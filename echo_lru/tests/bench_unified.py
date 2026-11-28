#!/usr/bin/env python3
"""Unified KV-offload plan benchmark (offload-chain method).

Method (same for every candidate):
  T_base          original QLI
  T_ordered       ordered QLI (except plan_unordered, which uses T_base as upstream)
  T_chain         upstream QLI -> plan op, real data dependency
  plan-only       plan op on a fixed upstream output
Device view is collected with torch_npu.profiler (kernel P50); Event view is a
per-sample timing with state restore outside the Event window.

Every candidate .so is loaded in its own worker process (all Echo libraries
register the same torch.ops name).  Results are written per dataset:
  results/v2-standard/unified_glm.{json,md}
  results/v2-standard/unified_constructed.{json,md}

Usage:
  python3 bench_unified.py --orchestrate --device 2
  python3 bench_unified.py --orchestrate --device 2 --samples 10 --profile-steps 3
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

# Profiler scratch on /dev/shm.
PROFILE_ROOT = Path(os.environ.get("UNION_PROFILE_ROOT")
                    or tempfile.mkdtemp(prefix="unionprof.", dir="/dev/shm"))
(PROFILE_ROOT / "tmp").mkdir(parents=True, exist_ok=True)
os.environ["TMPDIR"] = os.environ["TMP"] = os.environ["TEMP"] = str(PROFILE_ROOT / "tmp")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("ECHO_PATH2_ASYNC", "0")

import numpy as np  # noqa: E402
import torch  # noqa: E402

import config  # noqa: E402
import refs  # noqa: E402

METHODS = config.METHODS

PROFILE_KINDS = ("echo_prepare", "echo_commit", "echo_publish", "echo_k0", "echo_k1", "echo_k2", "echo_k3", "newop")


# ---------------------------------------------------------------------------
# Artifact helpers
# ---------------------------------------------------------------------------
def artifact_info(path: str):
    p = Path(path)
    if not p.exists():
        return {"path": path, "exists": False}
    return {
        "path": str(p),
        "exists": True,
        "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
        "mtime": p.stat().st_mtime,
    }


def shape_key(batch, mtp, seq):
    return f"b{batch}_m{mtp}_s{seq}"


# ---------------------------------------------------------------------------
# Profiler
# ---------------------------------------------------------------------------
def _classify(name: str):
    n = name.lower()
    if "echo_lru_prepare" in n or "sparse_kv_lru_prepare" in n:
        return "echo_prepare"
    if "echo_lru_publish" in n:
        return "echo_publish"
    if "echo_lru_commit" in n or "sparse_kv_lru_commit" in n:
        return "echo_commit"
    if "echo_lru_init" in n:
        return "echo_init"
    if "echo_v2_kernel3" in n:
        return "echo_k3"
    if "echo_v2_kernel2" in n:
        return "echo_k2"
    if "echo_v2_sort" in n:
        return "echo_k0"
    if "echo_lru_kernel" in n:
        return "echo_k1"
    if n == "sparse_kv_plan" or n.startswith("sparsekvplan") or "ordered_bitmap_512" in n:
        return "newop"
    if "quantlightning" in n or "quant_lightning" in n:
        return "qli"
    if "addaicore" in n or ("adds" in n and "add" in n):
        return "add"
    return None


def profile_kernels(fn, restore, steps: int, tag: str):
    """Run one profiler window and return per-category kernel stats (P50)."""
    import torch_npu
    trace_dir = PROFILE_ROOT / f"trace_{tag}_{uuid.uuid4().hex[:8]}"
    trace_dir.mkdir(parents=True, exist_ok=True)
    schedule = torch_npu.profiler.schedule(wait=1, warmup=2, active=max(1, steps),
                                           repeat=1)
    with torch_npu.profiler.profile(
            activities=[torch_npu.profiler.ProfilerActivity.NPU],
            schedule=schedule,
            on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(trace_dir))) as prof:
        for _ in range(1 + 2 + max(1, steps)):
            if restore is not None:
                restore()
            fn()
            prof.step()
    torch_npu.npu.synchronize()

    by_name = {}
    for path in trace_dir.rglob("kernel_details.csv"):
        with path.open(newline="") as fh:
            for row in csv.DictReader(fh):
                name = row.get("Name") or row.get("Kernel Name") or ""
                dur = row.get("Duration(us)") or row.get("Duration(μs)")
                if not name or dur in (None, "", "N/A"):
                    continue
                try:
                    dur = float(dur)
                except ValueError:
                    continue
                by_name.setdefault(name, []).append(dur)
    shutil.rmtree(trace_dir, ignore_errors=True)

    return summarize_kernel_times(by_name)


def summarize_kernel_times(by_name):
    cats = {}
    for name, vals in by_name.items():
        cat = _classify(name)
        if cat is None:
            continue
        arr = np.asarray(vals, np.float64)
        entry = cats.setdefault(cat, {"count": 0, "p50_us": 0.0,
                                      "mean_us": 0.0, "names": []})
        entry["count"] += int(arr.size)
        entry["p50_us"] += float(np.percentile(arr, 50))
        entry["mean_us"] += float(arr.mean())
        entry["names"].append(name)
    # Each category is the P50 sum over its kernels ("separate" fallback).
    for entry in cats.values():
        entry["names"] = sorted(set(entry["names"]))
    return {"by_category": cats,
            "by_name": {k: float(np.percentile(v, 50))
                        for k, v in by_name.items()}}


def profile_group(cases, steps, method, seq):
    """Profile complete chains on one stream. Check the exact launch order before slicing."""
    import torch_npu
    from decimal import Decimal

    expected = {
        "base": ["qli"], "ordered": ["qli"],
        "plan_deferred": ["qli", "add", "echo_prepare", "echo_commit"],
        "plan": ["qli", "add", "echo_prepare", "echo_commit"],
        "newop": ["qli", "newop"], "newop_upstream": ["qli", "newop"], "newop_dual": ["qli", "newop"],
        "newop_adaptive": ["qli", "newop"],
    }[method]
    path = PROFILE_ROOT / f"sweep_{method}_{seq}_{uuid.uuid4().hex[:8]}"
    path.mkdir(parents=True)
    # Warm each shape after earlier golden and Event checks, outside this capture.
    for row, chain, restore, plan_only in cases:
        if restore is not None:
            restore()
        chain()
    torch.npu.synchronize()
    with torch_npu.profiler.profile(
        activities=[torch_npu.profiler.ProfilerActivity.NPU],
        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(path)),
    ):
        for row, chain, restore, plan_only in cases:
            for _ in range(steps):
                if restore is not None:
                    restore()
                chain()
            if plan_only is not None:
                for _ in range(steps):
                    restore()
                    plan_only()
        torch.npu.synchronize()

    records = []
    for csv_path in path.rglob("kernel_details.csv"):
        with csv_path.open(newline="") as f:
            for kernel in csv.DictReader(f):
                name = kernel["Name"]
                category = _classify(name)
                if category is not None:
                    start = Decimal(kernel["Start Time(us)"].strip())
                    records.append((start, category, name, float(kernel["Duration(us)"])))
    records.sort()
    cursor = 0
    def read_window(pattern):
        nonlocal cursor
        window = records[cursor:cursor + steps * len(pattern)]
        if [r[1] for r in window] != pattern * steps:
            raise RuntimeError(f"Unexpected device launches starting at {cursor} in {path}")
        cursor += len(window)
        by_name = {}
        spans = []
        for first in range(0, len(window), len(pattern)):
            start = window[first][0]
            last = window[first + len(pattern) - 1]
            spans.append(float(last[0] - start) + last[3])
        for _, _, name, duration in window:
            by_name.setdefault(name, []).append(duration)
        return summarize_kernel_times(by_name), refs.stats_us(spans)

    for row, _, _, plan_only in cases:
        pattern = [k for k in expected if k != "add"] if row.get("fused_numbering") else expected
        if method == "plan" and row["width"] > 4:
            pattern = ["qli", "add", "echo_k1", "echo_k2"]
        prof, row["device_span"] = read_window(pattern)
        row.update(profile=prof, qli_device_us=qli_device_us(prof))
        if plan_only is not None:
            row.update(plan_device_us=plan_device_us(prof), add_device_us=add_device_us(prof))
            plan_prof, row["standalone_plan_span"] = read_window([k for k in pattern if k in PROFILE_KINDS])
            row["standalone_plan_profile"] = plan_prof
    if cursor != len(records):
        raise RuntimeError(f"Unexpected extra device launches after {cursor} in {path}")
    shutil.rmtree(path)


def plan_device_us(prof: dict):
    cats = prof.get("by_category", {})
    return sum(cats[k]["p50_us"] for k in PROFILE_KINDS if k in cats)


def qli_device_us(prof: dict):
    return prof.get("by_category", {}).get("qli", {}).get("p50_us", 0.0)


def add_device_us(prof: dict):
    return prof.get("by_category", {}).get("add", {}).get("p50_us", 0.0)


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------
def prepare_qli_v2(kind, inputs, batch, width, seq, *, metadata=None, metadata_only=False):
    """Prepare one shape on the worker stream, outside the timing window."""
    from importlib import import_module

    ordered = kind == "ordered"
    variant = "ordered" if ordered else "base"
    op = "quant_lightning_indexer_v2_ordered" if ordered else "quant_lightning_indexer_v2"
    name = op if ordered else "quant_lightning_indexer"
    package_dir = str(HERE / "build" / f"qli-{variant}" / "python")
    if package_dir not in sys.path:
        sys.path.insert(0, package_dir)
    api = import_module(f"{config.V2_PACKAGES[kind]}.ops.attention.{op}")
    compute = getattr(api, name)
    q, k = inputs["query"], inputs["key"]
    ends = inputs["actual_seq_lengths_query"]
    lengths = dict(cu_seqlens_q=torch.cat((ends.new_zeros(1), ends)),
                   seqused_k=inputs["actual_seq_lengths_key"])
    layout = dict(layout_q="TND", layout_k="PA_BBND", mask_mode=3, cmp_ratio=1,
                  max_seqlen_q=width)
    if metadata is None:
        metadata = getattr(api, name + "_metadata")(
            q.size(1), k.size(2), q.size(2), refs.TOPK, 1, batch_size=batch,
            max_seqlen_k=seq, **lengths, **layout)
    if metadata_only:
        return metadata
    weights = inputs["weights"].float()

    def invoke(return_value=0):
        return compute(q, k, weights, inputs["query_dequant_scale"],
                       inputs["key_dequant_scale"], refs.TOPK, 1,
                       metadata=metadata, block_table=inputs["block_table"],
                       return_value=return_value, **lengths, **layout)
    return invoke


def topk_signature(indices, scores):
    """Across vendors, ties at the K-th score can select different tokens."""
    digest = hashlib.sha256()
    for ids, values in zip(indices[:, 0].cpu().numpy(), scores[:, 0].float().cpu().numpy()):
        if not np.isfinite(values).all():
            raise AssertionError("non-finite QLI score in full TopK")
        digest.update(np.sort(values).tobytes())
        above = values > values.min()
        order = np.argsort(ids[above])
        digest.update(ids[above][order].tobytes())
        digest.update(values[above][order].tobytes())
    return digest.hexdigest()


def plan_qli_shape(batch, width, capacity, seq):
    # Same ordered-decode bounds as DecodeTileShape in plan.
    return (batch <= 32 and width <= 4 and refs.TOPK == 2048
            and refs.TOPK <= capacity <= 8192 and seq + 1 <= (1 << 24))


def load_adaptive_plan():
    sys.path.insert(0, str(config.ADAPTIVE_ROOT / "python"))
    from cann_ops_transformer_sparsekvplan.ops.attention.sparse_kv_plan import sparse_kv_plan

    def invoke(*args):
        # The unified plan adapter supplies 17 buffers and two positional attributes.
        buffers, max_token, block_size = args[:-2], args[-2], args[-1]
        slot_to_token = buffers[7]
        sparse_kv_plan(*buffers, capacity=slot_to_token.size(1),
                       max_token=max_token, block_size=block_size)

    return invoke


def run_worker(args):
    import torch_npu
    if not torch.npu.is_available():
        raise RuntimeError("torch_npu reports no available device")
    torch.npu.set_device(args.device)

    data = args.data
    batches = [int(x) for x in args.batches.split(",") if x.strip()]
    seqs = [int(x) for x in args.seqs.split(",") if x.strip()]
    mtps = [int(x) for x in args.mtps.split(",") if x.strip()]
    widths = dict(refs.WIDTH_OF_MTP)
    capacities = dict(refs.CAP_OF_MTP)
    if args.kind != "plan" or args.method in ("plan", "newop_adaptive"):
        capacities = config.ADAPTIVE_CAPACITY
        widths = {mtp: mtp + 1 for mtp in capacities}
    elif args.method == "plan_deferred":
        widths[2], capacities[2] = 3, 8192
    unsupported = sorted(set(mtps) - widths.keys())
    if unsupported:
        print(f"[unsupported] MTP {unsupported} outside the common benchmark shapes "
              f"{sorted(widths)}", flush=True)
        mtps = [mtp for mtp in mtps if mtp in widths]
        if not mtps:
            raise ValueError("No requested MTP is supported by the common benchmark")
    scenarios = [s.strip() for s in args.scenarios.split(",") if s.strip()]
    template_batch = max(batches)
    plan_op = None
    method_cfg = None
    qli_plan_op = None
    if args.kind == "plan":
        method_cfg = METHODS[args.method]
        if method_cfg["abi"] != "aclnn":
            torch.ops.load_library(method_cfg["so"])
        if method_cfg["abi"] == "echo":
            ops = torch.ops.sparse_kv_plan_op
            plan_op = ops.echo_lru
            if args.method == "plan":
                qli_plan_op = getattr(ops, "echo_lru_qli", None)
        elif method_cfg["abi"] == "aclnn":
            plan_op = load_adaptive_plan()
        else:
            plan_op = torch.ops.sparse_kv_plan_op.ordered_bitmap_512
        cores = int(torch.ops.sparse_kv_plan_op.echo_lru_core_count()) \
            if method_cfg["abi"] == "echo" else 64

    qli_kind = "original"
    if args.kind == "ordered":
        qli_kind = "ordered"
    if args.kind == "plan":
        qli_kind = method_cfg["qli"]
    os.environ.setdefault("TORCH_EXTENSIONS_DIR", str(HERE / "build/torch-extensions" / qli_kind))
    print(f"[worker] data={data} kind={args.kind} method={args.method} "
          f"qli={qli_kind} device={args.device}", flush=True)

    out = {"data": data, "kind": args.kind, "method": args.method,
           "qli": qli_kind, "device": args.device,
           "batches": batches, "seqs": seqs, "mtps": mtps,
           "scenarios": scenarios, "artifact": None, "cases": []}
    if method_cfg is not None:
        out["artifact"] = artifact_info(method_cfg["so"])
        if unsupported:
            out["unsupported_mtps"] = unsupported
        if args.method in ("plan_deferred", "plan"):
            out["htd_dtype"] = args.htd_dtype

    t_start = time.perf_counter()
    grouped_cases = []
    for seq_index, seq in enumerate(seqs, 1):
        fixture = refs.make_fixture(data, seq, template_batch, args.device)
        print(f"[fixture:{data}] seq={seq} {fixture.key_mb:.0f} MB", flush=True)
        for batch in batches:
            for mtp in mtps:
                width = widths[mtp]
                if method_cfg and "max_seq" in method_cfg and seq > method_cfg["max_seq"][mtp]:
                    skey = shape_key(batch, mtp, seq)
                    out.setdefault("unsupported_shapes", []).append(skey)
                    print(f"[unsupported] {skey}: {args.method} MTP {mtp} limit "
                          f"{method_cfg['max_seq'][mtp]}", flush=True)
                    continue
                # The first causal position must have a full, distinct TopK.
                if seq - width + 1 < refs.TOPK:
                    print(f"[infeasible] {shape_key(batch, mtp, seq)}: first causal row has "
                          f"{seq - width + 1} tokens for TopK={refs.TOPK}", flush=True)
                    continue
                capacity = capacities[mtp]
                fused_numbering = qli_plan_op is not None and plan_qli_shape(batch, width, capacity, seq)
                tokens = batch * width
                qli_kwargs, _, meta, _ = fixture.inputs(batch, width)
                compute = prepare_qli_v2(qli_kind, qli_kwargs, batch, width, seq)

                def qli_fn(compute=compute):
                    return compute()[0]

                skey = shape_key(batch, mtp, seq)

                if args.kind in ("base", "ordered"):
                    out_kind = qli_fn()
                    torch.npu.synchronize()
                    refs.check_common(out_kind, tokens, meta["visible_seq_lens"])
                    scored_ids, scores = compute(return_value=1)
                    if not torch.equal(scored_ids, out_kind):
                        raise AssertionError(f"{skey}: QLI membership changed with return_value")
                    if args.kind == "ordered":
                        refs.check_ordered(out_kind)
                    signature = topk_signature(scored_ids, scores)
                    samples = refs.event_samples(
                        lambda: qli_fn(), None,
                        args.warmup, args.samples)
                    prof = {} if args.profile_group_lengths else profile_kernels(
                        qli_fn, None, args.profile_steps,
                        f"{data}_{skey}_{args.kind}")
                    row = {
                        "shape": skey, "batch": batch, "mtp": mtp,
                        "width": width, "seq_len": seq, "capacity": capacity,
                        "rows": tokens, "topk_signature": signature,
                        "event": refs.stats_us(samples),
                        "profile": prof,
                        "qli_device_us": qli_device_us(prof),
                        "topk_sha256": hashlib.sha256(out_kind[:, 0].cpu().numpy().tobytes()).hexdigest(),
                    }
                    out["cases"].append(row)
                    if args.profile_group_lengths:
                        grouped_cases.append((row, qli_fn, None, None))
                        continue
                    print(f"[{args.kind}] {skey} event_p50="
                          f"{refs.stats_us(samples)['p50_us']:.1f}us "
                          f"kernel_p50={qli_device_us(prof):.1f}us", flush=True)
                    continue

                # ---- plan worker ----
                out_up = qli_fn()
                torch.npu.synchronize()
                refs.check_common(out_up, tokens, meta["visible_seq_lens"])
                if method_cfg["qli"] == "ordered":
                    arr = refs.check_ordered(out_up)
                else:
                    arr = out_up[:, 0].cpu().numpy()
                topk_sha256 = hashlib.sha256(arr.tobytes()).hexdigest()
                unions = [int(np.unique(group).size)
                          for group in arr.reshape(batch, width * refs.TOPK)]
                for scenario in scenarios:
                    if scenario in refs.FULL_CACHE_FRACTIONS:
                        fraction = refs.FULL_CACHE_FRACTIONS[scenario]
                        if any(seq - u < capacity - round(fraction * u) for u in unions):
                            print(f"[infeasible] {skey}/{scenario}: insufficient non-query tokens",
                                  flush=True)
                            continue
                    tag = f"{args.method}_{data}_{skey}_{scenario}"
                    t0 = time.perf_counter()
                    if method_cfg["abi"] == "echo":
                        case, initial, pstats = refs.build_echo_case(
                            arr, meta, width, capacity, seq + 1, scenario)
                        compact = args.htd_dtype == "int16" and width <= 4
                        if compact:
                            if args.method not in ("plan_deferred", "plan"):
                                raise ValueError("int16 HTD requires tiled Echo")
                            initial = refs.compact_echo_initial(initial)
                        input_hit = refs.hit_rate_of(
                            case["topk_indices"], case["slot_to_token"], width)
                        blocks = refs.pick_blocks(batch, cores)
                        state, outputs, workspace, spl, reset = \
                            refs.allocate_echo_state(torch, initial, case,
                                                     args.device, blocks)
                        op = qli_plan_op if fused_numbering else plan_op
                        pos = out_up.view(tokens, refs.TOPK)
                        if not fused_numbering:
                            pos = pos + 1
                        golden = refs.check_echo_golden(
                            op, pos, spl, reset, state, outputs, workspace,
                            blocks, initial, case, args.device,
                            method_cfg["ref"])

                        def plan_only(pos=pos, spl=spl, reset=reset, state=state, outputs=outputs,
                                      workspace=workspace, blocks=blocks, op=op):
                            refs.echo_plan_call(op, pos, spl, reset, state,
                                                outputs, workspace, blocks)

                        def chain(qli_fn=qli_fn, tokens=tokens, spl=spl, reset=reset, state=state,
                                  outputs=outputs, workspace=workspace, blocks=blocks,
                                  op=op, fused_numbering=fused_numbering):
                            o = qli_fn()
                            p = o.view(tokens, refs.TOPK)
                            if not fused_numbering:
                                p = p + 1
                            refs.echo_plan_call(op, p, spl, reset, state,
                                                outputs, workspace, blocks)

                        def restore(state=state, initial=initial):
                            refs.restore_echo_state(state, initial, args.device)
                    else:
                        np_state, pstats = refs.build_newop_case(
                            arr, meta, width, capacity, seq, scenario)
                        input_hit = refs.hit_rate_of(
                            np_state["topk_indices"],
                            np_state["slot_to_token"][0::width], width)
                        state, outputs, max_token_attr, block_size = \
                            refs.allocate_newop_state(torch, np_state, args.device)
                        pos_view = out_up.view(tokens, refs.TOPK)
                        golden = refs.check_newop_golden(
                            plan_op, state, outputs, max_token_attr, block_size,
                            np_state)

                        def plan_only(pos_view=pos_view, state=state, outputs=outputs, max_token_attr=max_token_attr,
                                      block_size=block_size):
                            refs.newop_plan_call(plan_op, state, outputs,
                                                 max_token_attr, block_size,
                                                 topk=pos_view)

                        def chain(qli_fn=qli_fn, state=state, outputs=outputs, tokens=tokens,
                                  max_token_attr=max_token_attr, block_size=block_size):
                            o = qli_fn()
                            refs.newop_plan_call(plan_op, state, outputs,
                                                 max_token_attr, block_size,
                                                 topk=o.view(tokens, refs.TOPK))

                        def restore(state=state, np_state=np_state):
                            refs.restore_newop_state(state, np_state, args.device)

                    plan_samples = refs.event_samples(
                        plan_only, restore, args.warmup, args.samples)
                    chain_samples = refs.event_samples(
                        chain, restore, args.warmup, args.samples)
                    prof = {} if args.profile_group_lengths else profile_kernels(
                        chain, restore, args.profile_steps, tag)
                    pdev = plan_device_us(prof)
                    qdev = qli_device_us(prof)
                    adev = add_device_us(prof)
                    row = {
                        "shape": skey, "batch": batch, "mtp": mtp,
                        "width": width, "seq_len": seq, "capacity": capacity,
                        "rows": tokens, "scenario": scenario,
                        "golden": golden, "stats": {**pstats, "union_size_mean": float(np.mean(unions)),
                                                   "union_size_max": max(unions), "union_per_request": unions},
                        "topk_sha256": topk_sha256,
                        "input_hit_rate": input_hit,
                        "fused_numbering": fused_numbering,
                        **({"htd_dtype": "int16" if compact else "int32"}
                           if method_cfg["abi"] == "echo" else {}),
                        "plan_event": refs.stats_us(plan_samples),
                        "chain_event": refs.stats_us(chain_samples),
                        "profile": prof,
                        "plan_device_us": pdev,
                        "qli_device_us": qdev,
                        "add_device_us": adev,
                        "build_s": round(time.perf_counter() - t0, 2),
                    }
                    out["cases"].append(row)
                    if args.profile_group_lengths:
                        if not golden["ok"]:
                            raise AssertionError(f"{tag}: {golden}")
                        grouped_cases.append((row, chain, restore, plan_only))
                        print(f"[prepared] {tag} golden=PASS", flush=True)
                        continue
                    print(f"[plan:{args.method}] {skey}/{scenario} "
                          f"golden={'PASS' if golden['ok'] else 'FAIL'} "
                          f"plan_k={pdev:.1f} chain_k={qdev + adev + pdev:.1f} "
                          f"plan_e={row['plan_event']['p50_us']:.1f} "
                          f"chain_e={row['chain_event']['p50_us']:.1f}", flush=True)
                    torch.npu.synchronize()
        if grouped_cases and (seq_index % args.profile_group_lengths == 0 or seq_index == len(seqs)):
            label = args.method if args.kind == "plan" else args.kind
            profile_group(grouped_cases, args.profile_steps, label, seq)
            grouped_cases.clear()
            part = Path(args.part_out)
            part.parent.mkdir(parents=True, exist_ok=True)
            checkpoint = part.with_suffix(".tmp")
            checkpoint.write_text(json.dumps(out))
            checkpoint.replace(part)
            print(f"[profiled] {label} seq={seq} samples={args.profile_steps}", flush=True)
        fixture.release()
        torch.npu.empty_cache()

    out["elapsed_s"] = round(time.perf_counter() - t_start, 1)
    part = Path(args.part_out)
    part.parent.mkdir(parents=True, exist_ok=True)
    part.write_text(json.dumps(out, indent=2))
    print(f"[worker done] {part} in {out['elapsed_s']}s", flush=True)


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------
def _run(cmd, *env_scripts):
    if env_scripts:
        setup = 'source "$1" && shift && ' * len(env_scripts)
        cmd = ["bash", "-c", setup + 'exec "$@"', "qli-worker", *map(str, env_scripts), *cmd]
    print("[run]", " ".join(cmd) if isinstance(cmd, list) else cmd, flush=True)
    subprocess.run(cmd, check=True)


def orchestrate(args):
    requested = [m.strip() for m in args.methods.split(",") if m.strip()]
    missing = {m: METHODS[m]["so"] for m in requested
               if not Path(METHODS[m]["so"]).exists()}
    if missing:
        lines = ["missing candidate artifacts:"]
        for m, p in missing.items():
            env = {"newop_adaptive": "KV_NEWOP_ADAPTIVE_ROOT",
                   "plan_deferred": "KV_PLAN_DEFERRED_SO", "plan": "KV_PLAN_SO",
                   "plan_unordered": "KV_PLAN_UNORDERED_SO", "newop": "KV_NEWOP_SO",
                   "newop_upstream": "KV_NEWOP_UPSTREAM_SO", "newop_dual": "KV_NEWOP_DUAL_SO"}[m]
            lines.append(f"  {m}: {p}   (override with {env}=...)")
        raise SystemExit("\n".join(lines))
    for script in (config.BASE_ENV, config.ORDER_ENV):
        if not Path(script).is_file():
            raise SystemExit(f"Missing QLI V2 environment: {script}; run bash build_qli_v2.sh")

    results = Path(args.out_dir)
    parts = results / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    batches = args.batches
    seqs = args.seqs
    mtps = args.mtps
    scenarios = args.scenarios
    py = sys.executable

    for data in [d.strip() for d in args.datasets.split(",") if d.strip()]:
        common = [py, str(HERE / "bench_unified.py"), "--worker",
                  "--data", data, "--device", str(args.device),
                  "--batches", batches, "--seqs", seqs, "--mtps", mtps,
                  "--scenarios", scenarios, "--warmup", str(args.warmup),
                  "--samples", str(args.samples),
                  "--profile-steps", str(args.profile_steps)]
        base_part = parts / f"{data}_base.json"
        _run(common + ["--kind", "base", "--part-out", str(base_part)], config.BASE_ENV)
        ordered_part = parts / f"{data}_ordered.json"
        _run(common + ["--kind", "ordered", "--part-out", str(ordered_part)],
             config.ORDER_ENV)

        def signatures(part):
            cases = json.loads(part.read_text())["cases"]
            return {c["shape"]: c["topk_signature"] for c in cases}

        if signatures(base_part) != signatures(ordered_part):
            raise AssertionError(f"{data}: V2 TopK scores or above-cutoff tokens differ")

        for method in requested:
            part = parts / f"{data}_plan_{method}.json"
            env_script = config.ORDER_ENV if METHODS[method]["qli"] == "ordered" else config.BASE_ENV
            extra_env = [config.ADAPTIVE_VENDOR / "bin/set_env.bash"] if method == "newop_adaptive" else []
            _run(common + ["--kind", "plan", "--method", method,
                           "--htd-dtype", args.htd_dtype if method in ("plan_deferred", "plan") else "int32",
                           "--part-out", str(part)],
                 env_script, *extra_env)

    summarize(args)


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
def _load_parts(data: str, out_dir: Path):
    parts = out_dir / "parts"
    base_path = parts / f"{data}_base.json"
    ordered_path = parts / f"{data}_ordered.json"
    if not (base_path.exists() and ordered_path.exists()):
        raise SystemExit(
            f"missing raw parts under {parts} for data={data}.\n"
            "  `results/parts/` is gitignored and only exists after a run.\n"
            "  Run the orchestrator first, or use the output directory of a completed V2 run.")
    base = json.loads(base_path.read_text())
    ordered = json.loads(ordered_path.read_text())
    plans = {}
    for path in sorted(parts.glob(f"{data}_plan_*.json")):
        obj = json.loads(path.read_text())
        plans[obj["method"]] = obj
    return base, ordered, plans


def _index(cases, key="shape"):
    return {c[key]: c for c in cases}


def summarize(args):
    out_dir = Path(args.out_dir)
    for data in [d.strip() for d in args.datasets.split(",") if d.strip()]:
        base, ordered, plans = _load_parts(data, out_dir)
        base_idx = _index(base["cases"])
        ord_idx = _index(ordered["cases"])
        rows = []
        artifacts = {"base": {"path": config.V2_PACKAGES["original"]},
                     "ordered": {"path": config.V2_PACKAGES["ordered"]},
                     "plans": {m: p.get("artifact") for m, p in plans.items()}}
        for method, obj in plans.items():
            for case in obj["cases"]:
                skey = case["shape"]
                b = base_idx.get(skey)
                o = ord_idx.get(skey)
                t_base = b["event"]["p50_us"] if b else None
                t_ordered = o["event"]["p50_us"] if o else None
                chain_e = case["chain_event"]["p50_us"]
                offload_e = chain_e - t_base if t_base is not None else None
                offload_d = case["plan_device_us"] + case["add_device_us"]
                rows.append({
                    "method": method, **case,
                    "t_base_event_p50_us": t_base,
                    "t_ordered_event_p50_us": t_ordered,
                    "base_kernel_p50_us": b["qli_device_us"] if b else None,
                    "ordered_kernel_p50_us": o["qli_device_us"] if o else None,
                    "offload_event_us": offload_e,
                    "offload_device_us": offload_d,
                })
        result = {
            "dataset": data,
            "method": "offload_chain",
            "device": base["device"],
            "batches": base["batches"], "seqs": base["seqs"],
            "mtps": base["mtps"], "scenarios": base["scenarios"],
            "artifacts": artifacts,
            "base": base["cases"], "ordered": ordered["cases"],
            "results": rows,
        }
        (out_dir / f"unified_{data}.json").write_text(json.dumps(result, indent=2))
        (out_dir / f"unified_{data}.md").write_text(render_md(result))
        print(f"[summary] {out_dir / f'unified_{data}.json'}", flush=True)


def render_md(result):
    from report_tables import chain_header, chain_row, mdrow

    base = _index(result["base"])
    ordered = _index(result["ordered"])
    present = {r["method"] for r in result["results"]}
    methods = [m for m in METHODS if m in present]
    v2 = any("QuantLightningIndexerV2" in r["profile"]["by_category"]["qli"]["names"]
             for r in base.values() if "qli" in r["profile"]["by_category"])
    original = "QLI V2 原版" if v2 else "QLI 原版（V1）"
    ordered_name = "保序 V2" if v2 else "保序 QLI（V1）"
    candidates = [(m, ordered_name + " + " + m) for m in methods if m != "plan_unordered"]
    lines = [f"# {result['dataset']} 数据的联合测试", "",
             f"基线为 {original}。时间单位为 µs。此批历史记录用链内 QLI、编号转换、plan 各设备 kernel 的 P50 之和表示链耗时，kernel 间等待不计入。原版单独采集。增量与增幅均以该行原版为基准，当前行最优比较通过正确性校验的保序完整链。",
             "", "cold_reset 表示每次 decode 时重置缓存。full_cache_90pct 表示缓存已满，按查询并集预置约九成命中。"]
    for scenario in result["scenarios"]:
        lines += ["", f"## {scenario}", "",
                  *chain_header(["batch", "seq_len", "MTP"], original, candidates)]
        by = {(r["shape"], r["method"]): r for r in result["results"] if r["scenario"] == scenario}
        for key, record in sorted(base.items(), key=lambda item: (item[1]["batch"], item[1]["seq_len"], item[1]["mtp"])):
            times = {}
            for name, _ in candidates:
                r = by.get((key, name))
                if r and r["golden"]["ok"] and r["qli_device_us"] > 0 and r["plan_device_us"] > 0:
                    times[name] = r["qli_device_us"] + r["add_device_us"] + r["plan_device_us"]
            lines.append(chain_row([record["batch"], record["seq_len"], record["mtp"]],
                                   record["qli_device_us"] or None, times, candidates, missing="无有效样本"))
    lines += ["", "## 分项与 Event 交叉检查", "",
              "plan_unordered 消费原版 QLI 的输出。Event 包含调度时间。原版和保序列均为独立 indexer 的设备 kernel 时间。plan 设备列来自完整链内的 plan kernel。",
              "", mdrow("状态", "尺寸", "候选", "实际命中率", "校验", original, ordered_name, "链内 plan 设备", "编号转换", "完整链设备合计", "plan Event", "原版 Event", "完整链 Event", "Event 较原版增量 µs", "Event 增幅 %"),
              "|" + "---|" * 15]
    for r in result["results"]:
        key = r["shape"]
        head = [r["scenario"],key,r["method"],f'{r["input_hit_rate"]:.1%}']
        if not r["golden"]["ok"]:
            lines.append(mdrow(*head, "失败 " + ", ".join(r["golden"]["mismatch"]), *(["—"] * 10)))
            continue
        event_base = base[key]["event"]["p50_us"]
        event = r["chain_event"]["p50_us"]
        o = ordered.get(key)
        lines.append(mdrow(*head, "通过", f'{base[key]["qli_device_us"]:.1f}',
                           f'{o["qli_device_us"]:.1f}' if o else "未测",
                           f'{r["plan_device_us"]:.1f}', f'{r["add_device_us"]:.1f}',
                           f'{r["qli_device_us"] + r["offload_device_us"]:.1f}',
                           f'{r["plan_event"]["p50_us"]:.1f}', f"{event_base:.1f}",
                           f"{event:.1f}", f"{event-event_base:+.1f}", f"{(event-event_base)/event_base:+.2%}"))
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--orchestrate", action="store_true")
    p.add_argument("--summarize-only", action="store_true")
    p.add_argument("--worker", action="store_true")
    p.add_argument("--kind", choices=("base", "ordered", "plan"))
    p.add_argument("--htd-dtype", choices=("int32", "int16"), default="int32")
    p.add_argument("--method", choices=tuple(METHODS))
    p.add_argument("--data", choices=("glm", "constructed"))
    p.add_argument("--device", type=int, default=2)
    p.add_argument("--datasets", default="glm,constructed")
    p.add_argument("--methods", default="plan,plan_deferred,plan_unordered")
    p.add_argument("--batches", default="8,16")
    p.add_argument("--seqs", default="102400,358400")
    p.add_argument("--mtps", default="0,1,3")
    p.add_argument("--scenarios", default="cold_reset,full_cache_90pct")
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--samples", type=int, default=20)
    p.add_argument("--profile-steps", type=int, default=3)
    p.add_argument("--out-dir", default=str(HERE / "results" / "v2-standard"))
    p.add_argument("--part-out", default=None)
    p.add_argument("--group-plan-profiles", dest="profile_group_lengths", action="store_const", const=1,
                   default=0, help="profile the MTP widths of each length together")
    p.add_argument("--group-profiles", dest="profile_group_lengths", type=int, nargs="?", const=3,
                   help="number of consecutive sequence lengths per device profiler window (default 3 when enabled)")
    return p


def main():
    args = build_parser().parse_args()
    if args.worker:
        if args.profile_group_lengths < 0:
            raise SystemExit("Profile group length must be nonnegative")
        supported = args.method in ("plan_deferred", "plan", "newop", "newop_upstream", "newop_dual", "newop_adaptive")
        if args.profile_group_lengths and (args.profile_steps < 1 or (args.kind == "plan" and not supported)):
            raise SystemExit("Grouped profiling requires QLI, plan_deferred, plan or SparseKvPlan, steps >= 1")
        if not args.part_out:
            raise SystemExit("--part-out required for --worker")
        run_worker(args)
        return
    if args.summarize_only:
        summarize(args)
        return
    if args.orchestrate:
        orchestrate(args)
        return
    build_parser().print_help()


if __name__ == "__main__":
    main()
