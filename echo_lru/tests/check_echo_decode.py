"""Replay ordered Echo decode against its stateful NumPy oracle on an NPU."""
import argparse

import numpy as np
import torch
import torch_npu

import config
import refs


def run_shape(op, batch, width, k, capacity, cols, device, compact, from_qli=False):
    rng = np.random.default_rng(83 + width)
    # Queries within one position are ordered and distinct. Positions share
    # tokens, including padding token 0. Later steps exercise HTD invalidation.
    def queries(step):
        rows = []
        for _ in range(batch * width):
            common = (np.arange(k // 2) * 4 + step * 7) % (cols // 2)
            private = rng.choice(np.arange(cols // 2, cols), k - len(common), replace=False)
            row = np.sort(np.concatenate((common, private))).astype(np.int32)
            if from_qli and row[0] == 0:
                # The oracle reserves 0. QLI represents this padding as a trailing -1.
                row = np.roll(row, -1)
            rows.append(row)
        return np.stack(rows)

    q = queries(0)
    case, initial, _ = refs.build_echo_case(q, {"req_ids": torch.arange(batch)}, width,
                                            capacity, cols, "cold_reset")
    if compact:
        initial = refs.compact_echo_initial(initial)
    for key, arr in initial.items():
        arr.fill(17)  # Arbitrary dirty memory must be legal on the first reset.
    blocks = refs.pick_blocks(batch, int(torch.ops.sparse_kv_plan_op.echo_lru_core_count()))
    state, outputs, ws, spl, reset = refs.allocate_echo_state(torch, initial, case, device, blocks)
    pos = torch.from_numpy(q - 1 if from_qli else q).to(device)

    def call():
        refs.echo_plan_call(op, pos, spl, reset, state, outputs, ws, blocks)

    call()  # Fill the shape/stream tiling cache before capture.
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        call()
    refs.restore_echo_state(state, initial, device)
    expected = {**initial, "htd": initial["htd"].astype(np.int32)}
    for step in range(7):
        if width > 4 and step == 1:
            # The first chunk stays resident. Disjoint tail tokens exercise
            # the second miss run while the first run has no misses.
            q = q.copy()
            q.reshape(batch, width, k)[:, 4:] = np.arange(1, k + 1)
        elif step in (1, 3, 4, 6):
            q = queries(step)
        mask = np.ones(batch, np.uint8) if step == 0 else (
            ((np.arange(batch) + step) % 3 == 0) & (step in (3, 6))).astype(np.uint8)
        case.update(topk_indices=q, reset_mask=mask)
        expected = refs.PLAN_COMPARE.reference_echo(case, expected)
        pos.copy_(torch.from_numpy(q - 1 if from_qli else q))
        reset.copy_(torch.from_numpy(mask))
        graph.replay()
        torch.npu.synchronize()
        for key, arr in expected.items():
            got = (state if key in state else outputs)[key].cpu().numpy()
            if key == "htd" and compact:
                got = refs.logical_htd(got, state["dth"].cpu().numpy())
            mismatch = np.argwhere(got != arr)
            if mismatch.size:
                at = tuple(mismatch[0])
                raise AssertionError(f"b{batch} p{width} k{k} step{step} {key}{at} "
                                     f"got={got[at]} expected={arr[at]} mismatches={len(mismatch)}")
        assert not state["fresh"].count_nonzero().item()
    # Validate the separate request-admission entry point on a live mixed batch.
    init_mask = (np.arange(batch) % 2 == 0).astype(np.uint8)
    torch.ops.sparse_kv_plan_op.echo_lru_init(
        torch.from_numpy(init_mask).to(device), state["htd"], state["dth"], state["lru"],
        state["free_slots"], state["avail"], state["fifo"], state["fresh"], blocks)
    torch.npu.synchronize()
    expected_empty = refs.PLAN_COMPARE.make_echo_initial({**case, "reset_mask": np.ones_like(init_mask)})
    for key in refs.PLAN_COMPARE.ECHO_STATE:
        wanted = expected[key].copy()
        wanted[init_mask != 0] = expected_empty[key][init_mask != 0]
        got = state[key].cpu().numpy()
        if key == "htd" and compact:
            got = refs.logical_htd(got, state["dth"].cpu().numpy())
        np.testing.assert_array_equal(got, wanted, err_msg=f"masked init {key}")
    np.testing.assert_array_equal(state["fresh"].cpu().numpy(), init_mask)
    print(f"PASS b={batch} P={width} k={k} B={capacity} cols={cols} compact={compact} replays=7 init=PASS", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("plan", "plan_deferred"))
    parser.add_argument("--device", type=int, default=3)
    parser.add_argument("--compact", action="store_true")
    parser.add_argument("--qli-input", action="store_true", help="exercise the plan raw QLI entry")
    parser.add_argument("--both-layouts", action="store_true")
    args = parser.parse_args()
    if args.qli_input and args.method != "plan":
        parser.error("--qli-input requires plan")
    torch.npu.set_device(args.device)
    torch.ops.load_library(config.METHODS[args.method]["so"])
    ops = torch.ops.sparse_kv_plan_op
    op = ops.echo_lru_qli if args.qli_input else ops.echo_lru
    shapes = [(1, 1, 2048, 2048, 12677), (3, 2, 2048, 4096, 20003),
              (31, 4, 2048, 8192, 32769), (7, 4, 2048, 2048, 19001),
              (2, 2, 512, 1024, 8193)]
    shapes.append((13, 3, 2048, 8192, 32791))
    if args.method == "plan" and not args.qli_input:
        shapes.extend((2, p, 2048, 16384, 102401) for p in range(5, 9))
    for compact in ((False, True) if args.both_layouts else (args.compact,)):
        for shape in shapes:
            if (compact or args.qli_input) and (shape[2] != 2048 or shape[1] > 4):
                continue
            run_shape(op, *shape, f"npu:{args.device}", compact, args.qli_input)
