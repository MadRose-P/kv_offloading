"""Paths and candidate matrix of the echo_lru test harness.

This is the only file that usually needs editing on another machine. Every
path can be overridden with an environment variable.

Shape/method facts (do not silently broaden):
  * every candidate takes topk=2048;
  * capacity follows the method and the number of positions (P = MTP + 1):
      P=4 -> 8192, P=1/2 -> 4096.
"""
from __future__ import annotations

import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                       # the echo_lru directory

# ---------------------------------------------------------------------------
# CPU references: the golden oracles. Do not edit them.
#   ref/plan_reference.py            admission order = token ascending
#   ref/plan_unordered_reference.py  admission order = flat first occurrence
# ---------------------------------------------------------------------------
REF_DIR = HERE / "ref"
PLAN_REFERENCE = REF_DIR / "plan_reference.py"
PLAN_UNORDERED_REFERENCE = REF_DIR / "plan_unordered_reference.py"

# ---------------------------------------------------------------------------
# Candidate libraries. All of them register the same `sparse_kv_plan_op.echo_lru`
# operator, so the harness runs one worker process per method.
# ---------------------------------------------------------------------------
PLAN_SO = os.environ.get("KV_PLAN_SO", str(ROOT / "plan" / "build" / "libecho_lru_plan.so"))
PLAN_DEFERRED_SO = os.environ.get(
    "KV_PLAN_DEFERRED_SO", str(ROOT / "plan_deferred" / "build" / "libecho_lru_plan_deferred.so"))
PLAN_UNORDERED_SO = os.environ.get(
    "KV_PLAN_UNORDERED_SO",
    str(ROOT / "plan_unordered" / "build" / "libecho_lru_plan_unordered.so"))

# ---------------------------------------------------------------------------
# Upstream QLI V2. Both variants are third-party packages that are not part of
# this repository.
#   original : KV_BASE_ENV   -> its set_env.bash
#   ordered  : KV_ORDER_ENV  -> its set_env.bash
# bench_unified.py imports the Python packages of these builds; install them
# into the current Python environment (or override the package names below).
# ---------------------------------------------------------------------------
BASE_ENV = os.environ.get("KV_BASE_ENV", "/path/to/qli_v2_base/bin/set_env.bash")
ORDER_ENV = os.environ.get("KV_ORDER_ENV", "/path/to/qli_v2_ordered/bin/set_env.bash")
V2_PACKAGES = {
    "original": os.environ.get("KV_BASE_PACKAGE", "cann_ops_transformer_gptv2base"),
    "ordered": os.environ.get("KV_ORDER_PACKAGE", "cann_ops_transformer_gptv2ordered"),
}
# Token-domain bounds of the comparison operator's host tiling, per MTP.
NEWOP_MAX_SEQ = {0: 358400, 1: 358400, 3: 1048576}
# Capacity per MTP used by the harness: MTP 0-1 -> 4096, MTP 2-3 -> 8192,
# MTP 4-7 -> 16384 slots per request (P x 2048). The names are kept from the
# shared harness; the candidates that need ADAPTIVE_ROOT / ADAPTIVE_VENDOR are
# the comparison operator's and are not part of this repository.
ADAPTIVE_CAPACITY = dict(enumerate((4096, 4096, 8192, 8192, 16384, 16384, 16384, 16384)))
ADAPTIVE_ROOT = Path(os.environ.get("KV_NEWOP_ADAPTIVE_ROOT", str(HERE / "build/newop-adaptive")))
ADAPTIVE_VENDOR = ADAPTIVE_ROOT / "vendors/sparsekvplan_transformer"

# ---------------------------------------------------------------------------
# Candidate matrix
#   qli: "ordered"   -> the plan consumes the ordered QLI output
#        "original"  -> the plan consumes the original (unordered) QLI output
#   abi: "echo"      -> sparse_kv_plan_op.echo_lru
#   ref: "plan"           -> token-ascending reference
#        "plan_unordered" -> flat first-occurrence reference
# ---------------------------------------------------------------------------
METHODS = {
    "plan": {"so": PLAN_SO, "qli": "ordered", "abi": "echo", "ref": "plan"},
    "plan_deferred": {"so": PLAN_DEFERRED_SO, "qli": "ordered", "abi": "echo",
                      "ref": "plan"},
    "plan_unordered": {"so": PLAN_UNORDERED_SO, "qli": "original", "abi": "echo",
                       "ref": "plan_unordered"},
}


def method_enabled(method: str) -> bool:
    """A method is runnable only if its library exists."""
    return Path(METHODS[method]["so"]).exists()


def missing_methods(methods) -> dict:
    return {m: METHODS[m]["so"] for m in methods if not method_enabled(m)}
