#!/usr/bin/env bash
# Stateful graph-replay check against the CPU reference (no upstream QLI needed:
# the TopK rows are generated in the script).
#
#   bash run_decode_check.sh        # device 3
#   DEVICE=4 bash run_decode_check.sh
set -eo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")"
export ECHO_PATH2_ASYNC=0
device="${DEVICE:-3}"
# echo_lru of the main variant, int32 and int16 htd, including MTP 4-7.
python3 check_echo_decode.py plan --device "$device" --both-layouts
# echo_lru_qli: raw zero-based ordered QLI indices with -1 padding.
python3 check_echo_decode.py plan --device "$device" --both-layouts --qli-input
# echo_lru of the deferred variant, int32 and int16 htd.
python3 check_echo_decode.py plan_deferred --device "$device" --both-layouts
