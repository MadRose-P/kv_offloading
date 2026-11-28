#!/usr/bin/env bash
# Stateful graph-replay check of the tiled decode against the CPU reference.
#
#   bash run_decode_check.sh        # device 3, both layouts (int32 and int16 htd)
#   DEVICE=4 bash run_decode_check.sh
#
# Needs no upstream QLI: the TopK rows are generated in the script.
set -eo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")"
export ECHO_PATH2_ASYNC=0
python3 check_echo_decode.py plan --device "${DEVICE:-3}" --both-layouts
python3 check_echo_decode.py plan_deferred --device "${DEVICE:-3}" --both-layouts
