#!/usr/bin/env bash
# Tiled-decode measurement on the long-sequence shape (plan device time).
#
#   bash run_tiling.sh                       # device 3, batch 32, 1,048,576 tokens, int16 htd
#   DEVICE=4 BATCH=16 SEQS=358400 MTPS=0,1,2,3 bash run_tiling.sh
#   bash run_tiling.sh plan                  # one candidate
#
# Requires KV_ORDER_ENV (set_env.bash of the ordered QLI V2 package).
set -eo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")"
device=${DEVICE:-3}
dtype=${HTD_DTYPE:-int16}
tag=${RUN_TAG:-${dtype}-b${BATCH:-32}-s${SEQS:-1048576}}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} MKL_NUM_THREADS=${MKL_NUM_THREADS:-8}
export UNION_PROFILE_ROOT=${UNION_PROFILE_ROOT:-$PWD/build/profiles}
export KV_FIXTURE_CACHE=${KV_FIXTURE_CACHE:-$PWD/build/fixtures}
export ECHO_PATH2_ASYNC=0
source "${KV_ORDER_ENV:?Set KV_ORDER_ENV to the ordered QLI set_env.bash}"
if (( $# == 0 )); then set -- plan plan_deferred; fi
for method in "$@"; do
    python3 bench_unified.py --worker --kind plan --method "$method" --data "${DATA:-glm}" \
        --device "$device" --batches "${BATCH:-32}" --seqs "${SEQS:-1048576}" \
        --mtps "${MTPS:-0,1,2,3}" --htd-dtype "$dtype" \
        --scenarios cold_reset,full_cache_90pct \
        --samples "${SAMPLES:-5}" --warmup "${WARMUP:-2}" --profile-steps "${STEPS:-7}" \
        --part-out "results/tiling/$tag-$method.json"
done
