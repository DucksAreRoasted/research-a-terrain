#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
mode=${1:?bench or train}
out=${2:?new output directory}
profile=reach32
case "$mode" in
  bench48|train48) profile=stride48; mode=${mode%48} ;;
esac
common=(--m9 --save-every 1500 --preview-layout "$profile" --hard-course --tgi-cold --depth-cache-frames 56 --seed 109 --eval-seed 111 --margin-weight 2 --touchdown-delay 5
        --amp none --actor-compiler inductor --box-layout v2 --sensor-noise --support-replay --profile-phases)
if [[ "$profile" == stride48 ]]; then
  common+=(--actor-horizon 48 --actor-batch 1280 --fpm-query-block 1280)
fi
case "$mode" in
  bench)
    bash scripts/online/run_closed_course.sh bench "$out" "${common[@]}" --rounds 80 --support-from 25
    python scripts/online/m9_speed.py "$out" "$profile"
    ;;
  train)
    python scripts/online/m9_speed.py "${3:?benchmark directory required}" "$profile"
    exec bash scripts/online/run_closed_course.sh train "$out" "${common[@]}" --rounds 8500 --async-after 305 --support-from 1515
    ;;
  *) exit 2 ;;
esac
