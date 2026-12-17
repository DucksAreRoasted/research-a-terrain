#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
mode=${1:?bench or train}
out=${2:?new output directory}
common=(--m9 --hard-course --tgi-cold --depth-cache-frames 56 --seed 109 --eval-seed 111 --margin-weight 2 --touchdown-delay 5
        --amp none --actor-compiler inductor --box-layout v2 --sensor-noise --support-replay --profile-phases)
case "$mode" in
  bench)
    bash scripts/online/run_closed_course.sh bench "$out" "${common[@]}" --rounds 80 --support-from 25
    python scripts/online/m9_speed.py "$out"
    ;;
  train)
    python scripts/online/m9_speed.py "${3:?benchmark directory required}"
    exec bash scripts/online/run_closed_course.sh train "$out" "${common[@]}" --rounds 8500 --async-after 305 --support-from 1515
    ;;
  *) exit 2 ;;
esac
