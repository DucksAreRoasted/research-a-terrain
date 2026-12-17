#!/usr/bin/env bash
# Usage: run_m74.sh OUTPUT {scratch|M5_OR_M6_WEIGHTS} [TOTAL_ROUNDS]
set -euo pipefail
source_args=()
if [[ "${2:?provide scratch or a weights file}" != scratch ]]; then
  source_args=(--btp-warm-weights "$(realpath "$2")")
fi
exec bash "$(dirname "$0")/run_closed_course.sh" train "$1" --rounds "${3:-13500}" \
  --tgi-cold --btp --m5 --m6 --representation HC --depth-cache-frames 76 \
  --btp-routes --work-weight 0.15 --actor-batch "${M6_ACTOR_BATCH:-1536}" \
  --seed 109 --eval-seed 111 --margin-weight 2 --touchdown-delay 5 \
  --amp none --actor-compiler inductor --critic-graph --box-layout v2 --async-after 305 \
  --sensor-noise --support-replay --support-from 1515 --profile-phases --offline-eval --save-every 1500 \
  --hard-course --wm-motion feedback "${source_args[@]}"
