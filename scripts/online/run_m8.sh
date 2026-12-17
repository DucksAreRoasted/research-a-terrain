#!/usr/bin/env bash
set -euo pipefail
out=${1:?output}
parent=${2:?M6 Hard 16000 or M8 weights}
init=${3:?initial.pt}
rounds=${4:-21000}
shift "$(( $# < 4 ? $# : 4 ))"
exec bash "$(dirname "$0")/run_closed_course.sh" train "$out" --rounds "$rounds" \
  --tgi-cold --btp --m5 --m6 --representation HC --depth-cache-frames 76 \
  --btp-routes --work-weight 0.15 --actor-batch 1536 --hard-course \
  --seed 109 --eval-seed 111 --margin-weight 2 --touchdown-delay 5 \
  --amp none --actor-compiler inductor --critic-graph --box-layout v2 --async-after 305 \
  --sensor-noise --support-replay --support-from 1515 --profile-phases --offline-eval --save-every 1500 \
  --btp-warm-weights "$parent" --m8-init "$init" "$@"
