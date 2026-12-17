#!/usr/bin/env bash
# Fresh six-family policy. The current command is the only task reference.
set -euo pipefail
if (( $# < 1 || $# > 2 )) || [[ -z ${1:-} || ${1:-} == -* || ! ${2-8500} =~ ^[1-9][0-9]*$ ]]; then
  echo 'Usage: run_anticipation.sh NEW_OUTPUT_DIRECTORY [ROUNDS]' >&2
  exit 2
fi
exec bash "$(dirname "$0")/run_closed_course.sh" train "$1" --rounds "${2-8500}" \
  --anticipate --tgi-cold --btp --m5 --m6 --representation HC --depth-cache-frames 76 \
  --btp-routes --work-weight 0.15 --actor-batch 1536 --hard-course \
  --seed 109 --eval-seed 111 --margin-weight 2 --touchdown-delay 5 \
  --amp none --actor-compiler inductor --critic-graph --box-layout v2 --async-after 305 \
  --sensor-noise --support-replay --support-from 1515 --profile-phases --offline-eval --save-every 500
