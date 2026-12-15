#!/usr/bin/env bash
# Always use an unused output directory. No checkpoint or extra flags.
set -euo pipefail
if (( $# < 1 || $# > 2 )) || [[ -z ${1:-} || ${1:-} == -* || ! ${2-8500} =~ ^[1-9][0-9]*$ ]]; then
  echo 'Usage: run_btp.sh NEW_OUTPUT_DIRECTORY [ROUNDS]' >&2
  exit 2
fi
exec bash "$(dirname "$0")/run_closed_course.sh" train "$1" --rounds "${2-8500}" \
  --tgi-cold --btp --actor-batch 1792 --seed 109 --eval-seed 111 --margin-weight 2 --touchdown-delay 5 \
  --amp none --actor-compiler inductor --box-layout v2 --async-after 305 \
  --sensor-noise --support-replay --support-from 1515 --profile-phases
