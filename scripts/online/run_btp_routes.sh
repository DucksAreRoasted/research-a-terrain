#!/usr/bin/env bash
# One BTP route curriculum. The optional weights file needs its sibling metrics.jsonl.
set -euo pipefail
if (( $# < 1 || $# > 3 )) || [[ -z ${1:-} || $1 == -* || ! ${2-8500} =~ ^[1-9][0-9]*$ ]]; then
  echo 'Usage: run_btp_routes.sh NEW_OUTPUT_DIRECTORY [TOTAL_ROUNDS [BTP_WEIGHTS]]' >&2
  exit 2
fi
extra=()
if (( $# == 3 )); then extra=(--btp-warm-weights "$(realpath "$3")"); fi
exec bash "$(dirname "$0")/run_closed_course.sh" train "$1" --rounds "${2-8500}" \
  --tgi-cold --btp --btp-routes --work-weight 0.15 --actor-batch 1792 \
  --seed 109 --eval-seed 111 --margin-weight 2 --touchdown-delay 5 \
  --amp none --actor-compiler inductor --critic-graph --box-layout v2 --async-after 305 \
  --sensor-noise --support-replay --support-from 1515 --profile-phases "${extra[@]}"
