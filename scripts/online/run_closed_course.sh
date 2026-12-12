#!/usr/bin/env bash
# One full-difficulty training layout per family, each expanded to all 21 levels.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/src:$PWD:$PWD/scripts/online${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
mode=${1:?smoke, bench, train or resume}
out=${2:?new output directory}
shift 2
if [[ "$mode" == resume ]]; then
  checkpoint=${1:?continuous checkpoint}
  shift
  exec python -u scripts/online/train_terrain_wm.py --resume "$checkpoint" "$out" --rounds 10000 "$@"
fi
common=(--from-scratch --train-rows 11 --variants 1 --query-layout tgi --scan-source pstm
  --course-collision indexed --edge-reward hiking --forward-stride 2 --actor-horizon 32 --depth-cache-frames 24
  --wm-backend cuda-graph --actor-backend cuda-graph --actor-compiler eager
  --async-collect --amp bf16 --save-every 500 --eval-every 500)
full=(--envs 4096 --batch 2048 --actor-batch 2048 --wm-updates 8 --critic-epochs 5
  --fpm-batch 4096 --fpm-steps 8 --fpm-query-block 2048)
case "$mode" in
  smoke) opts=(--envs 32 --batch 32 --actor-batch 32 --wm-updates 1 --critic-epochs 1
    --fpm-batch 32 --fpm-steps 1 --rounds 8 --wm-warmup 1 --async-after 0
    --benchmark-only --check-graph --depth-cache-frames 15) ;;
  bench) opts=("${full[@]}" --rounds 60 --wm-warmup 1 --async-after 5 --fpm-bootstrap 20
    --benchmark-only --check-graph) ;;
  train) opts=("${full[@]}" --rounds 10000 --wm-warmup 300 --fpm-bootstrap 1500
    --async-after 1600 --eval-rows 1 3 5 7 9 --eval-repeats 4) ;;
  *) echo 'Expected smoke, bench, train or resume' >&2; exit 2 ;;
esac
exec python -u scripts/online/train_terrain_wm.py "$out" "${common[@]}" "${opts[@]}" "$@"
