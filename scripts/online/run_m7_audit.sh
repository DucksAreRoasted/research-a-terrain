#!/usr/bin/env bash
# Run from the project training venv. Existing trajectory caches belong to one fixed protocol.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/src:$PWD/scripts/online:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OMP_NUM_THREADS=2
out=results/btp/m7_0
mkdir -p "$out"
for stage in continuity events forks extra score validate confirm dynamics results; do
    python -u "scripts/online/m7_${stage}.py" 2>&1 | tee "$out/${stage}.log"
done
