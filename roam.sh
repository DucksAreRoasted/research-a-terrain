#!/usr/bin/env bash
set -eu
cd "$(dirname "$(realpath "$0")")"
export PYTHONPATH="$PWD/src:$PWD/scripts/online:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export MUJOCO_GL=glfw PYOPENGL_PLATFORM=glx OMP_NUM_THREADS=2
py=${G1_PYTHON:-"$HOME/SuperMimic_Reproduce/.venv-train/bin/python"}
if [[ ! -x "$py" ]]; then py=python3; fi
exec "$py" scripts/online/roam_g1.py "$@"
