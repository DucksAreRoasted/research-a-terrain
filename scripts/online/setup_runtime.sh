#!/usr/bin/env bash
# Bootstrap only the pinned GPU dependencies. Never sync the CPU or source venv.
set -euo pipefail
cd "$(dirname "$0")/../.."
src=$(realpath "${SUPERMIMIC_PLUS:-$HOME/Desktop/supermimic_plus}")
lab=$(realpath "$src/../mjlab_research")
dest="$PWD/results/m0_1/runtime"
check_source() {
    if [[ "$(git -C "$1" rev-parse HEAD)" != "$2" || -n "$(git -C "$1" status --porcelain)" ]]; then
        echo "Expected a clean checkout at $2 in $1" >&2
        exit 1
    fi
}
check_source "$src" 9612100d83b9390e62d9ef6ecb8039f7a2c38f93
check_source "$lab" dd51a9fcc98791a2f0b018b3c7f71a3eefd5ecdd
if [[ -e "$dest" || -L "$dest" ]]; then
    echo "Existing runtime left untouched: $dest" >&2
    exit 1
fi
case "${1:-locked}" in
    locked)
        UV_PROJECT_ENVIRONMENT="$dest" uv sync --python 3.12 --project "$src" \
            --frozen --no-dev --no-install-project --no-editable
        ;;
    local)
        # Same host only. Copy libraries, never share editable imports or console scripts.
        "$src/.venv/bin/python" -c 'import sys; assert sys.version_info[:2] == (3, 12)'
        uv pip check --python "$src/.venv/bin/python"
        uv venv --python "$src/.venv/bin/python" "$dest"
        rsync -a --exclude='*.pyc' --exclude='__pycache__' --exclude='/supermimic*' \
            --exclude='/mjlab*' --exclude='/_virtualenv*' \
            "$src/.venv/lib/python3.12/site-packages/" "$dest/lib/python3.12/site-packages/"
        uv pip install --offline --no-deps --python "$dest/bin/python" "$lab"
        ;;
    *) echo "Usage: $0 [locked|local]" >&2; exit 2 ;;
esac
uv pip check --python "$dest/bin/python"
"$dest/bin/python" -m scripts.online.check_runtime
