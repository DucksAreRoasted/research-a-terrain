#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export G1_MODEL=/root/gpufree-data/mjlab_research/src/mjlab/asset_zoo/robots/unitree_g1/xmls/g1.xml
export PATH=/root/gpufree-data/research-a-terrain/results/m0_1/isolated/bin:$PATH
export OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 TORCHINDUCTOR_COMPILE_THREADS=6
cpfile=${1:?}
echo $$ > runner.pid
trap 'echo $? >runner.exit; date -Is >> timeline' EXIT
test -r "$G1_MODEL"
sha256sum -c <<<"351c73bc69287bd7a5316a4f23d32dd0e5481b1f5bab33b38da34d2634793159  graph.tar.gz"
tar xzf graph.tar.gz
for name in B; do
    weight=0
    if [[ $name = B ]]; then weight=0.25; fi
    sha256sum -c <<<"adbcdbceb8856490f9765949824081facf144799a3969f932229b6d621e07420  $cpfile"
    test ! -e "$name"
    echo "$name start $(date -Is)" >>timeline
    bash scripts/online/run_closed_course.sh resume "$name" "$cpfile" --rounds 9000 --tri-weight "$weight" --tri-pairs 16 --recovery-weight 0 >"$name.log" 2>&1
    test -s "$name/models_9000.pt" && test -s "$name/eval_9000.json" || exit 2
    echo "$name end $(date -Is)" >>timeline
    sha256sum "$name"/{models_9000.pt,weights_9000.pt,config.json,metrics.jsonl,eval_9000.json} >>checksums
done
sync
