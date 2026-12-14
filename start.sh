#!/bin/bash
set -eu
cd /root/gpufree-data/D1213-109
export G1_MODEL=/root/gpufree-data/mjlab_research/src/mjlab/asset_zoo/robots/unitree_g1/xmls/g1.xml
export PATH=/root/gpufree-data/research-a-terrain/results/m0_1/isolated/bin:$PATH
export OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 TORCHINDUCTOR_COMPILE_THREADS=6
date -Is > formal.start
trap 'echo $? > formal.exit; date -Is > formal.end' EXIT
bash scripts/online/run_closed_course.sh train run --rounds 12500 --tgi-cold --seed 109 --eval-seed 111 --margin-weight 2 --touchdown-delay 5 --amp none --actor-compiler inductor --box-layout v2 --async-after 305 --sensor-noise --support-replay --support-from 1515 --profile-phases >formal.log 2>&1 &
p=$!
echo "$p" > formal.pid
( sleep "$(( $(date -d '2026-12-14 01:56:00' +%s) - $(date +%s) ))"; if [[ ! -f formal.exit ]] && grep -aq train_terrain_wm /proc/$p/cmdline; then kill -USR1 "$p"; fi ) </dev/null >>deadline.log 2>&1 &
wait "$p"
