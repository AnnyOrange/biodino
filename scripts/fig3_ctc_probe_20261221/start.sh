#!/bin/bash
set -euo pipefail
host=$1
if [[ $host == hxw ]];then
    groups=("musk" "gpfm" "deepcellmorpho chief" "virchow" "ck26383")
    py=/data/xzj/newfm_20261125/env_retest_v2/bin/python
else
    groups=("official" "genbio_pathfm" "gigapath uni" "hoptimus0 cytoself")
    py=/home/lxy/miniconda3/envs/dinov3/bin/python
fi
export WORK="$PWD" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
uptime
for group in "${groups[@]}";do
    key=${group%% *}
    tmux new-session -d -s f3id_$key "bash code/run.sh $host $group >logs/$key.driver 2>&1"
    for model in $group;do
        tmux new-session -d -s f3score_$model "WORK=$PWD OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 nice -n 15 $py -u code/match.py $model >logs/$model.score 2>&1"
    done
done
if [[ $host != hxw ]];then
    tmux new-session -d -s f3controls "WORK=$PWD OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 nice -n 15 $py -u code/match.py centroid pixels >logs/controls.score 2>&1"
fi
