#!/bin/bash
set -euo pipefail
export WORK=$PWD PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
host=$1
shift
if [[ $host == hxw ]];then
    run=/data/xzj/7b_ld094_hxw_20261204
    export BENCH=$run/hd/benchmark
    export PYTHONPATH="$WORK/code:$run/tools/pydeps:$run/hd/dinov3:$run/hd/dinov3/scripts"
    py=/data/xzj/newfm_20261125/env_retest_v2/bin/python
    lock=/data/xzj/fig3_trackastra_20261221
    cards="4 5 6 0"
else
    repo=/mnt/huawei_deepcad/dinov3
    run=$repo/outputs/02_eval_runs/7b_ld094_lyx_20261204
    export BENCH=/mnt/huawei_deepcad/benchmark
    export PYTHONPATH="$WORK/code:$repo:$repo/scripts:/mnt/huawei_deepcad/benchmark_model:$run/tools/pydeps"
    py=/mnt/huawei_deepcad/eval_envs/retest_20260918_v2/bin/python
    lock=$repo/outputs/02_eval_runs/fig3_expand_20261221
    cards="0 2 3 1"
fi
uptime
for model in "$@"; do
    [[ ! -e STOP && ! -e logs/$model.exit && ! -e logs/$model.failure && ! -e logs/$model.log ]]
    exec 9>"logs/$model.lock"
    flock -n 9
    while [[ ! -e STOP ]];do
        if [[ $model == ck26383 && ( ! -e "$run/weights/26383/VERIFIED" || ! -e "$run/train_config_26383_suxin_evalfp32.yaml" ) ]];then sleep 180;continue;fi
        if [[ $host == hxw ]];then
            if ! python3 -c "import json; s=json.load(open('$run/campaign_fp32/status.json'));assert not s['waiting'] and s['ram_available_fraction']>.25";then sleep 45;continue;fi
        fi
        if ! python3 -c "import os;assert os.getloadavg()[0]<.8*os.cpu_count()";then sleep 30;continue;fi
        for g in $cards;do
            exec 8>"$lock/gpu_$g.lock"
            if flock -n 8 && [[ $(nvidia-smi -i "$g" --query-gpu=memory.free --format=csv,noheader,nounits) -gt 31500 ]];then
                export CUDA_VISIBLE_DEVICES=$g
                break 2
            fi
            exec 8>&-
        done
        sleep 15
    done
    [[ ! -e STOP ]]
    echo "$(date -u) $model gpu=$CUDA_VISIBLE_DEVICES"
    if [[ $host == hxw ]];then
        assets=/data/xzj/extra_cls_20261201/hd/benchmark_model
        if [[ $model == gpfm ]];then assets=/data/xzj/extra_cls_20261201/hd/benchmark_model;fi
        cmd=(bwrap --bind / / --dev-bind /dev /dev --tmpfs /mnt --ro-bind "$assets" /mnt/huawei_deepcad/benchmark_model --ro-bind "$run/tools/model_utils.py" "$run/hd/dinov3/dinov3/eval/bio_segmentation/model_utils.py" --chdir "$WORK" -- "$py")
    elif [[ $model == official ]];then
        cmd=("$repo/outputs/02_eval_runs/7b_ld094_zxr_20261204/tools/bwrap" --bind / / --dev-bind /dev /dev --ro-bind "$run/tools/model_utils.py" "$repo/dinov3/eval/bio_segmentation/model_utils.py" --chdir "$WORK" -- "$py")
    else
        cmd=("$py")
    fi
    rc=0
    nice -n 15 "${cmd[@]}" -u code/embed_cells.py "$model" > "logs/$model.log" 2>&1 || rc=$?
    echo "$rc" > "logs/$model.exit"
    if ((rc));then touch "logs/$model.failure";exit "$rc";fi
    exec 8>&-
    exec 9>&-
done
