#!/bin/bash
set -euo pipefail
cd /mnt/huawei_deepcad/dinov3
a=scripts/fig3_ctc_probe_20261221
export WORK="$PWD/outputs/02_eval_runs/fig3_ctc_probe_20261221"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
remote=5090-hxw-xzj:/data/xzj/fig3_ctc_probe_20261221/
mkdir -p "$WORK/remote"
while [[ ! -f "$WORK/STOP_REFRESH" ]]; do
    if rsync -rt --timeout=150 --include='/progress.json' --include='/jobs.json' --include='/pilot/' --include='/pilot/**/' --include='/scores/' --include='/scores/**/' --include='/scores/**.json' --include='/scores/**.npz' --include='/logs/' --include='/logs/*.failure' --include='result.json' --include='audit.ok' --exclude='*' "$remote" "$WORK/remote/";then
        /home/lxy/miniconda3/envs/dinov3/bin/python "$a/summary.py"
        if [[ -e "$WORK/COMPLETE" || -e "$WORK/HALTED" ]];then break;fi
    fi
    if [[ ${1:-} == once ]];then break;fi
    sleep 180
done
