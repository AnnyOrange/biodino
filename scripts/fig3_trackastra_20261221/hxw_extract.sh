#!/bin/bash
set -euo pipefail
cd /data/xzj/fig3_trackastra_20261221
run=/data/xzj/7b_ld094_hxw_20261204
ctc=/data/xuzijing/ctc_lyx_20261202/ctcroot
export PYTHONPATH="$ctc:$ctc/outputs/02_eval_runtime/imagecodecs_py311_wheel_2026.3.6"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export CUDA_VISIBLE_DEVICES=$1
k=$2
shift 2
exec 8>gpu_${CUDA_VISIBLE_DEVICES}.lock
flock -n 8
uptime
[[ ! -e STOP ]]
[[ $(nvidia-smi --id="$CUDA_VISIBLE_DEVICES" --query-gpu=memory.free --format=csv,noheader,nounits) -gt 30300 ]]
exec nice -n 15 /data/xzj/newfm_20261125/env_retest_v2/bin/python -u code/extract.py . "ck$k" "$run/weights/$k/teacher_checkpoint.pth" "$run/train_config_${k}_suxin_evalfp32.yaml" data "$@"
