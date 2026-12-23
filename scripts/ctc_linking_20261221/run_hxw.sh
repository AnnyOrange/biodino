#!/bin/bash
# Run once, under a single lock. No automatic retry.
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
run=$(dirname "$root")
ctc=/data/xuzijing/ctc_lyx_20261202/ctcroot
cd "$ctc"
export PYTHONPATH="$ctc:$ctc/outputs/02_eval_runtime/imagecodecs_py311_wheel_2026.3.6"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export CUDA_VISIBLE_DEVICES=0
exec 8>"$root/gpu.lock"
flock -n 8
uptime
for k in "$@"; do
    cfg="$run/train_config_${k}_suxin_evalfp32.yaml"
    weight="$run/weights/$k/teacher_checkpoint.pth"
    [[ -s "$cfg" && -s "$weight" && -s "$run/weights/$k/VERIFIED" ]]
    [[ ! -e "$root/STOP" ]]
    while (( $(nvidia-smi --id=0 --query-gpu=memory.free --format=csv,noheader,nounits) < 30300 )); do
        [[ ! -e "$root/STOP" ]]
        sleep 60
    done
    date -u
    nice -n 15 /data/xzj/newfm_20261125/env_retest_v2/bin/python -u "$root/embed.py" "$root" "ck$k" "$weight" "$cfg" \
       --sets ${DOMAINS:-DIC-C2DH-HeLa Fluo-N2DL-HeLa}
done
date -u
