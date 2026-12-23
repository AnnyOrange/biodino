#!/bin/bash
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
run=$(dirname "$root")
ctc=/data/xuzijing/ctc_lyx_20261202/ctcroot
cd "$ctc"
export PYTHONPATH="$ctc:$ctc/outputs/02_eval_runtime/imagecodecs_py311_wheel_2026.3.6"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export CUDA_VISIBLE_DEVICES=0
py=/data/xzj/newfm_20261125/env_retest_v2/bin/python
if [[ $1 == restore ]]; then
    shift
    exec nice -n 15 "$py" -u "$root/repack.py" restore "$root" "$@"
fi
exec 8>"$root/gpu.lock"
flock -n 8
uptime
for k in 21503 24575; do
    [[ ! -e "$root/STOP" ]]
    while (( $(nvidia-smi --id=0 --query-gpu=memory.free --format=csv,noheader,nounits) < 30300 )); do
        [[ ! -e "$root/STOP" ]]
        sleep 60
    done
    date -u
    nice -n 15 "$py" -u "$root/embed_external.py" "$root" "ck$k" "$run/weights/$k/teacher_checkpoint.pth" "$run/train_config_${k}_suxin_evalfp32.yaml" "$@"
done
