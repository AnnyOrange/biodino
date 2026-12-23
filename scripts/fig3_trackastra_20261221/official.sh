#!/bin/bash
set -euo pipefail
cd /mnt/huawei_deepcad/dinov3
r=outputs/02_eval_runs/fig3_trackastra_20261221
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$PWD:$PWD/$r"
[[ $(nvidia-smi --id=0 --query-gpu=memory.free --format=csv,noheader,nounits) -gt 30300 ]]
exec nice -n 15 /home/lxy/miniconda3/envs/dinov3/bin/python -u scripts/fig3_trackastra_20261221/extract.py "$r" official /mnt/huawei_deepcad/weights/dinov3_vit7b16_pretrain_lvd1689m-a955f4ea.pth outputs/02_eval_runs/official_dinov3_baselines_20261111/official_dinov3_7b_fp8off_eval_config.yaml /mnt/huawei_deepcad/benchmark/external_benchmarks_20260901/CellTrackingChallenge/training_zips "$@"
