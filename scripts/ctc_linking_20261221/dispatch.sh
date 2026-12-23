#!/bin/bash
set -eu
cd /mnt/huawei_deepcad/dinov3
export MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
uptime
exec nice -n 15 /home/lxy/miniconda3/envs/dinov3/bin/python -u scripts/ctc_linking_20261221/continue.py "$1"
