#!/bin/bash
set -euo pipefail
export WORK="$PWD" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
if [[ -d /data/xzj/fig3_trackastra_20261221 ]];then
    py=/data/xzj/newfm_20261125/env_retest_v2/bin/python
    export ARCHIVES=/data/xzj/fig3_trackastra_20261221/data
    export PYTHONPATH=/data/xuzijing/ctc_lyx_20261202/ctcroot/outputs/02_eval_runtime/imagecodecs_py311_wheel_2026.3.6
else
    py=/home/lxy/miniconda3/envs/dinov3/bin/python
    export ARCHIVES=/mnt/huawei_deepcad/benchmark/external_benchmarks_20260901/CellTrackingChallenge/training_zips
fi
uptime
exec nice -n 15 "$py" -u code/prepare.py "$@"
