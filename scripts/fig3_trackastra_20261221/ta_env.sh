#!/bin/bash
set -euo pipefail
cd /data/xzj/fig3_trackastra_20261221
ctc=/data/xuzijing/ctc_lyx_20261202/ctcroot
export PYTHONPATH="$PWD/counterfactual:$PWD/deps:$PWD/code:$ctc/outputs/02_eval_runtime/py-ctcmetrics:$ctc/outputs/02_eval_runtime/imagecodecs_py311_wheel_2026.3.6"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 NUMBA_NUM_THREADS=2
export PYTHONHASHSEED=0
py=/data/xzj/newfm_20261125/env_retest_v2/bin/python
