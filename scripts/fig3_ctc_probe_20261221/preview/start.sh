#!/bin/bash
set -euo pipefail
cd /data/xzj/fig3_ctc_probe_20261221/preview
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
uptime
exec nice -n 15 /data/xzj/newfm_20261125/env_retest_v2/bin/python -u "$PWD/preview.py" "$1"
