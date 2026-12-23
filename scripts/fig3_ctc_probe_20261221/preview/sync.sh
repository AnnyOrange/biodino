#!/bin/bash
# Fetch interim scores and provenance only. Keep the locked main results separate.
set -euo pipefail
cd /mnt/huawei_deepcad/dinov3
a=scripts/fig3_ctc_probe_20261221/preview
export WORK=$PWD/outputs/02_eval_runs/fig3_ctc_probe_20261221
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
remote=5090-hxw-xzj:/data/xzj/fig3_ctc_probe_20261221/preview/
mkdir -p "$WORK/preview"
rsync -rt --timeout=100 --include='/ck*.log' --include='/link25599.log' --include='/ck*/' \
    --include='/ck*/code/' --include='/ck*/code/*' --include='/ck*/preview.py' --include='/ck*/manifest.json' --include='/ck*/replay.json' \
    --include='/ck*/progress.json' --include='/ck*/jobs.json' --include='/ck*/DONE' \
    --include='/ck*/scores/***' --include='/ck*/pilot/' --include='/ck*/pilot/*/' --include='/ck*/pilot/*/ck25599/' \
    --include='/ck*/pilot/*/ck25599/*/' --include='result.json' --include='audit.ok' --exclude='*' \
    "$remote" "$WORK/preview/"
nice -n 15 /home/lxy/miniconda3/envs/dinov3/bin/python "$a/report.py"
if [[ -f plot/fig3/tracking_20261221/preview_20261222/identity_macro.csv ]];then
    nice -n 15 /home/lxy/miniconda3/envs/dinov3/bin/python "$a/figure.py"
fi
