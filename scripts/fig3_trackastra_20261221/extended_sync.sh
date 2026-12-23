#!/bin/bash
set -euo pipefail
cd /mnt/huawei_deepcad/dinov3
s=scripts/fig3_trackastra_20261221
r=outputs/02_eval_runs/fig3_trackastra_20261221
host=5090-hxw-xzj
h=/data/xzj/fig3_trackastra_20261221
mkdir -p "$r/results/extended"
while [[ ! -e "$r/STOP_REFRESH" ]]; do
    if rsync -rt --include='/plan.json' --include='/status.json' --include='/pilot/' --include='/pilot/**/' --include='result.json' --include='audit.ok' --exclude='*' "$host:$h/extended/" "$r/results/extended/"; then
        python3 "$s/extended_report.py"
        if grep -Eq '"stage": "(complete|held|halted)"' "$r/results/extended/status.json"; then break; fi
    fi
    sleep 120
done
