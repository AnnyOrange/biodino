#!/bin/bash
set -euo pipefail
cd /mnt/huawei_deepcad/dinov3
s=scripts/fig3_trackastra_20261221
r=outputs/02_eval_runs/fig3_trackastra_20261221/results
host=5090-hxw-xzj
h=/data/xzj/fig3_trackastra_20261221
rsync -rt --include='/pilot_plan.json' --include='/pilot_status.json' --include='/final_status.json' --exclude='/pilot/*/ck21503/' --exclude='/pilot/*/ck24575/' --include='/pilot/' --include='/pilot/**/' --include='result.json' --include='audit.ok' --exclude='*' "$host:$h/" "$r/"
python3 "$s/report.py"
