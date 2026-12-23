#!/bin/bash
set -euo pipefail
cd /mnt/huawei_deepcad/dinov3
s=scripts/fig3_trackastra_20261221
r=outputs/02_eval_runs/fig3_trackastra_20261221
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
while [[ ! -f "$r/STOP_REFRESH" ]]; do
    if ! bash "$s/collect.sh"; then
        sleep 180
        continue
    fi
    delay=$(python3 - "$r/results" <<'PY'
from pathlib import Path
import json,sys
root=Path(sys.argv[1])
p=json.loads((root/'pilot_status.json').read_text())
f=root/'final_status.json'
stage=json.loads(f.read_text())['stage'] if f.exists() else ''
print(0 if p['failed'] or stage in ('complete','halted') else 600 if stage=='waiting for ck26383' else 90)
PY
)
    if ((delay==0)); then break; fi
    sleep "$delay"
done
