#!/bin/bash
# Read-only monitor. Never relaunch training, weight transfer or feature jobs.
set -euo pipefail
cd /mnt/huawei_deepcad/dinov3
localroot=outputs/02_eval_runs/fig3_ctc_probe_20261221/preview
remote=5090-hxw-xzj
last='none'
for tick in $(seq 1 300); do
    [[ ! -f "$localroot/STOP" ]] || exit 0
    if ! state=$(ssh -o ConnectTimeout=15 -o BatchMode=yes "$remote" 'cd /data/xzj/fig3_ctc_probe_20261221/preview && python3 -' <<'PY'
import json
from pathlib import Path
p=Path('ck25599')
base=Path('/data/xzj/7b_ld094_hxw_20261204')
w=base/'weights/25599'
flags=[f for f in [p/'STOP',Path('STOP'),Path('../STOP'),*p.glob('part*/logs/*.failure')] if f.exists()]
status=json.loads((p/'progress.json').read_text()) if (p/'progress.json').exists() else {}
errors=any('Traceback' in f.read_text() or 'SHA MISMATCH' in f.read_text()
    for f in (Path('ck25599.log'),Path('link25599.log'),base/'pull_25599.log') if f.exists())
n=len(list((p/'scores/ck25599').glob('*.json')))
a=sum(f.with_name('audit.ok').exists() for f in (p/'pilot').glob('*/ck25599/*/result.json'))
print((w/'teacher_checkpoint.pth').stat().st_size, int((w/'VERIFIED').exists()), n, a,
      int(bool(flags or errors or status.get('failed') or status.get('paused'))))
PY
    ); then sleep 60; continue; fi
    read -r bytes ready n a failure <<< "$state"
    echo "$(date -u +%T) $bytes $ready $n $a $failure"
    if [[ "$failure" != 0 ]];then exit 1;fi
    if [[ "$n" == 8 && "$n.$a" != "$last" ]] && ((a%8==0 || a==64)); then
        bash scripts/fig3_ctc_probe_20261221/preview/sync.sh
        last="$n.$a"
    fi
    [[ "$a" == 64 && -f plot/fig3/tracking_20261221/preview_20261222/linking_macro.csv ]] && exit 0
    sleep 45
done
exit 2
