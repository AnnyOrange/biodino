#!/usr/bin/env python3
"""After the 7 missing 20TB-L (lw5 @79543) CTC jobs finish on zxr: build the frame index each result needs."""
import json, sys, time
from pathlib import Path
sys.path[:0] = ['/mnt/huawei_deepcad/dinov3', '/mnt/huawei_deepcad/dinov3/scripts']
import unified_paper_ctc_statistics as st
C = Path('/mnt/huawei_deepcad/dinov3/outputs/02_eval_runs/2026-11_superseded/lw5_ctc_zxr_20261109')
jobs = json.loads((C / 'lw5_ctc_jobs.json').read_text())['jobs']
while not (C / 'SCHEDULER_FINISHED.json').exists():
    time.sleep(60)
data = json.loads(st.DATA.read_text())
done = []
for j in jobs:
    p = Path(j['result'])
    if p.is_file():
        st.index_frames(p, data); done.append(j['key'])
(C / 'FINALIZED.json').write_text(json.dumps(dict(time=time.time(), indexed=done, missing=[j['key'] for j in jobs if j['key'] not in done]), indent=2) + '\n')
print('indexed', len(done), 'of', len(jobs))
