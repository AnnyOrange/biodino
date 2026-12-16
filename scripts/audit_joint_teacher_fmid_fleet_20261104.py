"""Run the 20-minute dynamic capacity audit on every authorized host."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN = ROOT / 'outputs/02_eval_runs/joint_teacher_corrca_fmid_seed0_20261104_r6'
AUDITOR = ROOT / 'scripts/audit_joint_teacher_fmid_capacity_20261104.py'
REMOTE_PYTHON = '/mnt/huawei_deepcad/eval_envs/retest_20260918_v2/bin/python'
TARGETS = (
    ('5090-zxr', '0,1,2,3', 100.0),
)


def main() -> int:
    rows = []
    for host, gpus, max_util in TARGETS:
        base = [str(AUDITOR), '--campaign', str(CAMPAIGN), '--host', host,
                '--gpus', gpus, '--max-utilization-pct', str(max_util), '--slots-cap', '8']
        if host == '5090-zxr':
            command = [sys.executable, *base]
            cwd = ROOT
        else:
            command = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', host,
                       REMOTE_PYTHON, *base]
            cwd = ROOT
        started = time.time()
        try:
            result = subprocess.run(command, cwd=cwd, capture_output=True, text=True,
                                    timeout=360)
            row = dict(host=host, gpus=gpus, returncode=result.returncode,
                       elapsed_seconds=round(time.time() - started, 2),
                       stdout=result.stdout[-6000:], stderr=result.stderr[-3000:])
        except (OSError, subprocess.TimeoutExpired) as error:
            row = dict(host=host, gpus=gpus, returncode=None,
                       elapsed_seconds=round(time.time() - started, 2), error=repr(error))
        rows.append(row)

    report = dict(time_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                  campaign=str(CAMPAIGN), targets=rows)
    log = CAMPAIGN / 'fleet_capacity_audit_20261104.jsonl'
    with log.open('a') as stream:
        stream.write(json.dumps(report, ensure_ascii=True) + '\n')
    print(json.dumps(report, ensure_ascii=False))
    return 0 if all(row.get('returncode') == 0 for row in rows) else 1


if __name__ == '__main__':
    raise SystemExit(main())
