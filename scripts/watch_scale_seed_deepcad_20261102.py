#!/usr/bin/env python3
"""Fill three authorized deepcad GPUs with missing four-checkpoint ID tests."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import time


ROOT = Path('/mnt/huawei_deepcad/dinov3')
OUT = ROOT / 'outputs/02_eval_runs/unified_paper'
MASTER = OUT / 'scale_seed_id_20261031_queue.json'
PYTHON = '/mnt/huawei_deepcad/eval_envs/retest_20260918_v2/bin/python'
MODELS = {
    'biodino_1pb_seed1_ck4999', 'biodino_1pb_seed2_ck3499',
    'biodino_100tb_seed1_ck7999', 'biodino_100tb_seed3_ck5999',
}
LANES = {2: ('run_unified_paper_nucls.py', 'run_unified_paper_ctc.py'),
         3: ('run_unified_paper_rsna.py', 'run_unified_paper_ctc.py')}


def once():
    tasks = json.loads(MASTER.read_text())['tasks']
    pending = [job for job in tasks if job['model'] in MODELS and
               not Path(job['result']).is_file() and
               not job.get('blocked_reason')]
    launched = []
    for gpu, entrypoints in LANES.items():
        selected = []
        for entrypoint in entrypoints:
            for job in pending:
                if job['entrypoint'] == entrypoint:
                    copy = dict(job)
                    copy['allowed_hosts'] = sorted(set(job.get('allowed_hosts', [])) | {'deepcad'})
                    selected.append(copy)
        if not selected:
            continue
        queue = OUT / f'scale_seed_id31_deepcad_gpu{gpu}_queue.json'
        content = dict(tasks=selected, scope='Four selected 1PB/100TB FM-ID checkpoints on deepcad')
        if not queue.is_file() or json.loads(queue.read_text()) != content:
            temporary = queue.with_name(queue.name + f'.{os.getpid()}.tmp')
            temporary.write_text(json.dumps(content, indent=2) + '\n')
            temporary.replace(queue)
        slot = f'scale_seed_id31_deepcad_gpu{gpu}'
        command = [PYTHON, str(ROOT / 'scripts/launch_unified_priority_worker.py'),
                   '--host-label', 'deepcad', '--gpu', str(gpu),
                   '--queue', queue.name, '--slot', slot]
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=30)
        launched.append(dict(gpu=gpu, returncode=result.returncode,
                             output=result.stdout.strip()[-500:], error=result.stderr.strip()[-500:]))
    summary = dict(time=time.time(), pending=len(pending),
                   by_entrypoint={name: sum(job['entrypoint'] == name for job in pending)
                                  for name in sorted({job['entrypoint'] for job in pending})},
                   launched=launched)
    audit = OUT / 'audits/scale_seed_id_20261031/deepcad_fill_status.json'
    temporary = audit.with_name(audit.name + f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(summary, indent=2) + '\n')
    temporary.replace(audit)
    print(json.dumps(summary), flush=True)
    return len(pending)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--watch', action='store_true')
    args = parser.parse_args()
    while True:
        if not once() or not args.watch:
            break
        time.sleep(60)


if __name__ == '__main__':
    main()
