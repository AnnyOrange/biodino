#!/usr/bin/env python3
"""Watch the authorized transfer, retry failures, and publish its receipt."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'outputs/02_eval_runs/lw5_ood_transfer_20261110'
REPORT = ROOT / 'outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924/lw5_ood_transfer_20261110'
REMOTE = 'suxin-8H100-1:/data_2/suxin/runs/lw5_ood_transfer_20261110/plan/'


def active(state):
    try:
        cmd = Path('/proc', str(int(state['pid'])), 'cmdline').read_bytes()
        return b'transfer_lw5_to_suxin_20261110.py' in cmd
    except (OSError, KeyError, ValueError):
        return False


def main():
    os.nice(15)
    with (RUN / 'finalize_transfer.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        retries = 0
        deadline = time.monotonic() + 6 * 3600
        while time.monotonic() < deadline:
            state = json.loads((RUN / 'transfer_status.json').read_text())
            if state['status'] == 'REMOTE_SHA256_VERIFIED':
                note = REPORT / 'WEIGHT_DELIVERY.md'
                receipt = state['receipt']
                files = receipt['files']
                note.write_text(
                    '# lw5 权重交付\n\n'
                    f"远端 SHA256 核验时间：{receipt['verified_utc']}。\n\n"
                    '用户已明确授权本轮传输。权重和配置均已在 suxin 重新计算 SHA256，与主楼一致。\n\n'
                    + '\n'.join(f"- {name}: `{entry['path']}`；SHA256 `{entry['sha256']}`。" for name, entry in files.items())
                    + '\n\n本记录更新初始方案中的权重等待状态。本轮训练尚未启动；输入身份和新 full fine-tuning 入口仍需准备。\n'
                )
                command = ['rsync', '-a', '--checksum', '--timeout=120', '-e',
                           'ssh -o BatchMode=yes -o ConnectTimeout=15',
                           *[str(REPORT / name) for name in (
                               'job_plan.json', 'status.json', 'transfer_status.json',
                               'weight_transfer_plan.json', 'remote_weight_verified.json', 'WEIGHT_DELIVERY.md')], REMOTE]
                subprocess.run(command, check=True, timeout=180)
                result = dict(status='DELIVERY_AND_PLAN_SYNC_COMPLETE', verified_utc=receipt['verified_utc'], training_started=False)
                (RUN / 'transfer_finalized.json').write_text(json.dumps(result, indent=2) + '\n')
                print(json.dumps(result), flush=True)
                return
            if not active(state):
                if retries >= 3:
                    raise RuntimeError('Transfer retry budget exhausted; see transfer_status.json')
                retries += 1
                with (RUN / 'transfer_driver.log').open('a') as log:
                    child = subprocess.Popen([sys.executable, str(ROOT / 'scripts/transfer_lw5_to_suxin_20261110.py')],
                                             stdout=log, stderr=subprocess.STDOUT)
                    child.wait()
            time.sleep(10)
        raise TimeoutError('Transfer watch deadline reached; no success asserted')


if __name__ == '__main__':
    main()
