#!/usr/bin/env python3
"""Pull finished suxin results of the E/F 18639 offload (user 2026-11-11) into the S+/B campaign repo.

For every moved (main key, suxin key): once suxin has the result, copy that result directory WITHOUT weights/arrays
(*.pth, *.pt, *.npy, *.npz, *.safetensors, domains/, cache/) to the main result directory.  Heavy files stay on suxin;
a SUXIN_OFFLOAD.json records the suxin path, the backbone-copy provenance and the SHA256 of the pulled result json.
Loops every 20 minutes until every moved main key has its result.
"""
import hashlib, json, subprocess, time
from pathlib import Path

D = Path('/mnt/huawei_deepcad/dinov3/outputs/02_eval_runs/suxin_ctc_offload_20261110')
MOVE = json.loads((D / 'suxin_ef_tasks.json').read_text())
MAN = json.loads((D / 'weights/manifest.json').read_text())
QUEUE = Path('/mnt/liyixin22/20tb_splus_b_fmid_20261102/repo/outputs/02_eval_runs/unified_paper/splus_b_fmid_queue.json')
HOST, HD = 'suxin-8H100-1', '/data_2/suxin/runs/hplus_fmid_20261109/hd'
JOBS = f'{HD}/dinov3/outputs/02_eval_runs/hplus_fmid_20261109/hplus_jobs.json'
EXCL = ['--exclude=*.pth', '--exclude=*.pt', '--exclude=*.npy', '--exclude=*.npz', '--exclude=*.safetensors',
        '--exclude=domains/', '--exclude=cache/', '--exclude=*cache*/']


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def real(p):
    return p if p.startswith('/data_2') else HD + '/' + p.removeprefix('/mnt/huawei_deepcad/')


def once():
    main = {t['key']: t['result'] for t in json.loads(QUEUE.read_text())['tasks']}
    r = subprocess.run(['ssh', '-o', 'BatchMode=yes', HOST, f'cat {JOBS}'], capture_output=True, text=True, timeout=300)
    sux = {j['key']: real(j['result']) for j in json.loads(r.stdout)['jobs']} if r.returncode == 0 else {}
    left = 0
    for model, pairs in MOVE.items():
        for mk, sk in pairs:
            if mk is None:
                continue
            dest = Path(main.get(mk, ''))
            if not main.get(mk) or dest.is_file():
                continue
            left += 1
            src = sux.get(sk)
            if not src or subprocess.run(['ssh', '-o', 'BatchMode=yes', HOST, f'test -f {src}']).returncode != 0:
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            p = subprocess.run(['rsync', '-a', *EXCL, f'{HOST}:{Path(src).parent}/', f'{dest.parent}/'],
                               capture_output=True, text=True, timeout=1800)
            if p.returncode != 0 or not dest.is_file():
                print('pull failed', mk, p.stderr[-300:], flush=True)
                continue
            (dest.parent / 'SUXIN_OFFLOAD.json').write_text(json.dumps(dict(
                reason='user 2026-11-11: E/F 18639 remaining jobs offloaded to suxin; weights = backbone-only copy, '
                       'tensor-equal to the export', suxin_result=src, suxin_key=sk,
                result_sha256=sha(dest), **MAN[model]), indent=2) + '\n')
            left -= 1
            print(time.strftime('%FT%TZ', time.gmtime()), 'pulled', mk, flush=True)
    return left


if __name__ == '__main__':
    while True:
        n = once()
        if n == 0:
            print('ALL DONE', flush=True)
            break
        time.sleep(1200)
