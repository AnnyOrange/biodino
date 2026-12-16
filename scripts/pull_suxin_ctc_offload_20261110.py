#!/usr/bin/env python3
"""Pull finished suxin CTC results of the main-building offload (user 2026-11-10) into the S+/B campaign repo.

Only small files come back (component_result.json, head_metadata.json, invocation_manifest.json, train_epoch50.jsonl);
head_epoch50.pth and domains/ stay on suxin, recorded by head_epoch50.pth.REMOTE.json (host, path, bytes, SHA256, and
the SHA256 of the pulled component_result.json) as in the FM CTC suxin finalisation.  SUXIN_OFFLOAD.json records that
the evaluated weights were the backbone-only copy (tensor-equal to the source checkpoint; see weights/manifest.json).
Loops every 20 minutes until every offloaded (model, fold) has a result on the main side.
"""
import hashlib, json, subprocess, time
from pathlib import Path

D = Path('/mnt/huawei_deepcad/dinov3/outputs/02_eval_runs/suxin_ctc_offload_20261110')
TASKS = [tuple(x) for x in json.loads((D / 'suxin_ctc_tasks.json').read_text())]
MAN = json.loads((D / 'weights/manifest.json').read_text())
MAIN = Path('/mnt/liyixin22/20tb_splus_b_fmid_20261102/repo/outputs/02_eval_runs/unified_paper/results')
REMOTE = '/data_2/suxin/runs/hplus_fmid_20261109/ctcroot/outputs/02_eval_runs/unified_paper/results'
HOST = 'suxin-8H100-1'
SMALL = ('component_result.json', 'head_metadata.json', 'invocation_manifest.json', 'train_epoch50.jsonl')


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def ssh(cmd):
    return subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', HOST, cmd],
                          capture_output=True, text=True, timeout=600)


def once():
    todo = [(m, f) for m, f in TASKS if not (MAIN / m / f'ctc/fold{f}/seed0/component_result.json').is_file()]
    for m, f in todo:
        rdir = f'{REMOTE}/{m}/ctc/fold{f}/seed0'
        r = ssh(f'test -f {rdir}/component_result.json && sha256sum {rdir}/head_epoch50.pth && stat -c %s {rdir}/head_epoch50.pth')
        if r.returncode != 0:
            continue
        head_sha, _, size = r.stdout.split()[0], None, int(r.stdout.split()[-1])
        stage = D / 'results' / m / f'ctc/fold{f}/seed0'
        stage.mkdir(parents=True, exist_ok=True)
        files = ' '.join(f'{rdir}/{x}' for x in SMALL)
        p = subprocess.run(['rsync', '-a', *[f'{HOST}:{rdir}/{x}' for x in SMALL], str(stage) + '/'],
                           capture_output=True, text=True, timeout=1200)
        if p.returncode != 0 or not (stage / 'component_result.json').is_file():
            print('pull failed', m, f, p.stderr[-300:], flush=True)
            continue
        (stage / 'head_epoch50.pth.REMOTE.json').write_text(json.dumps(dict(
            host=HOST, path=f'{rdir}/head_epoch50.pth', bytes=size, sha256=head_sha,
            result_sha256=sha(stage / 'component_result.json'), domains=f'{rdir}/domains'), indent=2) + '\n')
        (stage / 'SUXIN_OFFLOAD.json').write_text(json.dumps(dict(
            reason='user 2026-11-10: CTC offloaded to suxin; weights = backbone-only copy, tensor-equal to the source',
            **MAN[m]), indent=2) + '\n')
        dest = MAIN / m / f'ctc/fold{f}/seed0'
        dest.mkdir(parents=True, exist_ok=True)
        for x in (*SMALL, 'head_epoch50.pth.REMOTE.json', 'SUXIN_OFFLOAD.json'):
            if (stage / x).is_file():
                (dest / x).write_bytes((stage / x).read_bytes())
        print(time.strftime('%FT%TZ', time.gmtime()), 'pulled', m, f, flush=True)
    return len(todo)


if __name__ == '__main__':
    while True:
        left = once()
        if left == 0:
            print('ALL DONE', flush=True)
            break
        time.sleep(1200)
