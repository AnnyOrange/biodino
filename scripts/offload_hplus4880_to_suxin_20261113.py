#!/usr/bin/env python3
"""Offload pending FM-ID tests of H+ cooldown and high-resolution points to suxin.

User 2026-11-18: get the already-produced HR checkpoints tested on suxin quickly.
Earlier authorization 2026-11-13: new H+ cooldown checkpoints should also be tested on suxin.

Per point, in priority order (latest steps first):
  1. wait until the export is complete (teacher_checkpoint.pth written > 15 min ago);
  2. backbone-only, tensor-equal copy (extract_eval_backbones_for_suxin_20261110.py; manifest with source and copy SHA256);
  3. rsync to suxin (resumable), verify the SHA256 there;
  4. move ONLY the tasks that are still pending on the main building and not running there (no execution guard) and that
     have a suxin counterpart; segmentation heads take their spatial_cache job along.  Everything else stays on the main
     building (bone age, FiLM, lc25000 global, native bbbc041, NuCLS, RSNA);
  5. register on suxin (extra_models.json scope 'subset' + hplus_suxin_20261109.py register_extra) and publish the
     main-key -> suxin-key mapping in suxin_tasks.json (the S+/B watcher re-reads it every round and pins those main keys to
     suxin).  Results come back with pull_suxin_hplus4880_offload_20261113.py.
Never moves checkpoints anywhere but this backbone copy; weights on suxin are deleted after all their jobs are done (manual).
"""
import hashlib, json, os, subprocess, sys, time
from pathlib import Path

ROOT = Path('/mnt/huawei_deepcad/dinov3')
D = ROOT / 'outputs/02_eval_runs/suxin_hplus4880_20261113'
W = D / 'weights'
MAP = D / 'suxin_tasks.json'
ARMS = ROOT / 'outputs/01_training_runs/hplus_cls_fork_20261109/arms'
REPO = Path('/mnt/liyixin22/20tb_splus_b_fmid_20261102/repo/outputs/02_eval_runs/unified_paper')
HOST, P = 'suxin-8H100-1', '/data_2/suxin/runs/hplus_fmid_20261109'
HD = P + '/hd'
RW = HD + '/dinov3/outputs/02_eval_runs/suxin_hplus4880_20261113/weights'
CAMP = HD + '/dinov3/outputs/02_eval_runs/hplus_fmid_20261109'
# priority (first READY item is sent); current request puts already-produced HR points first
ORDER = [('D_lw5_cooldown_official_hplus', 17615), ('D_lw5_cooldown_official_hplus', 18639), ('E4880_mt3_lw5weights', 18543),
         ('HR_E4880_21471_g384_512', 24399), ('HR_E4880_21471_g384_512', 23423),
         ('HR_E4880_21471_g384_512', 22447),
         ('E4880_mt3_lw5weights', 20495), ('E4880_mt3_lw5weights', 21471), ('F4880_mt3_phis_w0p6', 21471),
         ('F4880_mt3_phis_w0p6', 20495), ('E4880_mt3_lw5weights', 19519), ('F4880_mt3_phis_w0p6', 19519),
         ('F4880_mt3_phis_w0p6', 18543), ('T_ssl_lr5e5_trunk', 21471), ('T_ssl_lr5e5_trunk', 23423),
         ('T_ssl_lr5e5_trunk', 27327)]   # 31231 dropped 2026-11-16 (T stopped, user)   # 2026-11-16: T grid points, tests to suxin
NOT_ON_SUXIN = ('bone_age', 'film_age', 'global__lc25000', 'native_box__bbbc041', 'nucls_qc', 'rsna_pneumonia')


def log(m):
    print(time.strftime('%FT%TZ', time.gmtime()), m, flush=True)


def ssh(cmd, timeout=600):
    return subprocess.run(['ssh', '-o', 'BatchMode=yes', HOST, cmd], capture_output=True, text=True, timeout=timeout)


def suxin_template_suffixes():
    r = ssh(f"python3 -c \"import json;print(json.dumps(sorted(x['key'].split('__',1)[1] for x in json.load(open('{CAMP}/hplus_jobs.json'))['jobs'] if x['model']=='biodino_20tb_hplus_ck19519')))\"")
    return set(json.loads(r.stdout))


def plan(model, sux):
    q = json.loads((REPO / 'splus_b_fmid_queue.json').read_text())['tasks']
    locks = set(os.listdir(REPO / 'locks'))
    pairs, seg = [], set()
    for t in q:
        if not t['key'].startswith(model + '__') or Path(t['result']).is_file():
            continue
        if f"execution_{t['key']}.claimdir" in locks:
            continue                                       # running on the main building: leave it
        suf = t['key'].split('__', 1)[1]
        if suf.startswith(NOT_ON_SUXIN):
            continue
        sk = next((c for c in (suf, suf + '__seed0') if c in sux), None)
        if sk is None:
            continue
        pairs.append([t['key'], f'{model}__{sk}'])
        if sk.startswith('segmentation__'):
            ds, split = sk.split('__')[1:3]
            seg.add(f'{model}__spatial_cache__{ds}__{split}')
    return pairs, sorted(seg)


def push_parallel(model, n=16):
    """The main->suxin link limits each TCP stream to ~0.15 MB/s but not the sum (measured 2026-11-13): split the backbone copy
    into n parts, rsync them concurrently (resumable), reassemble on suxin; the caller verifies the SHA256."""
    src = W / f'{model}.pth'
    cd = W / f'chunks_{model}'
    if not cd.is_dir():
        tmp = W / f'chunks_{model}.tmp'
        subprocess.run(['rm', '-rf', str(tmp)]); tmp.mkdir()
        subprocess.run(['split', '-n', str(n), '-d', '-a', '2', str(src), str(tmp / 'part_')], check=True)
        tmp.rename(cd)
    rcd = f'{RW}/chunks_{model}'
    ssh(f'mkdir -p {rcd}')
    for f in ('manifest.json', f'{model}.config.yaml'):
        subprocess.run(['rsync', '-a', '--timeout=120', str(W / f), f'{HOST}:{RW}/'], check=True)
    parts = sorted(cd.iterdir())
    pending = list(parts)
    while pending:
        procs = [(p, subprocess.Popen(['rsync', '-a', '--partial', '--partial-dir=.rsync-partial', '--timeout=180', str(p), f'{HOST}:{rcd}/']))
                 for p in pending]
        pending = [p for p, pr in procs if pr.wait() != 0]
        if pending:
            log(f'{model}: {len(pending)} parts failed, retrying'); time.sleep(30)
    names = ' '.join(p.name for p in parts)
    r = ssh(f'cd {rcd} && cat {names} > ../{model}.pth.tmp && mv ../{model}.pth.tmp ../{model}.pth && cd .. && rm -rf {rcd}', timeout=1800)
    assert r.returncode == 0, r.stderr
    subprocess.run(['rm', '-rf', str(cd)])


def main():
    W.mkdir(parents=True, exist_ok=True)
    mapping = json.loads(MAP.read_text()) if MAP.exists() else {}
    sux = suxin_template_suffixes()
    assert len(sux) == 73, len(sux)
    ssh(f'mkdir -p {RW}')
    def ready(arm, step):
        wt = ARMS / arm / 'eval' / f'training_{step}' / 'teacher_checkpoint.pth'
        return wt.is_file() and time.time() - wt.stat().st_mtime > 900
    while True:
        todo = [(a, s_) for a, s_ in ORDER if f'biodino_hplus_zxr_{a}_ck{s_}' not in mapping]
        if not todo:
            break
        nxt = next(((a, s_) for a, s_ in todo if ready(a, s_)), None)
        if nxt is None:
            time.sleep(300); continue
        arm, step = nxt
        model = f'biodino_hplus_zxr_{arm}_ck{step}'
        wt = ARMS / arm / 'eval' / f'training_{step}' / 'teacher_checkpoint.pth'
        man = json.loads((W / 'manifest.json').read_text()) if (W / 'manifest.json').exists() else {}
        if model not in man:
            subprocess.run(['nice', '-n', '10', '/home/lxy/miniconda3/envs/dinov3/bin/python',
                            str(ROOT / 'scripts/extract_eval_backbones_for_suxin_20261110.py'), str(W),
                            f'{model}={wt}={ARMS / arm / "config.yaml"}'], check=True)
            man = json.loads((W / 'manifest.json').read_text())
        push_parallel(model)
        got = ssh(f'sha256sum {RW}/{model}.pth', timeout=1800).stdout.split()[0]
        assert got == man[model]['backbone_sha256'], (model, got)
        log(f'{model} on suxin, sha verified')
        pairs, seg = plan(model, sux)
        if not pairs:
            log(f'{model}: nothing left to move'); mapping[model] = []; MAP.write_text(json.dumps(mapping, indent=1)); continue
        keys = sorted({sk for _, sk in pairs} | set(seg))
        spec = dict(name=model, step=step, checkpoint=f'/mnt/huawei_deepcad/dinov3/outputs/02_eval_runs/suxin_hplus4880_20261113/weights/{model}.pth',
                    train_config=f'/mnt/huawei_deepcad/dinov3/outputs/02_eval_runs/suxin_hplus4880_20261113/weights/{model}.config.yaml',
                    scope='subset', arm=arm, priority=True, keys=keys,
                    note=(('user 2026-11-18: H+ 384/512 high-resolution stage checkpoint; ' if arm.startswith('HR_') else
                           'user 2026-11-13: H+ 4880-step cooldown point; ')
                          + 'backbone-only copy (tensor-equal, SHA in manifest); '
                          + 'only tasks still pending on the main building and not running there'))
        py = ("import json,shutil,os\n"
              f"p='{CAMP}/extra_models.json'\n"
              "b=p+'.before_hplus4880_20261113'\n"
              "os.path.exists(b) or shutil.copy2(p,b)\n"
              "d=json.load(open(p))\n"
              f"s=json.loads({json.dumps(json.dumps(spec))})\n"
              "d=[x for x in d if x['name']!=s['name']]+[s]\n"
              "json.dump(d,open(p,'w'),indent=2)\n")
        r = ssh(f"python3 - <<'E'\n{py}E\ncd {P} && ./bw.sh /mnt/huawei_deepcad/eval_envs/retest_20260918_v2/bin/python -u "
                f"/mnt/huawei_deepcad/dinov3/scripts/hplus_suxin_20261109.py register_extra 2>&1 | tail -1", timeout=1800)
        log(f'{model}: registered on suxin ({len(pairs)} tasks + {len(seg)} caches): {r.stdout.strip()[-200:]}')
        mapping[model] = pairs
        tmp = MAP.with_suffix('.tmp'); tmp.write_text(json.dumps(mapping, indent=1)); tmp.replace(MAP)
    log('ALL POINTS DONE')


if __name__ == '__main__':
    main()
