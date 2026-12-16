#!/usr/bin/env python3
"""H+ (20TB, hxw 8-GPU continuation) FM-ID testing on suxin: ingest pushed exports, register, build jobs.

Runs inside the H+ bwrap view (/mnt/huawei_deepcad -> .../hplus_fmid_20261109/hd) so every recorded path is the
canonical string. Division of labour with lyx (agreed with the user): lyx tests the existing 1952-step grid
(5855+1952k: 19519, 21471, ...), suxin tests the interleaved grid (5855+976+1952k: 24399, 26351, 28303, ...) so
that together an H+ point is tested about every 1k steps.

  bootstrap   build reference_templates.json from the pushed formal_id_seed0 reference (ck5855)
  ingest      for every pushed marker: verify SHA256, move into place, register the model, add jobs
  jobs        (re)build the job list from the registered models

Scope per point (single downstream seed0, same ID scope as the S+/B/H+ scale campaign):
  tier 1: 29 global + 7 retrieval/clustering + 9 segmentation caches + 18 segmentation heads (E20/E50 x 9 cells)
  tier 2: 3 detection proxies + BCCD + BBBC038 official
  tier 3: native CTC, 5 folds  (lowest priority)
"""
import copy, fcntl, hashlib, importlib.util, json, os, shutil, sys, time
from pathlib import Path

ROOT = Path('/mnt/huawei_deepcad/dinov3')
OUT = ROOT / 'outputs/02_eval_runs/unified_paper'
CAMP = ROOT / 'outputs/02_eval_runs/hplus_fmid_20261109'
JOBS = CAMP / 'hplus_jobs.json'
# Site parameters (defaults = suxin). lyx: HPLUS_REAL=/data/xuzijing/hplus_fmid_lyx_20261109 HPLUS_HOST=5090-lyx-xr
# HPLUS_NO_CTC=1 HPLUS_ARCHIVE=/data/xuzijing/checkpoints/20tb/h+/continued HPLUS_SKIP_STEPS=11711
REAL = Path(os.environ.get('HPLUS_REAL', '/data_2/suxin/runs/hplus_fmid_20261109'))
HOST = os.environ.get('HPLUS_HOST', 'suxin-8H100-1')
NO_CTC = os.environ.get('HPLUS_NO_CTC') == '1'
ARCHIVE = Path(os.environ['HPLUS_ARCHIVE']) if os.environ.get('HPLUS_ARCHIVE') else None  # existing EMA archive: never moved or deleted
SKIP_STEPS = {int(x) for x in os.environ.get('HPLUS_SKIP_STEPS', '').split(',') if x}
INCOMING = REAL / 'incoming'
CKPT = REAL / 'checkpoints'
CTC_ROOT = str(REAL / 'ctcroot')
SUXIN_GRID_OFFSET = 976
# User decision 2026-11-09: test one H+ point every 3904 steps (4 x 976), counted back from 27327:
# 7807, 11711, 15615, 19519, 23423, 27327, 31231, ... Points off this grid are not scheduled any more.
GRID_START, GRID_STEP = 7807, 3904


PRIORITY_STEPS = {16591}   # user 2026-11-09: top priority on suxin
EXTRA_STEPS = {16591, 17567, 21471}   # user 2026-11-09: 2k density around the best H+ point (19519); 16591 = the only kept full-state checkpoint near it


def on_grid(step):
    return step in EXTRA_STEPS or (step >= GRID_START and (step - GRID_START) % GRID_STEP == 0)


def read(p):
    return json.loads(Path(p).read_text())


def write(p, v):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_name(p.name + '.tmp'); t.write_text(json.dumps(v, indent=2) + '\n'); t.replace(p)


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(16 << 20), b''):
            h.update(b)
    return h.hexdigest()


def manager():
    """The lyx manager, retargeted to this mirror (grid 976, execution host suxin). Source is transformed, not forked."""
    src = (ROOT / 'scripts/manage_hplus_fmid_lyx.py').read_text()
    for old, new in [("ROOT = Path('/data/xuzijing/hs6_hplus_20tb_fmid/repo')", "ROOT = Path('/mnt/huawei_deepcad/dinov3')"),
                     ("(step - 5855) % 1952 == 0", f"(step - 5855) % {SUXIN_GRID_OFFSET} == 0"),
                     ("execution_host='5090-lyx-xr'", f"execution_host='{HOST}'")]:
        assert old in src, old
        src = src.replace(old, new)
    path = ROOT / 'scripts/_manage_hplus_fmid_suxin_generated.py'
    path.write_text(src)
    spec = importlib.util.spec_from_file_location('manage_hplus_suxin', path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def bootstrap():
    ref = INCOMING / 'ref_formal_id_seed0/outputs/02_eval_runs/unified_paper'
    assert ref.is_dir(), 'push the reference files first'
    for f in ref.iterdir():
        if f.is_file():
            shutil.copy2(f, OUT / f.name)
    # recipes are referenced by absolute OLD_ROOT paths inside the inventory; mirror them under the new root
    old_root = 'outputs/02_eval_runs/unified_paper/segmentation_cache_recovery'
    src_rec = INCOMING / 'ref_formal_id_seed0' / old_root
    if src_rec.is_dir():
        shutil.copytree(src_rec, OUT / 'segmentation_cache_recovery', dirs_exist_ok=True)
    m = manager()
    if (OUT / 'reference_templates.json').exists():
        print('already bootstrapped'); return
    # the reference was registered on hxw where the benchmark lives at /data/benchmark; the canonical view uses /mnt/huawei_deepcad/benchmark
    for f in list(OUT.glob('*.json')) + list((OUT / 'segmentation_cache_recovery').rglob('*.json')):
        text = f.read_text()
        if '/data/benchmark' in text:
            f.write_text(text.replace('/data/benchmark', '/mnt/huawei_deepcad/benchmark'))
    m.bootstrap()


def models_registered():
    cfg = read(OUT / 'config.json')
    return [m for m in cfg['models'] if m['model'].startswith('biodino_20tb_hplus_ck') and m['model'] != 'biodino_20tb_hplus_ck5855']


def ingest():
    m = manager()
    done = []
    for marker in sorted(INCOMING.glob('training_*.marker.json')):
        info = read(marker); step = int(info['step'])
        weight = INCOMING / f'teacher_checkpoint.training_{step}.pth'
        cfg_file = INCOMING / info['config_file']
        if not weight.is_file() or not cfg_file.is_file():
            continue
        if weight.stat().st_size != info['bytes'] or digest(weight) != info['sha256']:
            print('SHA/size mismatch, not ingesting', step, flush=True); continue
        if digest(cfg_file) != info['config_sha256']:
            print('config SHA mismatch', step, flush=True); continue
        dest_w = CKPT / f'training_{step}/teacher_checkpoint.pth'
        dest_c = CKPT / f'configs/{info["config_sha256"]}.yaml'
        dest_w.parent.mkdir(parents=True, exist_ok=True); dest_c.parent.mkdir(parents=True, exist_ok=True)
        if not dest_w.exists():
            weight.replace(dest_w)  # same filesystem: instant, no second copy
        else:
            weight.unlink()
        if not dest_c.exists():
            shutil.copy2(cfg_file, dest_c)
        m.register(step, dest_w, dest_c, info['sha256'], info['config_sha256'])
        marker.unlink()
        write(CAMP / 'ingested' / f'{step}.json', dict(info, ingested=time.time(), checkpoint=str(dest_w)))
        done.append(step)
    if done:
        build_jobs()
    print(json.dumps(dict(ingested=done)))


EXTRA_FILE = CAMP / 'extra_models.json'   # scaling-order extras (user 2026-11-09): [{name, step, checkpoint, train_config, scope, arm}]


def extra_specs():
    return read(EXTRA_FILE) if EXTRA_FILE.exists() else []


def register_extra():
    """Register the extra L-arch models (templates are arch-agnostic: only the model identity differs). scope='missing' keeps only
    the cells the earlier union_v4 results lack (allen-cell-volume, multimodal_cellseg, + BCCD/BBBC038 official added in build_jobs)."""
    m = manager()
    added = []
    for spec in extra_specs():
        name, step = spec['name'], int(spec['step'])
        weight, cfg = Path(spec['checkpoint']), Path(spec['train_config'])
        assert weight.is_file() and cfg.is_file(), spec
        with (OUT / 'registration.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            config = read(OUT / 'config.json')
            if name in config['selected_models']:
                continue
            w_sha, c_sha = digest(weight), digest(cfg)
            template = read(OUT / 'reference_templates.json')
            inventory = read(OUT / 'biodino_segmentation_inventory.json')
            model = m.replace(copy.deepcopy(template['model']), name)
            model.update(model=name, arm=spec['arm'], step=step, checkpoint=str(weight), train_config=str(cfg),
                         checkpoint_sha256=w_sha, train_config_sha256=c_sha, execution_host=HOST,
                         selection_note=spec.get('note', 'scaling-order extra (exploratory, post hoc)'))
            index_map = {}
            if spec['scope'] == 'ctc':   # user 2026-11-10: CTC-only offload of main-building points; no other cells or queues
                config['models'].append(model)
                config['selected_models'].append(name)
                write(OUT / 'config.json', config)
                added.append(name)
                continue
            for old_index, cell, recipe in zip(template['cell_indices'], template['cells'], template['recipes']):
                new_cell = m.replace(copy.deepcopy(cell), name)
                index_map[old_index] = len(inventory['cells'])
                new_recipe = m.replace(copy.deepcopy(recipe), name)
                new_recipe['model'] = model
                write(Path(new_cell['invocation']), new_recipe)
                inventory['cells'].append(new_cell)
            for filename in m.QUEUES:
                queue = read(OUT / filename)
                for task in template['jobs'][filename]:
                    if spec['scope'] == 'missing' and task.get('dataset') not in spec['datasets']:
                        continue
                    new_task = m.replace(copy.deepcopy(task), name)
                    if '--cell-index' in new_task.get('args', []):
                        position = new_task['args'].index('--cell-index') + 1
                        new_task['args'][position] = str(index_map[int(new_task['args'][position])])
                    queue['tasks'].append(new_task)
                write(OUT / filename, queue)
            config['models'].append(model)
            config['selected_models'].append(name)
            write(OUT / 'biodino_segmentation_inventory.json', inventory)
            write(OUT / 'config.json', config)
        added.append(name)
    build_jobs()
    print(json.dumps(dict(registered_extra=added)))


def build_jobs():
    queues = {'global_queue.json': 'global', 'retrieval_queue.json': 'retrieval',
              'segmentation_cache_queue.json': 'segmentation_cache', 'segmentation_queue.json': 'segmentation'}
    names = [m['model'] for m in models_registered()]
    extras = {e['name']: e for e in extra_specs() if e['name'] in {m['model'] for m in read(OUT / 'config.json')['models']}}
    names += list(extras)
    jobs = []
    off_grid = set()
    tier_family_order = {'segmentation_cache': 0, 'global': 1, 'retrieval': 2, 'segmentation': 3}
    for name in names:
        step = int(name.rsplit('ck', 1)[1])
        extra = extras.get(name)
        base = 200000 if extra else 0   # extras queue behind every H+ point
        if step in PRIORITY_STEPS:
            base = -10**6   # user 2026-11-09: 16591 first, ahead of every other job
        if extra and extra.get('priority'):
            base = -2 * 10**6   # user 2026-11-11: official DINOv3 L / H+ baselines, ahead of everything
        for filename, family in queues.items():
            for t in read(OUT / filename)['tasks']:
                if t['model'] != name:
                    continue
                jobs.append(dict(key=t['key'], family=family, task=t.get('task'), dataset=t.get('dataset'), seed=t.get('seed'),
                                 entrypoint=t['entrypoint'], args=t['args'], result=t['result'],
                                 requires=list(t.get('requires', [])), step=step, model=name,
                                 expected_peak_mib=max(int(t.get('expected_peak_mib', 0)), int(t.get('min_free_mib', 8000))),  # measured values from the formal queue
                                 sort=[base - step, 1, tier_family_order[family]]))
        ctc_only = bool(extra and extra['scope'] == 'ctc')
        if ctc_only:
            for fold in extra['ctc_folds']:
                jobs.append(dict(key=f'{name}__ctc__fold{fold}_seed0', family='ctc', task='cell_tracking', dataset='ctc', fold=fold,
                                 seed=0, entrypoint='run_unified_paper_ctc.py', args=['--model', name, '--fold', str(fold), '--seed', '0'],
                                 root=CTC_ROOT, requires=[],
                                 result=f'{CTC_ROOT}/outputs/02_eval_runs/unified_paper/results/{name}/ctc/fold{fold}/seed0/component_result.json',
                                 step=step, model=name, expected_peak_mib=14000, sort=[base - step, 3, 0]))
            continue
        for dataset in (('bbbc038', 'conic', 'livecell') if not (extra and extra['scope'] == 'missing') else ()):
            jobs.append(dict(key=f'{name}__detection_proxy__{dataset}__seed0', family='detection', task='detection_proxy',
                             dataset=dataset, seed=0, entrypoint='run_unified_paper_detection.py',
                             args=['--model', name, '--dataset', dataset, '--seed', '0'],
                             result=str(OUT / f'results/{name}/detection_proxy/{dataset}/seed0/component_result.json'),
                             requires=[], step=step, model=name, expected_peak_mib=16000, sort=[base - step, 2, 0]))
        jobs.append(dict(key=f'{name}__native_box__bccd__seed0', family='native_detection', task='box_detection', dataset='bccd', seed=0,
                         entrypoint='run_unified_paper_native_detection.py', args=['--model', name, '--dataset', 'bccd', '--seed', '0'],
                         result=str(OUT / f'results/{name}/native_box/bccd/seed0/component_result.json'),
                         requires=[], step=step, model=name, expected_peak_mib=16000, sort=[base - step, 2, 1]))
        jobs.append(dict(key=f'{name}__bbbc038_official__seed0', family='bbbc038_official', task='instance_segmentation',
                         dataset='bbbc038-official', seed=0, entrypoint='run_unified_paper_bbbc038_official.py',
                         args=['--model', name, '--seed', '0'],
                         result=str(OUT / f'results/{name}/bbbc038_official/seed0/component_result.json'),
                         requires=[], step=step, model=name, expected_peak_mib=16000, sort=[base - step, 2, 2]))
        for fold in ([] if (NO_CTC or (extra and extra['scope'] not in ('full_ctc', 'subset'))) else range(5)):   # full_ctc: hxw H+ fork arms (2026-11-11)
            jobs.append(dict(key=f'{name}__ctc__fold{fold}_seed0', family='ctc', task='cell_tracking', dataset='ctc', fold=fold, seed=0,
                             entrypoint='run_unified_paper_ctc.py', args=['--model', name, '--fold', str(fold), '--seed', '0'],
                             root=CTC_ROOT, requires=[],
                             result=f'{CTC_ROOT}/outputs/02_eval_runs/unified_paper/results/{name}/ctc/fold{fold}/seed0/component_result.json',
                             step=step, model=name, expected_peak_mib=14000, sort=[(-2 * 10**6 if (extra and extra.get('priority')) else -10**6 if step in PRIORITY_STEPS else 0) - step, 3, 0]))
    for j in jobs:   # per-model VRAM reservation (e.g. the 7B backbone: ~14 GB bf16 weights + activations)
        pk = extras.get(j['model'], {}).get('peak_mib')
        if pk:
            j['expected_peak_mib'] = max(int(j.get('expected_peak_mib', 0)), int(pk))
    # scope 'subset' (user 2026-11-11): only the listed job keys of that model (the rest ran on the main building)
    subset = {name: set(e['keys']) for name, e in extras.items() if e['scope'] == 'subset'}
    jobs = [j for j in jobs if j['model'] not in subset or j['key'] in subset[j['model']]]
    for j in jobs:  # off-grid points: keep finished results, never start new jobs
        if j['model'] in extras:
            continue
        if not on_grid(j['step']):
            j['disabled'] = True; off_grid.add(j['step'])
    assert len({j['key'] for j in jobs}) == len(jobs)
    write(JOBS, dict(created=time.time(), jobs=jobs))
    print(json.dumps(dict(models=len(names), jobs=len(jobs), on_grid=sorted({j['step'] for j in jobs if not j.get('disabled')}), disabled_points=sorted(off_grid))))


def ingest_archive():
    """lyx: register EMA exports that already sit in the local archive (read in place; nothing is moved or deleted)."""
    assert ARCHIVE is not None
    m = manager()
    registered = {int(x['model'].rsplit('ck', 1)[1]) for x in models_registered()}
    configs = sorted((ARCHIVE / 'ema/configs').glob('*.yaml'), key=lambda p: p.stat().st_mtime)
    assert configs, 'no archived config'
    config = configs[-1]
    config_sha = digest(config)
    assert config.stem == config_sha, 'archived config is not content-addressed'
    cache = REAL / 'sha_cache.json'
    sha_cache = read(cache) if cache.exists() else {}
    added = []
    for d in sorted(ARCHIVE.glob('ema/training_*'), key=lambda p: int(p.name.split('_')[1])):
        step = int(d.name.split('_')[1]); weight = d / 'teacher_checkpoint.pth'
        if step <= 5855 or (step - 5855) % 976 or step in registered or step in SKIP_STEPS or not weight.is_file():
            continue
        st = weight.stat()
        if st.st_size < 3_000_000_000 or time.time() - st.st_mtime < 600:
            continue
        key = f'{step}:{st.st_size}:{int(st.st_mtime)}'
        if key not in sha_cache:
            sha_cache[key] = digest(weight); write(cache, sha_cache)
        m.register(step, weight, config, sha_cache[key], config_sha)
        write(CAMP / 'ingested' / f'{step}.json', dict(step=step, sha256=sha_cache[key], ingested=time.time(), checkpoint=str(weight), in_place=True))
        added.append(step)
    if added:
        build_jobs()
    print(json.dumps(dict(ingested_in_place=added)))


def reap():
    """Delete the pulled checkpoint (temporary copy; the original stays on hxw) once every job of that point has a result."""
    if ARCHIVE is not None:  # archived checkpoints are the only copy on this host: never reaped
        print(json.dumps(dict(reaped=[], note='archive mode'))); return
    jobs = read(JOBS)['jobs'] if JOBS.exists() else []
    by_model = {}
    for j in jobs:
        by_model.setdefault(j['model'], []).append(j)
    freed = []
    st = read(CAMP / 'status.json') if (CAMP / 'status.json').exists() else {}
    running = set(st.get('running', {}))
    for name, js in by_model.items():
        if not name.startswith('biodino_20tb_hplus_ck'):
            continue   # extras read their weights in place and are never reaped
        step = int(name.rsplit('ck', 1)[1])
        folder = CKPT / f'training_{step}'
        active = [j for j in js if not j.get('disabled')]
        busy = any(j['key'] in running for j in js)
        if folder.exists() and not busy and all(Path(j['result']).is_file() for j in active):
            size = sum(f.stat().st_size for f in folder.rglob('*') if f.is_file())
            shutil.rmtree(folder)
            freed.append((step, size))
            write(CAMP / 'reaped' / f'{step}.json', dict(step=step, bytes=size, time=time.time()))
    print(json.dumps(dict(reaped=freed)))


def status():
    """Per registered point: finished / total jobs (canonical-path view); used by the main-side controller."""
    jobs = read(JOBS)['jobs'] if JOBS.exists() else []
    out = {}
    for j in jobs:
        if j.get('disabled') or not j['model'].startswith('biodino_20tb_hplus_ck'):
            continue
        d = out.setdefault(str(j['step']), dict(done=0, total=0, tier1_done=0, tier1_total=0))
        ok = Path(j['result']).is_file()
        d['total'] += 1; d['done'] += ok
        if j['family'] != 'ctc':
            d['tier1_total'] += 1; d['tier1_done'] += ok
    staged = sorted(int(p.name.split('.')[0].split('_')[1]) for p in INCOMING.glob('training_*.marker.json'))
    free_gib = shutil.disk_usage(REAL).free / 2**30
    print(json.dumps(dict(points=out, staged_markers=staged, free_gib=round(free_gib))))


if __name__ == '__main__':
    {'bootstrap': bootstrap, 'ingest': ingest, 'ingest_archive': ingest_archive, 'jobs': build_jobs, 'register_extra': register_extra, 'reap': reap, 'status': status}[sys.argv[1]]()
