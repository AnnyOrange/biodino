#!/usr/bin/env python3
"""Build the suxin campaign for the 2026-11-25 Nature-family FMs (run inside the bwrap mirror).

Template = the 161 non-CTC UNI jobs of uni_layerscale_rerun_20261106 (same FM-ID scope and
seeds as FM18: 29 global, 7 retrieval/clustering, 9 segmentation caches + 90 heads
(E20/E50 x seed0-4), 15 detection proxy, 5 native box, 5 BBBC038 official, LC25000 grouped).
CTC is excluded (user 2026-11-25). Only model names / paths are substituted.
"""
import copy
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path('/mnt/huawei_deepcad/dinov3')
OUT = ROOT / 'outputs/02_eval_runs/unified_paper'
TEMPLATE = ROOT / 'outputs/02_eval_runs/uni_layerscale_rerun_20261106/uni_jobs.json'
CAMPAIGN = ROOT / 'outputs/02_eval_runs/new_fm_nature_20261125'
TAG = 'before_newfm_20261125'
sys.path[:0] = [str(ROOT / 'scripts')]
from new_fm_adapters_20261125 import NEW_MODELS, WEIGHT_FILES  # noqa: E402

PEAK = {'musk': 1.4, 'virchow': 1.6, 'mstar': 1.2, 'chief': 0.8, 'deepcellmorpho': 0.8, 'deepcellmorpho_xb': 0.8}
PRIORITY = ['musk', 'mstar', 'virchow', 'chief', 'deepcellmorpho', 'deepcellmorpho_xb']
FAMILY_ORDER = {'segmentation_cache': 0, 'global': 1, 'retrieval': 2, 'hpa_retrieval': 2, 'rxrx1_retrieval': 2,
                'rxrx3_retrieval': 2, 'lc25000_grouped': 3, 'detection': 4, 'native_detection': 4,
                'bbbc038_official': 4, 'segmentation': 5}


def read(p):
    return json.loads(Path(p).read_text())


def write(p, v):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_suffix(p.suffix + '.tmp'); t.write_text(json.dumps(v, indent=2) + '\n'); t.replace(p)


def backup(p):
    b = p.with_name(f'{p.name}.{TAG}')
    if not b.exists():
        shutil.copy2(p, b)


def sub(value, model):
    """Replace the UNI identity in a path / key / argument string."""
    if isinstance(value, str):
        return (value.replace('/results/uni/', f'/results/{model}/')
                .replace('/uni/', f'/{model}/').replace('uni__', f'{model}__'))
    if isinstance(value, list):
        return [sub(v, model) for v in value]
    if isinstance(value, dict):
        return {k: sub(v, model) for k, v in value.items()}
    return value


def main():
    CAMPAIGN.mkdir(parents=True, exist_ok=True)
    # 1. model registry (config.json) -------------------------------------------------------
    cfg_path = OUT / 'config.json'; cfg = read(cfg_path)
    have = {m['model'] for m in cfg['models']}
    uni = next(m for m in cfg['models'] if m['model'] == 'uni')
    added = []
    for name in NEW_MODELS:
        if name in have:
            continue
        spec = {k: v for k, v in uni.items() if k not in ('checkpoint', 'model', 'sha256', 'checkpoint_sha256')}
        spec.update(model=name, checkpoint=str(NEW_MODELS[name] / WEIGHT_FILES[name]), kind='fm',
                    min_free_mib=16000 if name in ('virchow', 'musk') else 8000,
                    added='2026-11-25 Nature-family FM additions (new_fm_adapters_20261125)')
        cfg['models'].append(spec); added.append(name)
    if added:
        backup(cfg_path); write(cfg_path, cfg)
    # 2. segmentation inventory: clone the 9 UNI cells --------------------------------------
    inv_path = OUT / 'fm_segmentation_inventory.json'; inv = read(inv_path)
    index = {(c['model'], c['dataset'], c['split']): i for i, c in enumerate(inv['cells'])}
    uni_cells = [(i, c) for i, c in enumerate(inv['cells']) if c['model'] == 'uni']
    assert len(uni_cells) == 9, len(uni_cells)
    cell_map = {}
    changed = False
    for name in NEW_MODELS:
        for i, c in uni_cells:
            key = (name, c['dataset'], c['split'])
            if key in index:
                cell_map[(name, i)] = index[key]; continue
            recipe = read(c['invocation'])
            if 'expected_counts' not in recipe:  # take counts from UNI's verified cache record
                done = read(c['cache_completion'])
                recipe['expected_counts'] = {k: v['n_samples'] for k, v in done['caches'].items()}
            recipe = copy.deepcopy(recipe); recipe['model'] = name
            recipe['adapter'] = 'scripts/new_fm_adapters_20261125.py'
            rpath = CAMPAIGN / 'recipes' / name / c['dataset'] / c['split'] / 'recipe.json'
            write(rpath, recipe)
            new = sub({k: v for k, v in c.items() if k not in ('existing', 'invocation', 'recipe', 'recipe_sha256')}, name)
            new.update(model=name, invocation=str(rpath), recipe=str(rpath),
                       recipe_sha256=hashlib.sha256(rpath.read_bytes()).hexdigest(), existing=[],
                       cache_ready=False, ready_recovery_runs=0,
                       cache_parts_present={k: False for k in c['caches']})
            assert '/uni/' not in json.dumps(new), new
            inv['cells'].append(new); index[key] = len(inv['cells']) - 1
            cell_map[(name, i)] = index[key]; changed = True
    if changed:
        backup(inv_path); write(inv_path, inv)
    # 3. jobs ---------------------------------------------------------------------------------
    template = [j for j in read(TEMPLATE)['jobs'] if j['family'] != 'ctc']
    assert len(template) == 161, len(template)
    jobs = []
    for rank, name in enumerate(PRIORITY):
        for j in template:
            n = sub(copy.deepcopy(j), name)
            n['args'] = ['--model' if a == '--model' else a for a in n['args']]
            if '--model' in n['args']:
                n['args'][n['args'].index('--model') + 1] = name
            if '--cell-index' in n['args']:
                k = n['args'].index('--cell-index') + 1
                n['args'][k] = str(cell_map[(name, int(j['args'][k]))])
            n['model'] = name
            n['expected_peak_mib'] = int(round(j.get('expected_peak_mib', 8000) * PEAK[name] / 512) * 512) if j.get('expected_peak_mib') else 0
            # task family first, then model: every model gets its fast families early
            n['sort'] = [FAMILY_ORDER.get(n['family'], 9), rank]
            if n['family'] == 'segmentation':  # head fits need their frozen cache; wait instead of failing
                cell = inv['cells'][int(n['args'][n['args'].index('--cell-index') + 1])]
                n['requires'] = list(n.get('requires', [])) + [cell['cache_completion']]
            assert 'uni' not in json.dumps({k: n[k] for k in ('key', 'args', 'result')}).replace('unified', ''), n
            jobs.append(n)
    write(CAMPAIGN / 'jobs.json', {'model': PRIORITY, 'created': time.strftime('%F %T'),
                                   'reason': 'Nature-family FM additions; FM18 FM-ID scope minus CTC (user 2026-11-25)',
                                   'jobs': jobs, 'counts': {m: sum(j['model'] == m for j in jobs) for m in PRIORITY}})
    caps = CAMPAIGN / 'caps.json'
    if not caps.exists():
        write(caps, {'_slots': 6, '_max_jobs': 40, '_max_load_frac': 0.5, '_max_cpu_util': 0.85,
                     '_threads': 2, '_nice': 15, 'ctc': 0})
    print(json.dumps({'added_models': added, 'new_cells': changed, 'jobs': len(jobs),
                      'cell_map': {f'{k[0]}:{k[1]}': v for k, v in sorted(cell_map.items())}}))


if __name__ == '__main__':
    main()
