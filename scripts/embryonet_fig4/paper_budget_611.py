#!/usr/bin/env python3
"""Medaka label efficiency over ALL official training embryos (paper protocol, 2026-12-03).

The official medaka train archive (DOI 10.48606/35) has 611 embryos in 63 wells; the official test
archive (DOI 10.48606/34) is untouched. For budget f in {25, 50, 75 %} and draw d in 0-9:

  1. sample f x 611 embryos from the official training pool, stratified by treatment (Normal /
     Nodal well) x fate (dies / survives), at least one embryo per stratum;
  2. inside that subset only, hold out ~18 % of its wells (GroupShuffleSplit, every class present
     on both sides) to choose the epoch (macro-F1, ties: lower cross entropy);
  3. refit on the whole subset for the selected epoch (same 100-epoch cosine schedule; run-ahead
     evaluation of the same model) and test once on the official test archive.

So every label used by a point is inside its budget. 100 % is the main experiment (all 611
embryos, the fixed 12-well inner validation, refit, seeds 17/23/42). Decoder: frozen BioPano-L
lw5 79543 + frozen_attn_reg (same head as the BioDINO-7B handoff). Training uses the handoff
train_v2.py unchanged (paths via env: DINOV3_REPO, L_LW5_CKPT, L_LW5_CONFIG).

  python paper_budget_611.py build  --manifest M --crops C --out W
  python paper_budget_611.py run    --out W --code CODE --gpus 0 1 2 3 4 5 [--per-gpu 2]
  python paper_budget_611.py score  --out W --official OFFICIAL_DIR --main-dir MAIN
"""
import argparse
from collections import Counter, defaultdict
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

FRACTIONS = (0.25, 0.50, 0.75)
DRAWS = tuple(range(10))
MODE = 'frozen_attn_reg'
KEEP = ('label', 'label_name', 'frame', 'time', 'group', 'position', 'embryo', 'sample_id', 'label_rule')


def train_seed(draw):
    return (17, 23, 42)[draw] if draw < 3 else 100 + draw


def embryo_key(r):
    return r['group'], r['embryo']


def build(a):
    from sklearn.model_selection import GroupShuffleSplit
    m = json.loads(a.manifest.read_text())
    classes = m['classes']
    pool = [r for r in m['rows'] if r['split'] in ('train', 'validation')]
    test = [r for r in m['rows'] if r['split'] == 'test']

    def remap(r, split):
        out = {k: r[k] for k in KEEP if k in r}
        out['split'] = split
        out['crop_path'] = str(a.crops / r['crop_path'].split('/medaka/', 1)[1]) if '/medaka/' in r['crop_path'] \
            else r['crop_path']
        return out

    embryos = {}
    for r in pool:
        e = embryos.setdefault(embryo_key(r), dict(treatment='Normal' if '/Normal/' in '/' + r['position'] + '/'
                                                   else 'Nodal', dies=False))
        e['dies'] |= r['label_name'] == 'BOOM'
    strata = defaultdict(list)
    for k, e in sorted(embryos.items()):
        strata[(e['treatment'], e['dies'])].append(k)
    print('official training pool:', len(pool), 'frames,', len(embryos), 'embryos,',
          len({r['group'] for r in pool}), 'wells; strata', {f'{t}_{"dies" if d else "survives"}': len(v)
                                                              for (t, d), v in strata.items()}, flush=True)
    missing = [r['crop_path'] for r in (pool + test)[:: max(1, len(pool + test) // 500)]
               if not Path(remap(r, 'x')['crop_path']).is_file()]
    if missing:
        raise SystemExit(f'{len(missing)} sampled crops missing, e.g. {missing[0]}')
    a.out.mkdir(parents=True, exist_ok=True)
    index = []
    for frac in FRACTIONS:
        for d in DRAWS:
            rng = np.random.default_rng(20261203 + 100 * int(frac * 100) + d)
            chosen = set()
            for _, keys in sorted(strata.items()):
                n = max(1, round(frac * len(keys)))
                chosen |= {keys[i] for i in rng.choice(len(keys), min(n, len(keys)), replace=False)}
            sub = [r for r in pool if embryo_key(r) in chosen]
            groups = [r['group'] for r in sub]
            labels = np.array([r['label'] for r in sub])
            for fit, val in GroupShuffleSplit(n_splits=256, test_size=.18, random_state=17 + d).split(sub, labels, groups):
                if len(set(labels[fit])) == len(set(labels[val])) == len(set(labels)):
                    break
            else:
                raise SystemExit(f'no inner split with all classes for {frac} draw {d}')
            val_idx = set(val.tolist())
            rows = [remap(r, 'validation' if i in val_idx else 'train') for i, r in enumerate(sub)]
            rows += [remap(r, 'test') for r in test]
            tag = f'frac_{int(frac * 100):03d}/draw_{d}'
            path = a.out / 'manifests' / f'{tag.replace("/", "_")}.json'
            path.parent.mkdir(parents=True, exist_ok=True)
            info = dict(fraction_of_611=frac, draw=d, train_seed=train_seed(d),
                        embryos=len(chosen), of_embryos=len(embryos),
                        inner_fit_embryos=len({embryo_key(sub[i]) for i in fit}),
                        inner_val_embryos=len({embryo_key(sub[i]) for i in val}),
                        inner_val_wells=len({sub[i]['group'] for i in val}),
                        frames=len(sub), labels=dict(Counter(r['label_name'] for r in sub)))
            path.write_text(json.dumps(dict(classes=classes, rows=rows, budget=info)))
            index.append(dict(tag=tag, manifest=str(path), **{k: v for k, v in info.items() if k != 'labels'}))
            print(tag, {k: info[k] for k in ('embryos', 'inner_fit_embryos', 'inner_val_embryos', 'inner_val_wells')},
                  flush=True)
    (a.out / 'budget_index.json').write_text(json.dumps(index, indent=1))


def free_mem_gib():
    with open('/proc/meminfo') as f:
        info = {l.split(':')[0]: int(l.split()[1]) for l in f}
    return info['MemAvailable'] / 2 ** 20


def run(a):
    index = json.loads((a.out / 'budget_index.json').read_text())
    jobs = []
    for item in index:
        base = a.out / 'runs' / item['tag'] / MODE
        sel, fin = base / 'select', base / 'final'
        seed = str(item['train_seed'])
        jobs.append((sel, ['train_v2.py', item['manifest'], str(sel), MODE, seed, '--patience', '8']))
        jobs.append((fin, ['train_v2.py', item['manifest'], str(fin), MODE, seed, '--final', '--epochs', '100',
                           '--schedule-epochs', '100', '--selection', str(sel / 'result.json')]))
    active = {}
    while jobs or active:
        for out, proc in list(active.items()):
            if proc.poll() is not None:
                print(time.strftime('%H:%M:%S'), 'EXIT', out, proc.returncode, flush=True)
                active.pop(out)
        if (a.out / 'STOP').exists():
            jobs = []
        load = {g: sum(p.gpu == g for p in active.values()) for g in a.gpus}
        while jobs:
            out, args = jobs[0]
            if (out / 'result.json').exists():
                jobs.pop(0)
                continue
            gpu = min(a.gpus, key=lambda g: (load[g], g))
            if load[gpu] >= a.per_gpu or free_mem_gib() < a.min_free_gib:
                break
            jobs.pop(0)
            out.mkdir(parents=True, exist_ok=True)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='2', MKL_NUM_THREADS='2',
                       OPENBLAS_NUM_THREADS='2', NUMEXPR_NUM_THREADS='2')
            with (out / 'run.log').open('a') as log:
                proc = subprocess.Popen(['nice', '-n', '15', sys.executable, '-s', '-u', *args],
                                        cwd=a.code, stdout=log, stderr=log, env=env)
            proc.gpu = gpu
            active[out] = proc
            load[gpu] += 1
            print(time.strftime('%H:%M:%S'), 'START', out, 'gpu', gpu, 'pid', proc.pid,
                  f'MemAvailable {free_mem_gib():.0f} GiB', flush=True)
            time.sleep(20)  # let the new job allocate before the memory check of the next one
        time.sleep(20)


def score(a):
    sys.path.insert(0, str(a.code))
    from score_v2 import evaluate, tracks  # handoff scorer (same metrics as the paper figure)
    rows = None
    groups = defaultdict(list)
    index = json.loads((a.out / 'budget_index.json').read_text())
    for item in index:
        pred = a.out / 'runs' / item['tag'] / MODE / 'final' / 'predictions.npz'
        if pred.exists():
            groups[item['fraction_of_611']].append((item, pred))
    first = json.loads(Path(index[0]['manifest']).read_text())
    classes = first['classes']
    rows = [r for r in first['rows'] if r['split'] == 'test']
    ids = [r['sample_id'] for r in rows]
    truth = np.array([r['label'] for r in rows])
    order = tracks(rows)
    out_rows = []

    def add(name, frac, rep, path, embryos):
        with np.load(path) as d:
            assert d['sample_id'].tolist() == ids, path
            res = evaluate(str(path), truth, d['probability'], d['tta'], rows, classes, order)
        for vp in ('8view/raw', '8view/track'):
            e = res[vp]['all']
            out_rows.append(dict(model=name, fraction_of_611=frac, train_embryos=embryos, replicate=rep,
                                 view_post=vp, accuracy=round(e['accuracy'], 5),
                                 f_score_macro=round(e['f_score_macro'], 5)))

    add('EmbryoNet (released, validation-selected time scale)', 1.0, 'released',
        a.official / 'predictions_selected.npz', '')
    for frac, items in sorted(groups.items()):
        for item, pred in items:
            add('BioPano-L ' + MODE, frac, f"draw_{item['draw']}", pred, item['embryos'])
    for seed in (17, 23, 42):
        pred = a.main_dir / f'seed_{seed}' / 'predictions.npz'
        if pred.exists():
            add('BioPano-L ' + MODE, 1.0, f'main_seed_{seed}', pred, 611)
    with (a.out / 'paper_budget_611_long.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)
    summ = defaultdict(list)
    for r in out_rows:
        summ[(r['model'], r['fraction_of_611'], r['view_post'])].append(r)
    lines = ['| model | fraction of 611 | view/post | n | accuracy mean ± SD | macro-F1 mean ± SD |', '|---|---|---|---|---|---|']
    for (mname, frac, vp), rs in sorted(summ.items(), key=lambda x: (x[0][0], x[0][1], x[0][2])):
        acc = np.array([r['accuracy'] for r in rs])
        f1 = np.array([r['f_score_macro'] for r in rs])
        sd = lambda v: f'{v.std(ddof=1):.4f}' if len(v) > 1 else '—'
        lines.append(f'| {mname} | {frac:g} | {vp} | {len(rs)} | {acc.mean():.4f} ± {sd(acc)} | {f1.mean():.4f} ± {sd(f1)} |')
    (a.out / 'PAPER_BUDGET_611_SUMMARY.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('cmd', choices=['build', 'run', 'score'])
    p.add_argument('--manifest', type=Path)
    p.add_argument('--crops', type=Path)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--code', type=Path)
    p.add_argument('--gpus', type=int, nargs='+', default=[0, 1, 2, 3, 4, 5])
    p.add_argument('--per-gpu', type=int, default=2)
    p.add_argument('--min-free-gib', type=float, default=120)
    p.add_argument('--official', type=Path)
    p.add_argument('--main-dir', type=Path)
    a = p.parse_args()
    dict(build=build, run=run, score=score)[a.cmd](a)


if __name__ == '__main__':
    main()
