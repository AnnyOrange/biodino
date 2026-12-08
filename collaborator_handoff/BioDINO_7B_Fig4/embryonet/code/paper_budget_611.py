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
embryos, the fixed 12-well inner validation, refit, seeds 17/23/42); it is not rerun.

Handoff version for the collaborator (BioDINO-7B): default mode biodino7b_frozen_attn_reg (same
head and hyper-parameters as our frozen_attn_reg). Training runs train_v2.py from this directory;
host paths use paths.py (--work, --dinov3-repo, --backbone-ckpt, --backbone-config or env vars).
The subsets are deterministic given the main-experiment manifest; `verify` compares the SHA256 of
every draw's embryo list and inner-validation wells with ours (reference_label_budget/biopano_l_611/).

  python paper_budget_611.py build  --work W                       # writes W/paper_budget_611/
  python paper_budget_611.py verify --work W                       # must print 30/30 identical
  python paper_budget_611.py run    --work W --dinov3-repo R --backbone-ckpt C --backbone-config Y \
                                    --gpus 0 1 2 3 --per-gpu 1
  python paper_budget_611.py score  --work W                       # 25-75 % + main experiment 100 %
"""
import argparse
import hashlib
from collections import Counter, defaultdict
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

import paths

paths.apply_cli()  # --work / --dinov3-repo / --backbone-ckpt / --backbone-config -> environment
HERE = Path(__file__).resolve().parent
REFERENCE = HERE.parent / 'reference_label_budget' / 'biopano_l_611' / 'budget_index_reference.json'
FRACTIONS = (0.25, 0.50, 0.75)
DRAWS = tuple(range(10))
MODE = 'biodino7b_frozen_attn_reg'  # overridden by --mode
KEEP = ('label', 'label_name', 'frame', 'time', 'group', 'position', 'embryo', 'sample_id', 'label_rule')


def train_seed(draw):
    return (17, 23, 42)[draw] if draw < 3 else 100 + draw


def embryo_key(r):
    return r['group'], r['embryo']


def sha(items):
    return hashlib.sha256(json.dumps(sorted(items)).encode()).hexdigest()


def build(a):
    from sklearn.model_selection import GroupShuffleSplit
    m = json.loads(a.manifest.read_text())
    classes = m['classes']
    pool = [r for r in m['rows'] if r['split'] in ('train', 'validation')]
    test = [r for r in m['rows'] if r['split'] == 'test']

    def remap(r, split):
        out = {k: r[k] for k in KEEP if k in r}
        out['split'] = split
        out['crop_path'] = (str(a.crops / r['crop_path'].split('/medaka/', 1)[1])
                            if a.crops and '/medaka/' in r['crop_path'] else r['crop_path'])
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
                        chosen_embryos_sha256=sha(['#'.join(k) for k in chosen]),
                        inner_validation_wells_sha256=sha({sub[i]['group'] for i in val}),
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


def verify(a):
    mine = {x['tag']: x for x in json.loads((a.out / 'budget_index.json').read_text())}
    ref = {x['tag']: x for x in json.loads(REFERENCE.read_text())}
    same = 0
    for tag, r in sorted(ref.items()):
        m = mine.get(tag)
        ok = m is not None and all(m[k] == r[k] for k in ('chosen_embryos_sha256', 'inner_validation_wells_sha256',
                                                            'embryos', 'inner_fit_embryos', 'inner_val_embryos'))
        same += ok
        if not ok:
            print('DIFFERENT', tag, 'ours', {k: r[k] for k in ('embryos', 'inner_val_embryos')},
                  'yours', None if m is None else {k: m[k] for k in ('embryos', 'inner_val_embryos')})
    print(f'{same}/{len(ref)} subsets identical to the BioPano-L reference')
    if same != len(ref):
        raise SystemExit('subsets differ: do not run; check that medaka_manifest.json is the main-experiment one')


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
                                        cwd=HERE, stdout=log, stderr=log, env=env)
            proc.gpu = gpu
            active[out] = proc
            load[gpu] += 1
            print(time.strftime('%H:%M:%S'), 'START', out, 'gpu', gpu, 'pid', proc.pid,
                  f'MemAvailable {free_mem_gib():.0f} GiB', flush=True)
            time.sleep(20)  # let the new job allocate before the memory check of the next one
        time.sleep(20)


def score(a):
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

    official = a.official or a.work / 'results' / 'medaka' / 'official'
    if not (official / 'predictions_selected.npz').exists():  # shipped with this package
        official = HERE.parent / 'reference' / 'results' / 'medaka' / 'official'
    print('EmbryoNet predictions:', official, flush=True)
    main_dir = a.main_dir or a.work / 'results' / 'medaka' / MODE
    add('EmbryoNet (released, validation-selected time scale)', 1.0, 'released',
        official / 'predictions_selected.npz', '')
    for frac, items in sorted(groups.items()):
        for item, pred in items:
            add(MODE, frac, f"draw_{item['draw']}", pred, item['embryos'])
    for seed in (17, 23, 42):
        pred = main_dir / f'seed_{seed}' / 'predictions.npz'
        if pred.exists():
            add(MODE, 1.0, f'main_seed_{seed}', pred, 611)
        else:
            print('missing main-experiment seed', pred, flush=True)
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
    global MODE
    p = argparse.ArgumentParser()
    p.add_argument('cmd', choices=['build', 'verify', 'run', 'score'])
    p.add_argument('--mode', default=MODE, help='train_v2 mode; default biodino7b_frozen_attn_reg')
    p.add_argument('--manifest', type=Path, help='default <work>/medaka_manifest.json (main experiment)')
    p.add_argument('--crops', type=Path, default=None,
                   help='crop root (same as paths.py --crops); only needed to relocate crop paths')
    p.add_argument('--out', type=Path, default=None, help='default <work>/paper_budget_611')
    p.add_argument('--gpus', type=int, nargs='+', default=[0, 1, 2, 3, 4, 5])
    p.add_argument('--per-gpu', type=int, default=1)
    p.add_argument('--min-free-gib', type=float, default=120)
    p.add_argument('--official', type=Path)
    p.add_argument('--main-dir', type=Path)
    a = p.parse_args()
    MODE = a.mode
    a.work = Path(os.environ['EMBRYONET_WORK']) if os.environ.get('EMBRYONET_WORK') else None
    if a.crops is None and os.environ.get('EMBRYONET_CROPS'):  # paths.apply_cli() moved --crops into env
        a.crops = Path(os.environ['EMBRYONET_CROPS']) / 'medaka'
    if a.out is None:
        if a.work is None:
            p.error('give --work (or EMBRYONET_WORK) or --out')
        a.out = a.work / 'paper_budget_611'
    if a.manifest is None and a.work is not None:
        a.manifest = a.work / 'medaka_manifest.json'
    if a.cmd == 'score' and a.work is None and not (a.official and a.main_dir):
        p.error('score needs --work or both --official and --main-dir')
    dict(build=build, verify=verify, run=run, score=score)[a.cmd](a)


if __name__ == '__main__':
    main()
