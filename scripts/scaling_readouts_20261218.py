#!/usr/bin/env python3
"""2026-12-18 (user: fig2 scaling law, method up to me).  Readouts for the scaling comparison computed from the
frozen features already saved by the linear-probe runs (no re-extraction): FM11/fig3 kNN (cosine, k=20, T=0.07)
and few-shot (1/5/10/20 per class, 5 support draws, balanced logistic regression on standardised features), using
scripts/fewshot_knn_20261130/run_global.py --cache-only (same splits / group splits as the linear probe).

Usage:  scaling_readouts_20261218.py link  <name>=<results_dir> ...     # create paper dir + feature symlinks
        scaling_readouts_20261218.py run   --gpus 0,1 --per-gpu 2         # run all pending (model, dataset)
        scaling_readouts_20261218.py table                                # summary csv
Paper dir: $SCALING_READOUTS_PAPER (default below).  Feature files are symlinked, never copied or modified."""
import json, os, subprocess, sys, time, csv
from pathlib import Path
PAPER = Path(os.environ.get('SCALING_READOUTS_PAPER', '/mnt/liyixin22/20tb_splus_b_fmid_20261102/scaling_readouts_20261218/paper'))
RUNNER = Path(os.environ.get('READOUT_RUNNER', '/mnt/huawei_deepcad/dinov3/scripts/fewshot_knn_20261130/run_global.py'))  # 12-19: CPU wrapper scaling_knn_cpu_20261219.py when zxr CUDA is down
CLS = ['bbbc048-cellcycle', 'bloodmnist', 'breastmnist', 'chammi-allen-task1', 'chammi-allen-task2', 'chammi-cp-task1',
       'chammi-cp-task2', 'chammi-cp-task3', 'chammi-hpa-task1', 'chammi-hpa-task2', 'cyclops-protein-loc', 'dermamnist',
       'midog25-atypical', 'nct-crc-he', 'octmnist', 'organamnist', 'organcmnist', 'organsmnist', 'pathmnist', 'pcam',
       'pneumoniamnist', 'retinamnist', 'tissuemnist']          # chestmnist (multi-label) excluded: runner is single-label
REG = ['bbbc005', 'bbbc013', 'conic-cell-count', 'livecell-cell-count']
DATASETS = CLS + REG


def cfg_path(): return PAPER / 'config.json'


def link(pairs):
    PAPER.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(cfg_path().read_text()) if cfg_path().exists() else {'models': []}
    have = {m['model'] for m in cfg['models']}
    for pair in pairs:
        name, src = pair.split('=', 1); src = Path(src)
        n = 0
        for ds in DATASETS:
            g = src / 'global' / ds
            feats = [f for f in ('train_features.npz', 'test_features.npz') if (g / f).exists()]
            if 'train_features.npz' not in feats: continue
            out = PAPER / 'results' / name / 'global' / ds; out.mkdir(parents=True, exist_ok=True)
            for f in feats:
                if not (out / f).exists(): (out / f).symlink_to(g / f)
            n += 1
        if name not in have:
            cfg['models'].append({'model': name, 'kind': 'biodino', 'checkpoint': str(src), 'train_config': '',
                                  'min_free_mib': 8000, 'source_results': str(src)})
        print(name, 'datasets with features:', n)
    cfg_path().write_text(json.dumps(cfg, indent=1))


def pending():
    cfg = json.loads(cfg_path().read_text())
    for m in cfg['models']:
        for ds in DATASETS:
            d = PAPER / 'results' / m['model'] / 'global' / ds
            if (d / 'train_features.npz').exists() and not (d / 'component_result.json').exists() and not (d / 'FAILED').exists():
                yield m['model'], ds


def run(gpus, per_gpu):
    env = dict(os.environ, FEWSHOT_KNN_PAPER=str(PAPER), OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4')
    todo = list(pending()); slots = [g for g in gpus for _ in range(per_gpu)]; running = {}
    print('pending', len(todo), flush=True)
    while todo or running:
        for slot in [s for s in range(len(slots)) if s not in running]:
            if not todo: break
            model, ds = todo.pop(0)
            log = PAPER / 'results' / model / 'global' / ds / 'run.log'
            p = subprocess.Popen(['nice', '-n', '10', sys.executable, str(RUNNER), '--model', model, '--dataset', ds, '--cache-only'],
                                 env=dict(env, CUDA_VISIBLE_DEVICES='' if slots[slot] == 'cpu' else str(slots[slot])), stdout=open(log, 'w'), stderr=subprocess.STDOUT)
            running[slot] = (p, model, ds, time.time())
        time.sleep(5)
        for slot, (p, model, ds, t0) in list(running.items()):
            if p.poll() is None: continue
            del running[slot]
            ok = (PAPER / 'results' / model / 'global' / ds / 'component_result.json').exists()
            if not ok: (PAPER / 'results' / model / 'global' / ds / 'FAILED').write_text(str(p.returncode))
            print(time.strftime('%H:%M:%S'), 'done' if ok else 'FAIL', model, ds, f'{time.time() - t0:.0f}s', flush=True)


def table():
    rows = []
    for d in sorted((PAPER / 'results').glob('*/global/*/component_result.json')):
        r = json.loads(d.read_text()); task = r['task']; key = 'balanced_accuracy' if task == 'classification' else 'r2'
        few = {f['budget']: f['mean'][key] for f in r['fewshot']}
        rows.append(dict(model=r['model'], dataset=r['dataset'], task=task, knn=100 * r['knn'][key],
                         **{f'fewshot_{b}': 100 * v for b, v in few.items()}))
    out = PAPER.parent / 'readouts_long.csv'
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ('model', 'dataset', 'task'), k))
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print(out, len(rows))


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'link': link(sys.argv[2:])
    elif cmd == 'run':
        a = sys.argv[2:]; gpus = a[a.index('--gpus') + 1].split(','); per = int(a[a.index('--per-gpu') + 1]) if '--per-gpu' in a else 1
        run(gpus, per)
    elif cmd == 'table': table()
