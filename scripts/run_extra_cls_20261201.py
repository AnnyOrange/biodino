#!/usr/bin/env python3
"""Frozen linear probe on the 2026-12-01 extra pathology classification datasets (MHIST, BreakHis, SICAPv2).

Identical to the FM-ID global classification probe (run_unified_paper_global.py): same encoders
(make_encoder), same 224 input / resize rule, same final CLS + patch-mean readout, same
StandardScaler + balanced LBFGS LogisticRegression (probes.run_classification_probe_split), one fit.
Only the dataset loader differs: fixed manifests from make_extra_cls_manifests_20261201.py, every image
SHA256-checked before use. Data root: env EXTRA_CLS_ROOT (dir containing MHIST/, BreakHis/, SICAPv2/,
_extra_manifests_20261201/).
Extra official-style metrics: MHIST AUC (SSA positive); SICAPv2 quadratic-weighted Cohen kappa.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, os, sys, time
from pathlib import Path
PY = os.environ.get('UNIFIED_PAPER_PYTHON', '/mnt/huawei_deepcad/eval_envs/retest_20260918_v2/bin/python')
if sys.executable != PY:
    os.execv(PY, [PY, '-u', __file__, *sys.argv[1:]])
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/02_eval_runs/unified_paper'
os.environ['DINOV3_CODE_ROOT'] = str(ROOT)
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts'), '/mnt/huawei_deepcad/benchmark_model']
import numpy as np, torch
from PIL import Image
from torch.utils.data import Dataset

DATASETS = {'mhist': '8088fe85029774410d2ac7bd0a25a7baf10dbf57e303c294096d8aa7faa5c6c2',
            'sicapv2': 'd936e3cb0f790a59317a79295f67721e73df648bc6aa232ae1b165ff1c5cb200',
            'breakhis': '03bd1f38291f5b6f2931fc232dc007492c9e5d8f2ea21c6d19d98d96328641d0'}
SPLIT_NOTE = {'mhist': 'official MHIST partition (2175 train / 977 test)',
              'sicapv2': 'official SICAPv2 partition/Test (9959 train / 2122 test, patient-based)',
              'breakhis': 'NON-OFFICIAL patient-disjoint split (no official split exists): 30% of patients per subtype to test, seed-0 LCG; 5441 / 2468'}


class ManifestDataset(Dataset):
    def __init__(self, root, rows):
        self.root = Path(root); self.rows = rows
        self.samples = [(str(self.root / r['rel_path']), int(r['label'])) for r in rows]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        path, label = self.samples[i]
        with Image.open(path) as im:
            return im.convert('RGB'), label, path


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(); p.add_argument('--model', required=True); p.add_argument('--dataset', choices=list(DATASETS), required=True)
    a = p.parse_args()
    root = Path(os.environ['EXTRA_CLS_ROOT'])
    out = OUT / 'results' / a.model / 'global_extra' / a.dataset; out.mkdir(parents=True, exist_ok=True)
    target = out / 'component_result.json'
    if target.exists():
        return
    mpath = root / '_extra_manifests_20261201' / f'{a.dataset}.csv'
    assert sha(mpath) == DATASETS[a.dataset], 'manifest changed'
    rows = list(csv.DictReader(open(mpath)))
    for r in rows:  # identity check of every image
        if sha(root / r['rel_path']) != r['sha256']:
            raise ValueError('image differs from manifest: ' + r['rel_path'])
    train = [r for r in rows if r['split'] == 'train']; test = [r for r in rows if r['split'] == 'test']
    from run_unified_paper_global import make_encoder
    from dinov3.eval.bio_frozen_eval.encoder import extract_features
    from dinov3.eval.bio_frozen_eval.run_classification import resolve_image_size, resolve_dataset_resize_size
    from dinov3.eval.bio_frozen_eval import probes
    cfg = json.loads((OUT / 'config.json').read_text()); spec = next(m for m in cfg['models'] if m['model'] == a.model)
    torch.set_num_threads(2); np.random.seed(0); torch.manual_seed(0)
    size = resolve_image_size(a.dataset, 'best', 224); resize = resolve_dataset_resize_size(a.dataset, size, 0)
    encoder = make_encoder(spec, a.dataset, size, resize)
    t0 = time.time()
    x, y = extract_features(ManifestDataset(root, train), encoder, out / 'train_features.npz', 64, 2, False, a.model, save_features=True, save_paths=True)
    xt, yt = extract_features(ManifestDataset(root, test), encoder, out / 'test_features.npz', 64, 2, False, a.model, save_features=True, save_paths=True)
    del encoder; torch.cuda.empty_cache()
    result = probes.run_classification_probe_split(x, y, xt, yt)
    m = dict(result.metrics)
    pred = np.asarray(result.predictions['prediction']); score = np.asarray(result.predictions['score'])
    from sklearn.metrics import roc_auc_score, cohen_kappa_score, accuracy_score, f1_score
    m['accuracy'] = float(accuracy_score(yt, pred)); m['macro_f1'] = float(f1_score(yt, pred, average='macro'))
    if a.dataset == 'mhist':
        m['auc'] = float(roc_auc_score(yt, score[:, list(result.predictions['classes']).index(1)]))
    if a.dataset == 'sicapv2':
        m['kappa_quadratic'] = float(cohen_kappa_score(yt, pred, weights='quadratic'))
    np.savez_compressed(out / 'test_predictions.npz', **result.predictions, sample_id=np.asarray([r['rel_path'] for r in test]),
                        group_id=np.asarray([r['group'] for r in test]))
    for f in ('train_features.npz', 'test_features.npz'):  # regenerable cache
        (out / f).unlink(missing_ok=True)
    row = {**result.to_dict(), 'metrics': m, 'model': a.model, 'dataset': a.dataset, 'task': 'classification',
           'checkpoint': spec['checkpoint'], 'protocol': 'fmid-global-probe-extra-pathology-v1-20261201', 'split': SPLIT_NOTE[a.dataset],
           'manifest_sha256': DATASETS[a.dataset], 'n_train': len(train), 'n_test': len(test), 'image_size': size, 'resize_size': resize,
           'probe': 'StandardScaler+balanced-LBFGS-LogisticRegression (same as FM-ID global)', 'feature_readout': 'final CLS + patch mean',
           'host': os.uname().nodename, 'seconds': time.time() - t0, 'completed_at': time.time()}
    tmp = target.with_suffix('.tmp'); tmp.write_text(json.dumps(row, indent=2, default=float) + '\n'); tmp.replace(target)
    print('COMPLETE', a.model, a.dataset, json.dumps(m), flush=True)


if __name__ == '__main__':
    main()
