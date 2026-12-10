#!/usr/bin/env python3
"""Classification kNN and few-shot on cached frozen features, identical to the FM11 campaign
(fewshot_knn_suxin_20261130 / fewshot_scores.py), with 20 support draws (seeds 0-19) for box plots.

For each dataset: reads <results-root>/<model>/global/<dataset>/{train_features.npz,test_features.npz,
sample_manifest.json} written by scripts/run_unified_paper_global.py. Datasets without an official test split
(bbbc048-cellcycle, cyclops-protein-loc, midog25-atypical) keep all samples in train_features.npz; the
train/test rows are taken from sample_manifest.json in its order, exactly as the evaluation does.

- kNN: cosine, k=20, softmax(similarity / 0.07) weighted vote (GPU float32 as in the campaign).
- few-shot: per class 5/10/20 training examples, StandardScaler + LogisticRegression(class_weight=balanced,
  max_iter=10000). Draw s uses numpy default_rng(s) to permute each class (classes in np.unique order), so the
  support images of draw s are the same for every encoder; support_sha256 records the chosen indices.

Output: <output-dir>/fewshot_knn.json (per-draw scores, fingerprints) and <output-dir>/knn_predictions.npz
(per-sample kNN predictions for the test-set bootstrap). Only scores and predicted class indices leave the site.
"""
import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import sklearn
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATASETS = ('bbbc048-cellcycle', 'bloodmnist', 'breastmnist', 'chammi-cp-task1', 'chammi-hpa-task1',
            'chammi-hpa-task2', 'cyclops-protein-loc', 'midog25-atypical', 'organamnist', 'organcmnist',
            'pneumoniamnist', 'retinamnist')
BUDGETS = (5, 10, 20)


def scores(y, prediction):
    return {'balanced_accuracy': float(balanced_accuracy_score(y, prediction)),
            'macro_f1': float(f1_score(y, prediction, average='macro', zero_division=0))}


def knn_predict(train, labels, test, device, k=20):
    gallery = torch.nn.functional.normalize(torch.as_tensor(train, device=device, dtype=torch.float32), dim=1)
    classes = np.unique(labels)
    predictions = []
    for offset in range(0, len(test), 128):
        queries = torch.nn.functional.normalize(torch.as_tensor(test[offset:offset + 128], device=device,
                                                               dtype=torch.float32), dim=1)
        values, indices = (queries @ gallery.T).topk(min(k, len(train)), dim=1)
        weights = torch.softmax(values / 0.07, dim=1).cpu().numpy()
        neighbors = labels[indices.cpu().numpy()]
        votes = (weights[:, :, None] * (neighbors[:, :, None] == classes)).sum(axis=1)
        predictions.append(classes[votes.argmax(axis=1)])
    return np.concatenate(predictions)


def sha_strings(values):
    return hashlib.sha256('\n'.join(str(v) for v in values).encode()).hexdigest()


def sha_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        while chunk := stream.read(1 << 24):
            digest.update(chunk)
    return digest.hexdigest()


def load(directory, model):
    manifest = json.loads((directory / 'sample_manifest.json').read_text())
    with np.load(directory / 'train_features.npz', allow_pickle=False) as data:
        if str(data['model']) != model:
            raise ValueError(f'{directory}: cache belongs to {data["model"]}, expected {model}')
        # same as encoder.extract_features: cached features are read back as float32
        x, y, paths = data['features'].astype(np.float32), data['labels'].reshape(-1), data['paths']
    train_ids = [r[0] for r in manifest['train']]
    test_ids = [r[0] for r in manifest['test']]
    if (directory / 'test_features.npz').exists():  # official test split
        with np.load(directory / 'test_features.npz', allow_pickle=False) as data:
            if str(data['model']) != model:
                raise ValueError(f'{directory}: test cache belongs to {data["model"]}')
            xt, yt = data['features'].astype(np.float32), data['labels'].reshape(-1)
        if len(x) != len(train_ids) or len(xt) != len(test_ids):
            raise ValueError(f'{directory}: feature counts differ from sample_manifest.json')
    else:  # grouped split: rows of train_features.npz selected in manifest order
        index = {}
        for i, p in enumerate(paths):
            index.setdefault(str(p), []).append(i)
        position = {p: list(v) for p, v in index.items()}

        def take(ids):
            return np.asarray([position[i].pop(0) for i in ids])
        tr, te = take(train_ids), take(test_ids)
        xt, yt, x, y = x[te], y[te], x[tr], y[tr]
    for labels, records, name in ((y, manifest['train'], 'train'), (yt, manifest['test'], 'test')):
        if not np.array_equal(np.asarray(labels).astype(np.int64), np.asarray([r[1] for r in records], np.int64)):
            raise ValueError(f'{directory}: {name} labels differ from sample_manifest.json')
    fingerprint = dict(n_train=int(len(y)), n_test=int(len(yt)), n_classes=int(len(np.unique(y))),
                       feature_dim=int(x.shape[1]), train_order_sha256=sha_strings(train_ids),
                       test_order_sha256=sha_strings(test_ids),
                       train_label_sha256=hashlib.sha256(np.asarray(y, np.int64).tobytes()).hexdigest(),
                       test_label_sha256=hashlib.sha256(np.asarray(yt, np.int64).tobytes()).hexdigest(),
                       manifest_file_sha256=sha_file(directory / 'sample_manifest.json'))
    return x, np.asarray(y).astype(np.int64), xt, np.asarray(yt).astype(np.int64), fingerprint


def evaluate(x, y, xt, yt, seeds, device):
    knn = knn_predict(x, y, xt, device)
    groups = [np.flatnonzero(y == label) for label in np.unique(y)]
    omitted = [n for n in BUDGETS if n > min(map(len, groups))]
    trials = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        permutations = [rng.permutation(group) for group in groups]
        for budget in BUDGETS:
            if budget in omitted:
                continue
            chosen = np.sort(np.concatenate([group[:budget] for group in permutations])).astype('<i8')
            probe = make_pipeline(StandardScaler(), LogisticRegression(class_weight='balanced', max_iter=10000))
            prediction = probe.fit(x[chosen], y[chosen]).predict(xt)
            trials.append({'budget': budget, 'seed': int(seed),
                           'support_sha256': hashlib.sha256(chosen.tobytes()).hexdigest(),
                           'n_support': int(len(chosen)), 'metrics': scores(yt, prediction)})
    return knn, trials, omitted


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--results-root', type=Path, default=Path('outputs/02_eval_runs/unified_paper/results'))
    ap.add_argument('--model', default='biodino_7b')
    ap.add_argument('--checkpoint-sha256', required=True)
    ap.add_argument('--datasets', nargs='+', default=list(DATASETS))
    ap.add_argument('--seeds', type=int, nargs='+', default=list(range(20)))
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--output-dir', type=Path, required=True)
    a = ap.parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    out_json = a.output_dir / 'fewshot_knn.json'
    report = json.loads(out_json.read_text()) if out_json.exists() else {}
    report.update(model=a.model, checkpoint_sha256=a.checkpoint_sha256, script=Path(__file__).name,
                  script_sha256=sha_file(__file__), seeds=a.seeds, budgets=list(BUDGETS), knn_device=a.device,
                  knn=dict(k=20, temperature=0.07, similarity='cosine'),
                  probe='StandardScaler + LogisticRegression(class_weight=balanced, max_iter=10000)',
                  versions=dict(python=platform.python_version(), numpy=np.__version__,
                                sklearn=sklearn.__version__, torch=torch.__version__))
    report.setdefault('datasets', {})
    arrays = dict(np.load(a.output_dir / 'knn_predictions.npz')) if (a.output_dir / 'knn_predictions.npz').exists() else {}
    for dataset in a.datasets:
        directory = a.results_root / a.model / 'global' / dataset
        if not (directory / 'train_features.npz').exists():
            print('MISSING features for', dataset, flush=True)
            continue
        x, y, xt, yt, fingerprint = load(directory, a.model)
        knn, trials, omitted = evaluate(x, y, xt, yt, a.seeds, a.device)
        arrays[f'knn__{dataset}__prediction'] = knn.astype(np.int16)
        report['datasets'][dataset] = dict(fingerprint, knn=scores(yt, knn), unsupported_budgets=omitted,
                                           fewshot_trials=trials)
        out_json.write_text(json.dumps(report, indent=1))  # checkpoint progress after each dataset
        print('done', dataset, 'kNN bal.acc', round(report['datasets'][dataset]['knn']['balanced_accuracy'], 4),
              flush=True)
    np.savez_compressed(a.output_dir / 'knn_predictions.npz', **arrays)
    report['missing'] = [d for d in DATASETS if d not in report['datasets']]
    report['knn_predictions_npz_sha256'] = sha_file(a.output_dir / 'knn_predictions.npz')
    out_json.write_text(json.dumps(report, indent=1))
    print(f"wrote {out_json} and knn_predictions.npz; datasets {len(report['datasets'])}, missing {report['missing']}")


if __name__ == '__main__':
    main()
