#!/usr/bin/env python3
"""2026-12-18 fig2 bootstrap: read per-sample test outputs of one checkpoint and build bootstrap sufficient statistics
(scaling_bootstrap_20261218).  Every loader returns the builder tuple and the point estimate it implies (x100), which the
caller compares with the value used for the selection (must match).  Rows are sorted by sample id so tiers align."""
import glob, json
from pathlib import Path
import numpy as np
import scaling_bootstrap_20261218 as bs

CL5 = Path('/mnt/liyixin22/20tb_splus_b_fmid_20261102/scaling_readouts_20261218/clustering5')
KNNPRED = Path('/mnt/liyixin22/20tb_splus_b_fmid_20261102/scaling_readouts_20261218/knn_predictions')


def _sorted(ids, *arrays):
    o = np.argsort(np.asarray(ids).astype(str), kind='stable')
    return [np.asarray(a)[o] for a in arrays]


def cls_linear(d, ds):
    z = np.load(Path(d) / 'global' / ds / 'test_predictions.npz', allow_pickle=True)
    y, p, g = _sorted(z['sample_id'], z['true_label'], z['prediction'], z['group_id'])
    return bs.classification(y, p, g)


def reg_linear(d, ds):
    z = np.load(Path(d) / 'global' / ds / 'test_predictions.npz', allow_pickle=True)
    y, p, g = _sorted(z['sample_id'], z['true_label'], z['prediction'], z['group_id'])
    return bs.regression(y, p, g, ds)


def knn(d, ds, readout='knn'):
    """kNN predictions written by scaling_knn_predictions_20261218.py: <KNNPRED>/<model>/<ds>.npz"""
    z = np.load(KNNPRED / Path(d).name / f'{ds}.npz', allow_pickle=True)
    y, p, g = _sorted(z['sample_id'], z['true_label'], z['prediction'], z['group_id'])
    if str(z['task']) == 'classification':
        return bs.classification(y, p, g)
    return bs.regression(y, p, g, ds)


def retrieval(d, ds):
    z = np.load(Path(d) / 'retrieval_clustering' / ds / 'retrieval_predictions.npz', allow_pickle=True)
    r, g = _sorted(z['sample_id'], z['recall_at_1'], z['group_id'])
    return bs.retrieval(r, g)


def clustering(d, ds, five=True):
    z = np.load(Path(d) / 'retrieval_clustering' / ds / 'seed0' / 'cluster_predictions.npz', allow_pickle=True)
    ids = z['sample_id']
    if five:
        a = np.load(CL5 / Path(d).name / f'{ds}.assign.npz', allow_pickle=True)
        assert np.array_equal(a['labels'], z['labels']) and np.array_equal(a['clusters'][0], z['cluster']), (d, ds)
        clusters = list(a['clusters'])
    else:
        clusters = [z['cluster']]
    o = np.argsort(ids.astype(str), kind='stable')
    return bs.clustering(z['labels'][o], [c[o] for c in clusters], z['group_id'][o])


def _seg_one(run):
    z = np.load(Path(run) / 'test_semantic_predictions.npz')
    man = json.loads((Path(run) / 'test_sample_manifest.json').read_text())
    gid = {s['sample_index']: s['group_id'] for s in man['samples']}
    res = json.loads((Path(run) / 'component_result.json').read_text())['test']
    n_classes = sum(1 for k in res if k.startswith('dice_'))
    groups = [f"{Path(run).parents[2].name}|{gid[int(i)]}" for i in z['sample_index']]
    return bs.segmentation(z['true_label'], z['prediction'], groups, n_classes)


def segmentation(d, ds, budget=20):
    runs = sorted(glob.glob(str(Path(d) / 'segmentation' / ds / f'*/E{budget}/seed0')))
    runs = [r for r in runs if 'multimodal' not in ds or 'neurips22-author-public52-v2' in r]
    assert len(runs) == (3 if ds == 'pannuke' else 1), (d, ds, runs)
    return [_seg_one(r) for r in runs]   # list: PanNuke folds are scored separately and averaged


def detection(d, ds):
    base = Path(d) / 'detection_proxy' / ds / 'seed0'
    z = np.load(base / 'test_patch_predictions.npz')
    man = json.loads((base / 'sample_manifest.json').read_text())['test']
    assert len(man) == len(z['labels'])
    ids = [m['sample_id'] for m in man]; groups = [m['group_id'] for m in man]
    l, p, g = _sorted(ids, z['labels'], z['predicted'], groups)
    return bs.detection(l, p, g)   # in [0, 1]; the stored test_patch_f1 is already x100


LOADERS = {'classification': cls_linear, 'regression': reg_linear, 'retrieval': retrieval, 'clustering': clustering,
           'E20': segmentation, 'detection': detection}
