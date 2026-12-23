#!/usr/bin/env python3
"""2026-12-18 fig2 error bars (user: same as fig3).  Test-set group bootstrap: in every replicate each dataset's test
groups are resampled with replacement (multinomial weights; stratified by class when every group is single-class, as in
fig3), the dataset score is recomputed from per-group sufficient statistics, datasets are drawn independently, scores are
averaged within task family and the families are averaged with equal weight.  Error bar = SD over replicates.
All tiers share the same weights for a given dataset (paired), so between-tier differences can also be read off the draws.

Per-family sufficient statistics (each reproduces the stored point estimate; checked by `stats(...)` callers):
  classification  balanced accuracy  per group x class: n, correct
  regression      R2                 per group: n, sum y, sum y^2, sum (y-p)^2   (bbbc013: mean of the two compound strata)
  retrieval       recall@1           per group: n, sum recall@1
  clustering      NMI (arithmetic)   per group: label x cluster contingency (mean over the available KMeans seeds)
  segmentation    mDice              per image group: class confusion matrix (PanNuke: mean of the 3 official folds)
  detection       patch F1           per image group: TP, FP, FN (pooled F1)
"""
import hashlib, json
from pathlib import Path
import numpy as np

REPS = 1000
SEED = 20261218


def rng_for(key):
    return np.random.default_rng([SEED, int(hashlib.sha256(repr(key).encode()).hexdigest()[:8], 16)])


def weights(groups_per_stratum, n_groups, key, reps=REPS):
    g = rng_for(key)
    w = np.zeros((reps, n_groups))
    for idx in groups_per_stratum:
        w[:, idx] = g.multinomial(len(idx), np.full(len(idx), 1 / len(idx)), size=reps)
    return w


# ---------- per-family builders: return (group_ids, stats array [G, ...], strata, metric(weighted_stats [R, ...]) ) ----------
def _codes(groups):
    names, codes = np.unique(np.asarray(groups).astype(str), return_inverse=True)
    return names, codes


def classification(labels, pred, groups):
    labels, pred = np.asarray(labels).ravel(), np.asarray(pred).ravel()
    names, codes = _codes(groups)
    classes, target = np.unique(labels, return_inverse=True)
    st = np.zeros((len(names), len(classes), 2))
    np.add.at(st, (codes, target, 0), 1)
    np.add.at(st, (codes, target, 1), (pred == labels).astype(float))
    pure = ((st[:, :, 0] > 0).sum(1) == 1).all()
    strata = [np.flatnonzero(st[:, c, 0] > 0) for c in range(len(classes))] if pure else [np.arange(len(names))]
    def metric(s):   # s [R, C, 2]
        with np.errstate(invalid='ignore', divide='ignore'):
            return np.nanmean(s[..., 1] / s[..., 0], axis=-1)
    return names, st, strata, metric


def regression(y, p, groups, dataset):
    y, p = np.asarray(y, float).ravel(), np.asarray(p, float).ravel()
    names, codes = _codes(groups)
    st = np.zeros((len(names), 4))
    np.add.at(st, codes, np.column_stack([np.ones_like(y), y, y ** 2, (y - p) ** 2]))
    if dataset == 'bbbc013':
        comp = [np.flatnonzero(np.isin(names, list(c))) for c in ('ABCD', 'EFGH')]
        def metric(s):
            out = []
            for idx in comp:   # s here is [R, G, 4] -> handled by caller passing per-group; see score()
                t = s[:, idx].sum(1); var = t[:, 2] - t[:, 1] ** 2 / t[:, 0]
                out.append(1 - t[:, 3] / var)
            return np.mean(out, axis=0)
        return names, st, comp, metric, True
    def metric(s):
        var = s[..., 2] - s[..., 1] ** 2 / s[..., 0]
        return 1 - s[..., 3] / var
    return names, st, [np.arange(len(names))], metric


def retrieval(recall1, groups):
    names, codes = _codes(groups)
    st = np.zeros((len(names), 2))
    np.add.at(st, codes, np.column_stack([np.ones(len(codes)), np.asarray(recall1, float)]))
    return names, st, [np.arange(len(names))], lambda s: s[..., 1] / s[..., 0]


def nmi_from_contingency(c):   # c [..., L, K] counts
    n = c.sum((-1, -2), keepdims=True)
    pij = c / n; pi = pij.sum(-1, keepdims=True); pj = pij.sum(-2, keepdims=True)
    with np.errstate(divide='ignore', invalid='ignore'):
        mi = np.nansum(np.where(pij > 0, pij * np.log(pij / (pi * pj)), 0), axis=(-1, -2))
        hu = -np.nansum(np.where(pi > 0, pi * np.log(pi), 0), axis=(-1, -2))
        hv = -np.nansum(np.where(pj > 0, pj * np.log(pj), 0), axis=(-1, -2))
    return mi / np.maximum((hu + hv) / 2, 1e-15)


def clustering(labels, assignments, groups):
    """assignments: list of cluster arrays (one per KMeans seed); NMI averaged over seeds."""
    names, codes = _codes(groups)
    _, lab = np.unique(labels, return_inverse=True)
    K = max(int(np.max(a)) for a in assignments) + 1
    st = np.zeros((len(names), len(assignments), lab.max() + 1, K))
    for s, a in enumerate(assignments):
        np.add.at(st, (codes, s, lab, np.asarray(a, int)), 1)
    return names, st, [np.arange(len(names))], lambda s: nmi_from_contingency(s).mean(-1)


def dice_metric(s):   # s [..., C, C] confusion (true x pred)
    num = 2 * np.diagonal(s, axis1=-2, axis2=-1)
    den = s.sum(-1) + s.sum(-2)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.nanmean(num / den, axis=-1)


def segmentation(true, pred, groups, n_classes, ignore=255):
    names, codes = _codes(groups)
    st = np.zeros((len(names), n_classes, n_classes))
    for i, (t, p) in enumerate(zip(true, pred)):
        v = t != ignore
        st[codes[i]] += np.bincount(t[v].astype(np.int64) * n_classes + p[v], minlength=n_classes ** 2).reshape(n_classes, n_classes)
    return names, st, [np.arange(len(names))], dice_metric


def detection(labels, predicted, groups):
    names, codes = _codes(groups)
    l, p = np.asarray(labels) == 1, np.asarray(predicted).astype(bool)
    st = np.zeros((len(names), 3))
    np.add.at(st, codes, np.column_stack([(p & l).sum(1), (p & ~l).sum(1), (~p & l).sum(1)]))
    return names, st, [np.arange(len(names))], lambda s: 2 * s[..., 0] / (2 * s[..., 0] + s[..., 1] + s[..., 2])


# ---------- generic scorer ----------
def score(built, key, reps=REPS):
    """built: list over tiers of builder outputs for ONE dataset (same test set).  Returns (points [T], draws [reps, T])."""
    names0 = built[0][0]
    for b in built:
        if not np.array_equal(b[0], names0):
            raise ValueError(f'{key}: test groups differ between tiers')
    strata = built[0][2]
    w = weights(strata, len(names0), key, reps)
    pts, drs = [], []
    for b in built:
        st, metric = b[1], b[3]
        flat = st.reshape(len(names0), -1)
        if len(b) == 5:   # bbbc013: metric takes per-group weighted stats
            pts.append(float(metric((np.ones((1, len(names0)))[:, :, None] * st[None]))[0]))
            drs.append(metric(w[:, :, None] * st[None]))
        else:
            pts.append(float(metric(flat.sum(0).reshape(st.shape[1:])[None])[0]))
            drs.append(metric((w @ flat).reshape((reps,) + st.shape[1:])))
    return np.array(pts), np.column_stack(drs)


# ---------- 2026-12-19: rebuild a builder tuple from saved sufficient statistics (stats computed on another host) ----------
def _cls_metric(s):
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.nanmean(s[..., 1] / s[..., 0], axis=-1)


def _reg_metric(s):
    var = s[..., 2] - s[..., 1] ** 2 / s[..., 0]
    return 1 - s[..., 3] / var


def rebuild(kind, dataset, names, st, strata):
    """kind in classification|regression|retrieval|clustering|E20|detection (same metrics as the builders above)."""
    if kind == 'regression' and dataset == 'bbbc013':
        comp = strata
        def metric(s):
            out = []
            for idx in comp:
                t = s[:, idx].sum(1); var = t[:, 2] - t[:, 1] ** 2 / t[:, 0]
                out.append(1 - t[:, 3] / var)
            return np.mean(out, axis=0)
        return names, st, comp, metric, True
    metric = {'classification': _cls_metric, 'regression': _reg_metric,
              'retrieval': lambda s: s[..., 1] / s[..., 0],
              'clustering': lambda s: nmi_from_contingency(s).mean(-1),
              'E20': dice_metric,
              'detection': lambda s: 2 * s[..., 0] / (2 * s[..., 0] + s[..., 1] + s[..., 2])}[kind]
    return names, st, strata, metric
