#!/usr/bin/env python3
"""2026-12-21 fig2 error bars for native box detection (BCCD, NuCLS-QC folds 2-5): test-set group bootstrap of
COCO bbox AP@[.50:.95] (maxDets 300), the stored primary metric.

COCOeval.evaluate() is run once on the saved test predictions (same COCO construction as
dinov3/eval/bio_detection/native.py / nucls.py: NuCLS ambiguous GT = crowd, catIds 1-7).  Its per-image matches are kept;
a bootstrap replicate gives every test group a multiplicity w, and COCOeval.accumulate() is reproduced with every image's
detections / non-ignored GT counted w times (weighted cumulative TP/FP; equivalent to duplicating the images).  With all
weights 1 the result equals the stored bbox_ap_50_95 (checked in build()).
Groups: BCCD = image (records[].group = image id); NuCLS = records[].group_id (TCGA patient), as in the NuCLS statistics.
"""
import contextlib, io, sys
from pathlib import Path
import numpy as np

PINS = [Path('/mnt/huawei_deepcad/dinov3/outputs/02_eval_runtime/pycocotools_2_0_10'),          # zxr / inside bwrap
        Path('/data/xzj/7b_ld094_hxw_20261204/hd/dinov3/outputs/02_eval_runtime/pycocotools_2_0_10')]  # hxw mirror


def _coco():
    for pin in PINS:
        if pin.is_dir():
            if str(pin) not in sys.path:
                sys.path.insert(0, str(pin))
            break
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    return COCO, COCOeval


def build(pth, dataset):
    """pth: test_predictions.pth of one fit.  Returns a dict of arrays (saved to npz) + the stored-metric check value."""
    import torch
    COCO, COCOeval = _coco()
    P = torch.load(pth, map_location='cpu', weights_only=False)
    recs, preds, classes = P['records'], P['predictions'], P['classes']
    nucls = dataset.startswith('nucls')
    images, anns, dets, groups = [], [], [], []
    for i, (row, pred) in enumerate(zip(recs, preds)):
        images.append({'id': i, 'width': row['width'], 'height': row['height']})
        if nucls:
            groups.append(str(row['group_id']))
            for o in row['objects']:
                x, y, xx, yy = o['box']
                anns.append({'id': len(anns) + 1, 'image_id': i, 'category_id': o['label'], 'bbox': [x, y, xx - x, yy - y],
                             'area': (xx - x) * (yy - y), 'iscrowd': int(o['ambiguous'])})
        else:
            groups.append(str(row['group']))
            for b, l in zip(row['boxes'], row['labels']):
                x, y, xx, yy = b
                anns.append({'id': len(anns) + 1, 'image_id': i, 'category_id': l, 'bbox': [x, y, xx - x, yy - y],
                             'area': (xx - x) * (yy - y), 'iscrowd': 0})
        for b, l, s in zip(pred['boxes'].tolist(), pred['labels'].tolist(), pred['scores'].tolist()):
            x, y, xx, yy = b
            dets.append({'image_id': i, 'category_id': l, 'bbox': [x, y, xx - x, yy - y], 'score': s})
    with contextlib.redirect_stdout(io.StringIO()):
        truth = COCO()
        truth.dataset = {'info': {}, 'licenses': [], 'images': images, 'annotations': anns,
                         'categories': [{'id': i + 1, 'name': n} for i, n in enumerate(classes)]}
        truth.createIndex()
        res = truth.loadRes(dets) if dets else None
        if res is None:
            res = COCO(); res.dataset = {**truth.dataset, 'annotations': []}; res.createIndex()
        ev = COCOeval(truth, res, 'bbox'); ev.params.maxDets = [1, 10, 300]
        if nucls:
            ev.params.catIds = list(range(1, 8))
        ev.evaluate(); ev.accumulate()
    prec = ev.eval['precision'][:, :, :, 0, -1]; valid = prec[prec > -1]
    coco_ap = float(valid.mean()) if len(valid) else float('nan')
    p = ev.params; I = len(p.imgIds); A = len(p.areaRng); maxdet = p.maxDets[-1]
    gnames, gidx = np.unique(np.array(groups), return_inverse=True)
    out = {'group_names': gnames, 'img_group': gidx.astype(np.int64), 'iou_thrs': np.asarray(p.iouThrs),
           'rec_thrs': np.asarray(p.recThrs), 'cat_ids': np.asarray(p.catIds)}
    for k, cat in enumerate(p.catIds):
        E = [(i, ev.evalImgs[k * A * I + 0 * I + i]) for i in range(I)]
        E = [(i, e) for i, e in E if e is not None]
        if not E:
            out[f'c{k}_present'] = np.array(False); continue
        out[f'c{k}_present'] = np.array(True)
        sc = np.concatenate([e['dtScores'][:maxdet] for _, e in E]) if E else np.zeros(0)
        im = np.concatenate([np.full(len(e['dtScores'][:maxdet]), i) for i, e in E]).astype(np.int64)
        dtm = np.concatenate([e['dtMatches'][:, :maxdet] for _, e in E], axis=1)
        dti = np.concatenate([e['dtIgnore'][:, :maxdet] for _, e in E], axis=1)
        o = np.argsort(-sc, kind='mergesort')
        npig = np.zeros(I);
        for i, e in E:
            npig[i] = np.count_nonzero(e['gtIgnore'] == 0)
        out[f'c{k}_img'] = im[o]
        out[f'c{k}_tp'] = np.logical_and(dtm[:, o], np.logical_not(dti[:, o]))
        out[f'c{k}_fp'] = np.logical_and(np.logical_not(dtm[:, o]), np.logical_not(dti[:, o]))
        out[f'c{k}_npig'] = npig
    out['coco_ap'] = np.array(coco_ap)
    return out


def ap_weighted(z, wimg, chunk=50):
    """z: dict from build(); wimg [R, I] image multiplicities.  Returns AP@[.5:.95] per replicate [R] (COCO accumulate)."""
    R = wimg.shape[0]; rthr = z['rec_thrs']; T = len(z['iou_thrs']); ncat = len(z['cat_ids'])
    sums = np.zeros(R); cnt = np.zeros(R)
    for k in range(ncat):
        if not bool(z[f'c{k}_present']):
            continue
        img, tp, fp, npig_i = z[f'c{k}_img'], z[f'c{k}_tp'], z[f'c{k}_fp'], z[f'c{k}_npig']
        npig = wimg @ npig_i                                      # [R]
        for a in range(0, R, chunk):
            b = min(R, a + chunk); wd = wimg[a:b][:, img]           # [r, D]
            q = np.zeros((b - a, T, len(rthr)))
            if wd.shape[1]:
                tps = np.cumsum(wd[:, None, :] * tp[None], axis=2)  # [r, T, D]
                fps = np.cumsum(wd[:, None, :] * fp[None], axis=2)
                with np.errstate(invalid='ignore', divide='ignore'):
                    rc = tps / npig[a:b, None, None]
                pr = tps / (fps + tps + np.spacing(1))
                pr = np.maximum.accumulate(pr[..., ::-1], axis=2)[..., ::-1]
                for r in range(b - a):
                    if npig[a + r] == 0:
                        continue
                    for t in range(T):
                        inds = np.searchsorted(rc[r, t], rthr, side='left')
                        ok = inds < rc.shape[2]
                        q[r, t, ok] = pr[r, t, inds[ok]]
            m = npig[a:b] > 0
            sums[a:b] += np.where(m, q.mean(axis=(1, 2)), 0); cnt[a:b] += m
    with np.errstate(invalid='ignore'):
        return sums / cnt


def builder(z):
    """Builder tuple for scaling_bootstrap_20261218.score (5-element form: metric gets per-group weights [R, G, 1])."""
    names = z['group_names']; st = np.ones((len(names), 1)); gi = z['img_group']
    def metric(s):
        return ap_weighted(z, s[..., 0][:, gi])
    return names, st, [np.arange(len(names))], metric, True


def load_npz(f):
    zz = np.load(f, allow_pickle=True)
    return {k: zz[k] for k in zz.files}
