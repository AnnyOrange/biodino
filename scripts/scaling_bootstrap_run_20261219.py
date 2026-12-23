#!/usr/bin/env python3
"""2026-12-19 fig2 bootstrap driver.

build  --model-dir D --cells E20:cellpose,classification:chammi-allen-task2,... --out STATS
       reads the per-sample test outputs of one checkpoint (scaling_bootstrap_loaders_20261218) and saves the bootstrap
       sufficient statistics (per test group) to STATS/<model>/<kind>__<ds>[__k].npz; run on whichever host has the files
       (zxr NFS, or hxw for hxw-evaluated checkpoints; the stats are tiny and are rsynced back).
       Clustering uses the 5 stored seeds (seed0-4/cluster_predictions.npz) when present, else clustering5 assignments.
score  --picks picks.json --stats STATS --out OUT
       picks.json: {"cells": [...], "tiers": {"1000TB": "<model>", ...}, "selected": {"<tier>": {"<cell>": value}}}
       Paired test-set group bootstrap (1000 reps, same weights for every tier on a dataset, datasets independent);
       dataset score -> family mean -> family-equal mean; SD over replicates is the error bar.  Point estimates must
       equal the values used by the selection (|diff| < 1e-6 pp) unless --allow-diff."""
import argparse, glob, json, os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, '/mnt/huawei_deepcad/dinov3/scripts')
import scaling_bootstrap_20261218 as bs
import scaling_bootstrap_loaders_20261218 as L
import scaling_bootstrap_native_det_20261221 as ND

FAM = {'E20': 'segmentation', 'classification': 'classification', 'regression': 'regression', 'retrieval': 'retrieval',
       'clustering': 'clustering', 'detection': 'detection', 'native_det': os.environ.get('NATIVE_FAMILY', 'native_det')}
ALIAS = {'nati': 'native_det', 'clas': 'classification', 'retr': 'retrieval', 'dete': 'detection', 'clus': 'clustering', 'regr': 'regression'}


def parse(cell):
    k, ds = cell.split(':', 1)
    return ALIAS.get(k, k), ds


def clustering_any(d, ds):
    base = Path(d) / 'retrieval_clustering' / ds
    seeds = [base / f'seed{s}' / 'cluster_predictions.npz' for s in range(5)]
    if all(p.exists() for p in seeds):
        zs = [np.load(p, allow_pickle=True) for p in seeds]
        ids = zs[0]['sample_id']
        for z in zs[1:]:
            assert np.array_equal(z['sample_id'], ids) and np.array_equal(z['labels'], zs[0]['labels'])
        o = np.argsort(ids.astype(str), kind='stable')
        return bs.clustering(zs[0]['labels'][o], [z['cluster'][o] for z in zs], zs[0]['group_id'][o])
    return L.clustering(d, ds, five=True)


def build(a):
    d = Path(a.model_dir); out = Path(a.out) / d.name; out.mkdir(parents=True, exist_ok=True)
    for cell in a.cells.split(','):
        kind, ds = parse(cell)
        if kind == 'native_det':   # one npz per test set (BCCD fixed split; NuCLS folds 2-5, averaged like PanNuke)
            subs = ['native_box/%s/seed0' % ds] if ds != 'nucls_qc' else ['nucls_qc/fold%d/seed0' % f for f in (2, 3, 4, 5)]
            for i, sub in enumerate(subs):
                z = ND.build(str(d / sub / 'test_predictions.pth'), ds)
                stored = json.loads((d / sub / 'component_result.json').read_text())['metrics']['bbox_ap_50_95']
                p = float(ND.ap_weighted(z, np.ones((1, len(z['img_group']))))[0])
                assert abs(p - stored) < 1e-9, (d.name, sub, p, stored)
                np.savez_compressed(out / f'{kind}__{ds}__{i}.npz', point=p, **z)
                print(d.name, kind, ds, i, round(100 * p, 4), flush=True)
            continue
        if kind == 'clustering': bl = [clustering_any(d, ds)]
        elif kind == 'E20': bl = L.segmentation(d, ds)
        else: bl = [L.LOADERS[kind](d, ds)]
        for i, b in enumerate(bl):
            strata = np.empty(len(b[2]), dtype=object); strata[:] = list(b[2])
            p = bs.score([bs.rebuild(kind, ds, b[0], b[1], b[2])], ('point', kind, ds, i), reps=1)[0][0]
            np.savez_compressed(out / f'{kind}__{ds}__{i}.npz', names=b[0], st=b[1], strata=strata, point=p)
            print(d.name, kind, ds, i, round(100 * p, 4), flush=True)


def load_stats(stats, model, kind, ds):
    fs = sorted(glob.glob(str(Path(stats) / model / f'{kind}__{ds}__*.npz')))
    assert fs, (model, kind, ds)
    out = []
    if kind == 'native_det':
        return [ND.builder(ND.load_npz(f)) for f in fs]
    for f in fs:
        z = np.load(f, allow_pickle=True)
        out.append(bs.rebuild(kind, ds, z['names'], z['st'], list(z['strata'])))
    return out


def score(a):
    P = json.loads(Path(a.picks).read_text())
    tiers = list(P['tiers']); cells = P['cells']
    rows, fam_draws = [], {}
    for cell in cells:
        kind, ds = parse(cell)
        per_tier = [load_stats(a.stats, P['tiers'][t], kind, ds) for t in tiers]
        nf = len(per_tier[0]); assert all(len(x) == nf for x in per_tier)
        pts, drs = [], []
        for f in range(nf):   # PanNuke: 3 folds scored separately and averaged (as stored)
            p, d = bs.score([x[f] for x in per_tier], (kind, ds, f), reps=bs.REPS)
            pts.append(p); drs.append(d)
        pts, drs = 100 * np.mean(pts, 0), 100 * np.mean(drs, 0)
        for i, t in enumerate(tiers):
            sel = P.get('selected', {}).get(t, {}).get(cell)
            diff = None if sel is None else float(pts[i] - sel)
            if diff is not None and abs(diff) > 1e-6 and not a.allow_diff:
                raise SystemExit(f'{cell} {t}: bootstrap point {pts[i]:.6f} != selection value {sel:.6f}')
            rows.append({'cell': cell, 'family': FAM[kind], 'tier': t, 'model': P['tiers'][t], 'value': float(pts[i]),
                         'sd': float(drs[:, i].std(ddof=1)), 'selection_value': sel, 'diff': diff})
        fam_draws.setdefault(FAM[kind], []).append((pts, drs))
    fams = sorted(fam_draws)
    fp = {f: np.mean([x[0] for x in fam_draws[f]], 0) for f in fams}
    fd = {f: np.mean([x[1] for x in fam_draws[f]], 0) for f in fams}
    mean_p = np.mean([fp[f] for f in fams], 0); mean_d = np.mean([fd[f] for f in fams], 0)
    summary = []
    for i, t in enumerate(tiers):
        r = {'tier': t, 'model': P['tiers'][t], 'mean': float(mean_p[i]), 'sd': float(mean_d[:, i].std(ddof=1)),
             'ci95': [float(np.percentile(mean_d[:, i], 2.5)), float(np.percentile(mean_d[:, i], 97.5))]}
        for f in fams:
            r[f] = float(fp[f][i]); r[f + '_sd'] = float(fd[f][:, i].std(ddof=1))
        summary.append(r)
    # paired step differences (same bootstrap weights): fraction of replicates where the step is positive
    steps = []
    for chain in P.get('chains', []):
        for x, y in zip(chain, chain[1:]):
            i, j = tiers.index(x), tiers.index(y); dd = mean_d[:, j] - mean_d[:, i]
            steps.append({'from': x, 'to': y, 'diff': float(mean_p[j] - mean_p[i]), 'sd': float(dd.std(ddof=1)),
                          'p_positive': float((dd > 0).mean())})
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / 'bootstrap_summary.json').write_text(json.dumps({'reps': bs.REPS, 'seed': bs.SEED, 'families': fams,
                                                            'tiers': summary, 'steps': steps, 'cells': rows}, indent=1))
    import csv
    with open(out / 'bootstrap_cells.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for r in summary: print(f"{r['tier']:7s} {r['mean']:.2f} ± {r['sd']:.2f}  {r['model']}")
    for s in steps: print(f"  {s['from']}->{s['to']}: {s['diff']:+.2f} ± {s['sd']:.2f}  P(>0)={s['p_positive']:.3f}")


ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest='cmd', required=True)
b = sub.add_parser('build'); b.add_argument('--model-dir', required=True); b.add_argument('--cells', required=True); b.add_argument('--out', required=True)
s = sub.add_parser('score'); s.add_argument('--picks', required=True); s.add_argument('--stats', required=True); s.add_argument('--out', required=True); s.add_argument('--allow-diff', action='store_true')
a = ap.parse_args()
build(a) if a.cmd == 'build' else score(a)
