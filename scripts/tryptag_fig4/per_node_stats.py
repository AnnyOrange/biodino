#!/usr/bin/env python3
"""Per-localisation statistics over 10 training seeds of the FINAL recipe G4_I3_IMG (Merlin Fig. 3a style) + per-seed overall metrics CSV.

Units: primary Test units (one construct per gene, N = 1,558). For every ontology node:
counts (positive / not-recorded / unknown genes), prevalence, AUROC and AP (10-seed mean, seed s.d., and 95% CI from
2,000 gene-level bootstrap resamples of the 10-seed mean), node-call precision / recall at each seed's Cal-locked
high-precision threshold. Run from the v2 work dir.
"""
import csv, hashlib, json
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

B = 2000
OUT = Path('runs_full/per_node'); OUT.mkdir(parents=True, exist_ok=True)
L = [json.loads(l) for l in open('labels_v2.jsonl')]
on = json.load(open('ontology_nodes.json')); nodes, parent = on['nodes'], on['parent']
RUNS = [f'runs_full/G4_I3_IMG_s{s}' for s in range(10)]      # final recipe G4_I3_IMG, seeds 0-9


def stable(x):
    return int(hashlib.sha256(x.encode()).hexdigest()[:12], 16)


prim = {}
for i, x in enumerate(L):
    if x['split'] == 'test':
        h = stable('primary-unit-' + x['gene'] + x['tag'])
        if x['gene'] not in prim or h < prim[x['gene']][0]:
            prim[x['gene']] = (h, i)
units = np.array(sorted(i for _, i in prim.values()))
Y = np.array([L[i]['y'] for i in units])
X, CALL, TR = [], [], None
for s, r in enumerate(RUNS):
    P = np.load(f'{r}/pred.npz'); pos = {int(i): k for k, i in enumerate(P['ids'])}
    X.append(P['node_prob'][[pos[i] for i in units]])
    rec = json.load(open(f'runs_full/eval/G4_I3_IMG/seed{s}_records.json'))
    hp = np.array([np.inf if rec['node_hp_thresholds'][n] is None else rec['node_hp_thresholds'][n] for n in nodes])
    tr = np.array(json.load(open(f'{r}/run.json'))['trainable']); TR = tr if TR is None else TR & tr
    CALL.append((X[-1] >= hp) & tr)
X = np.stack(X); CALL = np.stack(CALL)          # [10, N, K]


def root(n):
    while parent[n] is not None:
        n = parent[n]
    return n


def depth(n):
    d = 0
    while parent[n] is not None:
        d += 1; n = parent[n]
    return d


fitpos = {}
for j, n in enumerate(nodes):
    g = {}
    for x in L:
        if x['split'] == 'fit':
            g.setdefault(x['gene'], set()).add(x['y'][j])
    fitpos[n] = sum(1 in v for v in g.values())


def metrics(y, xs):
    """mean over seeds of AUROC and AP (nan if not evaluable)."""
    if (y == 1).sum() == 0 or (y == 0).sum() == 0:
        return np.nan, np.nan, [np.nan] * len(xs), [np.nan] * len(xs)
    au = [roc_auc_score(y, x) for x in xs]; ap = [average_precision_score(y, x) for x in xs]
    return float(np.mean(au)), float(np.mean(ap)), au, ap


def node_job(j):
    v = Y[:, j] >= 0; y = Y[v, j]; xs = [X[s, v, j] for s in range(10)]
    au, ap, au_s, ap_s = metrics(y, xs)
    lo_au = hi_au = lo_ap = hi_ap = np.nan
    if TR[j] and not np.isnan(au):
        rng = np.random.default_rng(1000 + j); n = len(y); bau, bap = [], []
        for _ in range(B):
            b = rng.integers(0, n, n)
            if (y[b] == 1).sum() == 0 or (y[b] == 0).sum() == 0:
                continue
            bau.append(np.mean([roc_auc_score(y[b], x[b]) for x in xs])); bap.append(np.mean([average_precision_score(y[b], x[b]) for x in xs]))
        lo_au, hi_au = np.percentile(bau, [2.5, 97.5]); lo_ap, hi_ap = np.percentile(bap, [2.5, 97.5])
    c = CALL[:, v, j]; tp = (c & (y == 1)[None]).sum(1); fp = (c & (y == 0)[None]).sum(1)
    prec = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1), np.nan); rec = tp / max(1, (y == 1).sum())
    return j, dict(au=au, au_lo=lo_au, au_hi=hi_au, au_sd=float(np.nanstd(au_s, ddof=1)) if not np.isnan(au) else np.nan,
                   ap=ap, ap_lo=lo_ap, ap_hi=hi_ap, ap_sd=float(np.nanstd(ap_s, ddof=1)) if not np.isnan(ap) else np.nan,
                   prec=float(np.nanmean(prec)) if np.isfinite(prec).any() else np.nan, rec=float(np.mean(rec)) if TR[j] else np.nan,
                   tp=float(tp.mean()), fp=float(fp.mean()), au_s=au_s, ap_s=ap_s, tp_s=tp.tolist(), fp_s=fp.tolist(), prec_s=prec.tolist(), rec_s=list(rec))


with Pool(32) as pool:
    res = dict(pool.map(node_job, range(len(nodes))))

f = lambda v, d=4: '' if v is None or (isinstance(v, float) and np.isnan(v)) else (f'{v:.{d}f}' if isinstance(v, float) else v)
rows = []
for j, n in enumerate(nodes):
    y = Y[:, j]; npos, nneg, nunk = int((y == 1).sum()), int((y == 0).sum()), int((y < 0).sum()); r = res[j]
    rows.append(dict(localisation=n, parent=parent[n] or '', ontology_level=depth(n), top_compartment=root(n), trainable=bool(TR[j]),
                     fit_positive_genes=fitpos[n], test_positive_genes=npos, test_not_recorded_genes=nneg, test_unknown_genes=nunk,
                     test_prevalence=npos / max(1, npos + nneg),
                     auroc_mean10=r['au'], auroc_ci95_lo=r['au_lo'], auroc_ci95_hi=r['au_hi'], auroc_sd_seeds=r['au_sd'],
                     ap_mean10=r['ap'], ap_ci95_lo=r['ap_lo'], ap_ci95_hi=r['ap_hi'], ap_sd_seeds=r['ap_sd'], ap_chance=npos / max(1, npos + nneg),
                     call_precision_mean10=r['prec'], call_recall_mean10=r['rec'], call_tp_mean10=r['tp'], call_fp_mean10=r['fp']))
rows.sort(key=lambda r: -r['test_positive_genes'])
with open(OUT / 'per_localisation_test.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader()
    for r in rows:
        w.writerow({k: f(v) if isinstance(v, float) else v for k, v in r.items()})
with open(OUT / 'per_localisation_by_seed.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['localisation', 'seed', 'auroc', 'ap', 'call_tp', 'call_fp', 'call_precision', 'call_recall'])
    for j, n in enumerate(nodes):
        r = res[j]
        for s in range(10):
            w.writerow([n, s, f(float(r['au_s'][s])), f(float(r['ap_s'][s])), r['tp_s'][s], r['fp_s'][s], f(float(r['prec_s'][s])), f(float(r['rec_s'][s]))])
# per-seed overall metrics with raw counts
with open(OUT / 'overall_metrics_by_seed.csv', 'w', newline='') as fh:
    w = csv.writer(fh)
    w.writerow(['seed', 'n_test_genes', 'genes_with_suggestion', 'coverage_pct', 'calls_agree', 'calls_not_recorded', 'calls_finer_unjudgeable',
                'reference_positive_nodes', 'precision_pct', 'recall_pct', 'node_macro_ap'])
    for s in range(10):
        c = CALL[s]; tp = int((c & (Y == 1)).sum()); fp = int((c & (Y == 0)).sum()); unk = int((c & (Y < 0)).sum()); pos = int((Y == 1).sum())
        ov = json.load(open(f'runs_full/eval/G4_I3_IMG/seed{s}_overall.json'))
        w.writerow([s, len(units), int(c.any(1).sum()), f(100 * c.any(1).mean(), 2), tp, fp, unk, pos, f(100 * tp / (tp + fp), 2), f(100 * tp / pos, 2), f(ov['node_macro_ap'])])
print('wrote', OUT, 'nodes', len(rows), 'evaluable', sum(1 for r in rows if r['trainable'] and r['test_positive_genes'] >= 1))
