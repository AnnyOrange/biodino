#!/usr/bin/env python3
"""Per-localisation suggestion precision and recall, final recipe G4_I3_IMG, seeds 0-9 (run from the v2 work dir).

Unit = primary Test unit (one construct per gene, N = 1,558). Calls = node probability >= the seed's Cal-locked high-precision
threshold (precision >= 0.9 on Cal) on trainable nodes. Per node and seed:
  precision = calls present in the official record / judgeable calls   (calls on a child of a parent-only annotation, y < 0, are not judgeable)
  recall    = called reference-positive genes / reference-positive genes
Reported: mean over 10 seeds, s.d. across seeds, and a 95% CI from 2,000 gene-level bootstrap resamples of the 10-seed mean.
"""
import csv, hashlib, json
from pathlib import Path
import numpy as np

B = 2000
OUT = Path('runs_full/per_node'); OUT.mkdir(parents=True, exist_ok=True)
L = [json.loads(l) for l in open('labels_v2.jsonl')]
on = json.load(open('ontology_nodes.json')); nodes, parent = on['nodes'], on['parent']
RUNS = [f'runs_full/G4_I3_IMG_s{s}' for s in range(10)]


def stable(x): return int(hashlib.sha256(x.encode()).hexdigest()[:12], 16)


prim = {}
for i, x in enumerate(L):
    if x['split'] == 'test':
        h = stable('primary-unit-' + x['gene'] + x['tag'])
        if x['gene'] not in prim or h < prim[x['gene']][0]:
            prim[x['gene']] = (h, i)
units = np.array(sorted(i for _, i in prim.values())); N = len(units); K = len(nodes)
Y = np.array([L[i]['y'] for i in units])
CALL = []
for s, r in enumerate(RUNS):
    P = np.load(f'{r}/pred.npz'); pos = {int(i): k for k, i in enumerate(P['ids'])}
    X = P['node_prob'][[pos[i] for i in units]]
    rec = json.load(open(f'runs_full/eval/G4_I3_IMG/seed{s}_records.json'))
    hp = np.array([np.inf if rec['node_hp_thresholds'][n] is None else rec['node_hp_thresholds'][n] for n in nodes])
    tr = np.array(json.load(open(f'{r}/run.json'))['trainable'])
    CALL.append((X >= hp) & tr)
CALL = np.stack(CALL)                                           # [10, N, K]
TP = (CALL & (Y == 1)[None]).astype(np.float32); FP = (CALL & (Y == 0)[None]).astype(np.float32); UNJ = (CALL & (Y < 0)[None])
POS = (Y == 1).astype(np.float32)                                # [N, K]
rng = np.random.default_rng(0)
W = rng.multinomial(N, np.ones(N) / N, size=B).astype(np.float32)   # [B, N] gene resampling weights


def root(n):
    while parent[n] is not None: n = parent[n]
    return n


def depth(n):
    d = 0
    while parent[n] is not None: d += 1; n = parent[n]
    return d


rows = []
for j, n in enumerate(nodes):
    tp, fp = TP[:, :, j], FP[:, :, j]                           # [10, N]
    ntp, nfp = tp.sum(1), fp.sum(1)
    prec_s = np.where(ntp + nfp > 0, ntp / np.maximum(ntp + nfp, 1), np.nan)
    npos = POS[:, j].sum()
    rec_s = ntp / npos if npos else np.full(10, np.nan)
    btp, bfp = W @ tp.T, W @ fp.T                                # [B, 10]
    bprec = np.where(btp + bfp > 0, btp / np.maximum(btp + bfp, 1), np.nan)
    bpos = W @ POS[:, j]
    brec = (btp / np.maximum(bpos, 1)[:, None]) if npos else np.full((B, 10), np.nan)
    with np.errstate(all='ignore'):
        pm, bpm = np.nanmean(prec_s), np.nanmean(bprec, 1)
        rm, brm = np.nanmean(rec_s), np.nanmean(brec, 1)
    ci = lambda v: (np.nanpercentile(v, 2.5), np.nanpercentile(v, 97.5)) if np.isfinite(v).sum() > B * 0.5 else (np.nan, np.nan)
    pl, ph = ci(bpm); rl, rh = ci(brm)
    rows.append(dict(localisation=n, parent=parent[n] or '', ontology_level=depth(n), top_compartment=root(n),
                     test_positive_genes=int(npos), calls_judgeable_per_seed=float((ntp + nfp).mean()), calls_correct_per_seed=float(ntp.mean()),
                     calls_finer_than_record_per_seed=float(UNJ[:, :, j].sum(1).mean()),
                     precision_mean10=pm, precision_ci95_lo=pl, precision_ci95_hi=ph, precision_sd_seeds=float(np.nanstd(prec_s, ddof=1)) if np.isfinite(prec_s).sum() > 1 else np.nan,
                     recall_mean10=rm, recall_ci95_lo=rl, recall_ci95_hi=rh, recall_sd_seeds=float(np.nanstd(rec_s, ddof=1)) if np.isfinite(rec_s).sum() > 1 else np.nan))
rows.sort(key=lambda r: -r['test_positive_genes'])
f = lambda v: '' if isinstance(v, float) and np.isnan(v) else (f'{v:.4f}' if isinstance(v, float) else v)
with open(OUT / 'per_localisation_precision_recall.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader()
    for r in rows: w.writerow({k: f(v) for k, v in r.items()})
print('wrote', OUT / 'per_localisation_precision_recall.csv', len(rows), 'nodes')
