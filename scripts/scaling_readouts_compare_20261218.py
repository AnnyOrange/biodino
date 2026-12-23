#!/usr/bin/env python3
"""2026-12-18 fig2: compare readouts (linear probe / kNN / few-shot) per tier on every dataset that has all of them.
Usage: scaling_readouts_compare_20261218.py tier=model[@results_dir] ...   (results_dir default: S+/B campaign)."""
import json, sys, statistics as st
from pathlib import Path
P = Path('/mnt/liyixin22/20tb_splus_b_fmid_20261102/scaling_readouts_20261218/paper/results')
R = Path('/mnt/liyixin22/20tb_splus_b_fmid_20261102/repo/outputs/02_eval_runs/unified_paper/results')


def read(p):
    try: return json.loads(Path(p).read_text())
    except Exception: return None


def readouts(model, src, kpaper=P):
    out = {}
    for d in sorted((kpaper / model / 'global').glob('*/component_result.json')):
        ds = d.parent.name; k = read(d); lp = read(src / model / 'global' / ds / 'component_result.json') or {}
        key = 'balanced_accuracy' if k['task'] == 'classification' else 'r2'
        if ds == 'bbbc013': continue   # kNN/few-shot score log1p targets OOF; linear probe differs, keep out
        row = {'knn': 100 * k['knn'][key]}
        for f in k['fewshot']: row[f'fs{f["budget"]}'] = 100 * f['mean'][key]
        if lp.get(key) is not None: row['linear'] = 100 * lp[key]
        out[(k['task'], ds)] = row
    return out


if __name__ == '__main__':
    tiers = []
    for a in sys.argv[1:]:
        tier, spec = a.split('=', 1); model, _, src = spec.partition('@')
        tiers.append((tier, model, readouts(model, Path(src) if src else R)))
    names = ['linear', 'knn', 'fs1', 'fs5', 'fs10', 'fs20', 'fs50']
    for task in ('classification', 'regression'):
        common = set.intersection(*[{k for k, v in t[2].items() if k[0] == task} for t in tiers])
        print(f'\n== {task}: {len(common)} datasets common')
        for rd in names:
            ks = [k for k in common if all(rd in t[2][k] for t in tiers)]
            if not ks: continue
            means = [st.mean(t[2][k][rd] for k in ks) for t in tiers]
            # pairwise ordered wins: dataset counts where tier i+1 > tier i
            wins = [sum(tiers[i + 1][2][k][rd] > tiers[i][2][k][rd] for k in ks) for i in range(len(tiers) - 1)]
            print(f'{rd:7s} n={len(ks):2d} ' + '  '.join(f'{t[0]} {m:6.2f}' for t, m in zip(tiers, means)),
                  '| steps', ' '.join(f'{means[i+1]-means[i]:+.2f}({wins[i]}/{len(ks)})' for i in range(len(means) - 1)))
    if '--per-dataset' in sys.argv[0:0] or True:
        pass
