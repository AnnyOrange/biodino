#!/usr/bin/env python3
"""Addendum H2 joint selection on Dev (≤256 cells, 3 seeds)."""
import json, statistics as st, sys
from pathlib import Path
runs = json.load(open(sys.argv[1]))           # {recipe: [run dirs]}
base = 'G1_I1_IMG'; K = ('dev_macro_ap', 'dev_coverage', 'dev_precision', 'dev_recall')
tab = {}
for rec, rs in runs.items():
    v = [json.load(open(f'{r}/devjoint.json')) for r in rs]
    tab[rec] = {k: st.mean(x[k] for x in v) for k in K} | {k + '_sd': (st.stdev(x[k] for x in v) if len(v) > 1 else 0) for k in K} | {'n': len(v)}
b = tab[base]
elig = [r for r in tab if tab[r]['dev_coverage'] >= b['dev_coverage'] - .005 and tab[r]['dev_precision'] >= b['dev_precision'] - .005]
rank = lambda k: {r: i for i, r in enumerate(sorted(elig, key=lambda r: -tab[r][k]))}
ra, rr = rank('dev_macro_ap'), rank('dev_recall')
order = sorted(elig, key=lambda r: (ra[r] + rr[r], -tab[r]['dev_macro_ap']))
top = order[0] if order else base
winner = top if (top != base and tab[top]['dev_macro_ap'] > b['dev_macro_ap'] and tab[top]['dev_recall'] > b['dev_recall']) else base
json.dump(dict(table=tab, eligible=elig, order=order, top=top, selected=winner, baseline=base), open('recipe_selection_full.json', 'w'), indent=1)
md = ['# Full-condition recipe comparison on Dev (≤256 cells, 3 seeds; thresholds locked on Cal) — Addendum H2', '',
      '| Recipe | Dev macro-AP | Dev coverage | Dev precision | Dev recall | Eligible | Joint order |', '|---|---:|---:|---:|---:|---|---:|']
for r in sorted(tab, key=lambda r: (order.index(r) if r in order else 99)):
    t = tab[r]; tag = ' **(selected)**' if r == winner else (' (round 1)' if r == base else '')
    md.append(f"| {r}{tag} | {t['dev_macro_ap']:.3f} ± {t['dev_macro_ap_sd']:.3f} | {100*t['dev_coverage']:.1f} ± {100*t['dev_coverage_sd']:.1f} | "
              f"{100*t['dev_precision']:.1f} ± {100*t['dev_precision_sd']:.1f} | {100*t['dev_recall']:.1f} ± {100*t['dev_recall_sd']:.1f} | "
              f"{'yes' if r in elig else 'no'} | {order.index(r) + 1 if r in order else '—'} |")
Path('RECIPE_FULL_DEV.md').write_text('\n'.join(md) + '\n'); print('\n'.join(md)); print('SELECTED', winner)
