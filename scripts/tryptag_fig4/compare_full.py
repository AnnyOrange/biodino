#!/usr/bin/env python3
"""Test results (N = 1,558 genes, ≤256 cells) for every candidate recipe; all four metrics together; winner with 10 seeds."""
import json, os, statistics as st
sel = json.load(open('recipe_selection_full.json'))
def seeds(rec):
    d = 'runs_stats/eval' if rec == 'G1_I1_IMG' else f'runs_full/eval/{rec}'
    return [json.load(open(f'{d}/seed{s}_overall.json')) for s in range(10) if os.path.exists(f'{d}/seed{s}_overall.json')]
def ms(v, sc, d):
    v = [x * sc for x in v]
    return f'{st.mean(v):.{d}f} ± {st.stdev(v):.{d}f}' if len(v) > 1 else f'{v[0]:.{d}f}'
md = ['# Test results per input recipe (N = 1,558 genes, ≤256 cells/construct; post-hoc, Addendum H2)', '',
      f"Selected on Dev: **{sel['selected']}** (round 1 = G1_I1_IMG). Non-selected rows are descriptive only.", '',
      '| Recipe | Seeds | Coverage (%) | Precision (%) | Recall (%) | Node macro-AP |', '|---|---:|---:|---:|---:|---:|']
for rec in sel['table']:
    rs = seeds(rec)
    if not rs:
        continue
    tag = ' **(selected)**' if rec == sel['selected'] else (' (round 1)' if rec == 'G1_I1_IMG' else '')
    md.append(f"| {rec}{tag} | {len(rs)} | {ms([r['coverage'] for r in rs], 100, 1)} | {ms([r['precision'] for r in rs], 100, 1)} | "
              f"{ms([r['recall'] for r in rs], 100, 1)} | {ms([r['node_macro_ap'] for r in rs], 1, 3)} |")
for nm, f in (('Round-1 10-seed ensemble', 'runs_stats/eval/ens10_overall.json'), (f"{sel['selected']} 10-seed ensemble", f"runs_full/eval/{sel['selected']}/ens10_overall.json")):
    if os.path.exists(f):
        e = json.load(open(f)); md.append(f"| {nm} | 10 (ens) | {100*e['coverage']:.1f} | {100*e['precision']:.1f} | {100*e['recall']:.1f} | {e['node_macro_ap']:.3f} |")
b = f"runs_full/eval/{sel['selected']}/seed0_bootstrap.json"
if os.path.exists(b):
    bt = json.load(open(b)); md += ['', 'Selected recipe, seed 0, 95% gene-bootstrap CI: ' + ', '.join(
        f"{k} {v['lo']*(1 if k=='node_macro_ap' else 100):.{3 if k=='node_macro_ap' else 1}f}–{v['hi']*(1 if k=='node_macro_ap' else 100):.{3 if k=='node_macro_ap' else 1}f}"
        for k, v in bt.items() if k in ('coverage', 'precision', 'recall', 'node_macro_ap'))]
print('\n'.join(md))
