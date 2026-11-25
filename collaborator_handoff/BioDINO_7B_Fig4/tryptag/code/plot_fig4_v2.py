#!/usr/bin/env python3
"""Fig.4 v2 panels from final records.json files (main run + budget runs)."""
from __future__ import annotations
import argparse, glob, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

INK = '#222222'; MUTED = '#8a8a8a'; C1 = '#2b6cb0'; C2 = '#d97706'; C3 = '#2f855a'; C4 = '#9b2c2c'
plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': INK, 'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK,
                     'pdf.fonttype': 42, 'svg.fonttype': 'none'})


def panel_nodes(ax, rec, parent):
    rows = [r for r in rec['nodes_test'] if r['ap'] is not None and r['pos'] >= 3]
    def root(n):
        while parent[n] is not None:
            n = parent[n]
        return n
    def depth(n):
        d = 0
        while parent[n] is not None:
            d += 1; n = parent[n]
        return d
    roots = ['nucleus', 'cytoplasm', 'mitochondrion', 'flagellum', 'flagellar pocket', 'cell cortex']
    rows.sort(key=lambda r: (roots.index(root(r['node'])), depth(r['node']), -r['pos']))
    y = np.arange(len(rows))[::-1]
    cols = [C1 if depth(r['node']) == 0 else (C2 if depth(r['node']) == 1 else C3) for r in rows]
    ax.scatter([r['ap'] for r in rows], y, c=cols, s=14, zorder=3)
    ax.scatter([r['prevalence'] for r in rows], y, marker='|', c=MUTED, s=30, zorder=2)
    for yy, r in zip(y, rows):
        ax.plot([r['prevalence'], r['ap']], [yy, yy], color='#d0d0d0', lw=.8, zorder=1)
    ax.set_yticks(y); ax.set_yticklabels(['  ' * depth(r['node']) + f"{r['node']} ({r['pos']})" for r in rows], fontsize=5.5)
    ax.set_xlim(0, 1); ax.set_xlabel('Average precision (Test genes)')
    ax.set_ylabel('ontology node (n Test-positive constructs)', fontsize=6)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker='o', ls='', color=C1, label='level 0'),
                       Line2D([], [], marker='o', ls='', color=C2, label='level 1'),
                       Line2D([], [], marker='o', ls='', color=C3, label='level ≥2'),
                       Line2D([], [], marker='|', ls='', color=MUTED, label='prevalence (chance AP)')],
              fontsize=5.5, frameon=False, loc='lower right')
    ax.set_title('b  Node-level localisation readout', loc='left', fontsize=8, fontweight='bold')


def panel_curve(ax, rec):
    names = {'rec_loc': ('locations only', C3), 'rec_lw': ('locations + weak/<10% (primary)', C1),
             'rec_full': ('all qualifiers', C2)}
    for lvl in ('rec_loc', 'rec_lw', 'rec_full'):
        cu = rec['levels'][lvl]['test_curve']
        ax.plot(np.array(cu['coverage']) * 100, np.array(cu['acceptance']) * 100, color=names[lvl][1],
                lw=1.6 if lvl == 'rec_lw' else 1.0, label=names[lvl][0])
    t = rec['levels']['rec_lw']['test']
    if t['M']:
        lo, hi = t['acceptance_ci95']
        ax.errorbar([t['coverage'] * 100], [t['acceptance'] * 100], yerr=[[t['acceptance'] * 100 - lo * 100], [hi * 100 - t['acceptance'] * 100]],
                    fmt='o', color=INK, ms=4, capsize=2, zorder=5)
        ax.annotate(f"Cal-locked point\n{t['C']}/{t['M']} = {t['acceptance']*100:.1f}% accepted\ncoverage {t['coverage']*100:.1f}%",
                    (t['coverage'] * 100, t['acceptance'] * 100), xytext=(8, -32), textcoords='offset points', fontsize=6)
    ax.axhline(90, color=MUTED, lw=.6, ls='--')
    ax.set_xlabel('Coverage: records delivered as Complete (%)'); ax.set_ylabel('Whole-record acceptance (%)')
    ax.set_ylim(40, 101); ax.set_xlim(0, 100); ax.legend(fontsize=6, frameon=False, loc='lower left')
    ax.set_title('c  Complete-record acceptance vs coverage', loc='left', fontsize=8, fontweight='bold')


def panel_budget(axs, budget):
    # budget: {pct: [records.json dicts]}
    pcts = sorted(budget)
    metrics = [('test_macro_ap_quant', None, 'Node macro-AP'),
               ('acceptance', 'rec_lw', 'Acceptance (%)'), ('coverage', 'rec_lw', 'Coverage (%)'),
               ('correct_completion', 'rec_lw', 'Correct completion (%)')]
    for ax, (key, lvl, lab) in zip(axs, metrics):
        mu, sd = [], []
        for p in pcts:
            vals = []
            for r in budget[p]:
                v = r[key] if lvl is None else r['levels'][lvl]['test'][key]
                if v is not None:
                    vals.append(v * (1 if lvl is None else 100))
            mu.append(np.mean(vals) if vals else np.nan); sd.append(np.std(vals, ddof=1) if len(vals) > 1 else 0)
            ax.scatter([p] * len(vals), vals, s=5, color=MUTED, alpha=.6, zorder=2)
        ax.errorbar(pcts, mu, yerr=sd, color=C1, marker='o', ms=3, capsize=2, lw=1.2, zorder=3)
        if key == 'acceptance':
            ks = ', '.join(f"{p}%: {sum(1 for r in budget[p] if r['levels']['rec_lw']['test']['M'])}/{len(budget[p])}" for p in pcts)
            ax.set_title(f'draws with ≥1 Complete record\n{ks}', fontsize=5, color=MUTED)
        ax.set_xscale('log'); ax.set_xticks(pcts); ax.set_xticklabels([f'{p}%' for p in pcts])
        ax.set_xlabel('Fit genes annotated'); ax.set_ylabel(lab)
    axs[0].set_title('e  Annotation budget', loc='left', fontsize=8, fontweight='bold')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--main', required=True)
    p.add_argument('--budget-glob', default='')
    p.add_argument('--nodes', required=True)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    rec = json.load(open(a.main)); parent = json.load(open(a.nodes))['parent']
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(7.2, 7.6))
    gs = fig.add_gridspec(3, 4, height_ratios=[1.6, 1, .9], hspace=.55, wspace=1.1)
    panel_nodes(fig.add_subplot(gs[0:2, 0:2]), rec, parent)
    panel_curve(fig.add_subplot(gs[0, 2:4]), rec)
    ax = fig.add_subplot(gs[1, 2:4]); ax.axis('off')
    lw = rec['levels']['rec_lw']
    t = lw['test']; pa = lw['partial']
    txt = (f"Test genes (1 construct/gene): N = {t['N']}\n"
           f"Complete delivered: M = {t['M']}  ({t['coverage']*100:.1f}%)\n"
           f"Complete accepted: C = {t['C']}  ({t['acceptance']*100:.1f}%; one-sided 95% LB {t['acceptance_lower95']*100:.1f}%)\n"
           f"Correct completion C/N = {t['correct_completion']*100:.1f}%\n"
           f"Not complete: {pa['constructs_not_complete']} → Partial {pa['constructs_with_partial']} "
           f"(node-call precision {pa['precision']*100:.1f}%, recall {pa.get('recall', float('nan'))*100:.1f}%), Review {pa['review_only']}")
    ax.text(0, .95, txt, va='top', fontsize=6.5, family='DejaVu Sans')
    ax.set_title('Delivery outcome at the Cal-locked threshold', loc='left', fontsize=7)
    if a.budget_glob:
        budget = {}
        for f in glob.glob(a.budget_glob):
            r = json.load(open(f)); pct = int(r.get('budget_pct', 100))
            budget.setdefault(pct, []).append(r)
        budget.setdefault(100, []).append(rec)
        axs = [fig.add_subplot(gs[2, i]) for i in range(4)]
        panel_budget(axs, budget)
    for ext in ('png', 'pdf', 'svg'):
        fig.savefig(out / f'fig4_v2.{ext}', dpi=300, bbox_inches='tight')
    print('saved', out)


if __name__ == '__main__':
    main()
