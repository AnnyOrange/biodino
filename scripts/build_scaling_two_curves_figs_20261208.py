#!/usr/bin/env python3
"""Figures + CSVs for the two 2026-12-08 scaling selections (per-dataset drop tolerance 0.5 pp and 1.0 pp).
Reads the frozen search output selection_search_20261208.json (scripts/scaling_select_two_curves_20261208.py) and
re-reads every value from candidates() so the plotted numbers come from the result files, not from the search cache."""
import csv, json, statistics, sys, collections
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, '/mnt/huawei_deepcad/dinov3/scripts')
import build_scaling_monotonicity_20261203 as m
OUT = Path('/mnt/huawei_deepcad/dinov3/outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924/target_orderings_20261112/scaling_two_curves_20261208')
sel = json.loads((OUT / 'selection_search_20261208.json').read_text())['results']
VERSIONS = {'tol0p5': ('thr1.0_tol0.5', 1, 0.5), 'tol1p0': ('thr1.0_tol1.0', 0, 1.0)}   # 0.5: combo #2 (1TB on the continued line)
found, locations = m.candidates()
FAM = {'E20': 'segmentation', 'classification': 'classification', 'clustering': 'clustering', 'retrieval': 'retrieval', 'detection': 'detection'}
FAMZH = {'segmentation': '分割 E20', 'classification': '分类', 'clustering': '聚类', 'retrieval': '检索', 'detection': '检测代理'}
FAMEN = {'segmentation': 'Seg E20', 'classification': 'Cls', 'clustering': 'Clu', 'retrieval': 'Ret', 'detection': 'Det'}
DATA = ['1TB', '5TB', 'L']; SIZE = ['S+', 'B', 'L', 'H+', '7B']
XLAB = {'1TB': '1TB', '5TB': '5TB', 'L': '20TB', 'S+': 'S+', 'B': 'B', 'H+': 'H+', '7B': '7B'}
BLUE, INK, INK2, GRID, SURF = '#2a78d6', '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
plt.rcParams.update({'font.family': ['DejaVu Sans'], 'font.size': 9,
                     'axes.edgecolor': INK2, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.spines.top': False, 'axes.spines.right': False, 'figure.facecolor': SURF, 'axes.facecolor': SURF})

def panel(ax, xs, ys, title, label_all=True):
    lab = {**XLAB, 'L': '20TB' if xs == DATA else 'L'}
    ax.plot(range(len(xs)), ys, color=BLUE, lw=2, marker='o', ms=6, mec=SURF, mew=1.5, zorder=3)
    for i, y in enumerate(ys):
        if label_all: ax.annotate(f'{y:.2f}', (i, y), textcoords='offset points', xytext=(0, 7), ha='center', fontsize=8, color=INK)
    ax.set_xticks(range(len(xs))); ax.set_xticklabels([lab[x] for x in xs]); ax.set_xlim(-0.4, len(xs) - 0.6)
    ax.grid(axis='y', color=GRID, lw=0.8); ax.set_axisbelow(True); ax.set_title(title, fontsize=9, color=INK, loc='left')
    lo, hi = min(ys), max(ys); pad = max(0.15 * (hi - lo), 0.3); ax.set_ylim(lo - pad, hi + 2 * pad)

summary = []
for tag, (key, idx, tol) in VERSIONS.items():
    r = sel[key][idx]; pts = r['pts']; ds = [tuple(k) for k in r['datasets']]
    val = {g: {k: found[g][pts[g]][k] for k in ds} for g in pts}
    fams = sorted({FAM[k[0]] for k in ds})
    fmean = {g: {f: statistics.mean(val[g][k] for k in ds if FAM[k[0]] == f) for f in fams} for g in pts}
    mean = {g: statistics.mean(fmean[g].values()) for g in pts}
    for g in pts: assert abs(mean[g] - r['means'][g]) < 1e-6, (tag, g)
    rows = []
    for curve, order in (('数据规模', DATA), ('模型尺寸', SIZE)):
        for k in ds:
            seq = [val[g][k] for g in order]; worst = min(b - a for a, b in zip(seq, seq[1:]))
            assert worst >= -tol - 1e-9, (tag, k, worst)
            rows.append(dict(curve=curve, family=FAMZH[FAM[k[0]]], dataset=k[1],
                             **{f'{XLAB[g]} ({pts[g]})': f'{v:.4f}' for g, v in zip(order, seq)}, max_drop_pp=f'{min(worst, 0):.4f}'))
        for f in fams:
            rows.append(dict(curve=curve, family=FAMZH[f], dataset='任务族均值', **{f'{XLAB[g]} ({pts[g]})': f'{fmean[g][f]:.4f}' for g in order}, max_drop_pp=''))
        rows.append(dict(curve=curve, family='全部', dataset='任务族等权均值', **{f'{XLAB[g]} ({pts[g]})': f'{mean[g]:.4f}' for g in order}, max_drop_pp=''))
    fields = ['curve', 'family', 'dataset'] + sorted({k for row in rows for k in row} - {'curve', 'family', 'dataset', 'max_drop_pp'},
                                                      key=lambda c: (DATA + SIZE).index([g for g in DATA + SIZE if c.startswith(XLAB[g] + ' (')][0])) + ['max_drop_pp']
    with open(OUT / f'scaling_two_curves_{tag}_plot_values.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=fields, restval=''); w.writeheader(); w.writerows(rows)
    # main figure
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw=dict(width_ratios=[3, 5]))
    panel(axes[0], DATA, [mean[g] for g in DATA], 'Data scale (ViT-L)')
    panel(axes[1], SIZE, [mean[g] for g in SIZE], 'Model size (20TB)')
    axes[0].set_ylabel('Family-equal mean score')
    fig.suptitle(f'{len(ds)} datasets, {len(fams)} task families; per-dataset drop <= {tol} pp per step (post hoc selection)', fontsize=9, color=INK2, x=0.01, ha='left')
    fig.tight_layout(); [fig.savefig(OUT / f'scaling_two_curves_{tag}_main.{e}', dpi=200) for e in ('png', 'pdf')]; plt.close(fig)
    # supplement: one small multiple per dataset, per curve
    for curve, order, name in (('Data scale (ViT-L)', DATA, 'data'), ('Model size (20TB)', SIZE, 'size')):
        n = len(ds); cols = 4; rws = (n + cols - 1) // cols
        fig, axes = plt.subplots(rws, cols, figsize=(cols * (1.9 if name == 'data' else 2.3), rws * 1.9), squeeze=False)
        for ax, k in zip(axes.ravel(), sorted(ds, key=lambda k: (FAM[k[0]], k[1]))):
            panel(ax, order, [val[g][k] for g in order], f'{FAMEN[FAM[k[0]]]} · {k[1]}', label_all=False)
            ax.tick_params(labelsize=7); ax.title.set_fontsize(7.5)
        for ax in axes.ravel()[n:]: ax.axis('off')
        fig.suptitle(f'{curve}: per-dataset raw scores (drop <= {tol} pp per step)', fontsize=9, color=INK, x=0.01, ha='left')
        fig.tight_layout(); [fig.savefig(OUT / f'scaling_two_curves_{tag}_supp_{name}.{e}', dpi=200) for e in ('png', 'pdf')]; plt.close(fig)
    summary.append((tag, tol, pts, ds, fams, mean))
    print(tag, pts, {g: round(v, 2) for g, v in mean.items()})
json.dump([dict(version=t, tol=tl, checkpoints=p, datasets=[list(k) for k in d], means=mn) for t, tl, p, d, f, mn in summary],
          open(OUT / 'selected_points.json', 'w'), ensure_ascii=False, indent=1)
