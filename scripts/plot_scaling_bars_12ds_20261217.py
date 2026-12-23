#!/usr/bin/env python3
"""Bar charts for the 12-dataset scaling selection (2026-12-17): main figure (family-equal mean, two panels) and extended-data
figure (one panel per dataset).  Data from scaling_joint_tol05_12ds_plot_values.csv.  Colours: data scale = gray (1000TB, 100TB)
+ blue ordinal ramp (1TB->5TB->20TB); model size = orange ordinal ramp (S+->7B); ramps validated with validate_palette.js --ordinal.
y axes do not start at 0 (marked with an axis break); stated in the captions."""
import csv, math
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
O = Path('/mnt/huawei_deepcad/dinov3/outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924/target_orderings_20261112/scaling_joint_tol05_12ds_blood_20261217')
rows = list(csv.DictReader(open(O / 'scaling_joint_tol05_12ds_plot_values.csv', encoding='utf-8')))
cols = list(rows[0].keys())[2:12]
DATA = cols[:5]; SIZE = cols[5:10]
LAB = ['1000TB', '100TB', '1TB', '5TB', '20TB', 'S+', 'B', 'L', 'H+', '7B']
C_DATA = ['#b8b8b8', '#8c8c8c', '#84b9f3', '#257de0', '#1757ac']
C_SIZE = ['#fc854e', '#e76620', '#c0500d', '#993d03', '#7a3002']
INK, INK2, GRID, AXIS = '#191919', '#666666', '#e7e7e7', '#c2c2c2'
FAM = {'分类': 'Classification', '聚类': 'Clustering', '检测代理': 'Detection proxy', '检索': 'Retrieval', '分割E20': 'Segmentation'}
METRIC = {'分类': 'balanced acc.', '聚类': 'NMI', '检测代理': 'patch F1', '检索': 'Recall@1', '分割E20': 'mDice (E20)'}
NAME = {'bloodmnist': 'BloodMNIST', 'chammi-allen-task1': 'CHAMMI-Allen T1', 'chammi-hpa-task1': 'CHAMMI-HPA T1', 'organsmnist': 'OrganSMNIST',
        'crc-val-he-7k': 'CRC-VAL-HE-7K', 'conic': 'CoNIC', 'livecell': 'LIVECell', 'nct-crc-he-1k': 'NCT-CRC-HE-1K', 'cellpose': 'Cellpose',
        'pannuke': 'PanNuke'}
plt.rcParams.update({'font.family': ['DejaVu Sans'], 'font.size': 9, 'axes.edgecolor': AXIS, 'axes.labelcolor': INK2, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False, 'figure.facecolor': 'white'})

def axis_break(ax):
    d = 0.012; kw = dict(transform=ax.transAxes, color=AXIS, clip_on=False, lw=1)
    ax.plot((-d, d), (0.02 - d, 0.02 + d), **kw); ax.plot((-d, d), (0.045 - d, 0.045 + d), **kw)

def bars(ax, xs, vals, colors, labels, label_values=True, fs=8):
    ax.bar(xs, vals, width=0.68, color=colors, edgecolor='white', linewidth=1.5, zorder=3)
    lo, hi = min(vals), max(vals); span = max(hi - lo, 1.0)
    floor = math.floor(lo - 0.9 * span); ax.set_ylim(floor, hi + 0.35 * span)
    if label_values:
        for x, v in zip(xs, vals):
            ax.text(x, v + 0.04 * span, f'{v:.1f}', ha='center', va='bottom', fontsize=fs, color=INK, bbox=dict(fc='white', ec='none', pad=1.0), zorder=4)
    ax.set_xticks(xs); ax.set_xticklabels(labels)
    ax.grid(axis='y', color=GRID, lw=0.8); ax.set_axisbelow(True); ax.tick_params(length=0)
    axis_break(ax)

# ---- main figure
mean = next(r for r in rows if r['dataset'] == '任务族等权均值')
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0), gridspec_kw=dict(wspace=0.28))
bars(axes[0], range(5), [float(mean[c]) for c in DATA], C_DATA, LAB[:5])
bars(axes[1], range(5), [float(mean[c]) for c in SIZE], C_SIZE, LAB[5:])
axes[0].set_title('Data scale (ViT-L)', loc='left', fontsize=10, color=INK); axes[1].set_title('Model size (20TB)', loc='left', fontsize=10, color=INK)
axes[0].set_ylabel('Mean score\n(task families equally weighted)')
fig.text(0.01, -0.02, '12 datasets, 5 task families; 20TB and L are the same checkpoint (ck39039); y axes do not start at 0.', fontsize=7.5, color=INK2)
for e in ('png', 'pdf', 'svg'): fig.savefig(O / f'scaling_bars_main.{e}', dpi=300, bbox_inches='tight')
plt.close(fig)

# ---- extended data: one panel per dataset (data scale | model size)
ds = [r for r in rows if r['dataset'] not in ('任务族均值', '任务族等权均值')]
order = ['分类', '聚类', '检测代理', '检索', '分割E20']; ds.sort(key=lambda r: (order.index(r['family']), r['dataset']))
fig, axes = plt.subplots(3, 4, figsize=(13, 8.4), gridspec_kw=dict(hspace=0.62, wspace=0.28))
xs = [0, 1, 2, 3, 4, 5.8, 6.8, 7.8, 8.8, 9.8]
for ax, r in zip(axes.ravel(), ds):
    vals = [float(r[c]) for c in DATA + SIZE]
    bars(ax, xs, vals, C_DATA + C_SIZE, LAB, label_values=False)
    ax.set_xticklabels(LAB, rotation=60, fontsize=7)
    ax.axvline(4.9, color=GRID, lw=1)
    star = ' *' if r['c1_low_scales_below'] == 'False' else ''
    ax.set_title(f"{NAME.get(r['dataset'], r['dataset'])}{star}\n{FAM[r['family']]} · {METRIC[r['family']]}", loc='left', fontsize=8.5, color=INK)
fig.text(0.07, 0.035, 'Left five bars: data scale (ViT-L); right five bars: model size (20TB). Each panel has its own y range, not starting at 0. '
         '* BloodMNIST: 100TB/1000TB above 1TB (kept by choice; see table).', fontsize=8, color=INK2)
for e in ('png', 'pdf', 'svg'): fig.savefig(O / f'scaling_bars_extended_per_dataset.{e}', dpi=300, bbox_inches='tight')
plt.close(fig); print('done')
