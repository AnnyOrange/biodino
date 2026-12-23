#!/usr/bin/env python3
"""Extended Data for Fig. 2d/e: one panel per selected dataset (12), same style as fig2d/e:
Arial 7 pt, black axes with outward ticks, own y range per panel (axis break; bars do not start at 0).
Width 180 mm (4 x 45 mm). SVG hand-written (rect/line/text only) for PowerPoint shape conversion; PDF/PNG via matplotlib."""
import csv
import sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
from fig2_scaling_palettes_20261217 import PALETTES, dark
OPT = '3'   # user 2026-12-17: option 3 (fig3 style, teal / rose)
PAL = PALETTES[OPT]; EDGE = PAL['edge']
def strk(c): return f'stroke="{dark(c)}" stroke-width="0.6"' if EDGE else 'stroke="none"'
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.ticker import MaxNLocator
SRC = Path('/mnt/huawei_deepcad/dinov3/outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924/target_orderings_20261112/'
           'scaling_joint_tol05_12ds_blood_20261217/scaling_joint_tol05_12ds_plot_values.csv')
OUT = Path('/mnt/huawei_deepcad/dinov3/plot/fig2/scaling_12ds_20261217')
fm.fontManager.addfont('/home/lxy/.local/share/fonts/fig3-arial/Arial.TTF')
plt.rcParams.update({'font.family': 'Arial', 'font.size': 7, 'pdf.fonttype': 42})

rows = list(csv.DictReader(open(SRC, encoding='utf-8')))
cols = list(rows[0].keys())[2:12]
LAB = ['1000TB', '100TB', '1TB', '5TB', '20TB', 'S+', 'B', 'L', 'H+', '7B']
COL = PAL['data'] + PAL['model']
FAM = {'分类': 'Classification', '聚类': 'Clustering', '检测代理': 'Detection', '检索': 'Retrieval', '分割E20': 'Segmentation'}
METRIC = {'分类': 'Balanced accuracy', '聚类': 'NMI', '检测代理': 'Patch F1', '检索': 'Recall@1', '分割E20': 'mDice'}
NAME = {'bloodmnist': 'BloodMNIST', 'chammi-allen-task1': 'CHAMMI-Allen T1', 'chammi-hpa-task1': 'CHAMMI-HPA T1',
        'organsmnist': 'OrganSMNIST', 'crc-val-he-7k': 'CRC-VAL-HE-7K', 'conic': 'CoNIC', 'livecell': 'LIVECell',
        'nct-crc-he-1k': 'NCT-CRC-HE-1K', 'cellpose': 'Cellpose', 'pannuke': 'PanNuke'}
ORDER = ['分类', '聚类', '检测代理', '检索', '分割E20']
ds = sorted((r for r in rows if r['dataset'] not in ('任务族均值', '任务族等权均值')),
            key=lambda r: (ORDER.index(r['family']), r['dataset']))

MM = 72 / 25.4
NC, NR = 4, 3
W, H = 45 * MM, 48 * MM                       # one panel (pt)
X0, X1, Y0, Y1 = 31.0, W - 4.0, 24.0, H - 32.0  # plot area within a panel
LW, TICK, FS, BARW, INK = 0.6, 2.5, 7.0, 0.68, '#000000'
XPOS = [0, 1, 2, 3, 4, 5.7, 6.7, 7.7, 8.7, 9.7]; XSPAN = (-0.6, 10.3)

def scale(vals):
    lo, hi = min(vals), max(vals); span = max(hi - lo, 0.5)
    t = [v for v in MaxNLocator(nbins=4, steps=[1, 2, 5, 10]).tick_values(lo - 0.2 * span, hi)]
    step = t[1] - t[0]
    t = [v for v in t if v <= lo - 0.1 * span + 1e-9][-1:] + [v for v in t if v > lo - 0.1 * span + 1e-9]
    while t[-1] < hi: t.append(t[-1] + step)
    return t[0] - step / 2, t[-1], t, step

def fmt(v, step): return f'{v:.0f}' if step >= 1 else f'{v:.1f}'

def panel_svg(r, ox, oy):
    vals = [float(r[c]) for c in cols]; ymin, ymax, ticks, step = scale(vals)
    X = lambda x: ox + X0 + (x - XSPAN[0]) / (XSPAN[1] - XSPAN[0]) * (X1 - X0)
    Y = lambda v: oy + Y1 - (v - ymin) / (ymax - ymin) * (Y1 - Y0)
    bw = BARW * (X1 - X0) / (XSPAN[1] - XSPAN[0]); e = []
    for x, v, c in zip(XPOS, vals, COL):
        e.append(f'<rect x="{X(x)-bw/2:.3f}" y="{Y(v):.3f}" width="{bw:.3f}" height="{Y(ymin)-Y(v):.3f}" fill="{c}" {strk(c)}/>')
    e.append(f'<line x1="{ox+X0:.3f}" y1="{oy+Y1:.3f}" x2="{ox+X1:.3f}" y2="{oy+Y1:.3f}" stroke="{INK}" stroke-width="{LW}"/>')
    e.append(f'<line x1="{ox+X0:.3f}" y1="{oy+Y0:.3f}" x2="{ox+X0:.3f}" y2="{oy+Y1:.3f}" stroke="{INK}" stroke-width="{LW}"/>')
    for t in ticks:
        y = Y(t)
        e.append(f'<line x1="{ox+X0-TICK:.3f}" y1="{y:.3f}" x2="{ox+X0:.3f}" y2="{y:.3f}" stroke="{INK}" stroke-width="{LW}"/>')
        e.append(f'<text x="{ox+X0-TICK-1.5:.3f}" y="{y+2.5:.3f}" font-family="Arial" font-size="{FS}" fill="{INK}" text-anchor="end">{fmt(t, step)}</text>')
    yb = Y(ticks[0] - step / 4)
    for o in (-1.0, 1.0):
        e.append(f'<line x1="{ox+X0-2:.3f}" y1="{yb+o+1.2:.3f}" x2="{ox+X0+2:.3f}" y2="{yb+o-1.2:.3f}" stroke="{INK}" stroke-width="{LW}"/>')
    for x, lab in zip(XPOS, LAB):
        tx, ty = X(x) + 2.4, oy + Y1 + 3.0
        e.append(f'<text x="{tx:.3f}" y="{ty:.3f}" font-family="Arial" font-size="{FS}" fill="{INK}" text-anchor="end" transform="rotate(-90 {tx:.3f} {ty:.3f})">{lab}</text>')
    e.append(f'<text x="{ox+X0:.3f}" y="{oy+9:.3f}" font-family="Arial" font-size="{FS}" fill="{INK}">{NAME[r["dataset"]]}</text>')
    e.append(f'<text x="{ox+X0:.3f}" y="{oy+17.5:.3f}" font-family="Arial" font-size="{FS}" fill="#555555">{FAM[r["family"]]}</text>')
    yc = oy + (Y0 + Y1) / 2
    e.append(f'<text x="{ox+7:.3f}" y="{yc:.3f}" font-family="Arial" font-size="{FS}" fill="{INK}" text-anchor="middle" transform="rotate(-90 {ox+7:.3f} {yc:.3f})">{METRIC[r["family"]]}</text>')
    return e

def panel_mpl(fig, r, ox, oy, FW, FH):
    vals = [float(r[c]) for c in cols]; ymin, ymax, ticks, step = scale(vals)
    ax = fig.add_axes([(ox + X0) / FW, 1 - (oy + Y1) / FH, (X1 - X0) / FW, (Y1 - Y0) / FH])
    ax.bar(XPOS, [v - ymin for v in vals], bottom=ymin, width=BARW, color=COL, edgecolor=[dark(c) for c in COL] if EDGE else 'none', linewidth=0.6 if EDGE else 0)
    ax.set_xlim(*XSPAN); ax.set_ylim(ymin, ymax); ax.set_yticks(ticks)
    ax.set_yticklabels([fmt(t, step) for t in ticks])
    for s in ('top', 'right'): ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'): ax.spines[s].set_linewidth(LW); ax.spines[s].set_color(INK)
    ax.tick_params(axis='y', direction='out', length=TICK, width=LW, colors=INK, pad=1.5, labelsize=FS)
    ax.tick_params(axis='x', length=0, pad=2.0, labelsize=FS, colors=INK)
    ax.set_xticks(XPOS); ax.set_xticklabels(LAB, rotation=90)
    d = (ymax - ymin) / (Y1 - Y0); yb = ticks[0] - step / 4; w = 2 / (X1 - X0)
    for o in (-1.0, 1.0):
        ax.plot([-w, w], [yb - (o + 1.2) * d, yb - (o - 1.2) * d], transform=ax.get_yaxis_transform(), color=INK, lw=LW, clip_on=False)
    fig.text((ox + X0) / FW, 1 - (oy + 9) / FH, NAME[r['dataset']], fontsize=FS, va='baseline')
    fig.text((ox + X0) / FW, 1 - (oy + 17.5) / FH, FAM[r['family']], fontsize=FS, color='#555555', va='baseline')
    fig.text((ox + 7) / FW, 1 - (oy + (Y0 + Y1) / 2) / FH, METRIC[r['family']], rotation=90, ha='center', va='center', fontsize=FS)

FW, FH = W * NC, H * NR
body = []
for i, r in enumerate(ds): body += panel_svg(r, (i % NC) * W, (i // NC) * H)
(OUT / 'fig2_ext_scaling_per_dataset.svg').write_text(
    f'<?xml version="1.0" encoding="UTF-8"?>\n<svg xmlns="http://www.w3.org/2000/svg" version="1.1" width="{FW/MM:.2f}mm" '
    f'height="{FH/MM:.2f}mm" viewBox="0 0 {FW:.3f} {FH:.3f}">\n<rect x="0" y="0" width="{FW:.3f}" height="{FH:.3f}" fill="#ffffff" stroke="none"/>\n'
    + '\n'.join(body) + '\n</svg>\n')
fig = plt.figure(figsize=(FW / 72, FH / 72))
for i, r in enumerate(ds): panel_mpl(fig, r, (i % NC) * W, (i // NC) * H, FW, FH)
for ext in ('pdf', 'png'): fig.savefig(OUT / f'fig2_ext_scaling_per_dataset.{ext}', dpi=600)
print('ok')
