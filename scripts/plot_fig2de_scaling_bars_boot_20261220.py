#!/usr/bin/env python3
"""2026-12-20 version with error bars: Fig. 2d/2e = family-equal mean over the 6 selected datasets (in-house 7B, linear probe),
error bar = SD of 1000 paired test-set group-bootstrap replicates (scripts/scaling_bootstrap_run_20261219.py, same as fig3).
Nature style: Arial 7 pt, black axes with outward ticks, shared y range for d and e.
Size of each panel = the d/e slot in plot/fig2/fig2.png at 180 mm figure width (30 x 38 mm); plot area aligned with panel f.
SVG is written by hand (plain rect/line/text, no clip paths, text kept as text) so PowerPoint can convert it to shapes;
PDF/PNG are drawn by matplotlib from the same geometry."""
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
SRC = Path('/mnt/huawei_deepcad/dinov3/plot/fig2/bootstrap_20261220/bootstrap_summary.json')
OUT = Path('/mnt/huawei_deepcad/dinov3/plot/fig2/scaling_6ds_bootstrap_20261220'); OUT.mkdir(parents=True, exist_ok=True)
import json
for f in ('/home/lxy/.local/share/fonts/fig3-arial/Arial.TTF',): fm.fontManager.addfont(f)
plt.rcParams.update({'font.family': 'Arial', 'font.size': 7, 'pdf.fonttype': 42, 'svg.fonttype': 'none'})

T = {r['tier']: r for r in json.loads(SRC.read_text())['tiers']}
DT, MT = ['1000TB', '100TB', '1TB', '5TB', 'L'], ['S+', 'B', 'L', 'H+', '7B']
PANELS = {
    'd': dict(title='Data scale', labels=['1000TB', '100TB', '1TB', '5TB', '20TB'], rot=45,
              colors=PAL['data'], vals=[T[t]['mean'] for t in DT], sds=[T[t]['sd'] for t in DT]),
    'e': dict(title='Model scale', ylabel=False, labels=['S+', 'B', 'L', 'H+', '7B'], rot=0,
              colors=PAL['model'], vals=[T[t]['mean'] for t in MT], sds=[T[t]['sd'] for t in MT]),
}
YLABEL = 'Downstream performance'
YMIN, YMAX, TICKS = 70.0, 84.0, [72, 76, 80, 84]
YBREAK = 71.0
CAP = 1.6   # error-bar cap half-width (pt)
MM = 72 / 25.4
W, H = 30 * MM, 38 * MM                    # panel size in pt
X0, X1, Y0, Y1 = 25.0, W - 2.0, 32.0, 83.0  # plot area (pt from top-left); top/bottom aligned with panel f
LW, TICK, FS, BARW = 0.6, 2.5, 7.0, 0.62
INK = '#000000'

def ypt(v): return Y1 - (v - YMIN) / (YMAX - YMIN) * (Y1 - Y0)
def xc(i): return X0 + (i + 0.5) * (X1 - X0) / 5

def svg(p, dx=0.0):
    """Elements for one panel, offset dx (pt)."""
    e = []; slot = (X1 - X0) / 5
    for i, (v, c) in enumerate(zip(p['vals'], p['colors'])):
        e.append(f'<rect x="{dx+xc(i)-BARW*slot/2:.3f}" y="{ypt(v):.3f}" width="{BARW*slot:.3f}" height="{Y1-ypt(v):.3f}" fill="{c}" {strk(c)}/>')
    for i, (v, sd) in enumerate(zip(p['vals'], p['sds'])):   # error bars: mean +/- bootstrap SD
        x, ya, yb_ = dx + xc(i), ypt(v + sd), ypt(v - sd)
        e.append(f'<line x1="{x:.3f}" y1="{ya:.3f}" x2="{x:.3f}" y2="{yb_:.3f}" stroke="{INK}" stroke-width="{LW}"/>')
        for yy in (ya, yb_): e.append(f'<line x1="{x-CAP:.3f}" y1="{yy:.3f}" x2="{x+CAP:.3f}" y2="{yy:.3f}" stroke="{INK}" stroke-width="{LW}"/>')
    e.append(f'<line x1="{dx+X0:.3f}" y1="{Y1:.3f}" x2="{dx+X1:.3f}" y2="{Y1:.3f}" stroke="{INK}" stroke-width="{LW}"/>')
    e.append(f'<line x1="{dx+X0:.3f}" y1="{Y0:.3f}" x2="{dx+X0:.3f}" y2="{Y1:.3f}" stroke="{INK}" stroke-width="{LW}"/>')
    for t in TICKS:
        y = ypt(t)
        e.append(f'<line x1="{dx+X0-TICK:.3f}" y1="{y:.3f}" x2="{dx+X0:.3f}" y2="{y:.3f}" stroke="{INK}" stroke-width="{LW}"/>')
        e.append(f'<text x="{dx+X0-TICK-1.5:.3f}" y="{y+2.5:.3f}" font-family="Arial" font-size="{FS}" fill="{INK}" text-anchor="end">{t}</text>')
    # axis break on the y axis between baseline (75) and first tick (76)
    yb = ypt(YBREAK)
    for o in (-1.0, 1.0):
        e.append(f'<line x1="{dx+X0-2:.3f}" y1="{yb+o+1.2:.3f}" x2="{dx+X0+2:.3f}" y2="{yb+o-1.2:.3f}" stroke="{INK}" stroke-width="{LW}"/>')
    e.append(f'<rect x="{dx+X0-0.5:.3f}" y="{yb-0.6:.3f}" width="1" height="1.2" fill="#ffffff" stroke="none"/>')
    for i, lab in enumerate(p['labels']):
        if p['rot']:
            x, y = dx + xc(i) + 2.0, Y1 + 4.5
            e.append(f'<text x="{x:.3f}" y="{y:.3f}" font-family="Arial" font-size="{FS}" fill="{INK}" text-anchor="end" transform="rotate(-45 {x:.3f} {y:.3f})">{lab}</text>')
        else:
            e.append(f'<text x="{dx+xc(i):.3f}" y="{Y1+8.5:.3f}" font-family="Arial" font-size="{FS}" fill="{INK}" text-anchor="middle">{lab}</text>')
    e.append(f'<text x="{dx+X0:.3f}" y="{Y0-5:.3f}" font-family="Arial" font-size="{FS}" fill="{INK}">{p["title"]}</text>')
    yc = (Y0 + Y1) / 2
    if p.get('ylabel', True): e.append(f'<text x="{dx+7:.3f}" y="{yc:.3f}" font-family="Arial" font-size="{FS}" fill="{INK}" text-anchor="middle" transform="rotate(-90 {dx+7:.3f} {yc:.3f})">{YLABEL}</text>')
    return e

def write_svg(path, keys):
    w = W * len(keys); body = []
    for k, key in enumerate(keys): body += svg(PANELS[key], dx=k * W)
    path.write_text(f'<?xml version="1.0" encoding="UTF-8"?>\n<svg xmlns="http://www.w3.org/2000/svg" version="1.1" '
                    f'width="{w/MM:.2f}mm" height="{H/MM:.2f}mm" viewBox="0 0 {w:.3f} {H:.3f}">\n'
                    f'<rect x="0" y="0" width="{w:.3f}" height="{H:.3f}" fill="#ffffff" stroke="none"/>\n' + '\n'.join(body) + '\n</svg>\n')

def mpl(ax_fig, p, dx):
    fw = ax_fig.get_figwidth() * 72; fh = ax_fig.get_figheight() * 72
    ax = ax_fig.add_axes([(dx + X0) / fw, 1 - Y1 / fh, (X1 - X0) / fw, (Y1 - Y0) / fh])
    ax.bar(range(5), [v - YMIN for v in p['vals']], bottom=YMIN, width=BARW, color=p['colors'], edgecolor=[dark(c) for c in p['colors']] if EDGE else 'none', linewidth=0.6 if EDGE else 0)
    ax.errorbar(range(5), p['vals'], yerr=p['sds'], fmt='none', ecolor=INK, elinewidth=LW, capsize=CAP, capthick=LW)
    ax.set_xlim(-0.5, 4.5); ax.set_ylim(YMIN, YMAX); ax.set_yticks(TICKS)
    for s in ('top', 'right'): ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'): ax.spines[s].set_linewidth(LW); ax.spines[s].set_color(INK)
    ax.tick_params(axis='y', direction='out', length=TICK, width=LW, colors=INK, pad=1.5, labelsize=FS)
    ax.tick_params(axis='x', length=0, pad=2.5, labelsize=FS, colors=INK)
    ax.set_xticks(range(5))
    if p['rot']: ax.set_xticklabels(p['labels'], rotation=45, ha='right', rotation_mode='anchor')
    else: ax.set_xticklabels(p['labels'])
    yb = YBREAK; d = (YMAX - YMIN) / (Y1 - Y0)   # data units per pt
    tr = ax.get_yaxis_transform()
    for o in (-1.0, 1.0):
        ax.plot([-2 / (X1 - X0), 2 / (X1 - X0)], [yb + (o + 1.2) * -d, yb + (o - 1.2) * -d], transform=tr, color=INK, lw=LW, clip_on=False)
    ax.set_title(p['title'], loc='left', fontsize=FS, pad=3.5)
    if p.get('ylabel', True): ax_fig.text((dx + 7) / fw, 1 - (Y0 + Y1) / 2 / fh, YLABEL, rotation=90, ha='center', va='center', fontsize=FS)

for name, keys in (('fig2d_data_scale', ['d']), ('fig2e_model_scale', ['e']), ('fig2de_scaling', ['d', 'e'])):
    write_svg(OUT / f'{name}.svg', keys)
    fig = plt.figure(figsize=(W * len(keys) / 72, H / 72))
    for k, key in enumerate(keys): mpl(fig, PANELS[key], k * W)
    for ext in ('pdf', 'png'): fig.savefig(OUT / f'{name}.{ext}', dpi=600)
    plt.close(fig)
print('ok')
