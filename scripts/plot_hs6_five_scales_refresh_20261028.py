#!/usr/bin/env python3
"""Refresh the exploratory selected-29 HS6-L curves from validated summaries."""

import csv
import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924'
DEST = ROOT / 'plot/fig2/hs6_l5_5tb_selected29_gram_nogram_20260924'
STEM = 'hs6_five_scales_selected29_refresh_20261028'
FAMILIES = ('classification', 'regression', 'retrieval', 'clustering', 'segmentation', 'overall')
SOURCES = {
    '1TB local (v3)': ROOT / 'plot/fig2/route2_20tb_v4_20261008/route2_20tb_vs_5tb_nogram_vs_1tb_hs6_selected29_diagnostic_curve.csv',
    '1TB H100 (Union-v4)': BASE / '1tb_h100_selected29_v4_20261020.json',
    '5TB no-GRAM': BASE / '5tb_selected29_late_20261008/selected29_curve.csv',
    '5TB GRAM': BASE / '5tb_selected29_late_20261008/selected29_curve.csv',
    '20TB route2': BASE / 'route2_20tb_v4_20261008/family_curve.csv',
    '100TB full pool': BASE / '100tb_fullpool_every500_v4_20261019/selected29_complete_family_curve.csv',
    '1PB rolling': BASE / '1pb_rolling_selected29_v4_20261020/selected29_family_curve.csv',
}
STYLES = {
    '1TB local (v3)': ('#d97854', 'o', '-'),
    '1TB H100 (Union-v4)': ('#9a6aaf', '^', '-'),
    '5TB no-GRAM': ('#596b78', 's', '-'),
    '5TB GRAM': ('#138782', 'D', '-'),
    '20TB route2': ('#b18a23', 'v', '-'),
    '100TB full pool': ('#b63846', 'P', '-'),
    '1PB rolling': ('#3163a6', 'X', '-'),
}
EXPECTED_SPACING = {
    '1TB local (v3)': 1025, '1TB H100 (Union-v4)': 1000,
    '5TB no-GRAM': 488, '5TB GRAM': 488, '20TB route2': 1952,
    '100TB full pool': 500, '1PB rolling': 488,
}


def read_csv(path):
    with path.open(newline='') as stream:
        yield from csv.DictReader(stream)


def checked(value):
    return str(value).lower() in ('true', '1', 'yes')


def collect():
    rows = []

    def add(series, checkpoint, family, value, source, branch='main'):
        if family in FAMILIES and value not in ('', None):
            rows.append(dict(series=series, branch=branch, checkpoint=int(checkpoint),
                             family=family, value=float(value), source=str(source)))

    path = SOURCES['1TB local (v3)']
    for row in read_csv(path):
        if row['model'] == '1tb_hs6' and checked(row['complete']):
            add('1TB local (v3)', row['checkpoint'], row['family'], row['value'], path)

    path = SOURCES['1TB H100 (Union-v4)']
    snapshot = json.loads(path.read_text())
    for point in snapshot['points']:
        for family, value in point['values'].items():
            add('1TB H100 (Union-v4)', point['checkpoint'], family, value, path)

    path = SOURCES['5TB no-GRAM']
    for row in read_csv(path):
        series = {'noGRAM': '5TB no-GRAM', 'GRAM': '5TB GRAM'}.get(row['model'])
        if (series and int(row['n']) == int(row['required']) and
                math.isfinite(float(row['value']))):
            add(series, row['checkpoint'], row['family'], row['value'], path)

    path = SOURCES['20TB route2']
    for row in read_csv(path):
        if checked(row['complete']):
            add('20TB route2', row['checkpoint'], row['family'], row['value'], path)

    path = SOURCES['100TB full pool']
    for row in read_csv(path):
        if checked(row['complete']):
            add('100TB full pool', row['checkpoint'], row['family'], row['value'], path)

    path = SOURCES['1PB rolling']
    for row in read_csv(path):
        if checked(row['checkpoint_complete']):
            add('1PB rolling', row['checkpoint'], row['family'], row['value'], path,
                row['scale'])

    # A point is usable only when all five families were validated. The published
    # overall is retained where available; otherwise it is the equal-family mean.
    grouped = defaultdict(dict)
    for row in rows:
        key = row['series'], row['branch'], row['checkpoint']
        grouped[key][row['family']] = row
    clean = []
    for key, values in grouped.items():
        if not all(family in values for family in FAMILIES[:-1]):
            continue
        if 'overall' not in values:
            base = values['classification']
            values['overall'] = dict(base, family='overall',
                                     value=sum(values[f]['value'] for f in FAMILIES[:-1]) / 5)
        clean.extend(values[f] for f in FAMILIES)
    return clean, snapshot


def plot(rows):
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False,
                         'axes.spines.right': False, 'svg.fonttype': 'none'})
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.7), sharex=True, layout='constrained')
    titles = ('Classification · 16', 'Regression · 2', 'Retrieval · 4',
              'Clustering · 2', 'Segmentation · 5', 'Equal-family mean · 29')
    labels = ('Macro-F1', 'Spearman', 'mAP@5', 'NMI', 'mDice (E20)', 'Mean score')
    for ax, family, title, ylabel in zip(axes.flat, FAMILIES, titles, labels):
        ax.set(title=title, ylabel=ylabel, xlim=(0, 81000))
        ax.grid(axis='y', color='#dbe2e5', linewidth=.65)
        for series in SOURCES:
            color, marker, style = STYLES[series]
            branches = sorted({r['branch'] for r in rows if r['series'] == series})
            for branch in branches:
                points = sorted((r for r in rows if r['series'] == series and
                                 r['branch'] == branch and r['family'] == family),
                                key=lambda r: r['checkpoint'])
                if not points:
                    continue
                # 1PB baseline/replay are distinct weight histories: show points
                # without connecting them to the eight-GPU rolling trajectory.
                connect = not (series == '1PB rolling' and branch != '1PB')
                segments = []
                for point in points:
                    if (not segments or not connect or
                            point['checkpoint'] - segments[-1][-1]['checkpoint'] >
                            EXPECTED_SPACING[series] * 1.4):
                        segments.append([])
                    segments[-1].append(point)
                for index, segment in enumerate(segments):
                    ax.plot([p['checkpoint'] for p in segment],
                            [p['value'] for p in segment],
                            linestyle=style if connect and len(segment) > 1 else 'None',
                            color=color, marker=marker, markersize=3.0,
                            linewidth=1.4, markevery=max(1, len(segment) // 18),
                            alpha=.86,
                            label=series if branch == branches[0] and index == 0 else None)
        ax.set_xlabel('Optimizer updates')
    handles, names = axes.flat[-1].get_legend_handles_labels()
    fig.legend(handles, names, loc='outside lower center', ncol=4, frameon=False)
    fig.suptitle('HS6-L scale trajectories | fixed selected-29 diagnostic', fontsize=15)
    fig.savefig(DEST / f'{STEM}.png', dpi=220, facecolor='white')
    fig.savefig(DEST / f'{STEM}.pdf', facecolor='white')
    fig.savefig(DEST / f'{STEM}.svg', facecolor='white')
    plt.close(fig)


def main():
    rows, snapshot = collect()
    DEST.mkdir(parents=True, exist_ok=True)
    with (DEST / f'{STEM}_curve.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=('series', 'branch', 'checkpoint',
                                                     'family', 'value', 'source'))
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: (r['series'], r['branch'],
                                                      r['checkpoint'], r['family'])))
    plot(rows)
    coverage = {}
    for series in SOURCES:
        points = sorted({r['checkpoint'] for r in rows if r['series'] == series and
                         r['family'] == 'overall'})
        coverage[series] = dict(complete_selected29_points=len(points),
                                earliest=points[0] if points else None,
                                latest=points[-1] if points else None)
    manifest = dict(generated_utc=datetime.now(timezone.utc).isoformat(),
                    sources={key: str(value) for key, value in SOURCES.items()},
                    coverage=coverage,
                    h100_snapshot_points=len(snapshot['points']),
                    h100_pending_checkpoints=len(snapshot['pending']),
                    h100_live_refresh=False,
                    caveat='Post hoc selected-29; evaluator versions and training trajectories differ. '
                           'No full V4 score is inferred. Missing points are absent; 1PB replay is not '
                           'connected to the eight-GPU trajectory.')
    (DEST / f'{STEM}_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(coverage, indent=2))


if __name__ == '__main__':
    main()
