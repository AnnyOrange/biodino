#!/usr/bin/env python3
"""Plot validated 100TB checkpoints alongside the selected-29 1TB/5TB curves."""

from __future__ import annotations

import csv
import hashlib
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

import summarize_plot_hs6_100tb_every500_20261013 as source


ROOT = Path('/mnt/huawei_deepcad/dinov3')
OUT = ROOT / 'plot/fig2/hs6_l5_5tb_selected29_gram_nogram_20260924'
CONTROL = ROOT / 'outputs/02_eval_runs/hs6_100tb_fullpool_v4_every500_20261013'
TRAIN = ROOT / 'outputs/01_training_runs/HS6_L_quality_long_100tb_fullpool_ddp_gb1024_mb128_ga2_40k_4xa100_deepcad_20261010'
ONE_TB = ROOT / 'plot/fig2/route2_20tb_v4_20261008/route2_20tb_vs_5tb_nogram_vs_1tb_hs6_selected29_diagnostic_curve.csv'
FIVE_TB = OUT / 'task_family_curve.csv'
STEM = 'hs6_selected29_1tb_5tb_100tb_validated_20261019'
FAMILIES = (*source.FAMILIES, 'overall')
STYLE = {
    '1tb_hs6': ('1TB HS6-L', '#C46B53', '^', '-'),
    '5tb_gram12687': ('5TB GRAM', '#31709A', 'o', '-'),
    '5tb_no_gram': ('5TB no-GRAM', '#59636B', 's', '--'),
    '100tb_fullpool_every500': ('100TB full-pool', '#B33749', 'D', '-'),
}


def rows_from_csv(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def comparators():
    rows = [dict(row, source_csv=str(ONE_TB)) for row in rows_from_csv(ONE_TB)
            if row['model'] == '1tb_hs6' and row['family'] in FAMILIES and row['complete'] == 'True']
    for row in rows_from_csv(FIVE_TB):
        if row['model'] not in ('5tb_gram12687', '5tb_no_gram'):
            continue
        family = 'overall' if row['task_family'] == 'five_family_mean' else row['task_family']
        if family in FAMILIES:
            rows.append(dict(model=row['model'], checkpoint=row['checkpoint'], family=family,
                             value=row['raw_macro_mean'], complete=True,
                             source_protocol='selected29_fixed_family_means',
                             source=str(FIVE_TB), source_csv=str(FIVE_TB)))
    groups = defaultdict(set)
    for row in rows:
        groups[(row['model'], int(row['checkpoint']))].add(row['family'])
    if not groups or any(families != set(FAMILIES) for families in groups.values()):
        raise ValueError('Comparator checkpoint lacks one or more selected-29 families')
    return rows


def hundred_tb():
    rows, complete, saved = [], [], []
    for step in range(499, 80_000, 500):
        checkpoint = TRAIN / f'ckpt/{step}/checkpoint.pth'
        if checkpoint.is_file() and checkpoint.stat().st_size > 3_000_000_000:
            saved.append(step)
        campaign = source.OLD_CAMPAIGN if step == 7999 else CONTROL / f'campaigns/100tb_ck{step}'
        valid = campaign.is_dir() and source.validated_campaign(step, campaign)
        if valid:
            complete.append(step)
        for row in source.point_rows(step, campaign, valid):
            rows.append(dict(row, source_csv=''))
    if not set(complete) <= set(saved):
        raise ValueError('Validated checkpoint missing from saved checkpoint inventory')
    return rows, complete, saved


def plot(rows, complete, saved):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'svg.fonttype': 'none',
                         'pdf.fonttype': 42, 'axes.spines.top': False,
                         'axes.spines.right': False})
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True, layout='constrained')
    fig.get_layout_engine().set(rect=(.035, .16, .95, .74))
    for ax, family in zip(axes.flat, FAMILIES):
        for model, (label, color, marker, linestyle) in STYLE.items():
            points = sorted((row for row in rows if row['model'] == model and
                             row['family'] == family and str(row['complete']).lower() == 'true'
                             and row['value'] != ''), key=lambda row: int(row['checkpoint']))
            if not points:
                continue
            if model == '100tb_fullpool_every500':
                runs = []
                for point in points:
                    if not runs or int(point['checkpoint']) - int(runs[-1][-1]['checkpoint']) != 500:
                        runs.append([])
                    runs[-1].append(point)
            else:
                runs = [points]
            for index, run in enumerate(runs):
                ax.plot([int(row['checkpoint']) for row in run],
                        [float(row['value']) for row in run], label=label if index == 0 else None,
                        color=color, marker=marker, linestyle=linestyle, linewidth=1.5,
                        markersize=3, alpha=.95)
        count = source.EXPECTED.get(family, 29)
        ax.set_title(f'{source.LABELS[family]} | {count} datasets', fontsize=10)
        ax.set_ylabel(source.METRICS[family])
        ax.set_xlim(0, max(40_500, max(complete, default=0) + 1_000))
        ax.grid(axis='y', color='#D9DEE3', linewidth=.7)
    for ax in axes[1]:
        ax.set_xlabel('Optimizer updates')
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=4, frameon=False,
               bbox_to_anchor=(.5, .055), fontsize=9)
    fig.suptitle('HS6-L | selected-29 dataset performance', fontsize=15, y=.985)
    fig.text(.5, .02,
             f'100TB: {len(complete)}/{len(saved)} saved checkpoints fully validated; gaps are not connected. '
             'Selected-29 cross-protocol diagnostic; MoNuSeg 30/7/14 is validated separately.',
             ha='center', fontsize=8, color='#58636D')
    for suffix in ('png', 'svg', 'pdf'):
        fig.savefig(OUT / f'{STEM}.{suffix}', dpi=220, facecolor='white')
    plt.close(fig)


def main():
    base = comparators()
    hundred, complete, saved = hundred_tb()
    rows = base + hundred
    fields = ('model', 'checkpoint', 'family', 'value', 'complete',
              'source_protocol', 'source', 'source_csv')
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / f'{STEM}_curve.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({field: row.get(field, '') for field in fields} for row in rows)
    plot(rows, complete, saved)
    manifest = dict(generated_unix=time.time(), figure=STEM, saved_count=len(saved),
                    validated_count=len(complete), validated_steps=complete,
                    source_1tb=str(ONE_TB), source_5tb=str(FIVE_TB),
                    source_100tb=str(CONTROL / 'campaigns'),
                    source_sha256={str(path): sha256(path) for path in (ONE_TB, FIVE_TB)},
                    selected29_counts=source.EXPECTED,
                    aggregation='Equal dataset mean per family, then equal mean of five families.',
                    protocol_100tb='38 shared + 9 extension + MoNuSeg train30/val7/test14',
                    missing='Incomplete 100TB checkpoints have blank values and are not connected.',
                    limitation='Exploratory selected-29 cross-protocol comparison; not a matched training-condition test.')
    (OUT / f'{STEM}_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(dict(validated=len(complete), saved=len(saved),
                          latest_validated=max(complete), figure=str(OUT / f'{STEM}.png'))))


if __name__ == '__main__':
    main()
