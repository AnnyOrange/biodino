#!/usr/bin/env python3
"""Descriptive CCy/LC label-budget plots from <out-dir>/all_scores.json (5 draws per partial budget).

Handoff version of scripts/qpi_fig4_20261116/plot_qpi_label_curves.py; only the
input/output directory and the encoder list (read from the scores) changed.
Usage: python plot_qpi_label_curves.py [--out-dir DIR]   (default $QPI_OUT_DIR or ./qpi_outputs)
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qpi_common import BIOPANORAMA, default_out_dir

BASE_COLORS = {'CCy': '#2166ac', 'LC': '#4393c3', 'CPA': '#4d9221', 'EMT': '#9970ab',
               BIOPANORAMA: '#f4a582'}
NEW_COLOR = '#b2182b'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out-dir', type=Path, default=default_out_dir())
    root = p.parse_args().out_dir
    rows = json.loads((root / 'all_scores.json').read_text())
    protocol = json.loads((root / 'protocol.json').read_text())
    models = list(protocol['encoders'])
    new = protocol['reference_encoder']
    colors = {m: (NEW_COLOR if m == new else BASE_COLORS.get(m, '#777777')) for m in models}
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.5), sharex=True)
    for i, task in enumerate(['CCy', 'LC']):
        for j, head in enumerate(['tree_depth3', 'linear_probe']):
            ax = axes[i, j]
            for model in models:
                subset = [r for r in rows if r['task'] == task and r['head'] == head and r['encoder'] == model]
                grouped = defaultdict(list)
                for r in subset:
                    grouped[r['label_fraction']].append(r['macro_f1'])
                x = np.array(sorted(grouped)) * 100
                mean = np.array([np.mean(grouped[k]) for k in sorted(grouped)])
                sd = np.array([np.std(grouped[k], ddof=1) if len(grouped[k]) > 1 else 0
                               for k in sorted(grouped)])
                ax.errorbar(x, mean, yerr=sd, marker='o', markersize=3, linewidth=1.5,
                            capsize=2, label=model, color=colors[model],
                            zorder=4 if model == new else 2)
            ax.set_xscale('log')
            ax.set_xticks([1, 2, 5, 10, 20, 50, 100], ['1', '2', '5', '10', '20', '50', '100'])
            ax.grid(alpha=.22)
            ax.set_title(f'{task}: ' + ('depth-3 decision tree' if j == 0 else 'linear probe'))
            if j == 0:
                ax.set_ylabel('Macro-F1')
            if i == 1:
                ax.set_xlabel('Fraction of training cells with labels (%)')
            ax.set_ylim((.3, 1.02) if task == 'CCy' else (.5, 1.02))
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5, 1.02), ncol=len(models), frameon=False)
    fig.suptitle('QPI matched split: five draws per partial budget; one full-data split', y=1.07, fontsize=11)
    fig.tight_layout()
    fig.savefig(root / 'label_budget_curves.png', dpi=250, bbox_inches='tight')
    fig.savefig(root / 'label_budget_curves.pdf', bbox_inches='tight')


if __name__ == '__main__':
    main()
