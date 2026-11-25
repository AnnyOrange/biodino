#!/usr/bin/env python3
"""Plot the fixed-split LC label-budget experiment (20 paired draws) from <out-dir>/lc_robustness/summary.json.

Handoff version of scripts/qpi_fig4_20261116/plot_lc_robustness.py; only the
directory and the encoder list (read from lc_robustness/protocol.json) changed.
Usage: python plot_lc_robustness.py [--out-dir DIR]   (default $QPI_OUT_DIR or ./qpi_outputs)
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qpi_common import BIOPANORAMA, MORPHOGENIE, default_out_dir

BASE_COLORS = {'CCy': '#2166ac', 'LC': '#4393c3', 'CPA': '#4d9221', 'EMT': '#9970ab',
               BIOPANORAMA: '#f4a582'}
NEW_COLOR = '#b2182b'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out-dir', type=Path, default=default_out_dir())
    root = p.parse_args().out_dir / 'lc_robustness'
    rows = json.loads((root / 'summary.json').read_text())
    protocol = json.loads((root / 'protocol.json').read_text())
    new = protocol['reference_encoder']
    colors = {m: (NEW_COLOR if m == new else BASE_COLORS.get(m, '#777777')) for m in protocol['encoders']}

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharex=True)
    for ax, head, title in zip(axes, ['tree_depth3', 'linear_probe'],
                               ['Depth-3 tree', 'Frozen linear probe']):
        for model, color in colors.items():
            values = sorted((r for r in rows if r['head'] == head and r['model'] == model),
                            key=lambda r: r['label_fraction'])
            x = np.array([r['label_fraction'] * 100 for r in values])
            y = np.array([r['mean'] for r in values])
            sd = np.array([r['sd'] if r['sd'] is not None else 0 for r in values])
            ax.errorbar(x, y, yerr=sd, marker='o', markersize=4, capsize=2,
                        linewidth=1.5, color=color, label=model)
        ax.set_xscale('log')
        ax.set_xticks([1, 2, 5, 10, 20, 50, 100], ['1', '2', '5', '10', '20', '50', '100'])
        ax.set_ylim(.68, 1.005)
        ax.grid(alpha=.2)
        ax.set_title(title)
        ax.set_xlabel('Training cells labeled (%)')
    axes[0].set_ylabel('Macro-F1 on fixed held-out cells')
    five = {r['model']: r['mean'] for r in rows
            if r['head'] == 'linear_probe' and r['label_fraction'] == .05}
    best_name = max((m for m in colors if m in MORPHOGENIE), key=lambda m: five[m])
    axes[1].annotate(f"5%: {five[new]:.3f} vs {five[best_name]:.3f}",
                     xy=(5, five[new]), xytext=(7.5, .97), fontsize=9,
                     arrowprops=dict(arrowstyle='->', lw=.8))
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center', ncol=len(colors),
               frameon=False, bbox_to_anchor=(.5, 1.11))
    fig.text(.5, -.03, 'Bars: SD over 20 paired label draws on one fixed split; 100% is one fit.',
             ha='center', fontsize=9)
    fig.tight_layout()
    fig.savefig(root / 'lc_label_budget.png', dpi=300, bbox_inches='tight')
    fig.savefig(root / 'lc_label_budget.pdf', bbox_inches='tight')


if __name__ == '__main__':
    main()
