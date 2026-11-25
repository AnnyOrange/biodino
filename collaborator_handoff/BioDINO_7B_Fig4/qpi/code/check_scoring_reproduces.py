#!/usr/bin/env python3
"""Verify the scoring environment BEFORE adding a new encoder (CPU only, no GPU).

Reruns score_qpi_features.py with --new-encoder BioPanorama on the shipped
features (data/features) and compares every (task, encoder, head, fraction,
repeat) macro-F1 against reference/all_scores.csv. Passes if the maximum
absolute difference is <= --tol (default 0.002).

Optional:
  --robustness  also rerun robustness_lc.py (20 draws, ~5x slower) and compare
                every per-draw score with reference/lc_robustness/draw_scores.csv
                and the 5% statistics with five_percent_stats.json.
  --s20         also rerun score_qpi_s20.py and compare with reference/s20/all_results.csv
                (needs the shipped *_to_TCells / *_to_Batches features).

Why two tolerances: our reference draw_scores.csv (20-draw LC run, 2026-11-17)
was itself produced in a later session than all_scores.csv and differs from it by
up to 0.00112 on the first five draws; the 2,048-dim logistic-regression fits are
not bit-stable across sessions/BLAS threading. In our own local recheck (CPU,
numpy 2.4.3 / scikit-learn 1.8.0) all_scores.csv and s20 reproduced with max
|delta| 0 and 0.00043, while per-draw LC robustness scores differed by <= 0.0030
(BioPanorama linear only; the recomputed first five draws matched all_scores.csv
exactly). Hence per-draw robustness uses 0.005; summary means use 0.002.

Our environment: python 3.11/3.12, numpy 2.4.3, scipy 1.17.1, scikit-learn 1.8.0.
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
import tempfile
from pathlib import Path

import numpy as np
import scipy
import sklearn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qpi_common import BIOPANORAMA, PACKAGE, SHIPPED_FEATURES

REF = PACKAGE / 'reference'


def read_csv(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def compare(new_rows, ref_rows, keys, value='macro_f1'):
    ref = {tuple(str(float(r[k])) if k in ('label_fraction',) else str(r[k]) for k in keys): float(r[value])
           for r in ref_rows}
    new = {tuple(str(float(r[k])) if k in ('label_fraction',) else str(r[k]) for k in keys): float(r[value])
           for r in new_rows}
    missing = sorted(set(ref) - set(new))
    extra = sorted(set(new) - set(ref))
    deltas = {k: abs(new[k] - ref[k]) for k in ref if k in new}
    worst = max(deltas.items(), key=lambda kv: kv[1]) if deltas else (None, float('nan'))
    return dict(n_compared=len(deltas), n_missing=len(missing), n_extra=len(extra),
                max_abs_delta=worst[1], worst_key=list(worst[0]) if worst[0] else None,
                n_exact=int(sum(v == 0.0 for v in deltas.values())))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out-dir', type=Path, default=None, help='where to write the rerun (default: temp dir)')
    p.add_argument('--tol', type=float, default=0.002)
    p.add_argument('--robustness', action='store_true')
    p.add_argument('--s20', action='store_true')
    p.add_argument('--robustness-tol', type=float, default=0.005,
                   help='per-draw tolerance for lc_robustness/draw_scores.csv (default 0.005, see below)')
    p.add_argument('--compare-only', action='store_true', help='reuse existing outputs in --out-dir')
    args = p.parse_args()
    print(f'python {platform.python_version()} numpy {np.__version__} scipy {scipy.__version__} '
          f'scikit-learn {sklearn.__version__}', flush=True)
    out = args.out_dir or Path(tempfile.mkdtemp(prefix='qpi_check_'))
    out.mkdir(parents=True, exist_ok=True)

    import score_qpi_features
    if not args.compare_only:
        score_qpi_features.run(SHIPPED_FEATURES, out, BIOPANORAMA, False)
    report = dict(environment=dict(python=platform.python_version(), numpy=np.__version__,
                                   scipy=scipy.__version__, sklearn=sklearn.__version__),
                  out_dir=str(out), tol=args.tol)
    report['all_scores'] = compare(read_csv(out / 'all_scores.csv'), read_csv(REF / 'all_scores.csv'),
                                   ('task', 'encoder', 'head', 'label_fraction', 'repeat'))
    if args.robustness:
        import robustness_lc
        if not args.compare_only:
            robustness_lc.run(SHIPPED_FEATURES, out, BIOPANORAMA, False)
        report['lc_draw_scores'] = compare(read_csv(out / 'lc_robustness/draw_scores.csv'),
                                           read_csv(REF / 'lc_robustness/draw_scores.csv'),
                                           ('head', 'label_fraction', 'draw', 'model'))
        report['lc_draw_scores']['tol'] = args.robustness_tol
        report['lc_summary_mean'] = compare(read_csv(out / 'lc_robustness/summary.csv'),
                                            read_csv(REF / 'lc_robustness/summary.csv'),
                                            ('head', 'label_fraction', 'model'), value='mean')
        report['lc_summary_mean']['tol'] = args.tol
        new5 = json.loads((out / 'lc_robustness/five_percent_stats.json').read_text())
        ref5 = json.loads((REF / 'lc_robustness/five_percent_stats.json').read_text())
        report['lc_five_percent'] = dict(
            best_of_four_ci_new=new5['conditional_bootstrap_difference']['best_of_four'],
            best_of_four_ci_ref=ref5['conditional_bootstrap_difference']['best_of_four'],
            paired_vs_CCy_new=new5['paired_label_draw_difference']['CCy'],
            paired_vs_CCy_ref=ref5['paired_label_draw_difference']['CCy'])
    if args.s20:
        import score_qpi_s20
        if not args.compare_only:
            score_qpi_s20.run(SHIPPED_FEATURES, out, BIOPANORAMA, False)
        report['s20'] = compare(read_csv(out / 's20/all_results.csv'), read_csv(REF / 's20/all_results.csv'),
                                ('task', 'protocol', 'encoder', 'head'))
    checks = [v for k, v in report.items() if isinstance(v, dict) and 'max_abs_delta' in v]
    ok = all(c['n_missing'] == 0 and c['n_extra'] == 0 and c['max_abs_delta'] <= c.get('tol', args.tol)
             for c in checks)
    report['PASS'] = bool(ok)
    (out / 'check_scoring_reproduces.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
    print('PASS' if ok else 'FAIL', f'(tolerance {args.tol} macro-F1)')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
