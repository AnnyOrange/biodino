"""[Handoff copy 2026-11-27: paths from paths.py (--work); official predictions read from <work>/results
or ../reference/results; scoring code unchanged.] Statistics for the medaka label-budget runs versus the released EmbryoNet model.

Per budget and decoder (one row per independent embryo draw):
  * across-draw mean, sample SD (ddof=1) and 95 % t confidence interval;
  * one-sample t test of the draws against the official model's value (one-sided, BioPano > official);
  * hierarchical bootstrap of the paired difference BioPano - official: each iteration picks one draw
    at random, resamples the 102 test embryos with replacement and scores both models on the same
    resampled embryos (frame-level accuracy and macro-F1, 8-view, with and without the released
    EmbryoLogic track correction). Reports the 95 % percentile interval and the one-sided bootstrap p
    (share of iterations with difference <= 0).
The official model is a single released network (no training replicates), so the bootstrap captures
test-embryo sampling and draw-to-draw variation of BioPano.
"""
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np
from scipy import stats

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402
paths.apply_cli()
from score_v2 import embryo_logic, evaluate, tracks  # noqa: E402

V2 = paths.work()
RESULTS = V2 / 'results'
if not (RESULTS / 'medaka/official/predictions_selected.npz').exists():  # official predictions are shipped
    RESULTS = paths.SHIPPED_REFERENCE / 'results'

OUT = V2 / 'results_lowdata'
B = 5000
RNG = np.random.default_rng(20261123)


def per_embryo_counts(pred, truth, embryo_index, n_embryos, k):
    """Per embryo: correct, frames, and TP/FP/FN per class -> array (n_embryos, 2 + 3k)."""
    out = np.zeros((n_embryos, 2 + 3 * k))
    np.add.at(out[:, 0], embryo_index, (pred == truth).astype(float))
    np.add.at(out[:, 1], embryo_index, 1.0)
    for c in range(k):
        np.add.at(out[:, 2 + 3 * c], embryo_index, ((pred == c) & (truth == c)).astype(float))
        np.add.at(out[:, 3 + 3 * c], embryo_index, ((pred == c) & (truth != c)).astype(float))
        np.add.at(out[:, 4 + 3 * c], embryo_index, ((pred != c) & (truth == c)).astype(float))
    return out


def metrics_from_totals(tot, k, present):
    acc = tot[..., 0] / tot[..., 1]
    f1s = []
    for c in present:
        tp, fp, fn = tot[..., 2 + 3 * c], tot[..., 3 + 3 * c], tot[..., 4 + 3 * c]
        f1s.append(np.where(2 * tp + fp + fn > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1e-12), 0.))
    return acc, np.mean(f1s, axis=0)


def main():
    manifest = json.loads((V2 / 'medaka_manifest.json').read_text())
    classes = manifest['classes']
    k = len(classes)
    rows = [r for r in manifest['rows'] if r['split'] == 'test']
    ids = [r['sample_id'] for r in rows]
    truth = np.array([r['label'] for r in rows])
    present = sorted(set(truth.tolist()))
    order = tracks(rows)
    embryo_keys = sorted({(r['group'], r['embryo']) for r in rows})
    eidx = {e: i for i, e in enumerate(embryo_keys)}
    embryo_index = np.array([eidx[(r['group'], r['embryo'])] for r in rows])
    n_emb = len(embryo_keys)

    def counts(prob):
        pred = prob.argmax(1)
        corrected = pred.copy()
        for ix in order:
            corrected[ix] = embryo_logic(pred[ix])
        return {post: per_embryo_counts(p, truth, embryo_index, n_emb, k)
                for post, p in (('raw', pred), ('track', corrected))}

    def load(path):
        with np.load(path) as d:
            assert d['sample_id'].tolist() == ids, path
            return counts(d['tta'])

    official = load(RESULTS / 'medaka/official/predictions_selected.npz')
    groups = defaultdict(list)
    for path in sorted(OUT.glob('medaka/frac_*/*/draw_*/predictions.npz')):
        frac, dec, draw = path.parts[-4:-1]
        groups[(frac, dec)].append((draw, load(path)))
    table = []
    for (frac, dec), draws in sorted(groups.items()):
        for post in ('raw', 'track'):
            off_acc, off_f1 = metrics_from_totals(official[post].sum(0), k, present)
            per_draw = np.array([metrics_from_totals(c[post].sum(0), k, present) for _, c in draws])  # (n, 2)
            stacked = np.stack([c[post] for _, c in draws])  # (n_draws, n_emb, cols)
            pick = RNG.integers(len(draws), size=B)
            w = RNG.multinomial(n_emb, np.full(n_emb, 1 / n_emb), size=B).astype(float)  # (B, n_emb)
            bio_tot = np.einsum('be,bec->bc', w, stacked[pick])
            off_tot = w @ official[post]
            b_acc, b_f1 = metrics_from_totals(bio_tot, k, present)
            o_acc, o_f1 = metrics_from_totals(off_tot, k, present)
            for m, j, off, d in (('accuracy', 0, off_acc, b_acc - o_acc), ('f_score_macro', 1, off_f1, b_f1 - o_f1)):
                x = per_draw[:, j]
                n = len(x)
                mean, sd = float(x.mean()), float(x.std(ddof=1)) if n > 1 else float('nan')
                half = stats.t.ppf(.975, n - 1) * sd / np.sqrt(n) if n > 1 else float('nan')
                t = stats.ttest_1samp(x, off, alternative='greater') if n > 1 else None
                table.append(dict(
                    budget=frac, decoder=dec, post=post, metric=m, n_draws=n,
                    mean=round(mean, 4), sd=round(sd, 4), ci95_low=round(mean - half, 4),
                    ci95_high=round(mean + half, 4), official=round(float(off), 4),
                    diff_mean=round(mean - float(off), 4),
                    t_test_p_greater=float(f'{t.pvalue:.3g}') if t else '',
                    boot_diff_ci95_low=round(float(np.percentile(d, 2.5)), 4),
                    boot_diff_ci95_high=round(float(np.percentile(d, 97.5)), 4),
                    boot_p_greater=float(f'{max((d <= 0).mean(), 1 / B):.3g}'),
                    per_draw=';'.join(f'{v:.4f}' for v in x)))
    with (OUT / 'lowdata_stats.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, list(table[0]))
        w.writeheader()
        w.writerows(table)
    lines = ['| budget | decoder | post | metric | n | mean ± SD | 95% CI | official | diff | t-test p | bootstrap diff 95% CI | bootstrap p |',
             '|' + '---|' * 12]
    for r in table:
        lines.append(f"| {r['budget']} | {r['decoder']} | {r['post']} | {r['metric']} | {r['n_draws']} | "
                     f"{r['mean']:.4f} ± {r['sd']:.4f} | [{r['ci95_low']:.4f}, {r['ci95_high']:.4f}] | {r['official']:.4f} | "
                     f"{r['diff_mean']:+.4f} | {r['t_test_p_greater']} | [{r['boot_diff_ci95_low']:+.4f}, {r['boot_diff_ci95_high']:+.4f}] | {r['boot_p_greater']} |")
    note = (f'\nOfficial = released EmbryoNet, validation-selected time scale, 8-view. Hierarchical bootstrap B={B} '
            f'over draws and {n_emb} test embryos; p values one-sided (BioPano > official); p < 1/B shown as 1/B.\n')
    (OUT / 'LOWDATA_STATS.md').write_text('\n'.join(lines) + '\n' + note)
    print('\n'.join(lines) + note)


if __name__ == '__main__':
    main()
