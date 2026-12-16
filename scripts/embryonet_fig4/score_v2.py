"""Score v2 (paper-convention) predictions with the paper's metrics.

Paper (Methods, 'Evaluation of classification efficiency'): subset accuracy over images and
F-score; Unknown is included in the overall metrics and left out of the displayed confusion
matrices. Every model is scored on the same test rows, single view and 8-view, with and
without the released EmbryoLogic track correction (C++ GUI, ported below and applied
identically to every model).
"""
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

V2 = Path('/home/suxin/usb_device/biodino_fig4_datasets/campaign/v2_paper')
RESULTS = V2 / 'results'
OUT = RESULTS / 'report'
SPECIES = ('medaka', 'stickleback')
MODES = ('frozen', 'lora', 'full', 'frozen_attn', 'frozen_meanfilm', 'frozen_attn_reg',
         'hplus_frozen_attn', 'hplus_frozen_meanfilm')
SEEDS = (17, 23, 42)
# DefaultConfig 'logic.transactions' for both species; ids follow the config class list
# NORMAL 0, NODAL 1, BOOM 2, UNKNOWN 3 (no severities), which is also the output order.
TEMPLATES = ((3, 1), (3, 0), (3, 2))


def embryo_logic(pred):
    """Port of EmbryoLogic::findBestModel/calculateQuality/overrideStates for 2-state models."""
    n = len(pred)
    best = None
    for order, (first, second) in enumerate(TEMPLATES):
        q = np.cumsum(np.where(pred == first, 1, -1))
        border = int(np.argmax(q))  # std::max_element -> first maximum
        expected = np.where(np.arange(n) < border, first, second)
        quality = int(np.where(pred == expected, 1, -1).sum())
        if border == 0:
            states = np.full(n, second)
        elif border == n - 1:
            states = np.full(n, first)
        else:
            states = expected
        key = (quality, order)  # ties: later template (std::sort + rbegin, order unspecified)
        if best is None or key > best[0]:
            best = (key, states)
    return best[1]


def tracks(rows):
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[(r['group'], r['embryo'])].append(i)
    return [sorted(ix, key=lambda i: rows[i]['frame']) for ix in groups.values()]


def score(truth, pred, classes, mask=None):
    if mask is not None:
        truth, pred = truth[mask], pred[mask]
    k = len(classes)
    present = sorted(set(truth.tolist()))
    recall = {classes[c]: float((pred[truth == c] == c).mean()) for c in present}
    confusion = np.zeros((k, k), int)
    np.add.at(confusion, (truth, pred), 1)
    out = dict(n=int(len(truth)), accuracy=float((truth == pred).mean()),
               f_score_macro=float(f1_score(truth, pred, labels=present, average='macro', zero_division=0)),
               recall=recall, confusion=confusion.tolist())
    if 'UNKNOWN' in classes:  # paper figure: Unknown left out
        u = classes.index('UNKNOWN')
        keep = [c for c in range(k) if c != u]
        sub = confusion[np.ix_(keep, keep)]
        out['paper_matrix_without_unknown'] = (sub / np.maximum(sub.sum(1, keepdims=True), 1)).round(3).tolist()
    return out


def embryo_level(truth, pred, rows):
    seg = defaultdict(list)
    for i, r in enumerate(rows):
        seg[(r['group'], r['embryo'], int(truth[i]))].append(i)
    hit = defaultdict(lambda: [0, 0])
    for (_, _, label), ix in seg.items():
        vote = np.bincount(pred[ix]).argmax()
        hit[label][0] += int(vote == label)
        hit[label][1] += 1
    return {int(k): v for k, v in hit.items()}


def evaluate(name, truth, single, tta, rows, classes, order):
    out = {}
    for view, prob in (('single', single), ('8view', tta)):
        pred = prob.argmax(1)
        corrected = pred.copy()
        for ix in order:
            corrected[ix] = embryo_logic(pred[ix])
        for post, p in (('raw', pred), ('track', corrected)):
            entry = dict(all=score(truth, p, classes))
            frames = np.array([r['frame'] for r in rows])
            if 'treatment_from_timepoint_1' in {r.get('label_rule') for r in rows}:
                early = np.array([r['label_rule'] == 'treatment_from_timepoint_1' for r in rows])
                entry['early_frames_le250'] = score(truth, p, classes, early)
                entry['late_frames_gt250'] = score(truth, p, classes, ~early)
            entry['embryo_majority'] = {classes[k]: v for k, v in embryo_level(truth, p, rows).items()}
            out[f'{view}/{post}'] = entry
            del frames
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    report, table = {}, []
    for s in SPECIES:
        manifest = json.loads((V2 / f'{s}_manifest.json').read_text())
        classes = manifest['classes']
        rows = [r for r in manifest['rows'] if r['split'] == 'test']
        ids = [r['sample_id'] for r in rows]
        truth = np.array([r['label'] for r in rows])
        order = tracks(rows)
        runs = {}
        for name in ('native', 'selected'):
            path = RESULTS / s / 'official' / f'predictions_{name}.npz'
            if path.exists():
                runs[f'official_{name}'] = path
        for mode in MODES:
            for seed in SEEDS:
                path = RESULTS / s / mode / f'seed_{seed}' / 'predictions.npz'
                if path.exists():
                    runs[f'{mode}_{seed}'] = path
        report[s] = dict(classes=classes, test_rows=len(rows),
                         test_embryos=len(order), runs={})
        for name, path in runs.items():
            with np.load(path) as d:
                assert d['sample_id'].tolist() == ids, name
                assert (d['truth'] == truth).all(), name
                result = evaluate(name, truth, d['probability'], d['tta'], rows, classes, order)
            report[s]['runs'][name] = result
            for key, entry in result.items():
                for part in ('all', 'early_frames_le250', 'late_frames_gt250'):
                    if part in entry:
                        e = entry[part]
                        table.append(dict(species=s, run=name, model=name if name.startswith('official') else name.rsplit('_', 1)[0], view_post=key,
                                          frames=part, n=e['n'], accuracy=round(e['accuracy'], 4),
                                          f_score_macro=round(e['f_score_macro'], 4),
                                          **{f'recall_{c}': round(v, 4) for c, v in e['recall'].items()}))
    (OUT / 'scores.json').write_text(json.dumps(report, indent=1))
    keys = sorted({k for r in table for k in r}, key=lambda k: (not k.startswith(('species', 'run', 'model', 'view', 'frames', 'n')), k))
    with (OUT / 'scores_long.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(table)
    # mean over seeds
    agg = defaultdict(list)
    for r in table:
        agg[(r['species'], r['model'], r['view_post'], r['frames'])].append(r)
    lines = ['| species | model | view/post | frames | n runs | accuracy | F-score (macro) | recall |', '|' + '---|' * 8]
    for (s, m, v, fr), rs in sorted(agg.items()):
        rec = {k[7:]: np.mean([r[k] for r in rs]) for k in rs[0] if k.startswith('recall_')}
        lines.append(f"| {s} | {m} | {v} | {fr} | {len(rs)} | {np.mean([r['accuracy'] for r in rs]):.4f}"
                     f"±{np.std([r['accuracy'] for r in rs]):.4f} | {np.mean([r['f_score_macro'] for r in rs]):.4f} | "
                     + ', '.join(f'{k} {x:.3f}' for k, x in rec.items()) + ' |')
    (OUT / 'SUMMARY_V2.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
