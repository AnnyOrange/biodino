"""Score v2 (paper-convention) predictions with the paper's metrics.

Paper (Methods, 'Evaluation of classification efficiency'): subset accuracy over images and
F-score; Unknown is included in the overall metrics and left out of the displayed confusion
matrices. Every model is scored on the same test rows, single view and 8-view, with and
without the released EmbryoLogic track correction (C++ GUI, ported below and applied
identically to every model).

Handoff copy: scoring code and constants unchanged. Differences: paths are arguments; runs are
looked up in several results directories in order (default: <work>/results, then the shipped
../reference/results with the official ONNX predictions and our ViT-L frozen_attn_reg seeds);
manifests may be .json or .json.gz; mode 'biodino7b_frozen_attn_reg' added; scores.json records
the file each run was read from.

  python score_v2.py --work $WORK                       # 7B + shipped references
  python score_v2.py --manifest-dir ../data --out /tmp/check   # shipped references only
"""
import argparse
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402

SPECIES = ('medaka', 'stickleback')
MODES = ('frozen', 'lora', 'full', 'frozen_attn', 'frozen_meanfilm', 'frozen_attn_reg',
         'hplus_frozen_attn', 'hplus_frozen_meanfilm', 'biodino7b_frozen_attn_reg',
         'biodino7b_frozen_meanfilm')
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


def load_manifest(directory, species):
    plain = directory / f'{species}_manifest.json'
    if plain.exists():
        return json.loads(plain.read_text())
    with gzip.open(directory / f'{species}_manifest.json.gz', 'rt') as f:
        return json.load(f)


def find(dirs, relative):
    for d in dirs:
        if (d / relative).exists():
            return d / relative
    return None


def main():
    paths.apply_cli()
    import os
    work = Path(os.environ['EMBRYONET_WORK']) if os.environ.get('EMBRYONET_WORK') else None
    p = argparse.ArgumentParser()
    p.add_argument('--manifest-dir', type=Path, default=None,
                   help='dir with <species>_manifest.json[.gz]; default --work, else ../data')
    p.add_argument('--results', type=Path, nargs='+', default=None,
                   help='results dirs searched in order; default <work>/results then ../reference/results')
    p.add_argument('--no-reference', action='store_true', help='do not add ../reference/results')
    p.add_argument('--out', type=Path, default=None, help='default <work>/results/report')
    p.add_argument('--species', nargs='+', default=list(SPECIES), choices=SPECIES)
    a = p.parse_args()
    manifest_dir = a.manifest_dir or work or paths.SHIPPED_DATA
    dirs = list(a.results or ([work / 'results'] if work else []))
    if not a.no_reference:
        dirs.append(paths.SHIPPED_REFERENCE / 'results')
    OUT = a.out or (work / 'results' / 'report' if work else None)
    if OUT is None:
        p.error('give --out or --work')
    OUT.mkdir(parents=True, exist_ok=True)
    print('manifests', manifest_dir, 'results', [str(d) for d in dirs], flush=True)
    report, table = {}, []
    for s in a.species:
        manifest = load_manifest(manifest_dir, s)
        classes = manifest['classes']
        rows = [r for r in manifest['rows'] if r['split'] == 'test']
        ids = [r['sample_id'] for r in rows]
        truth = np.array([r['label'] for r in rows])
        order = tracks(rows)
        runs = {}
        for name in ('native', 'selected'):
            path = find(dirs, Path(s) / 'official' / f'predictions_{name}.npz')
            if path is not None:
                runs[f'official_{name}'] = path
        for mode in MODES:
            for seed in SEEDS:
                path = find(dirs, Path(s) / mode / f'seed_{seed}' / 'predictions.npz')
                if path is not None:
                    runs[f'{mode}_{seed}'] = path
        report[s] = dict(classes=classes, test_rows=len(rows),
                         test_embryos=len(order), runs={},
                         sources={k: str(v) for k, v in runs.items()})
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
