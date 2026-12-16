"""Time-resolved NODAL calls (detection in Nodal wells, false alarms in Normal wells), per-class
precision/recall/F1 and well-level majority calls for EmbryoNet vs BioPano-7B (medaka test).

Usage: python -I time_resolved_7b.py <dir with medaka_manifest.json, score_v2.py, predictions_selected.npz> <7B predictions.npz ...>
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

base = Path(sys.argv[1])
sys.path.insert(0, str(base))
from score_v2 import embryo_logic, tracks  # noqa: E402

rows = [r for r in json.loads((base / 'medaka_manifest.json').read_text())['rows'] if r['split'] == 'test']
ids = [r['sample_id'] for r in rows]
y = np.array([r['label'] for r in rows])
fr = np.array([r['frame'] for r in rows])
treat = np.array([0 if '/Normal/' in '/' + r['position'] + '/' else 1 for r in rows])
order = tracks(rows)
wells = defaultdict(list)
for i, r in enumerate(rows):
    wells[r['group']].append(i)
BINS = [(1, 50), (51, 100), (101, 150), (151, 200), (201, 250), (251, 300), (301, 350), (351, 400), (401, 450)]


def load(path):
    d = np.load(path)
    assert d['sample_id'].tolist() == ids, path
    assert (d['truth'] == y).all(), path
    return d['tta'].argmax(1)


def summarize(name, paths, post):
    per = []
    for p in paths:
        pred = load(p)
        if post == 'track':
            q = pred.copy()
            for ix in order:
                q[ix] = embryo_logic(pred[ix])
            pred = q
        cls = []
        for c in range(3):
            tp = ((pred == c) & (y == c)).sum()
            pr, rc = tp / max((pred == c).sum(), 1), tp / max((y == c).sum(), 1)
            cls.append((pr, rc, 2 * pr * rc / max(pr + rc, 1e-9)))
        curve = []
        for a, b in BINS:
            k = (fr >= a) & (fr <= b)
            curve.append(((pred[k] == y[k]).mean(), (pred[k & (treat == 1)] == 1).mean(),
                          (pred[k & (treat == 0)] == 1).mean()))
        ok = 0
        for ix in wells.values():
            ix = np.array(ix)
            ix = ix[y[ix] != 2]
            ok += int(np.bincount(pred[ix], minlength=3)[:2].argmax() == treat[ix][0])
        per.append((np.array(cls), np.array(curve), ok))
    cls = np.mean([p[0] for p in per], 0)
    curve = np.mean([p[1] for p in per], 0)
    print(f'== {name} 8view/{post} (n={len(paths)})')
    for c, nm in enumerate(('NORMAL', 'NODAL', 'BOOM')):
        print(f'   {nm:6s} precision {cls[c, 0]:.3f} recall {cls[c, 1]:.3f} F1 {cls[c, 2]:.3f}')
    print('   frames  : accuracy / NODAL call in Nodal wells / NODAL call in Normal wells')
    for (a, b), (acc, det, fa) in zip(BINS, curve):
        print(f'   {a:3d}-{b:3d}: {acc:.3f} / {det:.3f} / {fa:.3f}')
    print(f'   wells correct by majority (of {len(wells)}):', [p[2] for p in per])


official = [base / 'predictions_selected.npz']
sevenb = sys.argv[2:]
for post in ('raw', 'track'):
    summarize('EmbryoNet (validation-selected time scale)', official, post)
    summarize('BioPano-7B', sevenb, post)
