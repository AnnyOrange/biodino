"""[Handoff copy 2026-11-27: paths from paths.py (--work); official predictions read from <work>/results
or ../reference/results; scoring code unchanged.] Score the medaka label-budget runs with the same paper metrics as score_v2.py."""
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np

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


def main():
    manifest = json.loads((V2 / 'medaka_manifest.json').read_text())
    classes = manifest['classes']
    rows = [r for r in manifest['rows'] if r['split'] == 'test']
    ids = [r['sample_id'] for r in rows]
    truth = np.array([r['label'] for r in rows])
    order = tracks(rows)
    runs = {('official (100%, selected time scale)', 'official', 0):
            RESULTS / 'medaka/official/predictions_selected.npz'}
    for path in sorted(OUT.glob('medaka/frac_*/*/draw_*/predictions.npz')):
        frac, dec, draw = path.parts[-4:-1]
        runs[(frac, dec, draw)] = path
    table = []
    for (frac, dec, draw), path in runs.items():
        with np.load(path) as d:
            assert d['sample_id'].tolist() == ids, path
            res = evaluate(str(path), truth, d['probability'], d['tta'], rows, classes, order)
        budget = {}
        if dec != 'official':
            budget = json.loads((path.parent / 'result.json').read_text())['label_budget']
        for key in ('8view/raw', '8view/track'):
            for part in ('all', 'early_frames_le250', 'late_frames_gt250'):
                e = res[key][part]
                table.append(dict(fraction=frac, decoder=dec, draw=draw, view_post=key, frames=part,
                                  train_embryos=budget.get('embryos', ''), train_frames=budget.get('frames', ''),
                                  accuracy=e['accuracy'], f_score_macro=e['f_score_macro'],
                                  **{f'recall_{c}': v for c, v in e['recall'].items()}))
    with (OUT / 'lowdata_long.csv').open('w', newline='') as f:
        keys = sorted({k for r in table for k in r}, key=lambda k: (k.startswith('recall'), k))
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(table)
    agg = defaultdict(list)
    for r in table:
        agg[(r['fraction'], r['decoder'], r['view_post'], r['frames'])].append(r)
    lines = ['| train embryos | decoder | view/post | frames | draws | embryos | accuracy | F-score |',
             '|' + '---|' * 8]
    for (frac, dec, v, part), rs in sorted(agg.items()):
        acc = [r['accuracy'] for r in rs]
        f = [r['f_score_macro'] for r in rs]
        emb = '/'.join(str(r['train_embryos']) for r in rs)
        lines.append(f'| {frac} | {dec} | {v} | {part} | {len(rs)} | {emb} | {np.mean(acc):.4f}±{np.std(acc):.4f} '
                     f'| {np.mean(f):.4f}±{np.std(f):.4f} |')
    (OUT / 'LOWDATA_SUMMARY.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
