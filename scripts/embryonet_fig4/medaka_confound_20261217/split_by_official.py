"""3-class accuracy / macro-F1 / balanced accuracy on frames with official labels (251-450) vs treatment-labelled frames (1-250)."""
import json, numpy as np
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score
C = '/data_2/suxin/biodino_fig4_datasets/campaign/v2_paper/'
rows = [r for r in json.load(open(C + 'medaka_manifest.json'))['rows'] if r['split'] == 'test']
ids = [r['sample_id'] for r in rows]; y = np.array([r['label'] for r in rows]); fr = np.array([r['frame'] for r in rows])
off = np.array([r['released_class'] != 'UNKNOWN' for r in rows])
files = {'EmbryoNet': 'results/medaka/official/predictions_selected.npz'}
files.update({f'BioPanoL_s{s}': f'results/medaka/frozen_attn_reg/seed_{s}/predictions.npz' for s in (17, 23, 42)})
for name, f in files.items():
    z = np.load(C + f); pos = {k: j for j, k in enumerate(z['sample_id'].tolist())}
    p = z['tta'][[pos[k] for k in ids]].argmax(1)
    for lab, m in [('all', np.ones(len(y), bool)), ('frames1-250', fr <= 250), ('frames251-450', fr > 250), ('official_label_frames', off)]:
        print(f'{name:14s} {lab:22s} n={m.sum():6d} acc={accuracy_score(y[m], p[m]):.4f} F1={f1_score(y[m], p[m], average="macro"):.4f} bal={balanced_accuracy_score(y[m], p[m]):.4f}')
    if name == 'EmbryoNet':
        released = {'NORMAL': 0, 'NODAL': 1, 'BOOM': 2}
        yo = np.array([released.get(r['released_class'], -1) for r in rows])
        print('  official labels == our labels on official frames:', (yo[off] == y[off]).mean())
