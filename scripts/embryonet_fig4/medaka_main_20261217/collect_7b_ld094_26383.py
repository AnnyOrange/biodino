"""Collect the suxin rerun for BioDINO-7B ld094 E4880 ck26383.

The model is scored on the same 19,414 released-label test rows used by the Medaka box plot.
The remote worker writes all 42,678 test predictions. We retain only rows whose released_class is
NORMAL, NODAL, or BOOM, then regenerate per-run and summary CSVs.
"""
import csv, json, subprocess, shutil
from pathlib import Path
import numpy as np
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'outputs/00_reports/fig4/embryonet/medaka_main_20261217'
REMOTE = 'suxin-8H100-1:/data_2/suxin/biodino_fig4_datasets/campaign/v2_7b_ld094_26383/results/'
STAGE = OUT / 'ld094_e4880_26383_rerun'
REMOTE_SHA = 'a41516c0e3e1ab9ebb7dba65c75eea00b678b862f7e681a918593194d3363b7b'

def pull():
    STAGE.mkdir(parents=True, exist_ok=True)
    subprocess.run(['rsync', '-a', '--exclude=run.log', REMOTE, str(STAGE / 'results') + '/'], check=True)

def main():
    pull()
    old = ROOT / 'outputs/00_reports/fig4/embryonet/medaka_7b_label_audit_20261217'
    rows = list(csv.DictReader((old / 'test_rows.csv').open()))
    ids = [r['sample_id'] for r in rows]
    keep = np.array([r['released_class'] in {'NORMAL', 'NODAL', 'BOOM'} for r in rows])
    assert len(rows) == 42678 and int(keep.sum()) == 19414
    truth = np.array([int(r['label']) for r in rows])
    reference = {'accuracy': 0.8627279282991656, 'macro_f1': 0.8332188268909845}
    per = [dict(mask='released', model='EmbryoNet', pct='reference', rep='released',
                accuracy=reference['accuracy'], macro_f1=reference['macro_f1'])]
    for pct in (25, 50, 75):
        for draw in range(10):
            p = STAGE / 'results' / f'frac_{pct:03d}' / 'frozen_attn_reg' / f'draw_{draw}' / 'predictions.npz'
            assert p.is_file(), p
            with np.load(p, allow_pickle=False) as z:
                assert z['sample_id'].tolist() == ids
                assert np.array_equal(z['truth'], truth)
                pred = z['tta'].argmax(1)
            per.append(dict(mask='released', model='BioPano-7B', pct=str(pct), rep=f'draw_{draw}',
                            accuracy=float((pred[keep] == truth[keep]).mean()),
                            macro_f1=float(f1_score(truth[keep], pred[keep], labels=[0,1,2], average='macro', zero_division=0))))
    for seed in (17, 23, 42):
        p = STAGE / 'results' / 'full' / 'frozen_attn_reg' / f'seed_{seed}' / 'predictions.npz'
        assert p.is_file(), p
        with np.load(p, allow_pickle=False) as z:
            assert z['sample_id'].tolist() == ids
            assert np.array_equal(z['truth'], truth)
            pred = z['tta'].argmax(1)
        per.append(dict(mask='released', model='BioPano-7B', pct='100', rep=f'main_seed_{seed}',
                        accuracy=float((pred[keep] == truth[keep]).mean()),
                        macro_f1=float(f1_score(truth[keep], pred[keep], labels=[0,1,2], average='macro', zero_division=0))))
    assert len(per) == 34
    with (STAGE / 'per_run.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, ['mask','model','pct','rep','accuracy','macro_f1']); w.writeheader(); w.writerows(per)
    summary = []
    for metric in ('accuracy','macro_f1'):
        summary.append(dict(mask='released', n=19414, pct='reference', runs=1, metric=metric,
                            mean=reference[metric], sd='', baseline=reference[metric], diff=0, above=0, lo=0, hi=0))
        for pct in (25,50,75,100):
            vals = np.array([float(r[metric]) for r in per if r['pct'] == str(pct)])
            base = reference[metric]
            summary.append(dict(mask='released', n=19414, pct=str(pct), runs=len(vals), metric=metric,
                                mean=float(vals.mean()), sd=float(vals.std(ddof=1)), baseline=base,
                                diff=float(vals.mean()-base), above=int((vals > base).sum()), lo='', hi=''))
    with (STAGE / 'summary.csv').open('w', newline='') as f:
        fields=['mask','n','pct','runs','metric','mean','sd','baseline','diff','above','lo','hi']
        w=csv.DictWriter(f, fields); w.writeheader(); w.writerows(summary)
    (STAGE / 'README.md').write_text(f'''# BioDINO-7B ld094 E4880 ck26383 Medaka rerun\n\nCheckpoint SHA256 `{REMOTE_SHA}` from `/data_2/suxin/biodino_eval_weights/7b_ld094_suxin_20261204/26383/teacher_checkpoint.pth`. This is a new self-trained checkpoint, so these values replace the earlier partner-checkpoint result only after review.\n\nProtocol follows the existing frozen_attn_reg pipeline, with the same 19,414 released-label test rows, 8-view TTA, internal validation epoch selection, 10 random embryo draws for 25/50/75%, and three seeds for 100%.\n''')
    print('wrote', STAGE, 'n=',len(per))
    print((STAGE/'summary.csv').read_text())
if __name__ == '__main__': main()
