#!/usr/bin/env python3
"""CPU-only source audit and publisher PXCT human-reference reproduction.

Does not load an encoder, start a queue, or remove the user's evaluation pause.
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import numpy as np
from unified_ood_task_protocol import TASKS,INPUTS,PROTOCOL,admit
from prepare_ood_author_v2 import read_pxct_table
from dinov3.eval.eval_ood.author_metrics import pxct_confidence_metrics


def main():
    admissions={task:admit(task) for task in TASKS}
    from dinov3.eval.eval_ood.film_native import training_pairs
    film=json.loads((INPUTS/'film_spend.json').read_text())
    inputs,targets,pairing=training_pairs()
    if pairing!=film['pairing']:raise ValueError('FILM publisher pairing changed')
    for name,array in [('input',inputs),('target',targets)]:
        if hashlib.sha256(array.tobytes()).hexdigest()!=film['pairs_sha256'][name]:raise ValueError('FILM author patch data changed')
    del inputs,targets
    manifest=json.loads((INPUTS/'pxct_synapse.json').read_text())
    refs={}
    for group in ['C319','Y357']:
        rows=[r for r in manifest['records'] if r['group_id']==group]
        for modality in ['em','xr']:
            mean=np.array([r[modality+'_mean'] for r in rows])
            released=np.array([r[modality+'_category'] for r in rows])
            if not np.array_equal(np.floor(mean+.5),released):
                raise ValueError('Released MATLAB categories differ from decoded means')
            individual=np.array([r[modality+'_scores'] for r in rows])
            if not np.allclose(individual.mean(1),mean):
                raise ValueError('Expert scores differ from released mean')
        refs[group]=pxct_confidence_metrics([r['em_mean'] for r in rows],[r['xr_mean'] for r in rows])
    # Verify the published binary categorical codes as well as the four levels.
    for path in manifest['source_hashes']:
        table=read_pxct_table(path)
        for i,keep in enumerate(table['EMXRscored']):
            if not keep[0]:continue
            for modality in ['EM','XR']:
                expected='Syn' if table['avg'+modality][i][0]>=2.5 else 'noSyn'
                if table['avg'+modality+'2cat'][i][0]!=expected:
                    raise ValueError('Released binary category differs from paper threshold')
    payload=dict(protocol=PROTOCOL,scope='Input and annotation audit; no FM/DINOv3 model evaluation',
                 admissions=admissions,pxct_publisher_human_reference=refs,film_author_pairing_verified=pairing,
                 model_evaluation_run=False,FM_OOD_pause_changed=False)
    dest=ROOT/'outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924/OOD_AUTHOR_V2_INPUT_AUDIT.json'
    dest.write_text(json.dumps(payload,indent=2)+'\n')
    print(json.dumps({'report':str(dest),'tasks':list(admissions),'pxct_human_reference':refs},indent=2))

if __name__=='__main__':main()
