"""Rebuild b-d from the self-trained checkpoint using the paper's bootstrap and layout."""
import csv
import json
from pathlib import Path
import numpy as np

repo = Path(__file__).resolve().parents[2]
Q = repo / 'outputs/00_reports/fig4/self26383_20261223/qpi'
meta = json.loads((Q/'protocol.json').read_text())['feature_files']
metrics = json.loads((Q/'lc_lda/lda_metrics.json').read_text())['encoders']
for t,n in [('LC',5997), ('CCy',2722)]:
    f = meta['BioDINO7B_to_'+t]
    assert f['checkpoint_sha256']=='a41516c0e3e1ab9ebb7dba65c75eea00b678b862f7e681a918593194d3363b7b'
    assert f['feature_shape']==[n,8192] and not any(f['backbone']['fp8'].values())
names={'BioDINO7B':'BioPano-7B','LC':'MorphoGenie-LC'}
lines={'H1975':'LUAD','H2170':'LUSC','H526':'SCLC'}
def scores(cm):
    a=2*np.diagonal(cm,axis1=-2,axis2=-1)/(cm.sum(-1)+cm.sum(-2))
    return np.concatenate([a,a.mean(-1,keepdims=True)],axis=-1)*100
rows=json.loads((Q/'all_scores.json').read_text())
assert len(rows)==620
with (Q/'comparison.csv').open('w',newline='') as dest:
    w=csv.writer(dest)
    w.writerow(['model','metric','observed_pct','bootstrap_sd_pp','p2.5','q1','median','q3','p97.5'])
    for enc,model in names.items():
        assert meta[enc+'_to_LC']['output_sha256']==metrics[enc]['feature_sha256']
        r,=[r for r in rows if r['task']=='LC' and r['encoder']==enc and r['head']=='linear_probe' and r['label_fraction']==1]
        cm=np.asarray(r['confusion'])
        assert list(cm.sum(1))==[597,600,603]
        v=scores(cm)
        assert abs(v[-1]-r['macro_f1']*100)<1e-9
        rng=np.random.default_rng(20261216)
        bs=scores(np.stack([rng.multinomial(row.sum(),row/row.sum(),size=100000) for row in cm],axis=1))
        for i,label in enumerate([*lines.values(),'Macro-F1']):
            w.writerow([model,label,v[i],bs[:,i].std(ddof=1),*np.percentile(bs[:,i],[2.5,25,50,75,97.5])])
        print(model,v)
with (Q/'lc_lda/lda_coordinates.csv').open() as fh:
    lda=[dict(encoder=names[r['encoder']],cell_path=r['path'],histology=lines[r['cell_line']],lda1=r['ld1'],lda2=r['ld2'])
         for r in csv.DictReader(fh) if r['split']=='test']
assert len(lda)==3600 and len({r['cell_path'] for r in lda})==1800
sil={names[e]:m['silhouette'] for e,m in metrics.items()}
with (Q/'lc_robustness/draw_scores.csv').open() as fh:
    draws=[dict(r,model=names[r['model']]) for r in csv.DictReader(fh) if r['model'] in names]
import sys
sys.path.insert(0,str(repo/'plot/fig4'))
from plot_qpi_lc_combined import draw
for wide in [True,False]:
    draw(wide, source=(Q,lda,sil,draws))
