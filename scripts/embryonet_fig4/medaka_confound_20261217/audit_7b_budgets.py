"""Rescore the same 33 saved 8-view raw predictions using different evaluation masks."""
import csv, io, zipfile
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parents[3]/'outputs/00_reports'
P=R/'fig4/embryonet/medaka_7b_label_audit_20261217'
A=R/'hs0_hs6_1tb_5tb_fm14_20260924'
rows=list(csv.DictReader((P/'test_rows.csv').open()))
ids=[r['sample_id'] for r in rows]
y=np.array([int(r['label']) for r in rows])
f=np.array([int(r['frame']) for r in rows])
off=np.array([r['released_class']!='UNKNOWN' for r in rows])
assert len(set(ids))==42678 and off.sum()==19414
assert all(['NORMAL','NODAL','BOOM'][y[i]]==rows[i]['released_class'] for i in np.where(off)[0])
assert np.all(off[f>250]) and sum(off&(f<=250))==539
groups=sorted(set((r['group'],r['embryo']) for r in rows))
e=np.array([groups.index((r['group'],r['embryo'])) for r in rows])
bywell=np.array([sorted({r['group'] for r in rows}).index(g) for g,_ in groups])
masks={'all':f>=1,'released':off,'gt250':f>250,'assigned':~off}
reference=list(csv.DictReader((R/'fig4/fig4_panels_7b/fig4e_source_data.csv').open()))
preds={0:[np.array([int(r['embryonet_prediction']) for r in rows])],25:[],50:[],75:[],100:[]}
def load(source,pct,rep):
    z=np.load(source,allow_pickle=False)
    assert z['sample_id'].tolist()==ids and np.array_equal(z['truth'],y)
    t=z['tta']; assert t.shape==(42678,3) and np.allclose(t.sum(1),1,atol=.0001)
    preds[pct].append(t.argmax(1))
    names[pct].append(rep)
names={k:[] for k in preds}
names[0]=['released']
with zipfile.ZipFile(next((A/'7b_collab').glob('*xds*1209.zip.004'))) as archive:
    for pct in (25,50,75):
        for j in range(10):
            s=next(path for path in archive.namelist() if path.endswith(f'04_EmbryoNet_611/runs/frac_{pct:03d}/draw_{j}/biodino7b_frozen_attn_reg/final/predictions.npz'))
            load(io.BytesIO(archive.read(s)),pct,f'draw_{j}')
for seed in [17,23,42]:
    load(next(A.glob(f'collab_7b_fig3_fig4*/as_received/*/ld094/fig4/embryonet/results/medaka/*/seed_{seed}/predictions.npz')),100,f'main_seed_{seed}')
def score(c):
    tp=np.diagonal(c,axis1=-2,axis2=-1)
    return np.stack([tp.sum(-1)/c.sum((-2,-1)),(2*tp/np.maximum(c.sum(-2)+c.sum(-1),1)).mean(-1)],-1)
per=[]; summary=[]
for maskname,mask in masks.items():
    C=2 if maskname=='assigned' else 3
    def calc(c):
        a=score(c)
        if C==2:
            a[...,1]=(2*np.diagonal(c,axis1=-2,axis2=-1)/np.maximum(c.sum(-2)+c.sum(-1),1))[...,:2].mean(-1)
        return a
    for pct,pp in preds.items():
        cm=np.array([np.bincount(e[mask]*9+y[mask]*3+x[mask],minlength=len(groups)*9).reshape(-1,3,3) for x in pp])
        s=calc(cm.sum(1))
        if not pct: base=cm[0]; orig=s[0]
        if maskname=='all':
            for j,rep in enumerate(names[pct]):
                old=next(r for r in reference if r['post_processing']=='raw' and r['replicate']==rep and int(r['label_budget_pct'])==(pct or 100))
                assert np.max(np.abs(s[j]-np.array([float(old[k]) for k in ['accuracy','macro_f1']])))<.000051
        for j,rep in enumerate(names[pct]):
            per.append(dict(mask=maskname,model='BioPano-7B' if pct else 'EmbryoNet',pct=pct or 'reference',rep=rep,accuracy=s[j,0],macro_f1=s[j,1]))
        rng=np.random.default_rng(171226)
        # Paired test-embryo bootstrap of the run-mean difference, conditional on saved fits.
        w=rng.multinomial(len(groups),np.ones(len(groups))/len(groups),size=5000)
        diff=calc((w@cm.reshape(len(pp),len(groups),9)).reshape(len(pp),-1,3,3)).mean(0)-calc((w@base.reshape(len(groups),9)).reshape(-1,3,3))
        for k,metric in enumerate(['accuracy','macro_f1']):
            lo,hi=np.quantile(diff[:,k],[.025,.975])
            summary.append(dict(mask=maskname,n=int(mask.sum()),pct=pct or 'reference',runs=len(pp),metric=metric,mean=s[:,k].mean(),sd=s[:,k].std(ddof=1) if pct else '',baseline=orig[k],diff=s[:,k].mean()-orig[k],above=int(sum(s[:,k]>orig[k])),lo=lo,hi=hi))
            if metric=='macro_f1':print(maskname,pct,np.round(s.mean(0),4),int(sum(s[:,k]>orig[k])),np.round([lo,hi],4))
for name,t in [('per_run',per),('summary',summary)]:
    with (P/(name+'.csv')).open('w') as fp:
        wr=csv.DictWriter(fp,list(t[0])); wr.writeheader();wr.writerows(t)
