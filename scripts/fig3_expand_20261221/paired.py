"""Conditional paired bootstrap against each observed FM leader. Fixed gallery."""
from pathlib import Path
import numpy as np,pandas as pd
W=Path('outputs/02_eval_runs/fig3_expand_20261221/results')
O=Path('plot/fig3/expansion_20261221')
old=O.parent/'retrieval_candidates_20261221'
scores=pd.read_csv(O/'scores.csv',index_col=0)
rows=[]
def vectors(model,t):
    metric='hit' if t.endswith('Hit@1') else 'ap'
    if t.startswith('HPA'):
        sub={'T1':'chammi','T3':'chammi_task3','gene':'hpa_gene'}[t.split()[1]]
        p=W/model/sub/(model+'.npz')
        if not p.exists():
            name=model if model!='official' else 'dinov3_official_7b_fp8off_ck0'
            p=old/sub/(name+'.npz')
        a=np.load(p)
        return a['query'],a['cluster'],a['label'],a[metric]
    if t.startswith('moa'):
        a=np.load(W/model/'bbbc021'/(t.split()[0]+'.npz'))
        ids=a['query']
        return ids,np.array([k.split('@')[0] for k in ids]),a['label'],a[metric]
    if t.startswith('GlaS') or t.startswith('cross_patient'):
        a=np.load(W/model/'glas'/'grade5.npz')
        if t.startswith('GlaS'):return a['ids'],a['group'],a['labels'],a[metric]
        b=np.load(W/model/'glas'/'cross_patient_grade.npz')
        assert np.array_equal(a['ids'],b['query'])
        return a['ids'],a['group'],b['label'],b[metric]
    if t.startswith('derma'):
        if t.endswith('accuracy'):
            a=np.load(W/model/'dermamnist'/'classification.npz')
            return a['ids'],a['ids'],a['target'],a['target']==a['pred']
        a=np.load(W/model/'dermamnist'/'test_train.npz')
        return a['ids'],a['ids'],a['label'],a[metric]
    return None
for task in scores.index:
    ref=scores.loc[task,'leader']
    z=vectors(ref,task)
    if z is None:continue
    ids,group,labels,x=z
    unique,g=np.unique(group,return_inverse=True)
    labs=np.unique(labels)
    rng=np.random.default_rng(20261221)
    if len(unique)==len(ids):
        counts=np.zeros((2000,len(unique)))
        for l in labs:
            ix=g[labels==l]
            counts[:,ix]=rng.multinomial(len(ix),np.ones(len(ix))/len(ix),size=2000)
    else:
        counts=rng.multinomial(len(unique),np.ones(len(unique))/len(unique),size=2000)
    w=counts[:,g].astype('float64')
    for l in labs:
        ix=labels==l
        n=w[:,ix].sum(1,keepdims=True)
        w[:,ix]/=np.where(n>0,n,np.nan)
    w=w[np.isfinite(w).all(1)]*(100/len(labs))
    for ck in ('ck22527','ck24575','ck26383'):
        if pd.isna(scores.loc[task,ck]):continue
        b=vectors(ck,task)
        assert all(np.array_equal(i,j) for i,j in zip(z[:3],b[:3])),(task,ck,ref)
        y=b[-1]
        delta=y.astype(float)-x.astype(float)
        gap=100*np.mean([delta[labels==l].mean() for l in labs])
        assert np.isclose(gap,scores.loc[task,ck]-scores.loc[task,ref],atol=1.e-5),(task,ck,ref,gap)
        draws=w@delta
        lo,hi=np.percentile(draws,[2.5,97.5])
        rows.append(dict(task=task,checkpoint=ck,ref=ref,groups=len(unique),gap=gap,low=lo,high=hi,
                         n_valid=len(draws),n_requested=2000,sd=np.std(w@y,ddof=1),ref_sd=np.std(w@x,ddof=1)))
def remaining(t,model):
    if t=='CellFMCount R2':
        a=np.load(W/model/'cellfm/regression.npz')
        return a['ids'],a['ids'],a['target'].astype(float),a['pred'].astype(float)
    sub=t.split()[0]
    path=W/model/sub
    if t.endswith('Dice') and not (path/'segmentation.npz').exists():
        path=W/model/(sub+'_dense')
    meta=np.load(W.parent/'data'/(sub+'.npz'))
    test=meta['split']!='train'
    ids=meta['ids'][test]
    group=meta['group'][test] if sub=='glas' else np.array([i.split('_')[1] for i in ids])
    if t.endswith('Dice'):
        a=np.load(path/'segmentation.npz')
        labels=np.zeros(len(ids))
        val=a['dice'].astype(float)
    else:
        a=np.load(path/'classification.npz')
        labels=a['target']
        val=(a['target']==a['pred']).astype(float)
    assert np.array_equal(a['ids'],ids)
    return ids,group,labels,val
for task in ['glas balanced accuracy','glas foreground Dice','bbbc039 foreground Dice','nuclei672 foreground Dice','CellFMCount R2']:
    ref=scores.loc[task,'leader']
    z=remaining(task,ref)
    ids,group,labels,x=z
    unique,g=np.unique(group,return_inverse=True)
    rng=np.random.default_rng(20261221)
    w=rng.multinomial(len(unique),np.ones(len(unique))/len(unique),size=2000)[:,g].astype(float)
    if task=='CellFMCount R2':
        mu=w@labels/w.sum(axis=1)
        denom=(w*(labels[None,:]-mu[:,None])**2).sum(axis=1)
        def stat(v):
            return 100*(1-np.sum((v-labels)**2)/np.sum((labels-labels.mean())**2)),100*(1-(w@((v-labels)**2))/denom)
    else:
        labs=np.unique(labels)
        for lab in labs:
            ix=labels==lab
            n=w[:,ix].sum(1,keepdims=True)
            w[:,ix]/=np.where(n>0,n,np.nan)
        w=w[np.isfinite(w).all(1)]*(100/len(labs))
        def stat(v):
            return 100*np.mean([v[labels==k].mean() for k in labs]),w@v
    base,dx=stat(x)
    for ck in ('ck22527','ck24575','ck26383'):
        if pd.isna(scores.loc[task,ck]):continue
        b=remaining(task,ck)
        assert all(np.array_equal(i,j) for i,j in zip(z[:3],b[:3]))
        score,dy=stat(b[-1])
        assert np.allclose([base,score],scores.loc[task,[ref,ck]].astype(float),atol=1e-5)
        lo,hi=np.percentile(dy-dx,[2.5,97.5])
        rows.append(dict(task=task,checkpoint=ck,ref=ref,groups=len(unique),gap=score-base,low=lo,high=hi,
                         n_valid=len(dy),n_requested=2000,sd=np.std(dy,ddof=1),ref_sd=np.std(dx,ddof=1)))
df=pd.DataFrame(rows)
df.to_csv(O/'paired.tmp',index=False)
(O/'paired.tmp').replace(O/'paired.csv')
print(df.round(3).to_string(index=False))
