"""Official wells. All model selection on separate validation wells and anchor times only."""
import csv,sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.preprocessing import normalize
D=Path(__file__).resolve().parent/'dense_448'
rows=list(csv.DictReader((D/'subset.csv').open()))
def field(key): return np.array([r[key] for r in rows])
ids=field('sample_id')
well=field('group')
date=np.array([g[:6] for g in well])
track=np.array([r['group']+'#'+r['embryo'] for r in rows])
split=field('split')
frame=field('frame').astype(int)
t=(frame-1)/12
anchors=[3]+list(range(25,451,25))
test=split=='test'
assert (field('label')=='0').all() and len(set(ids))==len(ids)
assert set(frame[~test])==set(anchors) and set(frame[test])==set(range(3,451))
assert not set(well[~test])&set(well[test])
assert not set(well[split=='train'])&set(well[split=='validation'])
inter=test&~np.isin(frame,anchors)
assert len(set(frame[inter]))==429
def write(name,items):
    with (D/name).open('w') as stream:
        w=csv.DictWriter(stream, list(items[0]))
        w.writeheader()
        w.writerows(items)
def run(model):
    z=np.load(D/(model+'.npz'))
    assert np.array_equal(z['ids'],ids)
    x=normalize(z['x'].astype(float))
    validation=[]; scores=[]; gaps=[]; predictions=[]; summary=[]
    for grid in [anchors,[3,125,225,325,450]]:
        dev=(~test)&np.isin(frame,grid)
        tr=dev&(split=='train'); val=dev&(split=='validation')
        def fit(i,j,a): return Ridge(alpha=a,solver='cholesky').fit(x[i],t[i]).predict(x[j])
        losses={a:np.mean(abs(fit(tr,val,a)-t[val])) for a in [.001,.01,.1,1.,10.]}
        alpha=min(losses,key=losses.get)
        for a,v in losses.items():
            validation.append(dict(model=model,n_times=len(grid),alpha=a,validation_mae_h=v,selected=int(a==alpha),train_n=tr.sum(),val_n=val.sum()))
        yp=np.full(len(ids),np.nan)
        yp[test]=fit(dev,test,alpha)
        assert np.isfinite(yp[test]).all()
        for j in np.flatnonzero(test):
            predictions.append(dict(model=model,n_times=len(grid),sample_id=ids[j],well=well[j],embryo=track[j],frame=frame[j],time_h=t[j],pred_h=yp[j],seen_time=int(frame[j] in grid),common_interpolation=int(inter[j])))
        masks={'common429':inter}
        if len(grid)==19: masks.update(same19=test&~inter,all448=test)
        else: masks.update(all443=test&~np.isin(frame,grid))
        for tag,mask in masks.items():
            rec=[]
            for d in sorted(set(date[mask])):
                ix=mask&(date==d)
                rho=[]
                for k in np.unique(track[ix]):
                    v=ix&(track==k)
                    if v.sum()>=3: rho.append(spearmanr(t[v],yp[v]).statistic)
                r=dict(model=model,n_times=len(grid),subset=tag,date=d,alpha=alpha,n=ix.sum(),embryos=len(set(track[ix])),mae_h=abs(t[ix]-yp[ix]).mean(),r2=r2_score(t[ix],yp[ix]),rho=np.mean(rho),median_baseline_mae_h=abs(t[ix]-np.median(t[dev])).mean())
                scores.append(r); rec.append(r)
            entry=dict(model=model,n_times=len(grid),subset=tag,alpha=alpha,n=mask.sum(),embryos=len(set(track[mask])),time_points=len(set(frame[mask])),**{k:np.mean([r[k] for r in rec]) for k in ['mae_h','r2','rho','median_baseline_mae_h']})
            summary.append(entry)
            print(entry,flush=True)
        # Local rank within gaps, excluding short fragments. This does not assess five-minute accuracy.
        for a,b in zip(grid,grid[1:]):
            keep=test&(frame>a)&(frame<b)
            for k in sorted(set(track[keep])):
                idx=keep&(track==k)
                if idx.sum()>=.8*(b-a-1):
                    gaps.append(dict(model=model,n_times=len(grid),left=a,right=b,embryo=k,date=k[:6],n=idx.sum(),rho=spearmanr(t[idx],yp[idx]).statistic))
    for filename,table in [('validation',validation),('by_date',scores),('predictions',predictions),('summary',summary),('interval_ranks',gaps)]:
        write(model+'_'+filename+'.csv',table)
for model in sys.argv[1:]:run(model)

