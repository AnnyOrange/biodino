"""Compare date-excluded and official well-disjoint protocols on identical held-out frames."""
import csv, sys
from pathlib import Path
import numpy as np
from scipy.special import softmax
from scipy.stats import spearmanr
from sklearn.metrics import r2_score
from sklearn.preprocessing import normalize
from sklearn.linear_model import Ridge

W=Path(__file__).resolve().parent
out=W/'regression'
out.mkdir(exist_ok=True)
rows=list(csv.DictReader((W/'subset.csv').open()))
dates=np.array([r['group'][:6] for r in rows])
well=np.array([r['group'] for r in rows])
track=np.array([r['group']+'#'+r['embryo'] for r in rows])
spl=np.array([r['split'] for r in rows])
normal=np.array([r['label']=='0' for r in rows])
time=np.array([(int(r['frame'])-1)/12 for r in rows])
dev=normal&(spl!='test')
test=normal&(spl=='test')
ds=sorted(set(dates[dev]))
assert set(dates[test])==set(ds) and not set(well[test])&set(well[dev])
assert len(set(track[test]))==46 and test.sum()==394 and dev.sum()==2041
ks=[1,3,5,10,20,50,100]
alphas=[.001,.01,.1,1.,10.]
def predict(x,i,j,methods):
    assert not set(well[i]) & set(well[j])
    res={}
    if 'kNN' in methods:
        s=x[j]@x[i].T
        order=np.argsort(-s,axis=1,kind='stable')[:,:max(ks)]
        sv=np.take_along_axis(s,order,axis=1)
        labels=time[i][order]
        for k in methods['kNN']:
            res['kNN',k]=(softmax(sv[:,:k]/.07,axis=1)*labels[:,:k]).sum(1)
    for a in methods['Ridge']:
        res['Ridge',a]=Ridge(alpha=a,solver='cholesky').fit(x[i],time[i]).predict(x[j])
    return res
preds=[]; tuning=[]; metrics=[]
for model in sys.argv[1:] or ['EN','L']:
    z=np.load(W/(model+'.npz'))
    assert list(z['ids'])==[r['sample_id'] for r in rows]
    x=normalize(z['x'].astype(float))
    for proto in ['date','well']:
        for fold in ds if proto=='date' else ['all']:
            if proto=='date':
                tr=dev&(dates!=fold); te=test&(dates==fold)
                inner=[(tr&(dates!=d),tr&(dates==d)) for d in ds if d!=fold]
            else:
                tr=dev; te=test
                inner=[(tr&(spl=='train'),tr&(spl=='validation'))]
            val={}
            for i,j in inner:
                for key,y in predict(x,i,j,dict(kNN=ks,Ridge=alphas)).items():
                    val.setdefault(key,[]).append(np.abs(y-time[j]).mean())
            best={m:min(g,key=lambda a:np.mean(val[m,a])) for m,g in [('kNN',ks),('Ridge',alphas)]}
            for (m,a),v in val.items():
                tuning.append(dict(model=model,protocol=proto,fold=fold,method=m,param=a,mae=np.mean(v),selected=int(best[m]==a)))
            ps=predict(x,tr,te,dict(kNN=sorted({20,best['kNN']}),Ridge=[best['Ridge']]))
            for m,a in [*best.items(),('fixed20',20)]:
                y=ps[('kNN' if m=='fixed20' else m),a]
                for ix,b in zip(np.flatnonzero(te),y):
                    preds.append(dict(protocol=proto,model=model,method=m,param=a,date=dates[ix],well=well[ix],track=track[ix],sample_id=rows[ix]['sample_id'],observed=time[ix],predicted=b))
                for d in sorted(set(dates[te])):
                    idx=dates[te]==d
                    t=time[te][idx]; yy=y[idx]; tracks=track[te][idx]
                    rho=[spearmanr(t[tracks==e],yy[tracks==e]).statistic for e in sorted(set(tracks)) if sum(tracks==e)>=3]
                    metrics.append(dict(protocol=proto,model=model,method=m,date=d,param=a,n_train=sum(tr),n_test=len(t),n_embryos=len(set(tracks)),mae=np.abs(t-yy).mean(),r2=r2_score(t,yy),rho=np.mean(rho)))
            print(model,proto,fold,best,flush=True)
summary=[]
for proto,model,m in sorted(set((r['protocol'],r['model'],r['method']) for r in metrics)):
    rr=[r for r in metrics if (r['protocol'],r['model'],r['method'])==(proto,model,m)]
    assert len(rr)==3
    summary.append(dict(protocol=proto,model=model,method=m,**{k:np.mean([r[k] for r in rr]) for k in ['mae','r2','rho']}))
for fn,data in [('predictions',preds),('validation',tuning),('by_date',metrics),('summary',summary)]:
    with (out/(fn+'.csv')).open('w') as f:
        w=csv.DictWriter(f,list(data[0]))
        w.writeheader()
        w.writerows(data)
