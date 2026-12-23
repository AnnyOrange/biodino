"""Exploratory check of time interpolation on held-out wells and held-out time points."""
from pathlib import Path
import csv
import numpy as np
from sklearn.preprocessing import normalize
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score

p = Path(__file__).resolve().parent
rows = list(csv.DictReader((p/'subset.csv').open()))
frames = np.array([int(r['frame']) for r in rows])
split = np.array([r['split'] for r in rows])
groups = np.array([r['group'] for r in rows])
date = np.array([g[:6] for g in groups])
normal = np.array([r['label']=='0' for r in rows])
t = (frames-1)/12
dev = normal & (split!='test') & np.isin(frames, [25,125,225,325,425])
test = normal & (split=='test') & np.isin(frames, [75,175,275,375])
assert not set(frames[dev]) & set(frames[test]) and not set(groups[dev]) & set(groups[test])
tr, va = dev & (split=='train'), dev & (split=='validation')
print('frames',tr.sum(),va.sum(),test.sum(),'test tracks',len({(r['group'],r['embryo']) for r,m in zip(rows,test) if m}))
points=[]; scores=[]
for m in ['EN','L']:
    z = np.load(p/(m+'.npz'))
    assert z['ids'].tolist()==[r['sample_id'] for r in rows]
    x=normalize(z['x'].astype(float))
    def predict(a,i,j):
        return Ridge(alpha=a,solver='cholesky').fit(x[i],t[i]).predict(x[j])
    loss={a:abs(predict(a,tr,va)-t[va]).mean() for a in [.001,.01,.1,1.,10.]}
    a=min(loss,key=loss.get)
    pred=predict(a,dev,test)
    for idx,v in zip(np.where(test)[0],pred):
        points.append(dict(model=m, sample_id=rows[idx]['sample_id'],well=groups[idx],track=rows[idx]['embryo'],frame=frames[idx],observed=t[idx],predicted=v))
    for d in sorted(set(date[test])):
        mask=date[test]==d
        y=t[test][mask]
        scores.append(dict(model=m,date=d,alpha=a,n=sum(mask),mae=abs(y-pred[mask]).mean(),r2=r2_score(y,pred[mask]),median_baseline_mae=abs(y-np.median(t[dev])).mean()))
    print(m,'alpha',a,[(k,np.mean([r[k] for r in scores if r['model']==m])) for k in ['mae','r2','median_baseline_mae']])
for name,data in [('interpolation_predictions',points),('interpolation_scores',scores)]:
    with open(p/'regression'/(name+'.csv'),'w') as stream:
        w=csv.DictWriter(stream,list(data[0]))
        w.writeheader()
        w.writerows(data)
