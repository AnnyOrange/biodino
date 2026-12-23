"""Raw 8-view Nodal scores, before any trajectory correction. Each embryo votes once per window."""
import csv,json
from collections import defaultdict
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve, f1_score

W=Path(__file__).resolve().parent
R=Path('results/medaka')
rows=[r for r in json.load(open('medaka_manifest.json'))['rows'] if r['split']=='test']
ids=[r['sample_id'] for r in rows]
y=np.array([r['label'] for r in rows])
assert len(ids)==len(set(ids))==42678
files={'EmbryoNet':R/'official/predictions_selected.npz'}
files.update({f'L_{s}':R/f'frozen_attn_reg/seed_{s}/predictions.npz' for s in [17,23,42]})
ps=[]
for name,path in files.items():
    z=np.load(path)
    assert z['sample_id'].tolist()==ids and np.array_equal(z['truth'],y)
    p=z['tta']
    np.testing.assert_allclose(p.sum(1),1,atol=.0001)
    print(name,'macro F1',f1_score(y,p.argmax(1),average='macro'))
    ps.append(p[:,1])
ps=np.stack(ps,1)
dates=sorted(set(r['group'][:6] for r in rows))
agg,detail=[],[]
for a,b in [(a,a+49) for a in range(1,451,50)]+[(1,250),(251,450)]:
    bins=defaultdict(list)
    for i,r in enumerate(rows):
        if a<=r['frame']<=b and y[i]!=2:
            bins[r['group'],r['embryo']].append(i)
    data=[]
    for (g,e),ix in sorted(bins.items()):
        assert len(set(y[ix]))==1
        row=dict(start=a,end=b,well=g,track=e,date=g[:6],label=y[ix[0]],n=len(ix))
        row.update(zip(files,ps[ix].mean(0)))
        detail.append(row)
        data.append(row)
    for date in dates+['pooled']:
        d=[r for r in data if date=='pooled' or r['date']==date]
        t=np.array([r['label'] for r in d])
        if len(set(t))<2: continue
        for name in files:
            s=[r[name] for r in d]
            fpr,tpr,_=roc_curve(t,s,drop_intermediate=False)
            agg.append(dict(start=a,end=b,date=date,model=name,control=sum(t==0),nodal=sum(t==1),
                            auc=roc_auc_score(t,s),tpr_at_fpr_05=max(tpr[fpr<=.05])))
    for col in ['auc','tpr_at_fpr_05']:
        vals=np.array([r[col] for r in agg if r['start']==a and r['end']==b and r['date']!='pooled']).reshape(-1,4)
        print(a,b,col,'matched mean',vals[:,0].mean().round(3),vals[:,1:].mean().round(3))
for fn,table in [('time_windows',agg),('time_embryos',detail)]:
    with open(W/(fn+'.csv'),'w') as f:
        w=csv.DictWriter(f,list(table[0]))
        w.writeheader()
        w.writerows(table)
