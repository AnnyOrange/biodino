"""HPA Task 3 single-cell-line sensitivity with fixed gallery."""
from pathlib import Path
import pandas as pd,numpy as np
W=Path('outputs/02_eval_runs/fig3_expand_20261221')
O=Path('plot/fig3/expansion_20261221')
d=pd.read_csv(W/'data/chammi_task3.csv',dtype=str)
assert (d.groupby('group')[['context','source','label']].nunique()==1).all().all()
d=d.drop_duplicates('group').set_index('group')
r=pd.read_csv(O/'scores.csv',index_col=0)
models=list(r.columns[:11])
focus=[k for k in ['ck22527','ck24575','ck26383'] if pd.notna(r.loc['HPA T3 Hit@1',k])]
values={}
for model in models+focus:
    with np.load(W/'results'/model/'chammi_task3'/(model+'.npz')) as a:
        m=d.loc[a['query']]
        assert np.array_equal(m.label.to_numpy(),a['label'])
        assert np.array_equal(m.source.to_numpy(),a['cluster'])
        assert m.index.is_unique and len(m)==len(d)
        for k in ('ap','hit'):
            values[model,k]=pd.Series(a[k],index=m.index).reindex(d.index)
rows=[]
for metric,f in [('Hit@1','hit'),('mAP','ap')]:
    df=pd.DataFrame({k:values[k,f] for k in models+focus})
    def score(keep,tag):
        s=df[keep].groupby(d.label[keep]).mean().mean()*100
        ref=s[models].idxmax()
        fixed=r.loc['HPA T3 '+metric,'leader']
        rows.append(dict(metric=metric,selection=tag,wells=int(keep.sum()),leader=ref,top=s[ref],fixed_ref=fixed,
                         **s.to_dict(),**{k+'_gap':s[k]-s[ref] for k in focus},**{k+'_vs_fixed':s[k]-s[fixed] for k in focus}))
        if tag=='all':assert np.allclose(s,r.loc['HPA T3 '+metric,models+focus].astype(float))
    score(d.label.notna(),'all')
    for lab in sorted(d.label.unique()):score(d.label==lab,'only '+lab)
    for line in sorted(d.context.unique()):
        assert d.label[d.context!=line].nunique()==3
        score(d.context!=line,'omit '+line)
res=pd.DataFrame(rows)
res.to_csv(O/'hpa_t3_sensitivity.csv',index=False)
print(res.loc[res.metric=='Hit@1',['selection','wells','leader','top','ck22527','ck24575','ck24575_gap','ck24575_vs_fixed']].round(3).to_string(index=False))
