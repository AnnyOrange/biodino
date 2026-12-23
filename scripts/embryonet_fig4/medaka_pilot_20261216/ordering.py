"""Time ordering and absolute times for exactly matched complete tracks."""
import csv,collections
import numpy as np
from plot import root, read, plt
fig,axes=plt.subplots(1,3,figsize=(8,2.9),gridspec_kw={'width_ratios':[1,1,.84]})
fig.subplots_adjust(left=.075,right=.97,bottom=.2,top=.83,wspace=.46)
table=[]
for j,(model,color,name) in enumerate([('EN','#6855cb','EmbryoNet'),('L','#f0632c','BioPano-L')]):
    groups=collections.defaultdict(list)
    for r in read(model+'_pred'):
        groups[r['embryo']].append((int(r['frame']),float(r['pred'])))
    tracks={k:np.array(sorted(g)) for k,g in groups.items() if len(g)==9}
    if j==0: ids=sorted(tracks)
    assert sorted(tracks)==ids
    t=np.array([tracks[k][:,1] for k in ids])
    x=np.array([s[0] for s in tracks[ids[0]]])
    rho=np.array([np.corrcoef(x,v.argsort().argsort())[0,1] for v in t])
    assert all(len(set(v))==9 for v in t)
    for k,v in zip(ids,rho):
        table.append(dict(model=name,embryo=k,date=k[:6],rho=v))
    print(name,'complete',len(ids),np.mean(rho),'MAE h',np.abs(t-x).mean()/12)
    ax=axes[j]
    xx=(x-1)/12
    ax.plot([0,38],[0,38],ls='--',lw=.8,color='#626978')
    ax.plot(xx,(t.T-1)/12,color=color,lw=.55,alpha=.2)
    ax.plot(xx,(np.median(t,axis=0)-1)/12,color=color,lw=1.6,marker='o',ms=3)
    ax.set(xlim=(0,38),ylim=(-12,50),xlabel='Elapsed time (h)',ylabel='Predicted time (h)',xticks=[0,10,20,30],yticks=[-10,0,10,20,30,40,50])
    ax.set_title(name,size=10,weight='bold',color=color)
    if j==0: base=rho
a=axes[2]
a.plot([0,1],np.vstack([base,rho]),lw=.6,color='#9da5b4',alpha=.55)
for i,(v,c) in enumerate([(base,'#6855cb'),(rho,'#f0632c')]):
    a.scatter([i]*len(v),v,s=7,color=c)
    a.text(i,1.048,f'{np.mean(v):.3f}',ha='center',size=8,color=c)
a.set(xlim=(-.35,1.35),ylim=(min(base.min(),rho.min())-.06,1.125),xticks=[0,1],xticklabels=['EmbryoNet','BioPano-L'],ylabel='Within-embryo Spearman ρ')
a.set_yticks([.8,.85,.9,.95,1.0])
a.set_title('Time ordering',size=10,weight='bold')
for ax in axes:
    ax.grid(axis='y',lw=.4,color='#e5e7ec')
    ax.set_axisbelow(True)
for ext in ['pdf','svg','png']:
    fig.savefig(root/('ordering.'+ext),dpi=300)
with open(root/'complete_tracks.csv','w') as f:
    w=csv.DictWriter(f,list(table[0]))
    w.writeheader()
    w.writerows(table)
