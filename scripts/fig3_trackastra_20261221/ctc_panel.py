"""Show the original Fig. 3 subset alongside all five CTC folds, using matched seed 0."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

ROOT=Path('outputs/00_reports/biopano_ctc_scope_20261221')
with (ROOT/'fig3_ctc_5fold_seed0.csv').open(encoding='utf-8-sig') as f:
    rows=list(csv.DictReader(f))
names=[r['label'] for r in rows]
values=np.array([[float(r[f'fold{i}']) for i in range(5)]+[float(r['TRA_20'])] for r in rows])
assert len(rows)==12 and all(r['seed']=='0' for r in rows)
assert np.allclose(values[:,:5].mean(1),values[:,-1])
i=names.index('BioPano')
ranks=(values>values[i]).sum(0)+1
fig=plt.figure(figsize=(10.4,6.35),dpi=155)
matplotlib.rcParams.update({'pdf.fonttype':42,'svg.fonttype':'none'})
ink='#142e40'
muted='#466074'
accent='#ad4827'
fig.text(.039,.926,'End-to-end cell tracking',fontsize=18,weight='bold',color=ink)
fig.text(.039,.87,'CTC training data   /   TRA × 100   /   Same downstream seed (0) across all 12 encoders',fontsize=10.3,color=muted)
ax=fig.add_axes([.04,.184,.92,.62])
ax.set(xlim=(-2.15,6.75),ylim=(12.06,-1.26))
ax.axis('off')
xs=[.5,1.45,2.4,3.35,4.3,5.96]
for j,x in enumerate(xs):
    ax.text(x,-.84,'Fold '+str(j) if j<5 else 'All folds',weight='bold',ha='center',va='center',color=ink,fontsize=10)
    ax.text(x,-.29,'4 datasets' if j<5 else '20 datasets',ha='center',va='center',color=muted,fontsize=8.1)
ax.text(-2.1,-.7,'Encoder',weight='bold',va='center',color=ink,fontsize=10)
for r,name in enumerate(names):
    y=r+.53
    if r==i:
        ax.add_patch(Rectangle((-2.14,y-.475),8.81,.95,color='#fbeade',lw=0))
    ax.text(-2.1,y,name,color=accent if r==i else ink,va='center',fontsize=10,weight='bold' if r==i else 'normal')
    for j,x in enumerate(xs):
        v=values[r,j]
        win=(v==values[:,j].max())
        if win:
            ax.add_patch(Rectangle((x-.435,y-.435),.87,.87,color=accent if r==i else '#1e5966',lw=0))
        elif j==5 and r!=i:
            ax.add_patch(Rectangle((x-.55,y-.46),1.10,.92,color='#e9f3f5',lw=0))
        ax.text(x,y,f'{v:.2f}',ha='center',va='center',fontsize=9.8,
                color='white' if win else accent if r==i else ink,
                weight='bold' if win or r==i or j==5 else 'normal')
ax.vlines(5.07,-1.1,12,color='#acc5cb',lw=.9)
ax.hlines([.02,12.04],-2.14,6.67,color='#acc5cb',lw=.8)
fig.text(.039,.128,'BioPano ranks first on fold 0 and third across all 20 datasets.',color=accent,fontsize=11,weight='bold')
fig.text(.039,.083,'Dark cells mark column leaders. The overall score gives each dataset equal weight. Fold 0 is included in the overall score.',fontsize=8.7,color=muted)
fig.text(.039,.045,'BioPano uses archived E4880 ck26383 fold logs. Project cross-validation on public data. No submissions to the blind test server.',fontsize=8.2,color=muted)
for ext in ('pdf','png'):
    fig.savefig(ROOT/('CTC_folds_seed0.'+ext))
print('BioPano ranks',ranks)
