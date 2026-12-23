"""Plot descriptive interim measurements. No imputation or data from the primary figure."""
from pathlib import Path
import csv

import numpy as np
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

out=Path('plot/fig3/tracking_20261221/preview_20261222')
def read(name):
    with (out/name).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

rows=read('identity_by_dataset.csv')
datasets=[r['dataset'] for r in rows]
have='ck25599' in rows[0]
bio='ck25599' if have else 'ck24575'
assert len(rows)==8 and sum(int(r['n']) for r in rows)==95559
links=have and (out/'linking_by_dataset.csv').exists()
ink='#172D43'
grey='#526A7A'
pink='#A41454'
ochre='#B66F00'
teal='#087E82'
colors={'official':grey,'gpfm':teal,'none':ochre,bio:pink}
symbols={'official':'o','gpfm':'s','none':'D',bio:'o'}
labels={'official':'DINOv3-7B','gpfm':'GPFM','none':'Trackastra without FM',bio:'E4880 '+bio}
mpl.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'font.size':9,
                     'text.color':ink,'xtick.color':grey,'ytick.color':ink,'axes.edgecolor':'#CAD6DF',
                     'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False})
width=13.5 if links else 8.4
fig=plt.figure(figsize=(width,5.95),facecolor='white')
fig.text(.28/width,.939,'BioPano E4880    /    CTC cell identity and linking' if links else 'BioPano E4880    /    Adjacent-frame cell identity',
         fontsize=15.5,weight='bold')
fig.text(.28/width,.889,'Interim EMA checkpoint  '+bio[2:]+'     ·     8 two-dimensional datasets     ·     GT cell locations     ·     Evaluation on sequence 01',color=grey,fontsize=9)
ys=np.arange(9)[::-1]
def panel(xpos,plen,header,subtitle,axislim,tick,values,reference,first=False):
    fig.text(xpos/width,.805,header,weight='bold',fontsize=11.3)
    fig.text(xpos/width,.762,subtitle,fontsize=8.4,color=grey)
    ax=fig.add_axes([xpos/width,.172,plen/width,.506])
    ax.set_xlim(axislim)
    ax.set_ylim(-.55,8.55)
    ax.xaxis.set_major_locator(MultipleLocator(tick))
    ax.set_yticks(ys, datasets+['Macro average'] if first else ['']*9)
    if first: ax.get_yticklabels()[-1].set_weight('bold')
    ax.tick_params(axis='y',length=0,pad=10)
    ax.tick_params(axis='x',length=3,labelsize=8.5)
    ax.grid(axis='x',color='#E1EAEE',lw=.6)
    ax.axhspan(-.47,.47,color='#EDF3F7',zorder=-2)
    handles=[]
    series={m:np.r_[v,np.mean(v)] for m,v in values.items()}
    for i,y in enumerate(ys):
        ax.plot([min(v[i] for v in series.values()),max(v[i] for v in series.values())],[y,y],
                color='#B3C4CD',lw=1.45,zorder=1)
    for m,v in series.items():
        offset={list(values)[0]:.115,reference:0,bio:-.115}[m] if not first else 0
        ax.scatter(v,ys+offset,s=43 if m==bio else 32,c=colors[m],marker=symbols[m],
                   edgecolor='white',linewidth=.75,zorder=5 if m==bio else 3)
        handles.append(Line2D([],[],lw=0,marker=symbols[m],ms=6,mfc=colors[m],mec='none',label=labels[m]))
    ax.legend(handles=handles,ncol=3,loc='lower left',bbox_to_anchor=(-.025,1.006),frameon=False,
              borderpad=0,handletextpad=.3,columnspacing=1.15,fontsize=8.1)
    for x,t,c in [(1.125,'E4880',pink),(1.37,'Δ vs '+('GPFM' if reference=='gpfm' else 'no FM'),grey)]:
        ax.text(x,1.036,t,transform=ax.transAxes,weight='bold',ha='right',fontsize=8,color=c)
    for i,y in enumerate(ys):
        weight='bold' if y==0 else 'normal'
        v=series[bio][i]
        ax.text(1.125,y,f'{v:.2f}',transform=ax.get_yaxis_transform(),ha='right',va='center',weight=weight,fontsize=8.65,color=pink)
        delta=v-series[reference][i]
        delta_label=f'{delta:+.3f}' if abs(delta)<0.005 else f'{delta:+.2f}'
        ax.text(1.37,y,delta_label,transform=ax.get_yaxis_transform(),ha='right',va='center',weight=weight,fontsize=8.65,color=grey)

panel(1.85,3.86,'A   Cell identity, Top-1 (%)','Frozen features   /   95,559 queries   /   Full next frame',
      (54.5,101),10,{m:[float(r[m]) for r in rows] for m in ['official','gpfm',bio]},'gpfm',True)
if links:
    traj=read('linking_by_dataset.csv')
    v={(r['model'],r['dataset']):float(r['LNK']) for r in traj}
    data={m:[v[m,d] for d in datasets] for m in ['official','none',bio]}
    x0=min(map(min,data.values()))
    panel(7.85,3.86,'B   Cell linking, LNK × 100','Matched Trackastra   /   8 seeds   /   Fitted on sequence 02',
          (np.floor(x0)-.6,100.5),2 if x0>86 else 5,data,'none')
centroid=np.mean([float(r['centroid']) for r in rows])
fig.text(.28/width,.066,f'Each dataset has equal weight. Nearest-centroid Top-1 is {centroid:.2f}%. Deltas are in percentage points.',fontsize=8.5,color=grey)
fig.text(.28/width,.029,'Interim results only. Identity matching excludes divisions and does not measure trajectory recovery.',fontsize=8.5,color=grey)
for ext in ['png','pdf']:
    temp=out/('interim.tmp.'+ext)
    fig.savefig(temp,dpi=200)
    temp.replace(out/('interim.'+ext))
plt.close(fig)
