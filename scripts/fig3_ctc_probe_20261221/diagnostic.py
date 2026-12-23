"""Separate the three endpoints. Never fill a missing E4880 measurement with the collaborator's result."""
import csv, numpy as np, matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from pathlib import Path
from design import sets,models
OUT=Path('plot/fig3/tracking_20261221')
def read(p):
    with p.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
hit={(x['model'],x['dataset']):x for x in read(OUT/'data/cell_identity.csv')}
links=read(OUT/'data/cell_linking.csv')
catalog=read(OUT.parent/'fig3_20261215/data/models.csv')
colors=[r['color'] for r in catalog]
labels=[r['name'] for r in catalog]
ink='#172f44'; slate='#4e6476'; red='#a3304f'; dark='#176b69'
mpl.rcParams.update({'pdf.fonttype':42,'font.size':9,'text.color':ink,'axes.labelcolor':slate,
                     'xtick.color':slate,'ytick.color':ink,'axes.spines.top':False,'axes.spines.left':False,
                     'axes.spines.right':False,'axes.edgecolor':'#b9c7d1'})
def publish(fig,stem):
    for ext in ('pdf','png'):
        fig.savefig(OUT/(stem+'.'+ext),dpi=170)
    plt.close(fig)
def tracking(m):
    rows=[x for x in links if x['arm']==m]
    if len(rows)!=64:return
    return np.array([[[float(next(x for x in rows if x['dataset']==d and x['seed']==str(s))[k])
            for k in ('LNK','CT','TF')] for d in sets] for s in range(8)])*100
def point(ax,x,y,c):
    ax.scatter(x,y,s=30,color=c,zorder=4,linewidths=.4,edgecolors=ink)
def label(fig,x,y,t):fig.text(x,y,t,fontsize=11,weight='bold')
def axis(ax,n):
    ax.set(xlim=(0,102),ylim=(n-.5,-.5),xticks=[0,25,50,75,100])
    ax.grid(axis='x',color='#e0e5eb',lw=.65)
    ax.tick_params(axis='both',length=0,pad=4)
    ax.set_axisbelow(True)

fig=plt.figure(figsize=(11.25,6.45))
fig.text(.034,.928,'Cell identity matching and trajectory controls',fontsize=17,weight='bold')
fig.text(.034,.879,'CTC 2D   /   Sequence 01   /   Adjacent frames   /   95,559 continuing-cell queries   /   Equal weight per dataset',color=slate,fontsize=10)
label(fig,.034,.801,'a    Identity matching by dataset')
label(fig,.55,.801,'b    Frozen features, cosine 1-NN')
a=fig.add_axes([.179,.445,.306,.311])
b=fig.add_axes([.687,.195,.253,.562])
axis(a,8);axis(b,12)
a.set_yticks(range(8),sets);a.set_xlabel('Top-1 accuracy (%)')
for i,d in enumerate(sets):
    values=[100*float(hit['centroid',d]['chance']),100*float(hit['pixels',d]['top1']),100*float(hit['centroid',d]['top1'])]
    a.plot([min(values),max(values)],[i,i],color='#cad6df',lw=1,zorder=1)
    for v,c in zip(values,['#b3c5d0','#dd9432',dark]):point(a,v,i,c)
for j,(s,c) in enumerate(zip([f'{title}  {100*np.mean([float(hit[m,d][metric]) for d in sets]):.2f}' for title,m,metric in [('Chance','centroid','chance'),('Pixels','pixels','top1'),('Centroid','centroid','top1')]],['#b3c5d0','#dd9432',dark])):
    x=.046+j*.158
    a.scatter([x],[.338],s=33,c=c,transform=fig.transFigure,clip_on=False,linewidth=.5,edgecolor=ink)
    fig.text(x+.012,.338,s,va='center',fontsize=9)
b.set_yticks(range(12),labels);b.set_xlabel('Top-1 accuracy (%)')
for i,m in enumerate(models):
    if not all((m,d) in hit for d in sets):
        b.text(101,i,'Pending',va='center',ha='right',color=red,fontsize=9)
        continue
    v=np.mean([float(hit[m,d]['top1']) for d in sets])*100
    b.barh(i,v,color=colors[i],height=.56)
    b.text(v+1,i,f'{v:.2f}',va='center',color=ink,fontsize=8)
label(fig,.034,.267,'c    Trackastra without FM features')
fig.text(.034,.227,'Annotation-based linking, 8 seeds per dataset',fontsize=9,color=slate)
z=tracking('none')
assert z is not None
for i,(title,v) in enumerate(zip(['Linking (LNK)','Complete tracks (CT)','Track fractions (TF)'],z.mean((0,1)))):
    x=.034+i*.168
    fig.text(x,.161,f'{v:.2f}',fontsize=15,color=dark,weight='bold')
    fig.text(x,.127,title,fontsize=8.6)
fig.text(.034,.057,'Panels a and b test identity among known candidates. Panel c scores the graph, including divisions. Each score is multiplied by 100.',fontsize=9,color=slate)
fig.text(.034,.028,'For panel b, the embeddings use cell-centred image crops without explicit coordinates. The raw pixels and centroid are separate controls.',fontsize=8.6,color=slate)
publish(fig,'Tracking_controls')
if all(tracking(m) is not None for m in models):
    fig,axs=plt.subplots(1,3,figsize=(11.6,6.2),sharey=True)
    fig.subplots_adjust(left=.16,right=.975,top=.82,bottom=.18,wspace=.14)
    fig.text(.032,.93,'Cell linking with a shared Trackastra architecture',weight='bold',fontsize=16)
    fig.text(.032,.884,'CTC 2D   /   Frozen encoders   /   Train 02, evaluate 01   /   8 datasets and 8 paired training seeds',color=slate)
    for j,ax in enumerate(axs):
        axis(ax,13)
        ax.set_xlabel(['LNK × 100','CT × 100','TF × 100'][j])
        ax.set_yticks(range(13),['No FM']+labels)
        for i,m in enumerate(['none']+models):
            vals=tracking(m)[:,:,j].mean(1)
            ax.scatter(vals,np.arange(8)*.055+i-.19,color=slate,s=8,lw=0)
            point(ax,vals.mean(),i,(['#dddddd']+colors)[i])
    fig.text(.032,.059,'Small points show the dataset-averaged scores for each seed. Large points show means. BioPano uses the self-trained E4880 ck26383.',color=slate)
    publish(fig,'Tracking_complete')
