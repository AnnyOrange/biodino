"""Dual-axis Medaka figure and a four-budget box plot with every fit visible."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.backends.backend_pdf import PdfPages

O=Path(__file__).resolve().parents[3]/'outputs/00_reports/fig4/embryonet'
src=O/'medaka_main_20261217'
out=src/'07_dual_axis'
out.mkdir(exist_ok=True)
for f in (Path.home()/'.local/share/fonts/fig3-arial').glob('Arial*.TTF'):
    font_manager.fontManager.addfont(f)
plt.rcParams.update({'font.family':['Arial','DejaVu Sans'],'font.size':8.5,'pdf.fonttype':42,
    'svg.fonttype':'none','axes.linewidth':.7,'axes.spines.top':False,'axes.labelpad':6,
    'xtick.major.width':.65,'ytick.major.width':.65,'xtick.major.size':3,'ytick.major.size':3,
    'axes.edgecolor':'#27354a','axes.labelcolor':'#203148','text.color':'#203148',
    'xtick.color':'#203148','ytick.color':'#203148'})
raw=list(csv.DictReader((src/'per_run.csv').open()))
s=list(csv.DictReader((src/'summary.csv').open()))
assert len(raw)==34 and all(r['mask']=='released' for r in raw)
assert all(r['n']=='19414' for r in s)
xx=np.arange(4); pct=[25,50,75,100]; counts=[152,305,459,611]
keys=['accuracy','macro_f1'];names=['Accuracy','Macro-F1']
colors=['#006C91','#C2501D']; fills=['#C6E7F0','#FADBC7']; markers=['o','D']
ink='#27354a';dash=(0,(4.2,2.6))
vals=[]; refs=[]; stats=[]
for i,m in enumerate(keys):
    v=[np.array([100*float(r[m]) for r in raw if r['pct']==str(x)]) for x in pct]
    assert [len(a) for a in v]==[10,10,10,3]
    vals.append(v)
    refs.append(float(next(r[m] for r in raw if r['model']=='EmbryoNet'))*100)
    for x,n,a in zip(pct,counts,v):
        row=next(r for r in s if r['metric']==m and r['pct']==str(x))
        assert np.isclose(a.mean(),float(row['mean'])*100) and np.isclose(refs[-1],float(row['baseline'])*100)
        q1,med,q3=np.percentile(a,[25,50,75])
        stats.append(dict(metric=m,budget=x,embryos=n,fits=len(a),mean=a.mean(),q1=q1,median=med,q3=q3,reference=refs[-1]))
with (out/'statistics_percent.csv').open('w') as f:
    w=csv.DictWriter(f,list(stats[0]));w.writeheader();w.writerows(stats)
def configure(ax,i,lim,ticks):
    ax.set_ylim(*lim);ax.set_yticks(ticks)
    ax.tick_params(axis='y',colors=colors[i],pad=4)
    ax.set_ylabel(names[i]+' (%)',color=colors[i],fontsize=9.5,fontweight='bold')
    ax.spines['left' if i==0 else 'right'].set_color(colors[i])
    ax.spines['right' if i==0 else 'left'].set_visible(False)
    if i:ax.spines['bottom'].set_visible(False)
    else:
        ax.set_axisbelow(True);ax.grid(axis='y',lw=.45,color='#E0E7EC')
def legend(fig,mode):
    items=[Line2D([],[],color=c,lw=1.65 if mode=='curve' else 0,marker=mr,ms=5.4 if i==0 else 4.8,mew=.6,mec='white',label='BioPano-7B  '+names[i]) for i,(mr,c) in enumerate(zip(markers,colors))]
    items.append(Line2D([],[],color=ink,lw=1.1,ls=dash,label='EmbryoNet'))
    fig.legend(handles=items,loc='upper center',bbox_to_anchor=(.5,.982),frameon=False,ncol=3,
        handlelength=1.85,handletextpad=.48,columnspacing=1.65,fontsize=8.2)
def dual(box=False):
    fig,ax=plt.subplots(figsize=(5.27,3.48 if not box else 3.94))
    fig.subplots_adjust(left=.119,right=.881,bottom=.206 if not box else .225,top=.846)
    axes=[ax,ax.twinx()]
    lim,ticks=((56,96),range(60,96,5)) if box else ((69,92),range(70,91,5))
    ax.set_xlim(-.68 if box else -.5,3.65 if box else 3.52)
    for i,b in enumerate(axes):
        configure(b,i,lim,ticks)
        c=colors[i];r=refs[i]
        b.axhline(r,color=c,lw=1.02,ls=dash,alpha=.83,zorder=1)
        b.text((-.64 if box else -.46),r,f'{r:.2f}',color=c,fontsize=7.6,ha='left',va='center',
               bbox=dict(facecolor='white',pad=.65,edgecolor='none'),zorder=6)
        v=vals[i];mu=np.array([a.mean() for a in v])
        if not box:
            b.plot(xx,mu,color=c,marker=markers[i],lw=1.65,ms=[6,5.3][i],mew=.75,mec='white',zorder=4)
            for j,y in enumerate(mu):
                # Place the two rightmost F1 labels below their dashed reference.
                dy=9.4 if not i else (-15.3 if j==2 else -19.5 if j==3 else -10.8)
                dx=((-7 if j==0 else -3) if not i else (7 if j==1 else 0))
                b.annotate(f'{y:.2f}',(j,y),xytext=(dx,dy),textcoords='offset points',ha='center',
                        va='center',color=c,fontsize=8.3,fontweight='bold',zorder=5,bbox=dict(fc='white',ec='none',pad=.32))
        else:
            draw_boxes(b,v,i,xx+(-.18 if not i else .18),.195)
    assert np.allclose(axes[0].get_ylim(),axes[1].get_ylim())
    ax.set_xticks(xx,[f'{x}%\n{n}' for x,n in zip(pct,counts)])
    ax.set_xlabel('Training budget (% and number of embryos)',fontsize=9)
    legend(fig,'box' if box else 'curve')
    if box:fig.text(.5,.025,'25–75%   10 subset draws each      /      100%   3 training seeds',ha='center',fontsize=7.6,color='#4d6071')
    return fig
def draw_boxes(ax,v,i,pos,width):
    c=colors[i]
    bp=ax.boxplot(v,positions=pos,widths=width,showfliers=False,patch_artist=True,manage_ticks=False,
        boxprops=dict(facecolor=fills[i],edgecolor=c,lw=.85),
        medianprops=dict(color=c,lw=1.1),capprops=dict(color=c,lw=.8),
        whiskerprops=dict(color=c,lw=.8),zorder=2)
    assert len(bp['boxes'])==4
    for j,a in enumerate(v):
        x=pos[j]+width*.88
        # Deterministic placement for all fits, including full-data seeds.
        off=np.random.default_rng(101+j).permutation(np.linspace(-width*.23,width*.23,len(a)))
        ax.scatter(x+off,a,s=10,color=c,alpha=.8,ec='white',lw=.32,zorder=4)
        ax.plot(pos[j],a.mean(),markers[i],ms=4.5,mfc=c,mec='white',mew=.55,zorder=5)
def boxes(indices):
    both=len(indices)==2
    fig,axs=plt.subplots(1,len(indices),figsize=(7.2 if both else 3.78,3.32),squeeze=False)
    fig.subplots_adjust(left=.084 if both else .148,right=.977,top=.823,bottom=.25,wspace=.29)
    for b,i in zip(axs.flat,indices):
        configure(b,0,(56,96),range(60,96,5))
        b.set_ylabel(names[i]+' (%)',color=colors[i])
        b.spines['left'].set_color(colors[i]);b.tick_params(axis='y',colors=colors[i])
        b.set_xlim(-.48,3.52)
        b.axhline(refs[i],lw=1.05,ls=dash,color=ink)
        draw_boxes(b,vals[i],i,xx-.10,.29)
        b.set_xticks(xx,[f'{x}%\n{n}' for x,n in zip(pct,counts)])
        b.set_xlabel('Training budget (% and number of embryos)')
        handles=[Line2D([],[],color=colors[i],marker=markers[i],ls='',label='Mean',ms=4.5),
            Line2D([],[],color=colors[i],marker='o',ms=3.2,ls='',alpha=.76,label='Individual fits'),
            Line2D([],[],color=ink,ls=dash,lw=1.05,label='EmbryoNet')]
        b.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,1.025),ncol=3,frameon=False,handlelength=1.45,handletextpad=.45,columnspacing=1.4,fontsize=7.6)
    fig.text(.5,.022,'25–75%   10 subset draws each      /      100%   3 training seeds',ha='center',size=7.25,color='#536476')
    return fig
with PdfPages(out/'comparison.pdf') as pdf:
    for title,fig in [('dual_axis',dual()),('dual_axis_boxes',dual(True)),('boxes_both',boxes([0,1])),('boxes_accuracy',boxes([0])),('boxes_macro_f1',boxes([1]))]:
        if title in ('dual_axis','dual_axis_boxes','boxes_both'):pdf.savefig(fig)
        for ext in ['svg','pdf','png']:
            p=out/(title+'.'+ext);fig.savefig(p,dpi=300)
            if title=='dual_axis':(O/('medaka_19414_biopano7b_dual_axis.'+ext)).write_bytes(p.read_bytes())
        plt.close(fig)
