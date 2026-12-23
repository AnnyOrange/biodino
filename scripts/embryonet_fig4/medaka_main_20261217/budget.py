from pathlib import Path
import csv, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.backends.backend_pdf import PdfPages
for f in (Path.home()/'.local/share/fonts/fig3-arial').glob('Arial*.TTF'):font_manager.fontManager.addfont(f)
plt.rcParams.update({'font.family':['Arial','DejaVu Sans'],'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,'font.size':8,'pdf.fonttype':42,'svg.fonttype':'none','axes.axisbelow':True,'xtick.major.size':3,'ytick.major.size':3,'xtick.major.width':.6,'ytick.major.width':.6,'axes.labelpad':5,'axes.edgecolor':'#243340','text.color':'#162836','axes.labelcolor':'#162836'})
O=Path(__file__).resolve().parents[3]/'outputs/00_reports/fig4/embryonet'
A=O/'medaka_main_20261217';D=O/'medaka_7b_label_audit_20261217'
def read(n):return [v for v in csv.DictReader((D/n).open()) if v['mask']=='released']
runs=read('per_run.csv');summary=read('summary.csv')
assert len(runs)==34 and len(summary)==10 and all(r['n']=='19414' for r in summary)
def write(name,rr):
 with (A/name).open('w') as f:
  w=csv.DictWriter(f,list(rr[0]));w.writeheader();w.writerows(rr)
write('per_run.csv',runs);write('summary.csv',summary)
blue='#107688';orange='#D35B27';ink='#172e43';grid='#e1e8eb'
pct=[25,50,75,100];num=[152,305,459,611];xx=np.arange(4)
labels={'accuracy':'Accuracy','macro_f1':'Macro-F1'}
def draw(ax,m,style):
 r=[v for v in summary if v['metric']==m and v['pct']!='reference']
 v=[100*np.array([float(x[m]) for x in runs if x['pct']==str(p)]) for p in pct]
 mu=np.array([x.mean() for x in v]);sd=np.array([x.std(ddof=1) for x in v])
 ref=100*float(r[0]['baseline'])
 assert np.allclose(mu,[100*float(x['mean']) for x in r])
 ticks=[f'{p}%\n{n}' for p,n in zip(pct,num)]
 ax.tick_params(labelsize=8)
 if style in ['04_interval','05_dumbbell']:
  ax.set_yticks(xx,[f'{p}%  ({n})' for p,n in zip(pct,num)])
  ax.set_ylim(3.55,-.55);ax.tick_params(axis='y',length=0,pad=5)
  ax.set_title(labels[m],loc='left',fontsize=9,pad=7,fontweight='bold')
  ax.grid(axis='x',color=grid,lw=.45);ax.spines['left'].set_visible(False)
  if style=='04_interval':
   delta=mu-ref;lo,hi=[np.array([float(d[k])*100 for d in r]) for k in ['lo','hi']]
   ax.axvline(0,ls=(0,(3,2)),color=orange,lw=1.05)
   ax.errorbar(delta,xx,xerr=[delta-lo,hi-delta],fmt='o',color=blue,ms=4.3,lw=1.1,capsize=2)
   ax.set(xlim=(-20,10),xticks=[-20,-15,-10,-5,0,5,10],xlabel='Difference from EmbryoNet (percentage points)')
   for j,a in enumerate(delta):ax.text(9.8,j,f'{a:+.2f}',va='center',ha='right',size=7,color=ink)
  else:
   ax.set(xlim=(69,94),xticks=[70,75,80,85,90],xlabel=labels[m]+' (%)')
   for j,a in enumerate(mu):
    ax.plot([ref,a],[j,j],color='#9aaeb8',lw=1.5)
    ax.plot(ref,j,'D',color=orange,ms=4);ax.plot(a,j,'o',color=blue,ms=4.6)
    ax.text(a+(.66 if a>ref else -.66),j,f'{a:.1f}',ha='left' if a>ref else 'right',va='center',color=blue,size=7.5)
  return
 ax.set(xlim=(-.58,3.41),ylim=(56,96),yticks=[60,70,80,90],ylabel=labels[m]+' (%)',xlabel='Training budget (% and number of embryos)')
 ax.set_xticks(xx,ticks);ax.grid(axis='y',color=grid,lw=.45)
 ax.axhline(ref,color=orange,ls=(0,(4,2)),lw=1.12,zorder=2)
 ax.text(3.405,ref-1.12,f'{ref:.1f}',color=orange,fontsize=7,ha='right',va='top',bbox=dict(facecolor='white',edgecolor='none',pad=.25))
 if style in ['01_curve','02_ribbon','03_boxes','06_points']:
  if style=='02_ribbon':ax.fill_between(xx,mu-sd,mu+sd,color=blue,alpha=.15,lw=0)
  if style=='03_boxes':
   ax.boxplot(v[:3],positions=xx[:3]-.07,widths=.32,patch_artist=True,boxprops=dict(facecolor='#d6ecee',edgecolor=blue,lw=.85),medianprops=dict(color=ink,lw=1),whiskerprops=dict(color=blue,lw=.8),capprops=dict(color=blue,lw=.8),showfliers=False,manage_ticks=False)
  if style!='02_ribbon':
   for j,a in enumerate(v):
    offset=np.random.default_rng(121+j).permutation(np.linspace(-.108,.108,len(a)))
    if style=='03_boxes' and j<3:offset=offset*.42+.2
    ax.scatter(j+offset,a,s=10,color='#6baeb8',ec='white',lw=.38,zorder=3,alpha=.94)
  if style in ['01_curve','02_ribbon']:
   ax.plot(xx,mu,'o-',ms=4.7,mec='white',mew=.65,color=blue,lw=1.45,zorder=4)
  if style=='06_points':ax.errorbar(xx,mu,sd,fmt='o',mec='white',mew=.55,capsize=3,ms=4.8,color=ink,lw=1.1,zorder=4)
  if style=='03_boxes':ax.plot(xx+np.array([-.07]*3+[0]),mu,'D',ms=3.6,color=ink,mec='white',mew=.45,zorder=4)
  if style in ['01_curve','02_ribbon']:
   for j,a in enumerate(mu):
    top=max(v[j].max() if style=='01_curve' else mu[j]+sd[j],ref+0.4 if j==0 else 0)
    if j<2:
     ax.text(j-.18,a,f'{a:.1f}',ha='right',va='center',color=blue,size=7.4,fontweight='bold',bbox=dict(facecolor='white',edgecolor='none',pad=.25))
     continue
    ax.text(j,min(95,top+1.35),f'{a:.1f}',color=blue,ha='center',size=7.4,va='bottom',fontweight='bold',bbox=dict(facecolor='white',edgecolor='none',pad=.3,alpha=.88))
def save(fig,stem):
 for ext in ['pdf','svg','png']:fig.savefig(str(stem)+'.'+ext,dpi=320)
styles=['01_curve','02_ribbon','03_boxes','04_interval','05_dumbbell','06_points']
for style in styles:
 dest=A/style;dest.mkdir(exist_ok=True)
 for sel in [['accuracy','macro_f1'],['accuracy'],['macro_f1']]:
  both=len(sel)==2;fig,axes=plt.subplots(1,len(sel),figsize=(7.12 if both else 3.64,3.03),squeeze=False)
  horiz=style in styles[3:5]
  fig.subplots_adjust(left=(.111 if both else .217) if horiz else (.083 if both else .16),right=.972 if both else .959,wspace=.39 if horiz else .29,bottom=.193 if horiz else .23,top=.759 if horiz else .817)
  for ax,m in zip(axes[0],sel):draw(ax,m,style)
  mean={'02_ribbon':'BioPano-7B ± s.d.','03_boxes':'BioPano-7B mean','04_interval':'Mean difference and 95% CI','06_points':'BioPano-7B ± s.d.'}.get(style,'BioPano-7B')
  handles=[Line2D([],[],color=ink if style in (styles[2],styles[5]) else blue,marker='D' if style==styles[2] else 'o',ms=4,ls='-' if style in styles[:2] else 'none',label=mean)]
  if style!='04_interval':handles.append(Line2D([],[],color=orange,lw=1.15,ls='--' if style!='05_dumbbell' else 'none',marker='D' if style=='05_dumbbell' else '',ms=4,label='EmbryoNet'))
  if style in ('01_curve','03_boxes','06_points'):handles.append(Line2D([],[],color='#6baeb8',ms=3,marker='o',ls='none',label='Individual fits'))
  if style=='04_interval':handles.append(Line2D([],[],color=orange,ls='--',label='No difference'))
  fig.legend(handles=handles,frameon=False,loc='upper center',ncol=len(handles),bbox_to_anchor=(.51,.98),fontsize=7.5,handlelength=1.55,handletextpad=.5,columnspacing=1.3)
  stem='combined' if both else sel[0];save(fig,dest/stem)
  if style=='01_curve':save(fig,O/('medaka_19414_biopano7b_'+stem))
  plt.close(fig)
