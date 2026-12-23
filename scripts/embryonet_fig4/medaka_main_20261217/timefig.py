from pathlib import Path
import numpy as np,pandas as pd,matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
for f in (Path.home()/'.local/share/fonts/fig3-arial').glob('Arial*.TTF'):font_manager.fontManager.addfont(f)
plt.rcParams.update({'font.family':['Arial','DejaVu Sans'],'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,'font.size':8,'pdf.fonttype':42,'svg.fonttype':'none','axes.axisbelow':True,'xtick.major.size':3,'ytick.major.size':3,'xtick.major.width':.6,'ytick.major.width':.6,'axes.labelpad':4,'axes.edgecolor':'#243340','text.color':'#162836','axes.labelcolor':'#162836'})
T=Path('outputs/00_reports/fig4/embryonet/twinnet_medaka_temp_20261217')
D=pd.read_csv(T/'time_predictions.csv');S=pd.read_csv(T/'tempo.csv');V=pd.read_csv(T/'time_metrics.csv').set_index('method')
C=['#187989','#b44c31','#6e55a6'];cold=['#366db0','#168777','#d45a2d']
def save(fig,n):
 for ext in ('png','svg','pdf'):fig.savefig(T/(n+'.'+ext),dpi=300)
 plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(7,3.46));fig.subplots_adjust(left=.092,right=.975,top=.82,bottom=.16,wspace=.31)
for i,(m,label) in enumerate([('ridge','Ridge regression'),('knn','k-nearest neighbours')]):
 ax=axs[i];r=D[D.temp==28];q=V.loc[m]
 ax.scatter(r.hpf,r[m],s=2.2,color=C[i],alpha=.19,lw=0,rasterized=True)
 ax.plot([-1,26],[-1,26],color='#506273',lw=.9,ls=(0,(3,2)))
 v=r.groupby('hpf')[m].median();ax.plot(v.index,v,color=C[i],lw=1.25)
 ax.set(xlim=(0,25.5),ylim=(-6.5,31),xticks=range(0,26,5),xlabel='Acquisition time (hpf)',ylabel='Predicted time (hpf)')
 ax.set_title(label,loc='left',fontweight='bold',size=9,pad=7)
 ax.text(.04,.96,f"MAE  {q.mae_h:.2f} h\nR²  {q.r2:.3f}",transform=ax.transAxes,va='top',fontsize=8,bbox=dict(fc='white',ec='none',alpha=.85,pad=.8))
fig.text(.02,.95,'BioPano-L   /   Held-out fields at 28 °C',weight='bold',size=10)
save(fig,'time_28C')
fig,axs=plt.subplots(2,2,figsize=(7.28,6.06))
fig.subplots_adjust(left=.098,right=.978,top=.901,bottom=.096,wspace=.32,hspace=.47)
for j,(m,label) in enumerate([('ridge','Ridge regression'),('knn','k-nearest neighbours')]):
 ax=axs[0,j]
 for t,c in zip([26,28,31],cold):
  r=D[(D.temp==t)&(D.hpf<=18.5)]
  v=r.groupby('hpf')[m].quantile([.25,.5,.75]).unstack()
  ax.fill_between(v.index,v[.25],v[.75],color=c,alpha=.12,lw=0)
  ax.plot(v.index,v[.5],color=c,lw=1.3,label=f'{t} °C')
 ax.plot([1,18.5],[1,18.5],lw=.7,ls='--',color='#80909d')
 ax.set(xlim=(1,18.5),ylim=(-1,36),xticks=[1,5,10,15,18.5],xlabel='Acquisition time (hpf)',ylabel='28 °C-equivalent age (hpf)')
 ax.set_title(label,loc='left',fontweight='bold',size=9)
 ax.legend(loc='upper left',frameon=False,ncol=1,handlelength=1.4,fontsize=7.2)
a,b=axs[1]
if (T/'anchor_sensitivity.csv').exists():
 h=pd.read_csv(T/'anchor_sensitivity.csv')
 a.plot(h.temp,h.mean_slope,'^-',lw=1,ms=3.6,c=C[2],label='10 reference images')
a.plot(S.temp,S.ridge,'o-',color=C[0],ms=3.8,lw=1.2,label='Ridge')
a.plot(S.temp,S.knn,'s-',color=C[1],ms=3.4,lw=1.2,label='kNN')
b.errorbar(S.temp,S.ridge,yerr=[S.ridge-S.lo,S.hi-S.ridge],color=C[0],fmt='o',ms=3.9,capsize=2,lw=1.1)
for ax,title in zip([a,b],['Temperature response','Ridge estimates and 95% intervals']):
 ax.set_title(title,loc='left',fontweight='bold',size=9)
 ax.axhline(1,ls='--',lw=.7,color='#80909d')
 ax.set(xlim=(17,37),xticks=[18,21,23,26,28,31,33,36],xlabel='Incubation temperature (°C)',ylabel='Estimated rate (h per h)')
 ax.set_ylim(min(-.03,S.lo.min()-.07),max(1.5,S.hi.max()+.08))
a.legend(loc='upper left',frameon=False,fontsize=7.2)
for ax,l in zip(axs.flat,'abcd'):ax.text(-.21,1.04,l,weight='bold',size=11,transform=ax.transAxes)
fig.text(.03,.966,'BioPano-L   /   Developmental tempo across temperatures',weight='bold',size=10)
save(fig,'tempo_10temps')
