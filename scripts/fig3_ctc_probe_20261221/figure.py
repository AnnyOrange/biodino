"""Build two separate Fig. 3 review copies without changing the archived master."""
from pathlib import Path
import sys,csv
import numpy as np
from scipy.stats import rankdata
base=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(base/'plot/fig3/fig3_20261215'))
import render as r
dest=base/'plot/fig3/tracking_20261221'
dest.mkdir(exist_ok=True)
source=base/'outputs/00_reports/biopano_ctc_scope_20261221/fig3_ctc_5fold_seed0.csv'
with source.open(encoding='utf-8-sig') as f:
    ctc={x['model']:x for x in csv.DictReader(f)}
assert set(ctc)==set(r.MODELS) and all(row['seed']=='0' for row in ctc.values())
def matched(include_tracking):
    data=r.get_data(False)
    for ds in ('ctc','bccd','nucls_qc'):
        v=[]
        for m in r.MODELS:
            rec=data['cells'][ds,m]
            value=float(rec['plot_seed0'])
            if ds=='ctc':
                assert abs(value-float(ctc[m]['fold0']))<1e-5
                value=float(ctc[m]['TRA_20'])
                assert np.isclose(value,np.mean([float(ctc[m]['fold'+str(k)]) for k in range(5)]))
            rec.update(plot_mean=str(value),plot_sd='',plot_seed0=str(value),uncertainty='one matched seed')
            for j in range(1,5):rec['plot_seed'+str(j)]=''
            v.append(value)
        data['scores'][ds]=np.array(v)
    if not include_tracking:
        data['tasks'].remove('ctc')
        del data['scores']['ctc']
    data['ranks']=np.array([rankdata(-data['scores'][k]) for k in data['tasks']])
    return data

def pending(ax):
    r.heading(ax,'f','Cell linking  ·  CTC 2D')
    for i,(label,detail) in enumerate([('Input','Same annotated cells'),('Features','12 frozen encoders'),('Tracker','Shared Trackastra recipe'),('Metric','LNK on 8 datasets')]):
        y=35+i*22
        r.text(ax,5,y,label,weight='bold',color=r.SOFT,align='left',points=6.4)
        r.text(ax,74,y,detail,align='left',points=6.4)
        if i<3:r.line(ax,[5,251],[y+11]*2,width=.52)
    r.text(ax,5,131,'In progress. Excluded from panel a.',weight='bold',color=r.RED,align='left',points=6.4)

def draw(legacy):
    data=matched(legacy)
    fig=r.new_figure(r.WIDTH,r.HEIGHT)
    page=r.region(fig,0,0,r.WIDTH,r.HEIGHT)
    r.legend(r.region(fig,20,2,r.WIDTH-40,42))
    for height in (48,201,803):r.line(page,[14,r.WIDTH-14],[height]*2,'#D3DCE5',.6)
    for letter in r.PANELS:
        if letter=='f' and not legacy:
            pending(r.region(fig,*r.PANELS['f'][1:]))
        else:
            r.panel(fig,letter,data,'ci')
    if legacy:
        for ax in fig.axes:
            for item in ax.texts:
                if item.get_text()=='Cell tracking  ·  CTC':item.set_text('Tracking  ·  CTC, all 5 folds')
    r.text(page,14,813,'c–e   Task means with 95% bootstrap CIs',align='left',color=r.SOFT,points=6.2)
    note='f–h   Matched seed 0 across models' if legacy else 'g–h   Matched seed 0 across models'
    r.text(page,r.WIDTH-14,813,note,align='right',color=r.SOFT,points=6.2)
    stem='Fig3_CTC_all_folds' if legacy else 'Fig3_Trackastra_draft'
    r.export(fig,dest/stem)
    with (dest/'data'/(stem+'.csv')).open('w',newline='') as stream:
        w=csv.writer(stream)
        w.writerow(['task','model','score_x100','rank'])
        for k,rank in zip(data['tasks'],data['ranks']):
            for m,v,j in zip(r.MODELS,data['scores'][k],rank):w.writerow([k,m,v,j])
    print(stem,len(data['tasks']),sum(data['ranks'][:,-1]==1))
if __name__=='__main__':
    for legacy in [True,False]:draw(legacy)
