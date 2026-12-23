#!/usr/bin/env python3
"""Descriptive draft figures: never fill missing tasks or select on test scores."""
import collections,csv,json,math,statistics,datetime
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
REPORT=ROOT/'outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924/scale_seed_fmid_single_20261104'

def load(name):return list(csv.DictReader((REPORT/name).open(encoding='utf-8-sig')))
def save(name,rows):
 with (REPORT/name).open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def scalar(r):
 d=json.loads(r['metrics']);t=r['task']
 if t=='classification':key='macro_auc' if r['dataset']=='chestmnist' else 'balanced_accuracy';fam=t
 elif t=='regression':key='r2';fam=t
 elif t=='retrieval':key='recall_at_1';fam=t
 elif t=='clustering':key='nmi';fam=t
 elif t=='segmentation':key='mDice';fam=t
 elif t=='instance_segmentation':key='Dice';fam='segmentation'
 elif t=='detection_proxy':key='test_patch_f1';fam='detection'
 elif t=='box_detection':key='bbox_ap_50_95';fam='detection'
 elif t=='cell_tracking':key='TRA';fam='tracking'
 else:raise ValueError(t)
 v=d.get(key)
 return fam,key,None if v is None or not math.isfinite(v) else float(v)*(1 if key=='test_patch_f1' else 100)
def main():
 policy=json.loads((REPORT/'plot_policy.json').read_text());rows=load('selected_datasets.csv');summary=load('selected_checkpoints.csv');index=collections.defaultdict(list)
 for r in rows:index[r['model']].append(r)
 points=[];families=[]
 for spec in summary:
  for budget in policy['budgets']:
   items=[r for r in index[spec['model']] if r['task']!='segmentation' or r['budget']==budget]
   cells=collections.defaultdict(list);bad=[]
   for r in items:
    fam,key,value=scalar(r)
    if r['status']!='RESULT_FOUND' or value is None:bad.append((r['task'],r['dataset'],r['fold']))
    else:cells[fam,r['dataset']].append(value)
   scores=collections.defaultdict(list)
   for (fam,ds),values in cells.items():scores[fam].append(statistics.mean(values))
   complete=not bad and set(scores)==set(policy['families'])
   certified=complete and all(r['protocol_check'] in ['RECORDED_IDENTITY_MATCH','RESIDENT_INPUTS_VERIFIED'] for r in items)
   value=statistics.mean(statistics.mean(v) for v in scores.values()) if complete else None
   points.append(dict(model=spec['model'],scale=spec['scale'],architecture=spec['architecture'],train_seed=spec['train_seed'],checkpoint=spec['checkpoint'],segmentation_budget=budget,complete_task_set=complete,score='' if value is None else value,missing_cells=len(bad),protocol_certification='INPUTS_AND_RECORDED_PROTOCOL_MATCH' if certified else 'DRAFT_REVIEW_PENDING',source_table='selected_datasets.csv'))
   for fam in policy['families']:
    required=[r for r in items if scalar(r)[0]==fam];ok=all(r['status']=='RESULT_FOUND' and scalar(r)[2] is not None for r in required)
    families.append(dict(model=spec['model'],segmentation_budget=budget,family=fam,datasets=len(scores[fam]),required_cells=len(required),complete=ok,score=statistics.mean(scores[fam]) if ok else '',status='DRAFT_REVIEW_PENDING'))
 save('plot_points.csv',points);save('family_scores.csv',families)
 plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
 for name,kind,labels in [('five_scales_L_fmid','scale',['1tb','5tb','20tb','100tb','1pb']),('20tb_model_sizes_fmid','architecture',['S+','B','L','H+'])]:
  fig,axs=plt.subplots(1,2,figsize=(12,4.5),sharey=True)
  title='L models across pretraining data scales' if kind=='scale' else 'Model sizes at 20 TB'
  figure_points=[r for r in points if (r['architecture']=='L' if kind=='scale' else r['scale']=='20tb')]
  figure_ready=all(r['protocol_certification']=='INPUTS_AND_RECORDED_PROTOCOL_MATCH' for r in figure_points)
  for ax,budget in zip(axs,policy['budgets']):
   selected=[r for r in points if r['segmentation_budget']==budget and (r['architecture']=='L' if kind=='scale' else r['scale']=='20tb')]
   for pos,label in enumerate(labels):
    group=[r for r in selected if r[kind]==label];done=[r for r in group if r['complete_task_set']]
    for r in done:
     ordinal=group.index(r);dx=(ordinal-(len(group)-1)/2)*.12
     ax.scatter(pos+dx,r['score'],s=45,facecolor='white',edgecolor='#2563a6',zorder=3)
     ax.annotate('s'+r['train_seed'],(pos+dx,r['score']),xytext=(0,6),textcoords='offset points',ha='center',fontsize=8)
    if len(done)==len(group) and len(group)>1:
     vals=[r['score'] for r in done];ax.errorbar(pos,statistics.mean(vals),yerr=statistics.stdev(vals),fmt='_',color='#213b50',capsize=4,zorder=4)
    if len(done)<len(group):ax.text(pos,.02,f'{len(group)-len(done)} pending',transform=ax.get_xaxis_transform(),ha='center',fontsize=8,color='#a35b19')
   ax.set_xticks(range(len(labels)),['1 TB','5 TB','20 TB','100 TB','1 PB'] if kind=='scale' else labels)
   ax.set_title(f'Semantic segmentation E{budget}');ax.grid(axis='y',alpha=.2);ax.set_xlim(-.5,len(labels)-.5)
  axs[0].set_ylabel('Descriptive mean of seven handoff families (%)')
  fig.suptitle(title+('' if figure_ready else ' — DRAFT'),fontweight='bold')
  fig.text(.5,.015,'Single downstream run; circles = training seeds; bars = mean ± sample SD of all three complete training runs. No imputation.',ha='center',fontsize=9)
  fig.tight_layout(rect=[0,.06,1,.94])
  for ext in ['png','pdf','svg']:fig.savefig(REPORT/(name+'.'+ext),dpi=180)
  plt.close(fig)
 print('Wrote two draft figures and traceable score tables; no complete/certified claim.')
if __name__=='__main__':main()
