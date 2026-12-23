"""Summarize test scores directly from archived results."""
import json
from pathlib import Path
import numpy as np

def read(f):return json.loads(f.read_text())

def matrix(results):
 rows=[['ck','数据集','权重和前向','真实类别','数量','最近邻同类数','Recall@1 (%)',*[f'簇{i}' for i in range(9)]]]
 for row in results[1:]:
  p=Path(row[-1]);x=p/'seed1/cluster_predictions.npz';y=p/'retrieval_predictions.npz'
  if not x.exists() or not y.exists():continue
  labels=read(Path(read(p/'retrieval_result.json')['manifest']))['classes']
  with np.load(x) as a, np.load(y) as b:
   assert np.array_equal(a['labels'],b['labels']) and np.array_equal(a['sample_id'],b['sample_id'])
   classes=a['labels'];clusters=a['cluster'];hit=b['recall_at_1']
   for i,name in enumerate(labels):
    sel=classes==i
    rows.append([*row[:3],name,int(sel.sum()),int(hit[sel].sum()),float(hit[sel].mean()*100),*np.bincount(clusters[sel],minlength=9).tolist()])
 return rows

def summary(jobs):
 rows=[['ck','主机','任务','数据集','子任务或训练轮次','指标','分数 ×100','任务名']]
 for h,step,f,d,state,_,key,path in jobs[1:]:
  if state!='完成' or 'noamp' in key or f=='segmentation_cache':continue
  p=Path(path);a=read(p)
  def record(metric,score,part='',scale=100):
   if isinstance(score,(int,float)):rows.append([step,h,f,d,part,metric,scale*score,key])
  if f=='retrieval':
   target=p.parent/'retrieval_result.json'
   if target.exists():record('Recall@1',read(target).get('metrics',{}).get('recall_at_1'))
   files=[p.parent/f'seed{i}/clustering_result.json' for i in range(5)]
   if all(x.is_file() for x in files):
    values=[read(x).get('metrics',{}).get('nmi') for x in files]
    if all(isinstance(v,(float,int)) for v in values):record('NMI',sum(values)/5,'seed 0–4 均值')
  if f=='global':
   k='macro_auc' if d=='chestmnist' else 'r2' if 'r2' in a else 'balanced_accuracy'
   record(k,a.get(k))
  if f=='segmentation':record('mDice',a.get('test',{}).get('mDice'),str(p.parents[2].name)+'/'+p.parents[1].name)
  if f=='detection':record('test_patch_f1',a.get('test_patch_f1'),scale=1)
  if f=='native_detection':record('bbox_ap_50_95',a.get('metrics',{}).get('bbox_ap_50_95'),key.split('__')[-1])
  if f=='bbbc038_official':
   for k,v in a.get('stages',{}).items():record('AP',v.get('metrics',{}).get('AP'),k)
 return rows
