"""Add the two earlier pure SSL checkpoints after SHA validation. Preserve active job indices."""
import json,os,hashlib,shutil
from pathlib import Path
R=Path(__file__).resolve().parents[2]
O=R/'outputs/02_eval_runs'
Q=O/'ssl7b_fp32_20261222'
W=Q/'zxr'
P=O/'unified_paper'
def read(p):return json.loads(p.read_text())
def write(p,a):
 p.parent.mkdir(exist_ok=True,parents=True)
 t=p.with_suffix('.tmp');t.write_text(json.dumps(a,indent=1)+'\n');t.replace(p)
def change(v):return json.loads(json.dumps(v).replace('21503',str(step)))
def name(step):return f'biodino_7b_ld094_ssl_ld094_ck{step}'
ref=read(O/'7b_ld094_lyx_20261204/paper/biodino_segmentation_inventory.json')['cells']
cfg=read(W/'paper/config.json')
cells=read(W/'paper/biodino_segmentation_inventory.json')['cells']
jobs=read(W/'full.json')['jobs']
for step in [2047,4095]:
 if any(j['step']==step for j in jobs):continue
 d=O/'7b_ld094_qi_20261130/weights'/str(step)
 m=next(m for m in read(O/'7b_ld094_qi_workspace_20261130/paper/config.json')['models'] if m['model']==name(step))
 sha=read(d/'teacher_checkpoint.export.json')['sha256']
 assert sha==m['checkpoint_sha256'] and sha+'  '+str((d/'teacher_checkpoint.pth').relative_to(R)) in (Q/'early.sha').read_text()
 c=W/f'train_config_{step}_zxr_evalfp32.yaml'
 shutil.copyfile(m['train_config'],c)
 assert hashlib.sha256(c.read_bytes()).hexdigest()==m['train_config_sha256']
 m.update(train_config=str(c),model=name(step)+'_evalfp32',checkpoint=str(d/'teacher_checkpoint.pth'))
 cfg['models'].append(m)
 verified=W/f'verified_{step}';verified.write_text(sha+'\n')
 indices={}
 for i,v in enumerate(ref):
  if v['model']!=name(21503)+'_evalfp32':continue
  indices[i]=len(cells);cell=change(v);cells.append(cell)
  recipe=read(O/'7b_ld094_lyx_20261204/paper'/Path(v['invocation']).relative_to(P));recipe['model']=m
  write(W/'paper'/Path(cell['invocation']).relative_to(P),recipe)
 for j in read(Q/'template.json')['jobs']:
  if j['model']!=name(21503)+'_evalfp32' or j.get('seed')!=0 or j['family'].startswith('knn'):continue
  j=change(j)
  if '--cell-index' in j['args']:
   i=j['args'].index('--cell-index')+1;j['args'][i]=str(indices[int(j['args'][i])])
  j['requires']=[str(verified) if v.endswith('/VERIFIED') else v for v in j['requires']]
  pair=j['dataset'] in ['crc-val-he-7k','nct-crc-he-1k'] and j['family']=='retrieval'
  if pair:j['entrypoint']=str(W/'paired_retrieval.py')
  j.update(sort=[-220000,0 if pair else 1 if j['dataset'] in ['bloodmnist','chammi-hpa-task1'] else 2 if j['family']=='segmentation_cache' else 3,step],expected_peak_mib=25400,allowed_hosts=['5090-zxr'])
  jobs.append(j)
a=jobs+read(Q/'lyx/jobs.json')['jobs']+read(Q/'hxw/jobs.json')['jobs']
assert len(set(j['result'] for j in a))==len(set(j['key'] for j in a))==len(a)==442
for j in jobs:
 if '--cell-index' in j['args']:assert cells[int(j['args'][j['args'].index('--cell-index')+1])]['model']==j['model']
write(W/'paper/config.json',cfg);write(W/'paper/biodino_segmentation_inventory.json',dict(cells=cells));write(W/'full.json',dict(jobs=jobs))
print(len(jobs),len(a))
