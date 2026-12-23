import json,os,shutil,hashlib,collections
from pathlib import Path
D,Q,Z,S,R=[Path(os.environ[k]) for k in ('D','Q','Z','S','R')]
P=R/'outputs/02_eval_runs/unified_paper'
if any((Q/h/'jobs.json').exists() for h in ('lyx','hxw','zxr')):
 raise SystemExit('Refusing to overwrite registered task lists. Use the saved manifests.')
def read(p):return json.loads(p.read_text())
def save(p,a):
 p.parent.mkdir(exist_ok=True,parents=True)
 p.write_text(json.dumps(a,indent=1)+'\n')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def name(i):return f'biodino_7b_ld094_ssl_ld094_ck{i}_evalfp32'
def replace(a,i):return json.loads(json.dumps(a).replace('21503',str(i)))
ref=read(D/'paper/biodino_segmentation_inventory.json')['cells']
base=read(D/'paper/config.json')
tpl=[j for j in read(Q/'template.json')['jobs'] if j['model']==name(21503) and j.get('seed')==0 and not j['family'].startswith('knn')]
assert len(tpl)==73
tasks={h:[] for h in ['zxr','lyx','hxw']}
models={};cells=[];index={}
for step in (16383,20479,8191,12287):
 host='zxr' if step in (16383,8191) else 'lyx'
 meta=read(D/f'weights/{step}/teacher_checkpoint.export.json')
 assert meta['sha256'] in (Q/(host+'.sha')).read_text()
 model=replace(next(m for m in base['models'] if m['model']==name(21503)),step)
 model['checkpoint_sha256']=meta['sha256']
 cfg=D/f'train_config_{step}_suxin.yaml'
 assert sha(cfg)==model['train_config_sha256']
 models[step]=model
 for j,c in enumerate(ref):
  if c['model']!=name(21503):continue
  index[step,j]=len(cells);new=replace(c,step);cells.append(new)
  recipe=read(D/'paper'/Path(c['invocation']).relative_to(P));recipe['model']=model
  save(Q/host/'paper'/Path(new['invocation']).relative_to(P),recipe)
 for src in tpl:
  j=replace(src,step);f=j['family'];d=j['dataset']
  if '--cell-index' in j['args']:
   ix=j['args'].index('--cell-index')+1
   j['args'][ix]=str(index[step,int(j['args'][ix])])
  pair=d in ['nct-crc-he-1k','crc-val-he-7k'] and f=='retrieval'
  focus=d in ['bloodmnist','chammi-hpa-task1','chammi-allen-task1','pathmnist','nct-crc-he-100','chammi-cp-task1','bbbc048-cellcycle','organsmnist']
  if f in ['segmentation_cache','segmentation'] or pair or d in ['bloodmnist','nct-crc-he-100']:h=host
  elif host=='zxr' and (f in ['detection','native_detection','bbbc038_official'] or (f=='global' and d not in ['lc25000','pcam','nct-crc-he','bbbc005','tissuemnist','chestmnist'])):h=host
  else:h='hxw'
  priority=0 if pair else 1 if focus else 2 if f=='segmentation' and j.get('budget')==20 else 3 if f=='segmentation_cache' and d not in ['livecell','multimodal_cellseg'] else 4 if f in ('global','retrieval','segmentation_cache') else 5 if f=='segmentation' else 6
  j['sort']=[-222000 if step in (16383,20479) else -221000,priority,step]
  j['allowed_hosts']=[{'zxr':'5090-zxr','lyx':'5090-lyx-xr','hxw':'5090-hxw-xzj'}[h]]
  j['expected_peak_mib']=25400
  if h!='hxw':
   j['requires']=[str(Q/h/f'verified_{step}') if v.endswith('/VERIFIED') else v for v in j['requires']]
   if pair:
    j['entrypoint']=str(Q/h/'paired_retrieval.py')
    if step in (16383,20479):
     other=json.loads(json.dumps(j).replace(name(step),name(step)+'_noamp'))
     other['args'].append('--no-amp');other['sort'][1]=-1
     tasks[h].append(other)
  tasks[h].append(j)
for h,jobs in tasks.items():
 work=Q/h
 save(work/'jobs.json',dict(jobs=jobs))
 print(h,len(jobs),collections.Counter(j['model'] for j in jobs))
 if h=='hxw':continue
 (work/'canonical').mkdir(exist_ok=True)
 (work/'paper/results').mkdir(parents=True,exist_ok=True)
 for k in ['gpu_reservations','locks','states','logs','validation']:(work/'paper'/k).mkdir(exist_ok=True)
 cfg=dict(base,models=[])
 for step,m in models.items():
  if not any(j['model']==m['model'] for j in jobs):continue
  cfg['models'].append(m)
  if step in (16383,20479):cfg['models'].append(dict(m,model=m['model']+'_noamp'))
  shutil.copyfile(D/f'train_config_{step}_suxin.yaml',work/Path(m['train_config']).name)
  (work/f'verified_{step}').write_text(m['checkpoint_sha256']+'\n')
 save(work/'paper/config.json',cfg)
 save(work/'paper/biodino_segmentation_inventory.json',{'cells':cells})
 save(work/'caps.json',{'_slots':1,'_threads':2,'_nice':15,'_max_jobs':4 if h=='lyx' else 8,'_max_ramping':2 if h=='lyx' else 4,'_ramp_seconds':80,'_max_cpu_util':.86,'_max_load_frac':.85})
 for path in [S/'paired_retrieval.py',D/'tools/model_utils.py']:shutil.copyfile(path,work/path.name)
 s=(R/'scripts/run_uni_layerscale_rerun_suxin_20261106.py').read_text().replace('0.80, 5, 0.20, 3','0.80, 5, 0.20, 1')
 (work/'scheduler.py').write_text(s.replace('for k in attempts if attempts[k]', 'for k in known if attempts[k]'))
save(Q/'models.json',list(models.values()))
a=sum(tasks.values(),[]);assert len(set(j['result'] for j in a))==len(set(j['key'] for j in a))==296
