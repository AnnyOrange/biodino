"""Admit fixed 100TB/1PB anchors to shared ID and reuse verified 55-cell evidence."""
import csv, fcntl, hashlib, json, os, subprocess, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
U=ROOT/'outputs/02_eval_runs/unified_paper'
S=ROOT/'outputs/02_eval_runs/seven_family_100tb_1pb_20261029'
A=U/'audits/five_scale_full_id_20261030'
MODELS=['biodino_1tb_l','biodino_5tb_l','biodino_20tb_l','biodino_20tb_nogram_best','biodino_20tb_lw2_best','biodino_20tb_lw5_best','biodino_100tb_ck7999','biodino_1pb_ck487']
QUEUES=['global_queue.json','lc25000_grouped_queue.json','retrieval_queue.json','hpa_retrieval_queue.json','rxrx1_retrieval_queue.json','rxrx3_retrieval_queue.json','detection_queue.json','ctc_queue.json','bbbc038_official_queue.json']
def read(p):return json.loads(p.read_text())
def write(p,x):
 p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+f'.{os.getpid()}.tmp');q.write_text(json.dumps(x,indent=2)+'\n');q.replace(p)
def digest(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
 A.mkdir(parents=True,exist_ok=True)
 specs=read(S/'config.json')['models'];scores=read(S/'scores.json')
 for spec in specs:
  for field in ['checkpoint','train_config']:assert digest(spec[field])==spec[field+'_sha256']
 for e in scores['evidence']:
  assert digest(e['path'])==e['sha256']
  r=read(Path(e['path']));assert r['model']==e['model'] and Path(r['prediction_path']).is_file()
 with (U/'locks/model_admission.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  cfg=read(U/'config.json')
  if not (A/'config_before.json').exists():write(A/'config_before.json',cfg)
  for spec in specs:
   old=next((m for m in cfg['models'] if m['model']==spec['model']),None)
   if old:assert old['checkpoint']==spec['checkpoint']
   else:cfg['models'].append(spec)
  cfg['statistics']['planned_comparisons_per_family']=sum(m['kind']=='biodino' for m in cfg['models'])*sum(m['kind']=='fm' for m in cfg['models'])
  write(U/'config.json',cfg)
  for name in QUEUES:
   q=read(U/name);templates=[j for j in q['tasks'] if j['model']=='biodino_1tb_l'];known={j['key'] for j in q['tasks']}
   for spec in specs:
    for ref in templates:
     j=json.loads(json.dumps(ref).replace('biodino_1tb_l',spec['model']))
     j['allowed_hosts']=['3090-qi','5090-zxr']
     if j['key'] not in known:q['tasks'].append(j);known.add(j['key'])
   write(U/name,q)
 # Immutable source results stay in their original location; no weight/cache copy.
 links=[]
 for spec in specs:
  m=spec['model'];src=S/'results'/m;dst=U/'results'/m
  for family in ['global','retrieval_clustering','detection_proxy']:
   for directory in (src/family).iterdir():
    target=dst/family/directory.name
    target.parent.mkdir(parents=True,exist_ok=True)
    if not target.exists():target.symlink_to(directory,target_is_directory=True);links.append(str(target))
  for e20 in list((src/'segmentation').glob('*/*/E20'))+list((src/'segmentation_refit').glob('*/*/E20')):
   relative=e20.relative_to(src);target=dst/'segmentation'/Path(*relative.parts[1:]);target.parent.mkdir(parents=True,exist_ok=True)
   if not target.exists():target.symlink_to(e20,target_is_directory=True);links.append(str(target))
   if relative.parts[0]=='segmentation_refit':
    target=dst/relative;target.parent.mkdir(parents=True,exist_ok=True)
    if not target.exists():target.symlink_to(e20,target_is_directory=True);links.append(str(target))
 for spec in specs:subprocess.run([sys.executable,str(ROOT/'scripts/admit_unified_biodino_spatial_gaps.py'),'--model',spec['model']],check=True,stdout=subprocess.DEVNULL)
 # Both old and new anchors use the same canonical job identities and claims.
 jobs={}
 for name in QUEUES+['spheroid_queue.json','segmentation_cache_queue.json','segmentation_queue.json','segmentation_recovery_queue.json','segmentation_refit_queue.json']:
  if not (U/name).exists():continue
  for j in read(U/name)['tasks']:
   if j['model'] not in MODELS or j.get('blocked_reason') or Path(j['result']).exists():continue
   if j['dataset']=='multimodal_cellseg' and 'neurips22-author-public52-v2' not in str(j):continue
   j=dict(j,allowed_hosts=['3090-qi','5090-zxr']);jobs.setdefault(j['key'],j)
 write(U/'five_scale_full_id_queue.json',dict(tasks=list(jobs.values()),scope='Full FM ID, fixed anchors, unchanged budgets/splits/seeds; only qi/zxr'))
 write(A/'admission.json',dict(time=time.time(),models=MODELS,new_specs=specs,verified_evidence_rows=len(scores['evidence']),result_links=links,priority_jobs=len(jobs),queue=str(U/'five_scale_full_id_queue.json'),note='Registration/reuse is not completion. CTC and all repeated heads require real validation.'))
 print(json.dumps(dict(models=MODELS,priority_jobs=len(jobs),reused_links=len(links))))
if __name__=='__main__':main()
