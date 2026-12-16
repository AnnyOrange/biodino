import json,csv,time,hashlib,copy
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/02_eval_runs/scale_seed_fmid_single_20261104'
DEST=Path('/mnt/liyixin22/20tb_splus_b_fmid_20261102/repo/outputs/02_eval_runs/unified_paper')
read=lambda p:json.loads(p.read_text())
def dump(p,d):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
models=['biodino_20tb_splus_main_ck22935','biodino_20tb_b_main_ck15127']
config=read(DEST/'config.json');specs=[x for x in config['models'] if x['model'] in models]
for x in specs:
 st=Path(x['checkpoint']).stat();x['checkpoint_stat']=dict(size=st.st_size,mtime_ns=st.st_mtime_ns,inode=st.st_ino)
 assert st.st_size==x['checkpoint_bytes'] and st.st_mtime_ns==x['checkpoint_mtime_ns']
 assert sha(x['train_config'])==x['train_config_sha256']
missing=list(csv.DictReader((ROOT/'outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924/scale_seed_fmid_single_20261104/missing_or_conflicting.csv').open(encoding='utf-8-sig')))
missing=[r for r in missing if r['model'] in models]
needed={(r['model'],r['task'],r['dataset'],r['budget'],r['fold']) for r in missing}
alljobs=[]
for n in ['ctc_queue.json','detection_queue.json','native_detection_queue.json','lc25000_grouped_queue.json','segmentation_queue.json']:
 for j in read(DEST/n)['tasks']:
  if j['model'] not in models or j.get('seed',0) not in [None,0]:continue
  candidates=[r for r in missing if (r['model'],r['task'],r['dataset'])==(j['model'],j['task'],j['dataset'])]
  if j['task']=='cell_tracking':candidates=[r for r in candidates if int(r['fold'])==j['fold']]
  if j['task']=='segmentation':candidates=[r for r in candidates if int(r['budget'])==j['budget']]
  if candidates:alljobs.append(copy.deepcopy(j))
rc={'nct-crc-he-1k':'retrieval','crc-val-he-7k':'retrieval','nct-crc-he-100':'retrieval','lc25000':'retrieval','hpa-subcellular':'hpa_retrieval','rxrx1-cross':'rxrx1','rxrx3-core':'rxrx3'}
for m,ds in sorted({(r['model'],r['dataset']) for r in missing if r['task'] in ['retrieval','clustering']}):
 name='run_sbh_formal_'+rc[ds]+'_seed0.py';key=f'{m}__retrieval_clustering__{ds}'
 args=['--model',m]+(['--dataset',ds] if rc[ds]=='retrieval' else [])
 alljobs.append(dict(key=key,claim_key=key,model=m,task='retrieval_clustering',dataset=ds,entrypoint=name,args=args,min_free_mib=8000,result=str(DEST/'results'/m/'retrieval_clustering'/ds/'component_result.json'),log=str(DEST/'logs'/f'{key}.log')))
for j in alljobs:
 j['runner']=j['entrypoint'].removesuffix('.py');j['runner_args']=j['args'];j['entrypoint']='run_unified_paper_scale_seed_single_20261104.py';j['args']=['--campaign',str(OUT),'--job-key',j['key']]
 j['allowed_hosts']=['5090-zxr','deepcad','cpu5','cpu9'];j.setdefault('claim_key',j['model'])
 j['host_peak_mib']=65536 if j['task']=='cell_tracking' else 32768
 j['expected_peak_mib']=12000 if j['task']=='cell_tracking' else 8000 if j['task']=='box_detection' else 4000
 j['required_downstream_seeds']='NA'
 # Existing queues and this queue share the exact same output and claim directory.
 if j['task']=='segmentation':j['runner_args']+=['--inventory-file',str(DEST/'biodino_segmentation_inventory.json')]
# Prioritize long native CTC fits; short tasks can fill remaining GPU capacity.
alljobs.sort(key=lambda x:x['task']!='cell_tracking')
config['models']=specs;dump(OUT/'config.json',config)
dump(OUT/'campaign.json',dict(output_root=str(DEST),evaluation_hosts={'5090-zxr':[0,1,2,3],'deepcad':[0,2,3],'cpu5':[0],'cpu9':[0]},scope='BioDINO_7B handoff ID, excluding NuCLS and spheroid; one fixed downstream run, no repeats',started_utc='2026-11-04T17:25:00Z',deadline_utc='2026-11-05T01:25:00Z',selected_models=models,authorization='Latest user message; campaign-scoped host exception; existing training preserved'))
dump(OUT/'queue.json',dict(tasks=alljobs))
pins={str(ROOT/'scripts'/f"{j['runner']}.py"):sha(ROOT/'scripts'/f"{j['runner']}.py") for j in alljobs}
dump(OUT/'scientific_source_hashes.json',pins)
print('jobs',len(alljobs),[(j['task'],j['dataset']) for j in alljobs])
