"""Strict same-55-cell aggregation; no imputation, no partial-family grand mean."""
import argparse,csv,fcntl,hashlib,json,math,os,statistics,time
from pathlib import Path
from joint_teacher_eval_20261102 import ROOT, OUT, MAIN_FAMILIES, SCOPE, teacher_provenance
DEST=OUT
read=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(path,data):
 path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(f'.{os.getpid()}.tmp');tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n');tmp.replace(path)
def build():
 cfg=read(OUT/'config.json');inv=read(OUT/'biodino_segmentation_inventory.json')['cells']
 reference=OUT/'template/frozen.json';refrows=read(reference)['protocol'];sets={}
 for row in refrows:sets.setdefault(row['family'],[]).append(row['dataset'])
 assert [len(v) for v in sets.values()]==[25,4,7,7,7,2,3]
 evidence=[];rows=[]
 def checked(path,m,f,d,seed=None):
  r=read(path);assert r['model']==m and r['dataset']==d
  if seed is not None:assert r['seed']==seed
  assert Path(r['prediction_path']).is_file()
  manifest=r.get('canonical_manifest',r.get('sample_manifest',r.get('manifest')))
  assert manifest and Path(manifest).is_file()
  expected=r.get('sample_manifest_sha256',r.get('manifest_sha256'))
  if expected:assert sha(manifest)==expected
  if f=='classification':
   if d=='lc25000':assert r['protocol']=='lc25000-clean-original-tile-80-20-seed0-v1' and r['split_sha256']=='5d7db052ca78639514cff2776c4af659e07d51f95b14aa2be2bb635d75cdbafa'
   value=100*r['macro_auc' if d=='chestmnist' else 'balanced_accuracy']
  elif f=='regression':value=100*r['r2']
  elif f in ['retrieval','clustering']:value=100*r['metrics']['recall_at_1' if f=='retrieval' else 'nmi']
  elif f=='segmentation':
   meta=r['_meta'];assert r['budget']==meta['probe_epochs']==20 and meta['probe_batch_size']==32
   assert meta['test_evaluations']==1 and meta['selection_metric']=='val_mIoU' and r['sample_manifest_status']=='verified'
   if d=='multimodal_cellseg':assert r['split']=='neurips22-author-public52-v2'
   value=100*r['test']['mDice']
  elif f=='native_detection':
   assert r['epochs']==10 and r['batch_size']==2
   selection=read(r['selection']);assert selection['test_used'] is False and selection['config_sha256']==sha(OUT/'native_detection_config.json')
   value=100*r['metrics']['bbox_ap_50_95']
  else:
   assert r['epochs']==5 and r['batch_size']==8
   value=r['test_patch_f1']
  assert math.isfinite(value)
  evidence.append(dict(model=m,family=f,dataset=d,seed=seed,value=value,path=str(path),sha256=sha(path)))
  return value
 for spec in cfg['models']:
  m=spec['model'];base=OUT/'results'/m;values={};missing=[]
  for f,datasets in sets.items():
   values[f]={}
   for d in datasets:
    try:
     if f in ['classification','regression']:v=checked(base/'global'/d/'component_result.json',m,f,d)
     elif f in ['retrieval','clustering']:
      b=read(base/'retrieval_clustering'/d/'component_result.json')
      if f=='retrieval':v=checked(b['retrieval_result'],m,f,d)
      else:
       paths={read(p)['seed']:p for p in b['clustering_results']};assert set(paths)==set(range(5))
       v=statistics.mean(checked(paths[s],m,f,d,s) for s in range(5))
     elif f=='segmentation':
      cells=[c for c in inv if c['model']==m and c['dataset']==d];assert len(cells)==(3 if d=='pannuke' else 1)
      v=statistics.mean(statistics.mean(checked(base/c['result_family']/d/c['split']/'E20'/f'seed{s}'/'component_result.json',m,f,d,s) for s in range(5)) for c in cells)
     else:
      folder='native_box' if f=='native_detection' else f
      v=statistics.mean(checked(base/folder/d/f'seed{s}'/'component_result.json',m,f,d,s) for s in range(5))
     values[f][d]=v
    except (OSError,KeyError,AssertionError,ValueError,TypeError) as error:missing.append(dict(family=f,dataset=d,reason=f'{type(error).__name__}: {error}'))
  means={f:statistics.mean(values[f].values()) for f in sets if len(values[f])==len(sets[f])}
  rows.append(dict(model=m,checkpoint=spec['checkpoint'],step=spec['step'],role=spec.get('role'),training_provenance=spec.get('training_provenance'),dataset_scores=values,family_scores=means,complete_cells=sum(map(len,values.values())),required_cells=55,complete=not missing,main_five_family_score=statistics.mean(means[f] for f in MAIN_FAMILIES) if all(f in means for f in MAIN_FAMILIES) else None,primary_complete=all(f in means for f in MAIN_FAMILIES),missing=missing))
 current_provenance=teacher_provenance(read(OUT/'campaign.json')['training_root'])
 result=dict(time=time.time(),definition=SCOPE,reference_protocol=str(reference),reference_sha256=sha(reference),new_stage_teacher_provenance=current_provenance,new_stage_provenance_scope='Applies only to new CorrCA exports, not retroactively to historical control models; an absent new-model score remains absent.',scores=rows,evidence=evidence,selection='All newly exported checkpoints are evaluated; historical lw5/79543 and strong5TB/19519 are separate controls, not assumed training initialization. No seven-family headline or historical43 numeric comparison.')
 baseline=next((r for r in rows if r['model']=='joint_corrca_baseline_lw5_79543'),None)
 reference5=next((r for r in rows if r['model']=='joint_corrca_reference_5tb_19519'),None)
 fork=next((r for r in rows if r['model']=='joint_corrca_reference_nogram74663'),None)
 for r in rows:
  r['delta_vs_lw5_control']={f:r['family_scores'][f]-baseline['family_scores'][f] for f in r['family_scores'] if baseline and f in baseline['family_scores']}
  r['delta_vs_strong5tb']={f:r['family_scores'][f]-reference5['family_scores'][f] for f in r['family_scores'] if reference5 and f in reference5['family_scores']}
  r['delta_vs_nogram_fork']={f:r['family_scores'][f]-fork['family_scores'][f] for f in r['family_scores'] if fork and f in fork['family_scores']}
  r['main_delta_vs_lw5_control']=r['main_five_family_score']-baseline['main_five_family_score'] if r['primary_complete'] and baseline and baseline['primary_complete'] else None
  r['main_delta_vs_strong5tb']=r['main_five_family_score']-reference5['main_five_family_score'] if r['primary_complete'] and reference5 and reference5['primary_complete'] else None
  r['main_delta_vs_nogram_fork']=r['main_five_family_score']-fork['main_five_family_score'] if r['primary_complete'] and fork and fork['primary_complete'] else None
 write(OUT/'scores.json',result)
 with (OUT/'scores.csv').open('w',newline='') as f:
  w=csv.writer(f);w.writerow(['family','dataset',*[r['model'] for r in rows]])
  for family,datasets in sets.items():
   for d in datasets:w.writerow([family,d,*[r['dataset_scores'][family].get(d,'') for r in rows]])
 lines=['# Joint-teacher evaluation','',SCOPE,'','| model | Complete cells | Five-family mean |','|---|---:|---:|']
 for r in rows:lines.append(f"| {r['model']} | {r['complete_cells']}/55 | {format(r['main_five_family_score'],'.4f') if r['primary_complete'] else 'Incomplete; no mean'} |")
 lines+=['','Detection families are supplementary. Scores require all prescribed seeds/folds and protocol validation. Historical43 and screening45 E50 scores are not reused.','', 'Current pending cells and evidence: scores.json; real execution state: status.json.']
 for limit in current_provenance.get('evaluation_claim_limits',[]):
  lines+=['',f"New CorrCA exports only — external teacher {limit['teacher']}: {limit['known_evaluation_overlap']}. Locked scores remain unchanged; affected cells cannot establish independent generalization."]
 (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
 return result
def main():
 global OUT,DEST
 p=argparse.ArgumentParser();p.add_argument('--campaign',type=Path,default=OUT);a=p.parse_args();OUT=DEST=a.campaign.resolve()
 DEST.mkdir(parents=True,exist_ok=True)
 with (DEST/'report.lock').open('a') as lock:
  try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:return
  build()
if __name__=='__main__':main()
