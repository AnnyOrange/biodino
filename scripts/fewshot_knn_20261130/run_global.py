#!/usr/bin/env python3
"""FM11 frozen-feature kNN (k=20, T=0.07) and few-shot probes on the canonical v4 ID splits.

Same feature extraction/splits as run_unified_paper_global.py; train/test features are retained
(they feed export_biopano_predictions_20261209.py). Copied from suxin runs/fewshot_knn_20261130.
"""
from __future__ import annotations
import argparse,hashlib,json,os,sys
from pathlib import Path
PY=os.environ.get('UNIFIED_PAPER_PYTHON','/mnt/huawei_deepcad/eval_envs/retest_20260918_v2/bin/python')
if sys.executable!=PY:os.execv(PY,[PY,'-u',__file__,*sys.argv[1:]])
ROOT=Path('/mnt/huawei_deepcad/dinov3')
# FM11 kNN/few-shot campaign (suxin fewshot_knn_20261130): paper dir next to this file unless FEWSHOT_KNN_PAPER is set
OUT=Path(os.environ.get('FEWSHOT_KNN_PAPER',Path(__file__).resolve().parent/'paper'))
os.environ['DINOV3_CODE_ROOT']=str(ROOT);sys.path[:0]=[str(Path(__file__).resolve().parent),str(ROOT),str(ROOT/'scripts'),'/mnt/huawei_deepcad/benchmark_model']
import numpy as np,torch
from dinov3.eval.bio_frozen_eval.registry import build_dataset,NATIVE_TEST_SPLIT_DATASETS,UNSUPPORTED_OFFICIAL_SPLIT_DATASETS
from dinov3.eval.bio_frozen_eval.encoder import Dinov3CkptEncoder,extract_features
from dinov3.eval.bio_frozen_eval.group_keys import GROUP_SPLIT_DATASETS,group_keys
from dinov3.eval.bio_frozen_eval.make_group_splits import group_split_indices
from dinov3.eval.bio_frozen_eval.run_classification import split_protocol_for_dataset,resolve_image_size,resolve_dataset_resize_size,_validate_explicit_split_labels
from dinov3.eval.bio_frozen_eval import probes
from run_shared_frozen_stage1_20260917 import identities as source_identities
BENCHMARK_ROOT=os.environ.get('UNIFIED_PAPER_BENCHMARK_ROOT','/mnt/huawei_deepcad/benchmark')

def identities(dataset,split):
 records,labels=source_identities(dataset,split)
 if hasattr(dataset,'coco_image_ids'):
  assert len(records)==len(dataset.coco_image_ids)
  records=[(name+'#image_id='+image_id,label) for (name,label),image_id in zip(records,dataset.coco_image_ids)]
 canonical=os.environ.get('UNIFIED_PAPER_CANONICAL_BENCHMARK_ROOT','/mnt/huawei_deepcad/benchmark')
 if canonical!=BENCHMARK_ROOT:
  records=[(canonical+name[len(BENCHMARK_ROOT):] if name.startswith(BENCHMARK_ROOT+'/') else name,label) for name,label in records]
 if hasattr(dataset,'coco_image_ids'):
  records=[(name.replace(canonical+'/segmentation/LIVECell/LIVECell_dataset_2021/',canonical+'/Regression/LIVECell_Cell_Count/data/'),label) for name,label in records]
 return records,labels

def make_encoder(spec,dataset,size,resize):
 if spec['kind']=='biodino':
  return Dinov3CkptEncoder(checkpoint=Path(spec['checkpoint']),train_config=Path(spec['train_config']),device='cuda:0',n_last_blocks=1,use_avgpool=True,autocast_dtype=torch.bfloat16,image_size=size,resize_size=resize,channel_policy='auto')
 from run_new_fm_v4_linear_20261016 import MODELS
 if spec['model'] in MODELS:
  from unified_paper_encoders import NewFormalGlobalEncoder
  encoder=NewFormalGlobalEncoder(spec['model'],'cuda:0',64);encoder.set_dataset(dataset);return encoder
 from run_fm_rules import StandardExternalEncoder
 return StandardExternalEncoder(spec['model'],size,resize)

def main():
 from unified_paper_gpu_admission import reserve_for_current_command
 reserve_for_current_command()
 p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--dataset',required=True);p.add_argument('--cache-only',action='store_true');p.add_argument('--diagnostic-pretraining-overlap',action='store_true');a=p.parse_args()
 if a.diagnostic_pretraining_overlap and (a.model,a.dataset)!=('openpath','pcam'):
  raise ValueError('Pretraining-overlap diagnostic is limited to OpenPath/PCam')
 cfg=json.loads((OUT/'config.json').read_text());spec=next(m for m in cfg['models'] if m['model']==a.model)
 fingerprints=dict(cfg.get('source_fingerprints',{}).get(a.dataset,{}));input_proof=cfg.get('global_input_proofs',{}).get(a.dataset);verified_stats={};proof={}
 if input_proof:
  proof_path=Path(input_proof['path']);assert hashlib.sha256(proof_path.read_bytes()).hexdigest()==input_proof['sha256']
  proof=json.loads(proof_path.read_text());fingerprints.update(proof['source_fingerprints']);verified_stats=proof.get('source_stats',{})
 for path,expected in fingerprints.items():
  stat=Path(path).stat();signature=dict(size=stat.st_size,mtime_ns=stat.st_mtime_ns,ctime_ns=stat.st_ctime_ns,inode=stat.st_ino)
  if verified_stats.get(path)==signature:continue
  with Path(path).open('rb') as stream:actual=hashlib.file_digest(stream,'sha256').hexdigest()
  if actual!=expected:raise ValueError(f'Remote data source differs from shared canonical file: {path}')
 if a.dataset in UNSUPPORTED_OFFICIAL_SPLIT_DATASETS:raise ValueError('Open-set task requires its existing retrieval/classification evaluator')
 if a.dataset not in NATIVE_TEST_SPLIT_DATASETS and a.dataset not in GROUP_SPLIT_DATASETS:raise ValueError('No verified native or grouped split for this entry')
 torch.set_num_threads(2);np.random.seed(0);torch.manual_seed(0)
 out=(OUT/'diagnostics'/'openpath_pcam_pretraining_overlap' if a.diagnostic_pretraining_overlap
      else OUT/'results'/a.model/'global'/a.dataset)
 out.mkdir(parents=True,exist_ok=True);target=out/'component_result.json'
 if target.exists():return
 size=resolve_image_size(a.dataset,'best',224);resize=resolve_dataset_resize_size(a.dataset,size,0)
 if a.cache_only:
  class CachedOnly:
   def encode_images(self,images):raise ValueError('Cache-only repair forbids encoder extraction')
  for part in ['train','test'] if a.dataset in NATIVE_TEST_SPLIT_DATASETS else ['train']:
   with np.load(out/f'{part}_features.npz') as z:
    assert str(z['model'])==a.model and len(z['features'])==len(z['labels'])
  encoder=CachedOnly()
 else:encoder=make_encoder(spec,a.dataset,size,resize)
 # Frozen inference microbatch does not alter downstream solver/training budget.
 original_encode=encoder.encode_images
 microbatch=2 if spec['min_free_mib']>=16000 or size>224 else 8
 inference_batches=set();oom_backoffs=0;calibrated=False
 def encode_micro(images):
  nonlocal microbatch,oom_backoffs,calibrated
  chunks=[];offset=0
  while offset<len(images):
   n=min(microbatch,len(images)-offset)
   free_before=torch.cuda.mem_get_info()[0];baseline=torch.cuda.memory_allocated();torch.cuda.reset_peak_memory_stats()
   try:encoded=original_encode(images[offset:offset+n])
   except torch.cuda.OutOfMemoryError:
    if n<=1:raise
    microbatch=max(1,n//2);oom_backoffs+=1;calibrated=True;torch.cuda.empty_cache();continue
   chunks.append(encoded);offset+=n;inference_batches.add(n)
   if not calibrated and n==microbatch:
    transient=max(torch.cuda.max_memory_allocated()-baseline,64*2**20)
    # Reserve half the observed free VRAM for other jobs and fragmentation.
    capacity=int(n*(max(0,free_before-2*2**30)*.5)/transient)
    limit=8 if size>224 else 32
    microbatch=max(1,min(limit,max(n,capacity)));calibrated=True
    print('FROZEN INFERENCE BATCH',a.model,a.dataset,microbatch,'initial_peak_delta_mib',transient/2**20,flush=True)
  return np.concatenate(chunks)
 encoder.encode_images=encode_micro
 ds,task=build_dataset(a.dataset,'train',None,None,benchmark_root=BENCHMARK_ROOT)
 if proof.get('source_order',{}).get('train'):
  from verify_unified_global_inputs import align_source_order
  align_source_order(ds,proof['source_order']['train'],BENCHMARK_ROOT)
 records,_=identities(ds,'train');x,y=extract_features(ds,encoder,out/'train_features.npz',64,2,False,a.model,save_features=True,save_paths=True)
 split=split_protocol_for_dataset(a.dataset);test_records=[];train_records=[]
 if a.dataset in NATIVE_TEST_SPLIT_DATASETS:
  test_ds,_=build_dataset(a.dataset,'test',None,None,benchmark_root=BENCHMARK_ROOT)
  if proof.get('source_order',{}).get('test'):
   from verify_unified_global_inputs import align_source_order
   align_source_order(test_ds,proof['source_order']['test'],BENCHMARK_ROOT)
  test_records,_=identities(test_ds,'test')
  xt,yt=extract_features(test_ds,encoder,out/'test_features.npz',64,2,False,a.model,save_features=True,save_paths=True);train_records=records
  # Public compressed MedMNIST lacks donor mapping: preserve image identifiers and document the limitation.
  test_groups=[r[0] for r in test_records];group_note='Published test image IDs; higher-level donor/source metadata unavailable in this loader; inference conditional on image independence'
  if a.dataset=='livecell-cell-count':
   test_groups=[r[0].split('#image_id=')[0] for r in test_records]
   group_note='Official COCO annotation records retained; repeated records of the same original image share one source-image group. Acquisition/patient grouping unresolved; image-conditional inference only.'
 elif a.dataset=='bbbc013':
  test_records=records;test_groups=[v.split('-')[0] for v in group_keys(a.dataset,ds)];group_note='Replicate row within compound; 4 OOF folds per compound; all 12 wells in a replicate stay together for uncertainty'
 else:
  tr,te=group_split_indices(a.dataset,ds,BENCHMARK_ROOT);groups=group_keys(a.dataset,ds,BENCHMARK_ROOT)
  train_records=[records[i] for i in tr];test_records=[records[i] for i in te];test_groups=[groups[i] for i in te];group_note='Existing committed group_keys source unit'
  if set(groups[i] for i in tr)&set(test_groups):raise ValueError('Group leakage')
  xt,yt=x[te],y[te];x,y=x[tr],y[tr]
 # CPU solvers no longer need the frozen encoder or its bound-method closure.
 del encoder,original_encode
 import gc
 gc.collect();torch.cuda.empty_cache()
 from unified_paper_gpu_admission import release_current_reservation
 release_current_reservation()
 from fewshot_scores import evaluate
 result=evaluate(x,y,None if a.dataset=='bbbc013' else xt,None if a.dataset=='bbbc013' else yt,task,a.dataset,records)
 manifest={'protocol':split,'train':train_records,'test':test_records,'test_groups':test_groups,'group_note':group_note}
 mp=out/'sample_manifest.json'
 mp.write_text(json.dumps(manifest,indent=2)+'\n')
 row={**result,'model':a.model,'dataset':a.dataset,'task':task,'checkpoint':spec['checkpoint'],
      'k':20,'temperature':0.07,'split':split,'sample_manifest':str(mp),
      'split_sha256':hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()}
 tmp=target.with_suffix('.tmp')
 tmp.write_text(json.dumps(row,indent=2)+'\n');tmp.replace(target)
 print('COMPLETE kNN/few-shot',a.model,a.dataset,flush=True)
if __name__=='__main__':main()
