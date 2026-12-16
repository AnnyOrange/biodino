#!/usr/bin/env python3
"""CPU-only segmentation membership and source-byte fingerprints, without tensors."""
import argparse,hashlib,json,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
OUT=ROOT/'outputs/02_eval_runs/scale_seed_fmid_single_20261104'

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--benchmark',required=True,type=Path);a=ap.parse_args()
 from dinov3.eval.bio_segmentation.datasets import DATASET_REGISTRY
 from dinov3.eval.bio_segmentation.datasets.pannuke import _find_fold_arrays
 from dinov3.eval.bio_segmentation.scripts.run_linear_probe_pipeline import _resolve_data_root
 os.environ.update(DINOV3_MONUSEG_MANIFEST_FILE='monuseg2018_train30_extra7val_test14_manifest.json',DINOV3_MONUSEG_MANIFEST_SHA256='52dd206e30f91238666b80e5b99501bb3111f79129c8e6400d91a2895a3632ec',DINOV3_MONUSEG_COUNTS=json.dumps(dict(train=30,val=7,test=14)))
 cachefile=OUT/'validation/segmentation_source_hash_cache.json'
 cache=json.loads(cachefile.read_text()) if cachefile.exists() else {}
 globalcache=ROOT/'outputs/02_eval_runs/unified_paper/validation/global_source_hash_cache.json'
 if globalcache.exists():cache.update(json.loads(globalcache.read_text()))
 def digest(p):
  p=Path(p);st=p.stat();sig=dict(size=st.st_size,mtime_ns=st.st_mtime_ns,ctime_ns=st.st_ctime_ns,inode=st.st_ino);prior=cache.get(str(p),{})
  if not all(prior.get(k)==v for k,v in sig.items()):
   with p.open('rb') as f:h=hashlib.file_digest(f,'sha256').hexdigest()
   cache[str(p)]=dict(sig,sha256=h)
  return cache[str(p)]['sha256']
 def identity(p):
  s=str(p)
  return s.split('/segmentation/',1)[1] if '/segmentation/' in s else str(Path(p).relative_to(a.benchmark))
 folds=['pannuke-fold1-train-fold2-val-fold3-test','pannuke-fold2-train-fold1-val-fold3-test','pannuke-fold3-train-fold2-val-fold1-test']
 target=OUT/'validation/segmentation_input_identities.json';output=json.loads(target.read_text()) if target.exists() else {}
 for ds in ['cellpose','monuseg','multimodal_cellseg','conic','livecell','pannuke','tissuenet','bbbc038']:
  root=_resolve_data_root(a.benchmark/'segmentation',ds);_,fn,kind=DATASET_REGISTRY[ds]
  protocols=folds if ds=='pannuke' else ['neurips22-author-public52-v2' if ds=='multimodal_cellseg' else 'official-baseline-fold0-nested-v1' if ds=='conic' else 'formal-static-v1']
  for protocol in protocols:
   if ds+'__'+protocol in output:continue
   parts={};files={}
   def add(p):files[identity(p)]=digest(p);return identity(p)
   for split in ['train','val','test']:
    if kind=='file':
     kwargs={'split_protocol':protocol} if ds=='multimodal_cellseg' else {}
     images,labels=fn(str(root),split=split,**kwargs);parts[split]=[[add(p),[add(f) for f in sorted(Path(q).glob('*')) if f.is_file()] if Path(q).is_dir() else add(q)] for p,q in zip(images,labels)]
    elif kind=='coco':
     annotation,image_root=fn(str(root),split=split);d=json.loads(Path(annotation).read_text());add(annotation)
     lookup={}
     for folder,_,names in os.walk(image_root):
      for name in names:lookup.setdefault(name,Path(folder)/name)
     parts[split]=[[row['id'],add(Path(image_root)/row['file_name'] if (Path(image_root)/row['file_name']).exists() else lookup[Path(row['file_name']).name])] for row in d['images']]
    elif ds=='conic':
     images,labels,indices=fn(str(root),split=split,split_protocol=protocol);parts[split]=dict(images=add(images),labels=add(labels),indices=list(map(int,indices)))
    elif ds=='pannuke':
     fold=int(protocol.split('-')[{'train':1,'val':3,'test':5}[split]].replace('fold',''))
     dirs=fn(str(root));images,labels=_find_fold_arrays(dirs[fold]);parts[split]=dict(fold=fold,images=add(images),labels=add(labels))
    else:parts[split]=dict(array=add(fn(str(root),split=split)))
   payload=dict(dataset=ds,protocol=protocol,members=parts,source_sha256=files)
   output[ds+'__'+protocol]=dict(identity_sha256=hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',',':')).encode()).hexdigest(),payload=payload)
   target.write_text(json.dumps(output)+'\n');cachefile.write_text(json.dumps(cache)+'\n');print('INPUT HASHED',ds,protocol,len(files),flush=True)
if __name__=='__main__':main()
