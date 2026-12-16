#!/usr/bin/env python3
"""Compare all seven retrieval/clustering inputs with canonical manifests."""
import hashlib,json,sys,zipfile,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
OUT=ROOT/'outputs/02_eval_runs/scale_seed_fmid_single_20261104';CANON='/mnt/huawei_deepcad/benchmark';BENCH=Path('/data_2/suxin/test-dataset')
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def actual(p):return BENCH/str(p)[len(CANON)+1:] if str(p).startswith(CANON+'/') else Path(p)
def main():
 from dinov3.eval.bio_frozen_eval.retrieval_clustering import build_retrieval_dataset,RxRx1ZipDataset
 target=OUT/'validation/retrieval_inputs_verified.json';proofs=json.loads(target.read_text()) if target.exists() else {}
 for ds in ['lc25000','nct-crc-he-1k','crc-val-he-7k','nct-crc-he-100','hpa-subcellular','rxrx3-core','rxrx1-cross']:
  if proofs.get(ds,{}).get('status')=='PASS':continue
  mf=ROOT/'outputs/02_eval_inputs/formal_v4'/f'{ds}_retrieval_manifest.json';d=json.loads(mf.read_text());n=0
  if ds in ['lc25000','nct-crc-he-1k','crc-val-he-7k','nct-crc-he-100']:
   dataset,_=build_retrieval_dataset(ds,benchmark_root=BENCH)
   if hasattr(dataset,'samples'):rows=[(CANON+str(p)[len(str(BENCH)):],int(label),sha(p)) for p,label in dataset.samples]
   else:rows=[(str(ident),int(label),hashlib.sha256(data).hexdigest()) for data,label,ident in dataset.rows]
   assert rows==[(r['sample_id'],r['label'],r['image_sha256']) for r in d['records']],ds;n=len(rows)
  elif ds=='hpa-subcellular':
   for p,h in d['source_hashes'].items():assert sha(actual(p))==h
   seen={}
   for rows in d['records'].values():
    for r in rows:
     if r['sample_id'] not in seen:seen[r['sample_id']]=sha(actual(r['sample_id']))
     assert seen[r['sample_id']]==r['image_sha256']
   n=len(seen)
  elif ds=='rxrx3-core':
   base=Path('/data_2/suxin/eval_inputs/formal_v3/rxrx3-core')
   for f,h in d['source_hashes'].items():assert sha(base/f)==h,(ds,f)
   n=len(d['records'])
  else:
   archive=actual(d['source_archive']);csv=actual(d['source_csv']);assert sha(csv)==d['source_csv_sha256']
   for role in ['gallery','query']:
    dataset=RxRx1ZipDataset(archive,csv,role);rows=d['records'][role]
    assert [r['site_id'] for r in dataset.rows]==[r['sample_id'] for r in rows]
    assert dataset.labels.tolist()==[r['label'] for r in rows]
   members=OUT/'validation/rxrx1_v4_member_hashes.json';assert sha(members)==d['member_index_sha256']
   index=json.loads(members.read_text())
   with zipfile.ZipFile(archive) as z:
    for i,(name,r) in enumerate(index.items()):
     b=z.read(name);assert len(b)==r['bytes'] and hashlib.sha256(b).hexdigest()==r['sha256'],name
     if i%10000==0:print('RxRx1 member hashes',i,'/',len(index),flush=True)
   n=len(index)
  proofs[ds]=dict(status='PASS',manifest_sha256=sha(mf),verified_source_units=n,time=time.time(),scope='canonical members/labels/split and original image bytes; no feature extraction')
  temp=target.with_suffix('.tmp');temp.write_text(json.dumps(proofs,indent=2)+'\n');temp.replace(target);print('RETRIEVAL INPUTS PASS',ds,n,flush=True)
if __name__=='__main__':main()
