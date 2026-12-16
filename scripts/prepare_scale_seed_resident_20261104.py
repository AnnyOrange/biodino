#!/usr/bin/env python3
"""Verify relocated inputs against canonical membership and byte hashes."""
import argparse,hashlib,json,os,time,traceback,collections
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs/02_eval_runs/scale_seed_fmid_single_20261104';DEST=ROOT/'outputs/02_eval_runs/unified_paper'
def read(p):return json.loads(Path(p).read_text())
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,d):
 p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix('.tmp');q.write_text(json.dumps(d,indent=2)+'\n');q.replace(p)
def sig(p):
 s=Path(p).stat();return dict(size=s.st_size,mtime_ns=s.st_mtime_ns,ctime_ns=s.st_ctime_ns,inode=s.st_ino)
def relocate(s):
 if isinstance(s,str) and s.startswith('/mnt/huawei_deepcad/dinov3/'):return str(ROOT)+s[len('/mnt/huawei_deepcad/dinov3'):]
 if isinstance(s,list):return [relocate(v) for v in s]
 if isinstance(s,dict):return {k:relocate(v) for k,v in s.items()}
 return s

def allen():
 import verify_unified_global_inputs as verifier
 benchmark=read(OUT/'campaign.json')['environment']['UNIFIED_PAPER_BENCHMARK_ROOT']
 datasets=sorted({j['dataset'] for j in read(OUT/'queue.json')['tasks'] if j['runner']=='run_unified_paper_global'})
 for dataset in datasets:
  prefix='allen' if dataset=='allen-cell-volume' else dataset
  target=OUT/'validation'/f'{prefix}_verified.json'
  if target.exists():continue
  source=OUT/'validation'/f'{prefix}_canonical.json'
  canonical=read(source);got=verifier.build(dataset,benchmark,canonical)
  def key(p):
   for marker in ['/Classification/','/Regression/']:
    if marker in p:return '/mnt/huawei_deepcad/benchmark'+marker+p.split(marker,1)[1]
   return p
  got['canonical_source_files']={key(p):h for p,h in got['canonical_source_files'].items()}
  for name in ['dataset','task','counts','membership_sha256','canonical_source_files']:assert got[name]==canonical[name],dataset+'/'+name
  got['canonical_proof_sha256']=sha(source);write(target,got)
  for file in [OUT/'config.json',DEST/'config.json']:
   d=read(file);d.setdefault('global_input_proofs',{})[dataset]=dict(path=str(target),sha256=sha(target));write(file,d)
  print('GLOBAL MEMBERS AND BYTES VERIFIED',dataset,flush=True)

def small():
 os.environ.update(read(OUT/'campaign.json')['environment'])
 from dinov3.eval.bio_detection.native import resolve_source_image
 from dinov3.eval.bio_segmentation.datasets.bbbc038_official import resolve_path
 p=ROOT/'outputs/02_eval_inputs/formal_v4/bccd_native_manifest.json';target=DEST/'validation/ai_native_bccd_resident.json'
 canonical=OUT/'validation/bccd_canonical_hashes.json'
 if p.exists() and canonical.exists() and not target.exists():
  d=read(p);fingerprints={};stats={};expected=read(canonical)
  for r in d['records']:
   q=resolve_source_image(r['path']);h=sha(q);assert h==expected[r['path']];fingerprints[str(q)]=h;stats[str(q)]=sig(q)
  write(target,dict(manifest_sha256=sha(p),n_records=len(d['records']),source_fingerprints=fingerprints,source_stats=stats));print('BCCD BYTES VERIFIED',flush=True)
 p=ROOT/'outputs/02_eval_inputs/formal_v4/bbbc038_official_manifest.json';target=OUT/'validation/bbbc038_verified.json'
 if p.exists() and not target.exists():
  d=read(p);n=0
  for rows in d['splits'].values():
   for r in rows:
    for key in ['image','instances']:assert sha(resolve_path(r[key]))==r[key+'_sha256'];n+=1
  write(target,dict(manifest_sha256=sha(p),files=n,counts={s:len(r) for s,r in d['splits'].items()}));print('BBBC038 BYTES VERIFIED',flush=True)

def ctc():
 target=DEST/'validation/ai_ctc_inputs_complete.json'
 if target.exists():return
 p=ROOT/'outputs/02_eval_inputs/formal_v3/ctc_native_full/data_manifest.json'
 if not p.exists():return
 proof=DEST/'validation/ctc_canonical_manifest.json'
 canonical=read(proof if proof.exists() else p)
 if not all(Path(relocate(r['path'])).is_file() and Path(relocate(r['path'])).stat().st_size==r['bytes'] for r in canonical['files']):return
 if not proof.exists():write(proof,canonical)
 proofs=[]
 for domain in canonical['domains']:
  dest=DEST/'validation'/f'ai_ctc_data_{domain}.json';rows=[r for r in canonical['files'] if r['source_member'].startswith(domain+'/')]
  fingerprints={};stats={};prior=read(dest) if dest.exists() else {}
  for r in rows:
   q=Path(relocate(r['path']));s=sig(q)
   if prior.get('source_stats',{}).get(str(q))!=s:assert sha(q)==r['sha256'],str(q)
   fingerprints[str(q)]=r['sha256'];stats[str(q)]=s
  write(dest,dict(domain=domain,source_stats=stats,source_fingerprints=fingerprints));proofs.append(str(dest));print('CTC VERIFIED',domain,flush=True)
 split=ROOT/'outputs/02_eval_inputs/formal_v3/ctc/split_manifest.jsonl';assert sha(split)==canonical['source_split_manifest_sha256']
 write(p,relocate(canonical))
 write(target,dict(status='PASS',domains=20,files=len(canonical['files']),canonical_manifest_sha256=sha(proof),resident_manifest_sha256=sha(p),source_split_manifest_sha256=sha(split),domain_proofs=proofs))

def main():
 p=argparse.ArgumentParser();p.add_argument('--loop',action='store_true');args=p.parse_args()
 while True:
  for fn in [allen,small,ctc]:
   try:fn()
   except Exception as e:write(OUT/'validation'/f'{fn.__name__}_pending.json',dict(time=time.time(),error=repr(e)));traceback.print_exc()
  if not args.loop:return
  time.sleep(60)
if __name__=='__main__':main()
