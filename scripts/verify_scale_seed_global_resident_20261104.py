#!/usr/bin/env python3
"""CPU-only full member/byte audit of resident global-task inputs."""
import json,hashlib,sys,traceback,datetime
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs/02_eval_runs/scale_seed_fmid_single_20261104'
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import verify_unified_global_inputs as verifier

def norm(p):
 for marker in ['/Classification/','/Regression/']:
  if marker in p:return marker+p.split(marker,1)[1]
 return p

def main():
 benchmark=sys.argv[1]
 results={};target=OUT/'validation/global_resident_comparison.json'
 if target.exists():results=json.loads(target.read_text())
 for p in sorted((OUT/'validation/global_inputs').glob('*.json')):
  if p.name.endswith('.resident.json'):continue
  ds=p.stem
  if results.get(ds,{}).get('status')=='PASS':continue
  try:
   expected=json.loads(p.read_text());actual=verifier.build(ds,benchmark,expected)
   matched={k:actual[k]==expected[k] for k in ['dataset','task','counts','membership_sha256']}
   matched['source_bytes']={norm(k):v for k,v in actual['canonical_source_files'].items()}=={norm(k):v for k,v in expected['canonical_source_files'].items()}
   assert all(matched.values()),matched
   proof=OUT/'validation/global_inputs'/(ds+'.resident.json')
   proof.write_text(json.dumps(actual)+'\n')
   results[ds]=dict(status='PASS',matched=matched,counts=actual['counts'],membership_sha256=actual['membership_sha256'],canonical_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),resident_proof=str(proof),resident_sha256=hashlib.sha256(proof.read_bytes()).hexdigest(),verified_at=datetime.datetime.now(datetime.timezone.utc).isoformat())
   print('PASS',ds,flush=True)
  except Exception as e:
   results[ds]=dict(status='REVIEW',error=str(e));traceback.print_exc()
  temp=target.with_suffix('.tmp');temp.write_text(json.dumps(results,indent=2)+'\n');temp.replace(target)
if __name__=='__main__':main()
