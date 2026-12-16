#!/usr/bin/env python3
"""Compare recorded sample identities; no inference from matching scores/counts."""
import argparse,hashlib,json
from pathlib import Path

def sha(raw):return hashlib.sha256(raw).hexdigest()
def normalize(x):
 if isinstance(x,str):
  for prefix in ['/benchmark/','/test-dataset/','/benchmark_standard_view_20260917/']:
   if prefix in x:return x.split(prefix,1)[1]
  return x
 if isinstance(x,list):return [normalize(v) for v in x]
 if isinstance(x,dict):return {k:normalize(v) for k,v in x.items()}
 return x
def digest(x):return sha(json.dumps(normalize(x),sort_keys=True,separators=(',',':')).encode())
def collect(rows):
 output={}
 for r in rows:
  path=Path(r['source'])
  if str(path) in output:continue
  item=dict(source=str(path));output[str(path)]=item
  if not path.is_file():item['source_missing']=True;continue
  raw=path.read_bytes();data=json.loads(raw);item['source_sha256']=sha(raw)
  candidates=[Path(json.loads(r.get('evidence','{}')).get('manifest_path','/__missing__')),path.parent/'sample_manifest.json',path.parent/'test_sample_manifest.json']
  for p in candidates:
   if not p.is_file():continue
   try:d=json.loads(p.read_text())
   except (ValueError,OSError):continue
   identity=None
   if isinstance(d,dict) and isinstance(d.get('train'),list) and isinstance(d.get('test'),list):
    identity={k:sorted(normalize(d[k]),key=lambda x:json.dumps(x,sort_keys=True)) for k in ['train','val','test'] if isinstance(d.get(k),list)}
    item['membership_scope']='train/val/test members and labels'
   elif isinstance(d,dict) and isinstance(d.get('samples'),list):
    wanted=['sample_id','group_id','stratum','image_path','label_path','label_sha256']
    identity=[dict({k:v for k,v in row.items() if k in wanted},stratum=row.get('stratum','all')) for row in d['samples']]
    identity=sorted(normalize(identity),key=lambda x:json.dumps(x,sort_keys=True));item['membership_scope']='recorded test members, groups and label hashes'
   if identity is not None:
    item.update(membership_sha256=digest(identity),manifest_path=str(p),manifest_sha256=sha(p.read_bytes()));break
  if r['task']=='cell_tracking':
   p=path.parent/'invocation_manifest.json'
   if p.is_file():
    d=json.loads(p.read_text());item.update(ctc_identity_sha256=digest(dict(dataset=d['dataset'],recipe=d['recipe'],seed=d['seed'])),invocation_sha256=sha(p.read_bytes()),invocation_path=str(p))
 return output
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--requests',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 result=collect(json.loads(a.requests.read_text()));a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2)+'\n')
 print(len(result),'result sources checked')
