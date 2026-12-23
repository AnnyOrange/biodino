"""Read only. Verify the evaluation run's actual training configuration and example tar members on suxin."""
from pathlib import Path
import json,glob,tarfile,hashlib,sys
import numpy as np
from PIL import Image
import io
config={}
for stage in ['ssl_ld094','e4880']:
 lines=(Path(stage)/'config.yaml').read_text().splitlines()
 config[stage]={k:next((t.strip().split(': ',1)[1] for t in lines if t.startswith('  '+k+': ')),None) for k in ['dataset_path','wds_deterministic_resampling']}
assert config['ssl_ld094']['dataset_path']==config['e4880']['dataset_path']
pools=[s.split('=',1)[1] for s in config['e4880']['dataset_path'].split(':',1)[1].split('::')[0].split('||')]
files=[sorted(glob.glob(p)) for p in pools]
print(json.dumps(dict(stage_config=config,counts=list(map(len,files)))),flush=True)
for i,name,targets in [
 (1,'filtered_mixed_train_w11-000056.tar',['idr0034-']),
 (1,'filtered_mixed_train_w03-000059.tar',['idr0036-']),
 (2,'filtered_projection_20TB_nested-r044-000022.tar',['idr0017-']),
 (2,'filtered_projection_20TB_nested-r067-000012.tar',['idr0072-']),
 (1,'filtered_mixed_train_w02-000042.tar',['id004968843_oid53073_crop_0_0','id004932229_oid24315_crop_0_0'])]:
 path=next(x for x in files[i] if Path(x).name==name)
 found=set();imgs={}
 with tarfile.open(path,'r:') as z:
  for m in z:
   if m.name.endswith('.ch1.tif') and m.name.split('.')[0] in targets:
    b=z.extractfile(m).read()
    a=np.array(Image.open(io.BytesIO(b)))
    scaled=np.rint((a.astype(float)-a.min())*255/np.ptp(a)).astype('uint8')
    imgs[m.name.split('.')[0]]=dict(sha256_tif=hashlib.sha256(b).hexdigest(),sha256_pixels=hashlib.sha256(a).hexdigest(),sha256_minmax8=hashlib.sha256(scaled).hexdigest(),shape=list(a.shape))
   if not m.name.endswith('.meta.json'):continue
   d=json.load(z.extractfile(m));src=d.get('source_path',d.get('original_path',''))
   for key in targets:
    if key in found or (key not in m.name and key not in src):continue
    found.add(key)
    print(json.dumps(dict(shard=path,member=m.name,source=src,crop=d.get('source_crop_coordinates'),**imgs.get(key,{}))),flush=True)
   if len(found)==len(targets):break
 assert len(found)==len(targets)
