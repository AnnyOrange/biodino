from pathlib import Path
import hashlib,sys,os,json,tarfile,zipfile,platform
import cv2,onnxruntime,numpy,torch,scipy,sklearn
sys.path.insert(0,str(Path.cwd().parent))
from archives import Archive
manifest={'github_commit':'5417b20e5bbf0f885ecb6193fe9ff78d140a09be','python':platform.python_version(),'packages':{m.__name__:m.__version__ for m in (cv2,onnxruntime,numpy,torch,scipy,sklearn)},'sha256':{},'source':{}}
with Archive(31) as a,tarfile.open(fileobj=a) as t:
 zf=next(i for i in t if i.isfile() and i.name.endswith('.zip'))
 with zipfile.ZipFile(t.extractfile(zf)) as z:
  for k in z.namelist():
   if k.startswith('Models/Medaka/') and not k.endswith('/'):
    b=z.read(k)
    assert b==(Path('..')/k).read_bytes()
    manifest['sha256'][k]=hashlib.sha256(b).hexdigest()
for p in sorted(Path('upstream').rglob('*.py')):
 b=p.read_bytes();manifest['source'][str(p.relative_to('upstream'))]=hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()
Path('results/provenance.json').write_text(json.dumps(manifest,indent=2))
