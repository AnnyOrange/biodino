import subprocess,concurrent.futures,os,zipfile,hashlib
from pathlib import Path
def part(job):
 url,name,start,end=job
 p=Path(f'{name}.chunk{start}')
 if p.exists() and p.stat().st_size==end+1-start:return p
 for proxy in ['http://127.0.0.1:17990']*3:
  if subprocess.call(['curl','-fsSL','--max-time','650','-x',proxy,'-r',f'{start}-{end}',url,'-o',str(p)])==0 and p.stat().st_size==end+1-start:return p
 raise ValueError(str(p))
import json,urllib.parse
def download(url,name,size,md5):
 if Path(name).is_file():return
 with concurrent.futures.ThreadPoolExecutor(4) as e:
  files=[e.submit(part,(url,name,k,min(size,k+12000000)-1)) for k in range(0,size,12000000)]
  paths=[j.result() for j in files]
 temp=Path(name+'.complete')
 with temp.open('wb') as o:
  for p in paths:o.write(p.read_bytes())
 if md5:
  with temp.open('rb') as fp:assert hashlib.file_digest(fp,'md5').hexdigest()==md5
 if name.endswith('.zip'):assert zipfile.ZipFile(temp).testzip() is None
 temp.replace(name)
 for p in paths:p.unlink()
 print(name,'ready',flush=True)
import sys
for id in sys.argv[1:]:
 a=json.load(open(f'{id}.json'))
 for f in a['files']:
  name=f['key']
  try:download(f'https://zenodo.org/records/{id}/files/'+urllib.parse.quote(name),name,f['size'],f['checksum'].split(':')[1])
  except Exception as err:print(name,'failed',err,flush=True)
