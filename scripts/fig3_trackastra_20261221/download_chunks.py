"""Download each public CTC archive directly on hxw, verify SHA against project archive."""
import os,subprocess,hashlib,shutil,zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from datetime import datetime
root=Path('data')
for line in Path('datasets.txt').read_text().splitlines():
    d,size=line.split()
    size=int(size)
    url=f'https://data.celltrackingchallenge.net/training-datasets/{d}.zip'
    dst=root/(d+'.zip')
    expected=Path('expected')/(d+'.sha256')
    if Path('STOP').exists(): break
    if not dst.exists():
        print(datetime.now(),d,size,flush=True)
        part=root/(d+'.pieces')
        part.mkdir(exist_ok=True)
        chunk=4<<20
        def fetch(a):
            p=part/str(a)
            b=min(a+chunk,size)-1
            if p.exists() and p.stat().st_size==b-a+1:return p
            status=subprocess.check_output(['curl','-fsSL','-x','http://127.0.0.1:7890','--retry','4','--retry-all-errors','--max-time','140','--range',f'{a}-{b}',url,'-w','%{http_code}','-o',str(p)],text=True)
            assert status=='206' and p.stat().st_size==b-a+1,(p,status)
            return p
        tmp=dst.with_suffix('.assembling')
        with ThreadPoolExecutor(max_workers=6) as pool,tmp.open('wb') as out:
            for p in pool.map(fetch,range(0,size,chunk)):
                with p.open('rb') as f:shutil.copyfileobj(f,out)
        assert tmp.stat().st_size==size
        with zipfile.ZipFile(tmp) as z:assert z.testzip() is None
        tmp.replace(dst)
        shutil.rmtree(part)
    with dst.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
    assert expected.read_text().split()[0]==sha,('SHA mismatch',d)
    (root/(d+'.sha256')).write_text(sha+'  '+str(dst)+'\n')
    print(datetime.now(),d,'verified',sha,flush=True)
