import tarfile,zipfile,numpy as np,cv2,re,csv,sys,os
from pathlib import Path
cv2.setNumThreads(1)
out=Path('pilot30');out.mkdir(exist_ok=True)
with tarfile.open('10.48606-100.tar','r:') as t:
 root='10.48606-100/data/dataset/'
 rows=list(csv.reader(t.extractfile(root+'dataSets_info_medaka.txt').read().decode().splitlines()))[2:]
 for temp in (28,26,31,18,21,23,30,32,33,36):
  name,n,dt,t0,last,status=next(list(map(str.strip,r)) for r in rows if r and r[0].startswith(str(temp)+'_'))
  data=[];ids=[]
  with zipfile.ZipFile(t.extractfile(root+name+'.zip')) as z:
   for k in sorted(z.namelist()):
    if not k.endswith('.tif'):continue
    f=int(re.search(r'--LO(\d+)',k)[1])
    if f>int(last) or (f-1)%15:continue
    a=cv2.imdecode(np.frombuffer(z.read(k),np.uint8),cv2.IMREAD_COLOR)
    assert a.dtype==np.uint8
    if not np.array_equal(a[:,:,0],a[:,:,2]) or not np.array_equal(a[:,:,0],a[:,:,1]):raise ValueError('color')
    ids.append((k.split('/')[1],k.split('--')[1],str(f)))
    data.append(cv2.resize(a[:,:,0],(256,256),interpolation=cv2.INTER_AREA))
  assert len(ids)==int(n)*len(range(1,int(last)+1,15))
  tmp=out/f'{temp}.tmp.npz';np.savez_compressed(tmp,ids=ids,x=np.array(data),name=name)
  tmp.rename(out/f'{temp}.npz')
  print(temp,len(ids),flush=True)
