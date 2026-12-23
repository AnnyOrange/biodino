from score import v,o,pd,np,Path,json
import io,tarfile,hashlib
from PIL import Image
pool=Path('/mnt/huawei_blm/DATA/4TB/wds_patched_shuffle')
base=Path('/mnt/huawei_deepcad/benchmark/Generation/BioSR/extracted')
d=pd.read_csv(o/'source_matches.csv')
hits=[]
for shard,rows in d[d.split=='test'].groupby('shard'):
 todo={n.record:n for n in rows.itertuples()}
 print(shard,len(todo),flush=True)
 with tarfile.open(pool/shard,'r:') as t:
  for m in t:
   key=m.name.split('.')[0]
   if key not in todo or not m.name.endswith('.ch1.tif'):continue
   n=todo.pop(key)
   b=np.asarray(Image.open(io.BytesIO(t.extractfile(m).read())))
   k=n.file.split('#')[1:]
   f=base.joinpath(*k[:-1],k[-1][:-9]+'.mrc')
   w,h,z,mode=np.fromfile(f,dtype='<i4',count=4)
   ix=int(k[-1][-7:-4])
   a=np.memmap(f,offset=1024,dtype='<u2',mode='r',shape=(z,h,w))[ix-1,::-1]
   assert b.shape==(512,512) and mode==6
   y,x=(512-h)//2,(512-w)//2
   b=b[y:y+h,x:x+w]
   assert a.shape==b.shape
   recon=np.rint(b.astype(float)/65535*np.ptp(a)+a.min())
   print(key,np.corrcoef(recon.ravel(),a.ravel())[0,1],int((a!=recon).sum()),flush=True)
   hits.append([n.type,n.group,str(f.relative_to(base)),ix,shard,key,hashlib.sha256(b.tobytes()).hexdigest(),a.min(),a.max(),a.size,int((a!=recon).sum())])
   if not todo:break
 assert not todo
a=pd.DataFrame(hits,columns=['type','cell','path','frame_1based','shard','key','pixel_sha256','min','max','pixels','different'])
a['used_as_WF_component']=a.path.isin(pd.read_csv(o/'splits.csv').query("split=='test'").id)
a.to_csv(o/'BioSR_pixels.csv',index=False)
print(a[['path','frame_1based','different','used_as_WF_component']].to_string(index=False))
