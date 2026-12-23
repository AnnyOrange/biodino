from prepare import *
from collections import defaultdict
import ctypes as ct
import subprocess,tempfile
rng=np.random.default_rng(20261222)
archive=next(r.glob('phytoplankton*.7z'))
out=X/'life_splits'
out.mkdir(exist_ok=True)
if not (out/'dataset_files_DS/train.txt').is_file():
 subprocess.run(['bsdtar','-xf',str(archive),'-C',str(out),'dataset_files_DS/*.txt'],check=True)
sets=[]
for stage in ['train','test']:
 d=defaultdict(list)
 for l in (out/'dataset_files_DS'/(stage+'.txt')).read_text().splitlines():
  key,y=l.rsplit(' ',1);d[int(y)].append('images_DS/'+key)
 sets.append(d)
labels=sorted(set(sets[0])&set(sets[1]))
print(len(labels),flush=True)
wanted={}
for lab in labels:
 for stage in [0,1]:
  for key in rng.choice(sets[stage][lab],min(len(sets[stage][lab]),[15,9][stage]),replace=False):
   assert key not in wanted
   wanted[key]=(lab,stage)
lib=ct.CDLL('/home/lxy/miniconda3/lib/libarchive.so')
P=ct.c_void_p;I=ct.c_int;S=ct.c_char_p
def af(name,ret,*types):
 f=getattr(lib,'archive_'+name);f.restype=ret;f.argtypes=list(types);return f
a=af('read_new',P)()
af('read_support_format_7zip',I,P)(a)
assert af('read_open_filename',I,P,S,ct.c_size_t)(a,os.fsencode(archive),65536)==0
step=af('read_next_header',I,P,ct.POINTER(P));name=af('entry_pathname',S,P)
size=af('entry_size',ct.c_int64,P);data=af('read_data',ct.c_ssize_t,P,P,ct.c_size_t)
p=P();images={}
while True:
 rc=step(a,ct.byref(p))
 if rc==1:break
 assert rc==0,rc
 key=name(p).decode()
 if key not in wanted:continue
 n=size(p);buf=ct.create_string_buffer(n);assert data(a,buf,n)==n
 images[key]=buf.raw
af('read_free',I,P)(a)
print('available',len(images),len(wanted),flush=True)
items=[];hashes=set()
for lab in labels:
 for stage,cap in enumerate([8,4]):
  n=0
  for k,t in wanted.items():
   if t!=(lab,stage) or k not in images:continue
   with Image.open(io.BytesIO(images[k])) as im:x=scale(np.asarray(im.convert('RGB')))
   dig=hashlib.sha256(x).digest()
   if dig in hashes:continue
   hashes.add(dig);items.append((str(k),x,lab,str(k),stage));n+=1
   if n==cap:break
  assert n==cap,(lab,stage,n)
save('lifewatch','ret',items)
