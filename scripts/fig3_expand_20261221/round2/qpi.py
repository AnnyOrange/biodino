from prepare import *
z=zipfile.ZipFile(r/'labelled.zip')
a=[]
for k in sorted(z.namelist()):
 if not k.endswith('_img.tif'):continue
 x=read((z,k))
 assert np.isfinite(x).all()
 y=read((z,k.replace('_img.tif','_mask.png')))
 a.append(seg(k,x,y,k.split('/')[1]))
assert len(a)==449
from collections import Counter
dig=[hashlib.sha256(t[1]).hexdigest() for t in a]
cnt=Counter(dig)
print('duplicate exclusions',[t[0] for t,h in zip(a,dig) if cnt[h]>1])
a=[t for t,h in zip(a,dig) if cnt[h]==1]
save('qpi','seg',a,2)
