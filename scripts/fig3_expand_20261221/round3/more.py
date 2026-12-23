from prepare import *
from sklearn.model_selection import StratifiedKFold
def strat(name,items,kind='cls',cv=5):
 from collections import Counter
 d=[hashlib.sha256(i[1]).digest() for i in items];counts=Counter(d)
 print(name,'exclude duplicated groups',[i[0] for i,k in zip(items,d) if counts[k]>1])
 items=[i for i,k in zip(items,d) if counts[k]==1]
 labels=np.array([a[2] for a in items]);ids=np.arange(len(labels))
 split=np.zeros(len(labels),int)
 for n,(_,te) in enumerate(StratifiedKFold(cv,shuffle=True,random_state=20261222).split(ids,labels)):split[te]=n
 save(name,kind,[(k,x,l,k,int(z)) for (k,x,l),z in zip(items,split)],-cv)
