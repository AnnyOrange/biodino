"""Control for differences between the image margins of each treatment group."""
from pathlib import Path
import numpy as np, json,csv,cv2
from collections import defaultdict
from sklearn.metrics import roc_auc_score
cv2.setNumThreads(1)
W=Path(__file__).resolve().parent
rows=json.load(open(W/'sample.json'))
ix=defaultdict(list)
for r in rows:
    if r['split']!='test' or r['label']==2 or r['frame']>250: continue
    v=cv2.imread(r['crop_path'],0)
    assert v.shape==(256,256)
    corner=v[np.ix_(np.r_[0:24,232:256],np.r_[0:24,232:256])].astype(float)
    ix[r['group'][:6],r['group'],r['embryo'],r['label']].append([corner.mean(),corner.std(),v.mean(),r['box'][2]-r['box'][0]])
data=[]
for d in sorted({k[0] for k in ix}):
    sub=[k for k in ix if k[0]==d]
    y=[k[3] for k in sub]
    if len(set(y))<2:continue
    for j,name in enumerate(['corners_mean','corners_sd','image_mean','box_width','well_row']):
        scores=[np.mean(ix[k],0)[j] if j<4 else ord(k[1].split('/')[-1][0]) for k in sub]
        data.append(dict(date=d,feature=name,n=len(y),auc=roc_auc_score(y,scores)))
        print(data[-1])
with open(W/'audit.csv','w') as f:
    wr=csv.DictWriter(f,list(data[0]))
    wr.writeheader()
    wr.writerows(data)

