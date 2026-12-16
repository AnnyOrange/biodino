#!/usr/bin/env python3
"""Check S20 image duplication and low-level pixel-statistics predictability."""
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path('/home/suxin/usb_device/fig4_ood_20261113')
EVAL = ROOT / 'eval/qpi_fig4_20261116'
QPI = ROOT / 'MorphoGenie/QPI/ProcessedDatasets'


def stats(path):
    with Image.open(path) as im:
        x = np.asarray(im.convert('L').resize((64,64)), dtype=np.float32) / 255
    return [x.mean(), x.std(), *np.quantile(x,[.1,.25,.5,.75,.9]),
            *[(x>t).mean() for t in (.25,.5,.75)],
            np.abs(np.diff(x,axis=0)).mean(), np.abs(np.diff(x,axis=1)).mean()]


def main():
    results={}
    for task in ('TCells','Batches'):
        split=json.loads((EVAL/'scores/s20'/f'{task}_random_70_30_split.json').read_text())
        train,test=split['train_paths'],split['test_paths']
        paths=train+test
        idx=1 if task=='TCells' else 3
        y=np.array([p.split('/')[idx] for p in paths])
        seen=defaultdict(set)
        x=[]
        for i,p in enumerate(paths):
            path=QPI/p
            seen[hashlib.sha256(path.read_bytes()).hexdigest()].add(i<len(train))
            x.append(stats(path))
            if i%5000==0:print(task,i,len(paths),flush=True)
        x=np.asarray(x,dtype=np.float32)
        clf=make_pipeline(StandardScaler(),LogisticRegression(max_iter=10000))
        clf.fit(x[:len(train)],y[:len(train)])
        pred=clf.predict(x[len(train):])
        results[task]=dict(n=len(paths),n_unique_sha256=len(seen),
            cross_split_exact_duplicate_hashes=sum(len(s)>1 for s in seen.values()),
            pixel_statistics_linear_macro_f1=float(f1_score(y[len(train):],pred,average='macro')))
        (EVAL/'scores/s20/image_audit.json').write_text(json.dumps(results,indent=2)+'\n')
        print(task,results[task],flush=True)

if __name__=='__main__':main()
