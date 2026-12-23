"""Secondary analysis specified on 01, before running either 02 comparison."""
import argparse
import json
from pathlib import Path
import numpy as np
from experiment import (ROOT,OUT,LOCK,PARAMS,MODELS,Case,FEATURES,sha,core,PILOT,record,
                        write_csv,sweep,trajectories)

LOCK2=OUT/'rerank_locked_01.json'


def rerank(c,geo,model,p):
    channel,weight=p
    d=c.data[model][:,FEATURES.index(channel)]
    scene=c.scene
    i=scene.pairs[:,0]
    g=scene.dist+geo[0]*(1-scene.iou)+.15*np.abs(np.log(scene.ratio))
    valid=g<(geo[0]+geo[1])
    anchor=np.full(len(scene.nodes),np.inf,dtype=np.float32)
    np.minimum.at(anchor,i[valid],d[valid])
    # A source with just one admissible candidate receives exactly zero penalty.
    # Preserve the geometric gate. No admissible option is displaced by a dummy
    # solely because of the appearance penalty on its individual edge.
    penalty=np.where(valid,np.minimum(weight*(d-anchor[i]),np.maximum(0,geo[0]+geo[1]-g-1e-5)),0)
    return scene.predict(*geo,appearance=penalty)


def search(cfg,models,extra):
    cases=[Case(d,'01',models) for d in PILOT]
    geo=cfg['geometry']
    rows=[]
    scores=[]
    choices={}
    for m in models:
        vals,k=sweep(cases,PARAMS,lambda c,p:c.ref.score(c.scene,rerank(c,geo,m,p)))
        for p,v in zip(PARAMS,vals):
            record(rows,m,geo,p,v)
        scores.append(vals)
        choices[m]=PARAMS[k]
        print(m,PARAMS[k],vals[k],vals[k].mean())
    if extra:
        path=OUT/'rerank_ck26383_locked_01.json'
        csv=OUT/'rerank_ck26383_search_01.csv'
        shared=json.loads(LOCK2.read_text())['shared']
    else:
        path=LOCK2
        csv=OUT/'rerank_search_01.csv'
        mean=np.average(scores,axis=0,weights=cfg['weights'])
        k=int(np.argmax(mean.mean(1)))
        shared=PARAMS[k]
        print('shared',shared,mean[k],mean[k].mean())
        for p,v in zip(PARAMS,mean):
            record(rows,'shared_objective',geo,p,v)
    assert not path.exists()
    write_csv(csv,rows)
    with path.open('x') as f:
        json.dump(dict(shared=shared,individual=choices,search=sha(csv),parent=sha(LOCK),
                       script=sha(Path(__file__))),f,indent=2)


def test(cfg,domains,tag,extra=False):
    locked=json.loads(LOCK2.read_text())
    assert locked['parent']==sha(LOCK) and locked['script']==sha(Path(__file__))
    models=MODELS
    if extra:
        models=['ck26383']
        locked=json.loads((OUT/'rerank_ck26383_locked_01.json').read_text())
    rows=[]
    for domain in domains:
        c=Case(domain,'02',models)
        for mode in ['shared','individual']:
            for m in models:
                p=locked['shared'] if mode=='shared' else locked['individual'][m]
                res=rerank(c,cfg['geometry'],m,p)
                values=c.ref.score(c.scene,res,True)
                rows.append(dict(domain=domain,model=m,protocol=mode,feature=p[0],weight=p[1],**values))
                dest=OUT/'predictions'/('rerank_'+tag)/mode/m
                dest.mkdir(parents=True,exist_ok=True)
                ids,tracks=trajectories(c.scene,*res)
                np.savez_compressed(dest/(domain+'_02.npz'),ids=ids,tracks=tracks,prev=res[0],division=res[1])
    write_csv(OUT/f'rerank_{tag}_02.csv',rows)
    summary=[]
    for mode,m in dict.fromkeys((r['protocol'],r['model']) for r in rows):
        sub=[r for r in rows if r['model']==m and r['protocol']==mode]
        summary.append(dict(protocol=mode,model=m,n=len(domains),
             **{k:np.mean([r[k] for r in sub]) for k in ['LNK_local','observed_link_F1','CT','TF','BIO2_local','OP_CLB2_local']}))
    write_csv(OUT/f'rerank_{tag}_macro.csv',summary)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('stage',choices=['tune','test','final','extra'])
    ap.add_argument('--domains',nargs='+')
    ap.add_argument('--tag',default='external')
    args=ap.parse_args()
    cfg=json.loads(LOCK.read_text())
    assert cfg['code']==core()
    if args.stage=='tune':
        search(cfg,MODELS,False)
    elif args.stage=='test':
        test(cfg,PILOT,'pilot')
    elif args.stage=='final':
        search(cfg,['ck26383'],True)
        test(cfg,PILOT,'ck26383',True)
    else:
        assert args.domains and not set(PILOT).intersection(args.domains)
        test(cfg,args.domains,args.tag)
