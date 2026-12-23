"""01-only calibration, immutable choices, then held-out evaluation on 02."""
import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np
from prepare import ROOT, PILOT
from link import Scene,trajectories
from evaluate import Reference

MODELS=['official','ck21503','ck24575']
GEOMETRY=list(itertools.product([0.,.3,.7],[.42,.68,.94],[.45,.65,.85],[0.,.6,1.]))
FEATURES=[f'l{l}_{m}' for l in (19,29,39) for m in ('raw','center')]
WEIGHTS=[.05,.1,.2,.4,.8,1.6]
PARAMS=list(itertools.product(FEATURES,WEIGHTS))
OUT=ROOT/'results'
LOCK=OUT/'locked_01.json'


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def write_csv(path,rows):
    tmp=path.with_suffix('.part')
    with tmp.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


class Case:
    def __init__(self,d,seq,models):
        self.domain=d
        fn=d+'_'+seq+'.npz'
        pack=ROOT/'inputs'/fn
        self.scene=Scene(pack)
        self.ref=Reference(self.scene,ROOT/'truth'/fn)
        self.data={}
        self.provenance={'input_hash':sha(pack),'reference':sha(ROOT/'truth'/fn)}
        for name in models:
            p=ROOT/'scores'/name/fn
            with np.load(p) as f:
                assert f['input_hash'].item()==self.provenance['input_hash']
                assert f['script'].item()==sha(Path(__file__).with_name('embed.py'))
                assert f['keys'].tolist()==FEATURES
                val=f['cosine']
                assert val.shape==(len(self.scene.pairs),len(FEATURES)) and np.isfinite(val).all()
                self.provenance[name]=dict(file_hash=sha(p),**{k:f[k].item() for k in ['config_hash','weight_id']})
            # Normalize independently using only unlabeled candidate pairs in the same
            # sequence. A typical non-match has unit dissimilarity on every layer.
            dist=np.maximum(0,1-val)
            self.data[name]=np.minimum(dist/np.maximum(np.median(dist,axis=0),1e-6),3.)
    def predict(self,geo,model=None,param=None):
        app=None
        if model:
            layer,w=param
            app=w*(self.data[model][:,FEATURES.index(layer)]-.35)
        return self.scene.predict(*geo,appearance=app)
    def score(self,*a):
        return self.ref.score(self.scene,self.predict(*a))


def sweep(cases,options,func):
    vals=np.array([[func(c,p) for c in cases] for p in options])
    return vals,int(np.argmax(vals.mean(1)))


def record(rows,model,geo,param,vals):
    rows.append(dict(model=model,iou=geo[0],gate=geo[1],split=geo[2],gap=geo[3],
                channel=param[0],weight=param[1],macro_LNK_local=float(np.mean(vals)),
                **dict(zip(PILOT,vals))))


def appearance(cases,models,geo,rows):
    all_vals=[]
    best={}
    for m in models:
        vals,k=sweep(cases,PARAMS,lambda c,p:c.score(geo,m,p))
        all_vals.append(vals)
        best[m]=PARAMS[k]
        for p,v in zip(PARAMS,vals):
            record(rows,m,geo,p,v)
        print('01',m,best[m],vals[k],flush=True)
    return best,np.array(all_vals)


def core():
    return {name:sha(Path(__file__).with_name(name+'.py')) for name in ['prepare','embed','link','evaluate','experiment']}


def tune():
    assert not LOCK.exists()
    cases=[Case(d,'01',MODELS) for d in PILOT]
    vals,k=sweep(cases,GEOMETRY,lambda c,p:c.score(p))
    geo=GEOMETRY[k]
    print('01 geometry',geo,vals[k],flush=True)
    rows=[]
    for p,v in zip(GEOMETRY,vals):
        record(rows,'geometry',p,('none',0),v)
    best,all_vals=appearance(cases,MODELS,geo,rows)
    # The two BioPano checkpoints share half of the selection weight.
    pooled=np.average(all_vals,axis=0,weights=[.5,.25,.25])
    k=int(np.argmax(pooled.mean(1)))
    for p,v in zip(PARAMS,pooled):
        record(rows,'shared_objective',geo,p,v)
    write_csv(OUT/'search_01.csv',rows)
    lock=dict(primary='macro LNK_local',development=PILOT,geometry=geo,
            shared=PARAMS[k],individual=best,models=MODELS,weights=[.5,.25,.25],
            tie='first in fixed grid',code=core(),search_sha256=sha(OUT/'search_01.csv'),
            data={c.domain:c.provenance for c in cases})
    with LOCK.open('x') as f:
        json.dump(lock,f,indent=2)
    print('locked',PARAMS[k],sha(LOCK),flush=True)


def test(domains,tag,extra=None):
    cfg=json.loads(LOCK.read_text())
    assert cfg['code']==core() and cfg['search_sha256']==sha(OUT/'search_01.csv')
    models=MODELS if not extra else [extra]
    geo=cfg['geometry']
    if extra:
        cases=[Case(d,'01',models) for d in PILOT]
        rows=[]
        best,_=appearance(cases,models,geo,rows)
        write_csv(OUT/f'search_01_{extra}.csv',rows)
        with (OUT/f'locked_01_{extra}.json').open('x') as f:
            json.dump(dict(individual=best,parent=sha(LOCK),data={c.domain:c.provenance for c in cases}),f,indent=2)
        cfg['individual'].update(best)
    rows=[]
    provenance={}
    for domain in domains:
        c=Case(domain,'02',models)
        provenance[domain]=c.provenance
        def evaluate(mode,m=None,param=('none',0)):
            res=c.predict(geo,m,param)
            scores=c.ref.score(c.scene,res,True)
            label=m or 'geometry'
            rows.append(dict(domain=domain,model=label,protocol=mode,feature=param[0],weight=param[1],**scores))
            trackdir=OUT/'predictions'/tag/mode/label
            trackdir.mkdir(parents=True,exist_ok=True)
            ids,tracks=trajectories(c.scene,*res)
            np.savez_compressed(trackdir/(domain+'_02.npz'),ids=ids,tracks=tracks,prev=res[0],division=res[1])
            print(domain,mode,label,round(scores['LNK_local'],7),round(scores['OP_CLB2_local'],7),flush=True)
        if not extra:
            evaluate('geometry')
        for mode in ('shared','individual'):
            for m in models:
                evaluate(mode,m,cfg['shared'] if mode=='shared' else cfg['individual'][m])
    write_csv(OUT/f'{tag}_02.csv',rows)
    summary=[]
    for mode,m in dict.fromkeys((r['protocol'],r['model']) for r in rows):
        sub=[r for r in rows if r['model']==m and r['protocol']==mode]
        assert len(sub)==len(domains)
        summary.append(dict(protocol=mode,model=m,n=len(domains),
            **{k:np.mean([r[k] for r in sub]) for k in ['LNK_local','observed_link_F1','CT','TF','BIO2_local','OP_CLB2_local']}))
    write_csv(OUT/f'{tag}_macro.csv',summary)
    (OUT/f'{tag}_metadata.json').write_text(json.dumps(dict(lock=sha(LOCK),data=provenance),indent=2))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('stage',choices=['tune','test','final','extra'])
    ap.add_argument('--domains',nargs='+')
    ap.add_argument('--tag',default='external')
    args=ap.parse_args()
    if args.stage=='tune':
        tune()
    elif args.stage=='test':
        test(PILOT,'pilot')
    elif args.stage=='final':
        test(PILOT,'ck26383','ck26383')
    else:
        assert args.domains and not set(PILOT).intersection(args.domains)
        test(args.domains,args.tag)
