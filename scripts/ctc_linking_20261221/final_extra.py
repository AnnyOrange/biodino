"""Complete the same 14 independent tests for the final export after its pilot."""
import importlib
import json,subprocess,sys
import numpy as np
from prepare_external import domains
from experiment import Case,OUT,ROOT,LOCK,sha,core,write_csv,trajectories
from rerank import LOCK2,rerank
from report import main as report

queue=importlib.import_module('continue')
model='ck26383'


def score():
    cfg=json.loads(LOCK.read_text())
    rank_cfg=json.loads(LOCK2.read_text())
    assert cfg['code']==core() and rank_cfg['parent']==sha(LOCK)
    params=json.loads((OUT/'locked_01_ck26383.json').read_text())
    rank_params=json.loads((OUT/'rerank_ck26383_locked_01.json').read_text())
    assert params['parent']==rank_params['parent']==sha(LOCK)
    rows={'add':[],'rank':[]}
    refs={}
    for d in domains:
        case=Case(d,'02',[model])
        refs[d]=case.provenance
        for label,locked,choices in [('add',cfg,params),('rank',rank_cfg,rank_params)]:
            for protocol in ('shared','individual'):
                p=locked['shared'] if protocol=='shared' else choices['individual'][model]
                if label=='add':
                    pred=case.predict(cfg['geometry'],model,p)
                else:
                    pred=rerank(case,cfg['geometry'],model,p)
                scores=case.ref.score(case.scene,pred,True)
                rows[label].append(dict(domain=d,model=model,protocol=protocol,feature=p[0],weight=p[1],**scores))
                folder=OUT/'predictions'/('ck26383external_'+label)/protocol/model
                folder.mkdir(parents=True,exist_ok=True)
                ids,tracks=trajectories(case.scene,*pred)
                np.savez_compressed(folder/(d+'_02.npz'),ids=ids,tracks=tracks,prev=pred[0],division=pred[1])
        print(d,'scored',flush=True)
    write_csv(OUT/'ck26383external_02.csv',rows['add'])
    write_csv(OUT/'rerank_ck26383external_02.csv',rows['rank'])
    (OUT/'ck26383external_metadata.json').write_text(json.dumps(refs,indent=2))
    report()


if __name__=='__main__':
    for prerequisite in ['external','final']:
        status=queue.LOG/('follow_'+prerequisite+'.exit')
        while not status.exists():
            queue.pause(300)
        if status.read_text().strip()!='0':
            raise RuntimeError('prerequisite failed '+prerequisite)
    queue.dispatch('finalextra','final_hxw.sh '+' '.join(domains))
    queue.wait_exit('finalextra')
    subprocess.run(['rsync','-rt',queue.HOST+':'+queue.HX+'/scores/ck26383',str(ROOT/'scores')+'/'],check=True)
    score()
