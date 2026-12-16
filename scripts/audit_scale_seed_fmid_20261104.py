#!/usr/bin/env python3
"""Read-only result collection; writes reports only, never invokes evaluators."""
import argparse
import collections
import concurrent.futures
import csv
import datetime
import gzip
import hashlib
import html
import json
import math
from pathlib import Path
import re
import subprocess
import sys

REPO = Path('/mnt/huawei_deepcad/dinov3')
REPORT = REPO/'outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924'
OUT = REPORT/'scale_seed_dataset_audit_20261104'
CANON = REPO/'outputs/02_eval_runs/unified_paper'
ANCHORS = {'biodino_1tb_l':15374, 'biodino_5tb_l':26351,
           'biodino_20tb_lw5_best':79543, 'biodino_100tb_ck7999':7999,
           'biodino_1pb_ck487':487}
DOCS = {}
MODELS = {}
FITS = []
ERRORS = []
HOST = ''

def sha(data):
    return hashlib.sha256(data).hexdigest()

def read(path):
    path = Path(path)
    key = str(path)
    if key in DOCS:
        return DOCS[key]['data']
    if not path.is_file():
        return {}
    try:
        raw = path.read_bytes()
        data = json.loads(raw)
        DOCS[key] = dict(sha256=sha(raw), data=data)
        return data
    except Exception as e:
        ERRORS.append(dict(path=key,error=str(e)))
        return {}

def scalar_metrics(data):
    out = {}
    for container in [data, data.get('metrics',{}), data.get('test',{}), data.get('macro',{})]:
        if not isinstance(container,dict): continue
        for k,v in container.items():
            if isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v):
                out[k] = v
    return out

def resolve(path, root, model):
    p = Path(path or '/__missing__')
    if p.is_file(): return p
    token = '/results/'+model+'/'
    if token in str(p):
        candidate = root/model/str(p).split(token,1)[1]
        if candidate.is_file(): return candidate
    return p

def metadata(data):
    keys = ['protocol','protocol_id','split','split_sha256','manifest_sha256',
            'sample_manifest_sha256','annotation_sha256','committed_split_sha256',
            'checkpoint_sha256','image_size','resize_size','n_train','n_test',
            'n_samples','n_gallery','n_query','n_classes','feature_readout',
            'probe','solver_seed','seed','batch_size','epochs','channel_policy',
            'channel_tta_samples','aggregation','completed_epochs']
    out = {k:data[k] for k in keys if k in data}
    out.update({k:v for k,v in data.get('_meta',{}).items() if k not in ['validation_history','class_counts','class_weights']})
    return out

def normalize_member(x):
    if isinstance(x,str):
        for marker in ['/benchmark/', '/test-dataset/']:
            if marker in x: return x.split(marker,1)[1]
        return x
    if isinstance(x,list): return [normalize_member(v) for v in x]
    if isinstance(x,dict): return {k:normalize_member(v) for k,v in x.items()}
    return x

def evidence(data, path, root=None, model=None):
    out = {}
    mf = data.get('sample_manifest') or data.get('manifest')
    if not mf and data.get('sample_manifest_sha256'):
        mf = str(Path(path).parent/'sample_manifest.json')
    if mf:
        p = resolve(mf,root,model) if root else Path(mf)
        if not p.is_file():
            for name in ['sample_manifest.json','test_sample_manifest.json']:
                q=Path(path).parent/name
                if q.is_file():p=q;break
        out['manifest_path'] = str(p)
        if p.is_file():
            raw=p.read_bytes(); actual=sha(raw)
            expected=data.get('sample_manifest_sha256') if data.get('sample_manifest') or data.get('sample_manifest_sha256') else data.get('manifest_sha256')
            out.update(manifest_sha256_actual=actual, manifest_hash_valid=(actual==expected if expected else None))
            try:
                d=json.loads(raw)
                if isinstance(d,dict) and isinstance(d.get('train'),list) and isinstance(d.get('test'),list):
                    members={k:sorted([normalize_member(v) for v in d[k]],key=lambda v:json.dumps(v,sort_keys=True)) for k in ['train','val','test'] if isinstance(d.get(k),list)}
                    out['membership_sha256']=sha(json.dumps(members,sort_keys=True,separators=(',',':')).encode())
                elif isinstance(d,dict) and isinstance(d.get('samples'),list):
                    fields=['sample_id','group_id','stratum','image_path','label_path','label_sha256']
                    members=[dict({k:v for k,v in row.items() if k in fields},stratum=row.get('stratum','all')) for row in d['samples']]
                    members=sorted(normalize_member(members),key=lambda v:json.dumps(v,sort_keys=True))
                    out['membership_sha256']=sha(json.dumps(members,sort_keys=True,separators=(',',':')).encode())
            except Exception: pass
        else: out['manifest_missing']=True
    pp=data.get('prediction_path')
    if pp:
        p=resolve(pp,root,model) if root else Path(pp)
        out.update(prediction_path=str(p),prediction_exists=p.is_file())
    if data.get('protocol_id')=='ctc-labelled-training-sequence-domain-heldout-v1':
        p=Path(path).parent/'invocation_manifest.json'
        if p.is_file():
            invocation=json.loads(p.read_text())
            identity=dict(dataset=invocation['dataset'],recipe=invocation['recipe'],seed=invocation['seed'])
            out['ctc_identity_sha256']=sha(json.dumps(identity,sort_keys=True,separators=(',',':')).encode())
    return out

def add_model(model, spec, source_root, branch=None):
    if model in MODELS:
        MODELS[model]['source_roots'].append(str(source_root));return
    step=spec.get('step',spec.get('checkpoint_number'))
    if step is None:
        mat=re.search(r'ck(\d+)$',model)
        step=int(mat.group(1)) if mat else ANCHORS.get(model)
    scale=next((s for s in ['100tb','20tb','5tb','1tb','1pb'] if s in model),'unknown')
    seed_match=re.search(r'seed(\d+)',model)
    seed=int(seed_match.group(1)) if seed_match else 0
    arch='H+' if 'hplus' in model else 'S+' if 'splus' in model else 'B' if re.search(r'20tb_b_',model) else 'L'
    MODELS[model]=dict(model=model,scale=scale,architecture=arch,train_seed=seed,
        checkpoint=step,checkpoint_path=spec.get('checkpoint',''),checkpoint_sha256=spec.get('checkpoint_sha256',''),
        train_config=spec.get('train_config',''),branch=branch or model.rsplit('_ck',1)[0],
        source_roots=[str(source_root)],host=HOST,exported=spec.get('exported',True),
        checkpoint_identity_note=spec.get('identity_note','registered config/result identity; weights not rehashed'))

def add_fit(model,task,dataset,budget,fold,seed,path,data,root=None,extra=None,priority=0):
    if not data:return
    meta=metadata(data)
    ev=evidence(data,path,root,model)
    if extra:meta.update(extra)
    FITS.append(dict(model=model,host=HOST,task=task,dataset=dataset,budget=str(budget or ''),fold=str(fold or 'fixed'),
        downstream_seed=str(seed),source=str(path),source_sha256=DOCS.get(str(path),{}).get('sha256',''),
        checkpoint_path=data.get('checkpoint',''),metadata=meta,evidence=ev,metrics=scalar_metrics(data),priority=priority))

def collect_unified(base, selected=None, branch=None):
    base=Path(base);root=base/'results'; cfg=read(base/'config.json')
    specs={x['model']:x for x in cfg.get('models',[]) if isinstance(x,dict) and 'model' in x}
    names=set(specs)|{p.name for p in root.glob('biodino_*') if p.is_dir()}
    for model in sorted(names):
        if selected and not selected(model):continue
        if not model.startswith(('biodino_','h100_')):continue
        p=root/model;add_model(model,specs.get(model,{}),p,branch)
        for f in p.glob('global/*/component_result.json'):
            d=read(f);ds=f.parent.name;task='regression' if 'r2' in d else 'classification'
            add_fit(model,task,ds,'','fixed','NA',f,d,root)
        for f in p.glob('retrieval_clustering/*/component_result.json'):
            d=read(f);ds=f.parent.name
            rp=resolve(d.get('retrieval_result'),root,model)
            if not rp.is_file():rp=f.parent/'retrieval_result.json'
            add_fit(model,'retrieval',ds,'','fixed','NA',rp,read(rp),root)
            paths=[resolve(x,root,model) for x in d.get('clustering_results',[])]
            paths+=list(f.parent.glob('seed*/clustering_result.json'))
            for cp in sorted(set(paths)):
                c=read(cp)
                if c:add_fit(model,'clustering',ds,'','fixed',c.get('seed',cp.parent.name.removeprefix('seed')),cp,c,root)
        for dirname in ['segmentation','segmentation_refit']:
            for f in p.glob(dirname+'/*/*/E*/seed*/component_result.json'):
                d=read(f);ds=f.parts[-5];split=f.parts[-4];budget=f.parts[-3][1:];seed=f.parts[-2][4:]
                fold=split if ds=='pannuke' else 'fixed'
                add_fit(model,'segmentation',ds,budget,fold,seed,f,d,root,priority=10 if dirname.endswith('refit') else 0)
        for folder,task in [('detection_proxy','detection_proxy'),('native_box','box_detection')]:
            for f in p.glob(folder+'/*/seed*/component_result.json'):
                add_fit(model,task,f.parts[-3],'','fixed',f.parts[-2][4:],f,read(f),root)
        for f in p.glob('ctc/fold*/seed*/component_result.json'):
            add_fit(model,'cell_tracking','ctc','',f.parts[-3][4:],f.parts[-2][4:],f,read(f),root)
        for f in p.glob('bbbc038_official/seed*/component_result.json'):
            d=read(f)
            for stage,metrics in d.get('stages',{}).items():
                row=dict(d);row['metrics']=metrics.get('metrics',metrics) if isinstance(metrics,dict) else {}
                add_fit(model,'instance_segmentation','bbbc038-official','',stage,f.parts[-2][4:],f,row,root)

def collect_h100():
    base=Path('/data_2/suxin/runs')
    runs=list((base/'L_seed_repeats_20261028').glob('*tb_seed[12]'))
    runs += [p for p in base.glob('HS6_L*') if (p/'eval/union_v4/manifest.json').is_file()]
    for run in sorted(runs):
        root=run/'eval/union_v4';manifest=read(root/'manifest.json')
        plan=read(run/'plan.json');new=run.parent.name=='L_seed_repeats_20261028'
        scale='5tb' if '5tb' in run.name.lower() else '1tb'
        branch=run.name
        points={int(p.name[2:]) for p in root.glob('ck[0-9]*') if p.is_dir()}
        points|={int(p.parent.name) for p in (run/'ckpt').glob('*/checkpoint.pth') if p.parent.name.isdigit()}
        points|={int(p.parent.name) for p in (root/'checkpoints').glob('*/identity.json') if p.parent.name.isdigit()}
        for step in sorted(points):
            model=('h100_'+run.name.lower()+'_ck'+str(step))
            identity=read(root/f'checkpoints/{step}/identity.json')
            add_model(model,dict(step=step,checkpoint=str(root/f'checkpoints/{step}/checkpoint.pth'),checkpoint_sha256=identity.get('sha256','')),
                      root,branch)
            MODELS[model].update(scale=scale,architecture='L',train_seed=int(plan.get('seed',0)),
                planned_checkpoints=manifest.get('checkpoints',[]),continuation=not new,
                identity=identity,scope=manifest.get('evaluation_scope',''),protocol_sha256=manifest.get('protocol_sha256',''))
            for task in manifest.get('tasks',[]):
                family=task['family'];ds=task['dataset'];tid=task['id']
                state=read(root/f'states/ck{step}/{tid}.json')
                out=root/f'ck{step}'/tid
                if ds=='multimodal_cellseg':
                    corrected=read(root/f'neurips22-author-public52-v2/states/ck{step}.json')
                    if corrected.get('status')=='VALID_COMPLETE':
                        out=Path(corrected['output']);state=corrected
                inv=read(out/'invocation.json');cmd=inv.get('command',[])
                extra=dict(local_validator_status=state.get('status',''),local_validator_reason=state.get('reason',''),
                    invocation_path=str(out/'invocation.json'),checkpoint_sha256=inv.get('checkpoint_sha256',identity.get('sha256','')))
                if family in ['classification','regression']:
                    p=out/'component_result.json'
                    if not p.is_file():p=out/'last_result.json'
                    add_fit(model,family,ds,'','fixed','NA',p,read(p),extra=extra)
                elif family=='retrieval_clustering':
                    p=out/'last_result.json';d=read(p)
                    if ds=='rxrx3-core':
                        ps=list((out/'models').glob('*/results.json'))
                        if ps:
                            p=ps[0];d=read(p).get('tests',{}).get('rxrx3',{})
                    rows=d.get('rows',[d]) if d else []
                    for name,metric in [('retrieval','recall_at_1'),('clustering','nmi')]:
                        options=[x for x in rows if metric in x]
                        chosen=next((x for x in options if x.get('aggregation')=='global'),options[0] if options else {})
                        add_fit(model,name,ds,'','fixed','NA' if name=='retrieval' else 0,p,chosen,extra=extra)
                elif family=='segmentation':
                    split=task.get('split') or task.get('split_protocol')
                    if '--dataset-split-protocol' in cmd:split=cmd[cmd.index('--dataset-split-protocol')+1]
                    if 'neurips22-author-public52-v2' in str(out):split='neurips22-author-public52-v2'
                    if split=='formal-v1' or not split:split='formal-static-v1' if ds!='conic' else 'official-baseline-fold0-nested-v1'
                    for p in (out/'results').rglob('results.json'):
                        d=read(p);meta=d.get('_meta',{})
                        if 'probe_epochs' not in meta:continue
                        ex=dict(extra,split=split)
                        add_fit(model,'segmentation',ds,meta['probe_epochs'],task.get('split') or 'fixed',meta.get('seed'),p,d,extra=ex)
                elif family=='detection_proxy':
                    p=out/'results_bio_detection.json';add_fit(model,family,ds,'','fixed',0,p,read(p),extra=extra)
            # Retain explicit excluded LC25000 archive status without promoting old results.
            MODELS[model]['lc25000_legacy_archive']=str(root/'legacy_lc25000_random_split_20261029')
        read(run/'source_config.json')

def collect(mode):
    global HOST
    HOST={'h100':'suxin-8H100-1','hxw':'5090-hxw-xzj','lyx':'5090-lyx-xr','local':'main-shared'}[mode]
    if mode=='h100': collect_h100()
    elif mode=='hxw':
        collect_unified('/home/xzj/biodino_archive/temporary_evaluation/20TB/sbh/formal_id_seed0/repo/outputs/02_eval_runs/unified_paper')
    elif mode=='lyx':
        collect_unified('/data/xuzijing/result/20tb/h+/fm_id_seed0')
        # Archived audit/configs preserve the checkpoint hashes after path relocation.
        b=Path('/data/xuzijing/result/20tb/h+/fm_id_seed0')
        for p in b.glob('**/config.json'):
            if 'results' not in p.parts:
                d=read(p)
                for x in d.get('models',[]):
                    if x.get('model') in MODELS:
                        MODELS[x['model']].update(checkpoint_sha256=x.get('checkpoint_sha256',''),checkpoint_path=x.get('checkpoint',''))
    else:
        collect_unified(CANON,lambda m:m in ANCHORS or bool(re.match(r'biodino_(100tb|1pb)_seed\d+_ck\d+$',m)))
        collect_unified(REPO/'outputs/02_eval_runs/seven_family_100tb_1pb_20261029',lambda m:m in ANCHORS)
        collect_unified('/mnt/liyixin22/20tb_splus_b_fmid_20261102/repo/outputs/02_eval_runs/unified_paper',lambda m:'20tb_splus_main_' in m or '20tb_b_main_' in m)
        train=Path('/mnt/liyixin22/seed_repeats_1pb_100tb_20261028')
        for name in ['100tb_seed1','100tb_seed3','1pb_seed1','1pb_seed2']:
            r=train/name;plan=read(r/'plan.json')
            paths=list((r/'ckpt').glob('*/checkpoint.pth'))+list((r/'eval').glob('training_*/teacher_checkpoint.pth'))
            for p in paths:
                step=int(p.parent.name.removeprefix('training_'));model='biodino_'+name+'_ck'+str(step)
                add_model(model,dict(step=step,checkpoint=str(p)),r,branch=name)
    return dict(host=HOST,collected_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),models=MODELS,
                fits=FITS,documents=DOCS,errors=ERRORS)

def csvwrite(path, rows, fields=None):
    rows=list(rows)
    if fields is None:fields=list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader()
        for r in rows:w.writerow({k:json.dumps(v,ensure_ascii=False,sort_keys=True) if isinstance(v,(list,dict)) else v for k,v in r.items()})

def reference_tasks():
    records=list(csv.DictReader((REPORT/'paper_results_id.csv').open()))
    tasks={}
    for r in records:
        if r['model']!='dinov2':continue
        key=(r['task'],r['dataset'],r['budget'],r['fold'])
        if key not in tasks:tasks[key]=dict(task=key[0],dataset=key[1],budget=key[2],fold=key[3],
            required_downstream_seeds=int(r['required_seeds'] or 0),metrics=[],reference_table=str(REPORT/'paper_results_id.csv'),
            excluded_by_user=r['dataset'] in ['nucls_qc','spheroid_lsfm'])
        tasks[key]['metrics'].append(r['metric'])
    return tasks

def keyfit(f):return(f['task'],f['dataset'],f['budget'],f['fold'])

def protocol_check(f,ref):
    a=f['metadata'];b=ref['metadata'] if ref else {};ev=f.get('evidence',{});be=ref.get('evidence',{}) if ref else {}
    errors=[];checked=[]
    if f['dataset']=='multimodal_cellseg' and a.get('split')!='neurips22-author-public52-v2':
        errors.append('Multimodal非author-public52-v2')
    if f['task']=='classification' and f['dataset']=='lc25000' and a.get('protocol')!='lc25000-clean-original-tile-80-20-seed0-v1':
        errors.append('LC25000非原始组织块固定划分')
    fields=['n_train','n_test','image_size','resize_size'] if f['task'] in ['classification','regression'] else []
    if f['task']=='segmentation':fields=['full_train_samples','used_train_samples','probe_batch_size','learning_rate','weight_decay','optimizer','scheduler','class_weight_mode','test_evaluations']
    for k in fields:
        if k in a and k in b:
            if a[k]!=b[k]:errors.append(f'{k}: {a[k]} != {b[k]}')
            else:checked.append(k)
    if ev.get('manifest_hash_valid') is False:errors.append('manifest文件SHA与结果声明不符')
    if ev.get('prediction_hash_valid') is False:errors.append('prediction文件SHA与结果声明不符')
    if errors:return 'MISMATCH', '; '.join(errors),checked
    identity=ev.get('verified_against_seed0_lc_membership') is True
    if identity:checked.append('verified_LC25000_train_test_image_label_membership')
    if ev.get('membership_sha256') and be.get('membership_sha256'):
        if ev['membership_sha256']==be['membership_sha256']:identity=True;checked.append('normalized_train_test_membership')
        else:return 'IDENTITY_REVIEW','规范化样本清单不一致，待逐样本核对',checked
    for k in ['split_sha256','manifest_sha256','sample_manifest_sha256']:
        if a.get(k) and a.get(k)==b.get(k):identity=True;checked.append(k)
    if a.get('annotation_sha256') and a.get('annotation_sha256')==b.get('annotation_sha256'):
        checked.append('annotation_sha256')
    if identity:
        return 'RECORDED_IDENTITY_MATCH','记录的样本/划分身份相符；未重新执行测试',checked
    return 'METADATA_ONLY','元数据未见冲突；缺少可对照的样本/划分身份，不能自动合并',checked

def build(reuse=False):
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'sources').mkdir(exist_ok=True)
    script=Path(__file__).read_bytes()
    modes={'local':None,'h100':'suxin-8H100-1','hxw':'5090-hxw-xzj','lyx':'5090-lyx-xr'}
    snapshots=[]
    def fetch(item):
        mode,host=item
        p=OUT/'sources'/f'{mode}.json.gz'
        if not reuse or not p.exists():
            cmd=[sys.executable,str(Path(__file__).resolve()),'--collect',mode] if host is None else ['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10',host,'python3','-','--collect',mode]
            proc=subprocess.run(cmd,input=None if host is None else script,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=900)
            if proc.returncode:raise RuntimeError(mode+': '+proc.stderr.decode()[-4000:])
            data=json.loads(proc.stdout)
            data['collector_source_sha256']=sha(script)
            with gzip.open(p,'wt',encoding='utf-8') as f:json.dump(data,f,ensure_ascii=False,separators=(',',':'))
            print(mode,len(data['models']),len(data['fits']),len(data['documents']),flush=True)
        with gzip.open(p,'rt',encoding='utf-8') as f:return json.load(f)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        snapshots=list(pool.map(fetch,modes.items()))
    tasks=reference_tasks();active={k:v for k,v in tasks.items() if not v['excluded_by_user']}
    assert len(tasks)==78 and len(active)==73
    csvwrite(OUT/'reference_tasks.csv',tasks.values())
    models={};fits=[]
    # Same model names across hosts are grouped only for finding candidates, identity is retained and checked below.
    for snap in snapshots:
        for f in snap['fits']:
            raw=snap['documents'].get(f['source'],{}).get('data',{})
            # Older snapshots paired the sample bytes with the canonical-manifest hash.
            # Keep the raw snapshot immutable, correct that interpretation here.
            if raw.get('sample_manifest') and raw.get('canonical_manifest') and not raw.get('sample_manifest_sha256'):
                f['evidence']['manifest_hash_valid']=None
                f['evidence']['hash_scope_note']='manifest_sha256 identifies canonical_manifest, not sample_manifest'
        extra=OUT/'h100_lc25000_evidence.json'
        if snap['host']=='suxin-8H100-1' and extra.exists():
            verified=json.loads(extra.read_text())['results']
            for f in snap['fits']:
                if f['source'] in verified:f['evidence'].update(verified[f['source']])
        for m,x in snap['models'].items():
            if m not in models:models[m]=x.copy();models[m]['source_hosts']=[snap['host']];models[m]['identity_candidates']=[]
            else:models[m]['source_roots']+=x['source_roots'];models[m]['source_hosts'].append(snap['host'])
            models[m]['identity_candidates'].append(dict(host=snap['host'],checkpoint_path=x.get('checkpoint_path',''),checkpoint_sha256=x.get('checkpoint_sha256','')))
        fits+=snap['fits']
    reference={}
    for f in sorted(fits,key=lambda x:x['priority']):
        if f['model']=='biodino_1tb_l' and f['downstream_seed'] in ['NA','0']:
            if f['dataset']=='multimodal_cellseg' and f['metadata'].get('split')!='neurips22-author-public52-v2':continue
            reference[keyfit(f)]=f
    indexed=collections.defaultdict(list)
    fitrows=[]
    for f in fits:
        k=keyfit(f)
        if k not in active:continue
        check,note,fields=protocol_check(f,reference.get(k))
        f.update(protocol_check=check,protocol_note=note,checked_fields=fields)
        indexed[(f['model'],k)].append(f)
        x=models[f['model']]
        fitrows.append(dict(model=f['model'],scale=x['scale'],architecture=x['architecture'],train_seed=x['train_seed'],checkpoint=x['checkpoint'],
            task=f['task'],dataset=f['dataset'],budget=f['budget'],fold=f['fold'],downstream_seed=f['downstream_seed'],
            protocol_check=check,protocol_note=note,metrics=f['metrics'],metadata=f['metadata'],evidence=f['evidence'],
            host=f['host'],source=f['source'],source_sha256=f['source_sha256']))
    cells=[];summaries=[];selected_sources=set()
    for m,x in sorted(models.items(),key=lambda it:(it[1]['scale'],it[1]['architecture'],it[1]['branch'],int(it[1]['checkpoint'] or 0))):
        hashes={v['checkpoint_sha256'] for v in x['identity_candidates'] if v['checkpoint_sha256']}
        multisite=len(set(x['source_hosts']))>1
        identity='HASH_CONFLICT' if len(hashes)>1 else 'CROSS_HOST_IDENTITY_PENDING' if multisite and any(not v['checkpoint_sha256'] for v in x['identity_candidates']) else 'REGISTERED_IDENTITY'
        counts=collections.Counter();missing=[];mismatches=[]
        for k,t in active.items():
            candidates=indexed.get((m,k),[])
            chosen={}
            for f in sorted(candidates,key=lambda f:(f['priority'],f['protocol_check']!='MISMATCH')):
                # Corrected protocol always wins over a legacy duplicate, independently of source host.
                old=chosen.get(f['downstream_seed'])
                if old and old['protocol_check']!='MISMATCH' and f['protocol_check']=='MISMATCH':continue
                chosen[f['downstream_seed']]=f
            deterministic=t['required_downstream_seeds']==0
            wanted=['NA'] if deterministic else ['0'] if x['architecture']!='L' else [str(i) for i in range(t['required_downstream_seeds'])]
            present=sorted(chosen)
            selected_sources.update((m,k,s,f['host'],f['source']) for s,f in chosen.items())
            valid=[s for s in wanted if s in chosen and chosen[s]['protocol_check']!='MISMATCH']
            absent=[s for s in wanted if s not in chosen]
            bad=[s for s in wanted if s in chosen and chosen[s]['protocol_check']=='MISMATCH']
            status='NO_RESULT' if not candidates else 'PROTOCOL_MISMATCH' if bad else 'REPEATS_MISSING' if absent else 'FILES_PRESENT'
            counts[status]+=1
            if candidates:counts['units_with_files']+=1
            checks=sorted({f['protocol_check'] for f in chosen.values()})
            if status=='NO_RESULT':missing.append('/'.join(str(v) for v in k if v))
            if bad:mismatches.append('/'.join(str(v) for v in k if v))
            cells.append(dict(model=m,scale=x['scale'],architecture=x['architecture'],train_seed=x['train_seed'],checkpoint=x['checkpoint'],branch=x['branch'],
                task=k[0],dataset=k[1],budget=k[2],fold=k[3],required_downstream_seeds=wanted,found_downstream_seeds=present,
                missing_downstream_seeds=absent,wrong_protocol_seeds=bad,status=status,protocol_checks=checks,
                protocol_notes=sorted({f['protocol_note'] for f in chosen.values()}),checkpoint_identity=identity,
                source_hosts=sorted({f['host'] for f in candidates}),result_paths=[f['host']+':'+f['source'] for f in chosen.values()],
                scores_by_seed={s:f['metrics'] for s,f in chosen.items()}))
        summaries.append(dict(model=m,scale=x['scale'],architecture=x['architecture'],train_seed=x['train_seed'],checkpoint=x['checkpoint'],branch=x['branch'],
            continuation=x.get('continuation',False),expected_tasks=73,units_with_files=counts['units_with_files'],no_result=counts['NO_RESULT'],
            repeats_missing=counts['REPEATS_MISSING'],protocol_mismatch=counts['PROTOCOL_MISMATCH'],files_complete=counts['FILES_PRESENT'],
            checkpoint_identity=identity,source_hosts=x['source_hosts'],checkpoint_path=x.get('checkpoint_path',''),
            checkpoint_sha256=';'.join(sorted(hashes)),missing_tasks=missing,mismatched_tasks=mismatches))
    for r in fitrows:
        r['used_in_dataset_coverage']=(r['model'],(r['task'],r['dataset'],r['budget'],r['fold']),r['downstream_seed'],r['host'],r['source']) in selected_sources
    csvwrite(OUT/'checkpoint_summary.csv',summaries)
    csvwrite(OUT/'dataset_coverage.csv',cells)
    csvwrite(OUT/'fit_results.csv',fitrows)
    issues=[r for r in fitrows if r['protocol_check'] in ['MISMATCH','IDENTITY_REVIEW']]
    csvwrite(OUT/'protocol_issues.csv',issues,fields=list(fitrows[0]))
    # Historical seed0 curves already indexed by the main report: preserve but do not promote aggregate-only rows.
    history=[];old=read(REPORT/'v4_all_models.json')
    for name in ['hs6_l','hs6_l_5tb_no_gram','hs6_l_5tb_gram12687']:
        for step,c in old.get(name,{}).get('checkpoints',{}).items():
            for task,datasets in c.get('cells',{}).items():
                for ds,v in datasets.items():
                    pref=v.get('preferred') or {}
                    history.append(dict(model=name,train_seed=0,checkpoint=step,task=task,dataset=ds,value=pref.get('value'),metric=pref.get('metric'),
                        provenance=pref.get('provenance'),status=v.get('status'),source=pref.get('source'),
                        merge_status='HISTORICAL_AGGREGATE_NOT_CERTIFIED_FOR_CURRENT_FM_ID'))
    csvwrite(OUT/'historical_seed0_cells.csv',history)
    legacy=[]
    historical_roots=[Path('/mnt/huawei_blm/rolling_1pb_eval_v4_20261019/cells')]
    for campaign in ['hs6_100tb_fullpool_v4_every500_20261013','hs6_100tb_fullpool_v4_resnapshot_20261023']:
        historical_roots += list((REPO/'outputs/02_eval_runs'/campaign/'campaigns').glob('100tb_ck*/shared/cells'))
    for root in historical_roots:
        for source in root.glob('*/component_result.json'):
            d=read(source);parts=source.parent.name.split('__');match=re.search(r'ck(\d+)',parts[0])
            if len(parts)<3 or not match:continue
            legacy.append(dict(model=parts[0],train_seed=0,checkpoint=int(match.group(1)),task=parts[1],dataset=parts[2],
                metrics=scalar_metrics(d),metadata=metadata(d),source=str(source),source_sha256=DOCS[str(source)]['sha256'],
                merge_status='HISTORICAL_PROTOCOL_REQUIRES_REVALIDATION_NOT_PROMOTED_TO_CURRENT_FM_ID'))
    csvwrite(OUT/'historical_100tb_1pb_cells.csv',legacy)
    manifest=dict(created_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),report_builder_sha256=sha(Path(__file__).read_bytes()),
        reference_table_sha256=sha((REPORT/'paper_results_id.csv').read_bytes()),excluded_datasets=['nucls_qc','spheroid_lsfm'],
        target_tasks=73,models=len(summaries),dataset_rows=len(cells),fit_rows=len(fitrows),historical_rows=len(history),
        historical_100tb_1pb_rows=len(legacy),no_new_20tb_l_training_seeds='user explicitly confirms not trained',
        source_snapshots=[dict(file=p.name,sha256=sha(p.read_bytes())) for p in sorted((OUT/'sources').glob('*.gz'))])
    (OUT/'audit_manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n')
    # A searchable page for the presentation: the detailed CSV remains the authoritative row listing.
    headers=['scale','architecture','train_seed','checkpoint','branch','units_with_files','no_result','repeats_missing','protocol_mismatch','checkpoint_identity']
    table='<table><thead><tr>'+''.join('<th>'+html.escape(k)+'</th>' for k in headers)+'</tr></thead><tbody>'
    for r in summaries:table+='<tr>'+''.join('<td>'+html.escape(str(r[k]))+'</td>' for k in headers)+'</tr>'
    table+='</tbody></table>'
    page='<!doctype html><meta charset="utf-8"><title>FM ID checkpoint audit</title><style>body{font-family:system-ui;margin:30px}td,th{padding:7px;border-bottom:1px solid #ddd;text-align:left}thead{position:sticky;top:0;background:#fff}input{padding:10px;width:70%}</style><h1>FM ID逐checkpoint覆盖</h1><p>范围73项，按用户要求排除NuCLS和spheroid。文件齐全不等于协议验收。训练seed与下游seed分开。</p><p><a href="dataset_coverage.csv">逐数据集明细</a> · <a href="fit_results.csv">逐下游seed结果</a> · <a href="protocol_issues.csv">协议疑点</a></p><input id="q" placeholder="搜索模型、seed、checkpoint或训练分支">'+table+'<script>document.querySelector("#q").oninput=e=>{let q=e.target.value.toLowerCase();document.querySelectorAll("tbody tr").forEach(r=>r.hidden=!r.textContent.toLowerCase().includes(q))}</script>'
    (OUT/'index.html').write_text(page)
    try:
        import openpyxl
        wb=openpyxl.Workbook();wb.remove(wb.active)
        for name,rows in [('checkpoints',summaries),('datasets',cells),('fit_results',fitrows),('protocol_issues',issues),('historical_seed0',history),('historical_100tb_1pb',legacy),('reference_tasks',list(tasks.values()))]:
            ws=wb.create_sheet(name)
            if not rows:continue
            keys=list(rows[0]);ws.append(keys)
            for r in rows:
                vals=[json.dumps(r.get(k),ensure_ascii=False,sort_keys=True) if isinstance(r.get(k),(dict,list)) else r.get(k) for k in keys]
                ws.append([v[:32760] if isinstance(v,str) else v for v in vals])
            ws.freeze_panes='A2';ws.auto_filter.ref=ws.dimensions
            for col in ws.columns:ws.column_dimensions[col[0].column_letter].width=23
        wb.save(OUT/'FM_ID_seed_checkpoint_dataset.xlsx')
    except ImportError:pass
    (OUT/'models.json').write_text(json.dumps(models,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(manifest,ensure_ascii=False,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--collect',choices=['local','h100','hxw','lyx']);p.add_argument('--build',action='store_true');p.add_argument('--reuse-snapshots',action='store_true');a=p.parse_args()
    if a.collect:json.dump(collect(a.collect),sys.stdout,ensure_ascii=False,separators=(',',':'))
    elif a.build:build(a.reuse_snapshots)
