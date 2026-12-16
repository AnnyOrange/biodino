#!/usr/bin/env python3
"""Shared frozen FM/DINOv3 readout on publisher OOD targets and populations."""
from __future__ import annotations
import argparse
import fcntl
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
PY=os.environ.get('UNIFIED_PAPER_PYTHON','/mnt/huawei_deepcad/eval_envs/retest_20260918_v2/bin/python')
if sys.executable!=PY:os.execv(PY,[PY,'-u',__file__,*sys.argv[1:]])
sys.path[:0]=[str(ROOT),str(ROOT/'scripts'),'/mnt/huawei_deepcad/benchmark_model']
import numpy as np
import torch
from PIL import Image
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from dinov3.eval.eval_ood.datasets import MRCStack
from dinov3.eval.eval_ood.author_metrics import structure_knn,pxct_confidence_metrics
from unified_ood_task_protocol import admit,PROTOCOL,OUT


def save(path,data):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def to_tensor(array):
    x=np.asarray(array,dtype=np.float32)
    if x.ndim!=2 or not np.isfinite(x).all():raise ValueError('Invalid grayscale author input')
    lo,hi=float(x.min()),float(x.max())
    x=(x-lo)/max(hi-lo,1e-12)
    return torch.nn.functional.interpolate(torch.from_numpy(x.copy())[None,None],size=(224,224),
        mode='bilinear',align_corners=False)[0].expand(3,-1,-1).contiguous()


class Inputs:
    def __init__(self,task,manifest):
        self.task=task;self.manifest=manifest;self.stacks={};self.records=[]
        if task=='cryo_pose_clustering':
            self.records=[dict(r) for r in manifest['records']]
        elif task.startswith('cryo_'):
            for project in manifest['projects']:
                p=project['project'];cs=np.load(project['particles'],allow_pickle=False)
                quality=json.loads(Path(project['quality_scores']).read_text())
                root=Path(project['particles']).parent
                for row in cs:
                    name=row['blob/path'];name=name.decode() if isinstance(name,bytes) else str(name)
                    self.records.append(dict(sample_id=f"{p}:{int(row['uid'])}",project=p,
                        group_id=f"{p}:{int(row['location/micrograph_uid'])}",
                        path=str(root/'restack'/Path(name).name),index=int(row['blob/idx']),
                        quality=float(quality[str(int(row['alignments2D/class']))])))
        else:
            self.records=[r for r in manifest['records'] if task!='rsna_bone_age_test' or r['split'] in ('train','official_test')]

    def images(self,i):
        r=self.records[i]
        if self.task.startswith('cryo_'):
            path=r['path']
            if path not in self.stacks:self.stacks[path]=MRCStack(Path(path))
            return [to_tensor(self.stacks[path].read(r['index']))]
        if self.task=='pxct_synapse':
            x=np.load(r['path'],allow_pickle=False).astype(np.float32)
            x=(x-x.min())/max(float(x.max()-x.min()),1e-12)
            return [torch.nn.functional.interpolate(
                torch.from_numpy(np.take(x,j,axis=axis).copy())[None,None],size=(224,224),
                mode='bilinear',align_corners=False)[0].expand(3,-1,-1).contiguous()
                for axis in range(3) for j in range(x.shape[axis])]
        with Image.open(r['path']) as im:
            x=np.asarray(im)
        # Retain the published uint8 intensity scale for bone-age images.
        if x.dtype!=np.uint8 or x.ndim!=2:raise ValueError('Bone-age image format changed')
        return [torch.nn.functional.interpolate(torch.from_numpy(x.astype(np.float32)/255)[None,None],
            size=(224,224),mode='bilinear',align_corners=False)[0].expand(3,-1,-1).contiguous()]


def extract(encoder,data,path,batch=16):
    bank=None
    sample_batch=1 if data.task=='pxct_synapse' else batch
    try:
        for start in range(0,len(data.records),sample_batch):
            images=[];counts=[]
            for i in range(start,min(start+sample_batch,len(data.records))):
                views=data.images(i);images.extend(views);counts.append(len(views))
            encoded=np.concatenate([encoder.encode_images(images[j:j+batch]).astype(np.float32)
                                    for j in range(0,len(images),batch)])
            features=[];offset=0
            for n in counts:features.append(encoded[offset:offset+n].mean(0));offset+=n
            x=np.stack(features)
            if not np.isfinite(x).all():raise ValueError('Nonfinite frozen features')
            if bank is None:bank=np.lib.format.open_memmap(path,mode='w+',dtype=np.float32,shape=(len(data.records),x.shape[1]))
            bank[start:start+len(x)]=x
            if start%1600==0:print('ENCODE',start+len(x),len(data.records),flush=True)
        bank.flush()
    finally:
        del bank
    return np.load(path,mmap_mode='r')


def score(task,data,features):
    records=data.records
    if task=='rsna_bone_age_test':
        train=np.array([r['split']=='train' for r in records]);truth=np.array([r['age_months'] for r in records])
        head=make_pipeline(StandardScaler(),Ridge(alpha=1.0))
        head.fit(np.asarray(features[train],dtype=np.float64),truth[train])
        pred=head.predict(np.asarray(features[~train],dtype=np.float64))
        return {'mae_months':float(mean_absolute_error(truth[~train],pred))},[
            dict(sample_id=r['sample_id'],truth=r['age_months'],prediction=float(v))
            for r,v in zip([r for r in records if r['split']=='official_test'],pred)]
    if task=='cryo_pose_clustering':
        predictions=[];by_dataset={}
        for dataset in sorted({r['dataset'] for r in records}):
            idx=np.array([i for i,r in enumerate(records) if r['dataset']==dataset],dtype=np.int64)
            labels=np.array([records[i]['pose_class'] for i in idx])
            metric,neighbors=structure_knn(features[idx],labels)
            by_dataset[dataset]=metric['top1_knn_accuracy']
            predictions.extend(dict(sample_id=records[int(i)]['sample_id'],dataset=dataset,
                pose_class=int(labels[j]),neighbor_id=records[int(idx[int(n)])]['sample_id'],
                predicted_pose_class=int(labels[int(n)]))
                for j,(i,n) in enumerate(zip(idx,neighbors)))
        return {'pose_top1_1nn_accuracy_by_dataset':by_dataset,
            'pose_top1_1nn_accuracy_macro':float(np.mean(list(by_dataset.values()))),
            'n_datasets':len(by_dataset),'n_particles':len(records),'k':1},predictions
    if task.startswith('cryo_'):
        structural=np.array([r['project'] for r in records]);quality=np.array([r['quality'] for r in records])
        tiers=np.where(quality<.3,0,np.where(quality>.7,2,1))
        metrics,neighbors=structure_knn(features,structural)
        metrics['quality_top1_knn_accuracy']=float(np.mean(tiers[neighbors]==tiers))
        return metrics,[dict(sample_id=r['sample_id'],structure=r['project'],
            predicted_structure=records[int(j)]['project'],quality_tier=int(tiers[i]),
            predicted_quality_tier=int(tiers[j]),neighbor_id=records[int(j)]['sample_id'])
            for i,(r,j) in enumerate(zip(records,neighbors))]
    truth=np.array([r['em_mean'] for r in records]);group=np.array([r['group_id'] for r in records]);pred=np.empty(len(records))
    folds={}
    for g in sorted(set(group)):
        test=group==g
        head=make_pipeline(StandardScaler(),Ridge(alpha=1.0));head.fit(features[~test],truth[~test]);pred[test]=head.predict(features[test])
        folds[g]=pxct_confidence_metrics(truth[test],pred[test])
    metrics=pxct_confidence_metrics(truth,pred);metrics['held_out_specimens']=folds
    metrics['human_reference']=pxct_confidence_metrics(truth,[r['xr_mean'] for r in records])
    return metrics,[dict(sample_id=r['sample_id'],held_out_specimen=r['group_id'],truth=r['em_mean'],prediction=float(v)) for r,v in zip(records,pred)]


def main():
    p=argparse.ArgumentParser();p.add_argument('--model',required=True)
    p.add_argument('--task',required=True,choices=['rsna_bone_age_test','cryo_structure','cryo_quality','cryo_pose_clustering','pxct_synapse'])
    a=p.parse_args();admission=admit(a.task,a.model)
    source=Path(admission['manifest']);manifest=json.loads(source.read_text())
    spec=next(m for m in json.loads((OUT/'config.json').read_text())['models'] if m['model']==a.model)
    shared_task='cryo_pose' if a.task=='cryo_pose_clustering' else 'cryo_genuine' if a.task.startswith('cryo_') else a.task
    dest=OUT/'author_task_v2/results'/a.model/shared_task;dest.mkdir(parents=True,exist_ok=True)
    implementation={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
        [Path(__file__),ROOT/'scripts/unified_ood_task_protocol.py',ROOT/'dinov3/eval/eval_ood/author_metrics.py']}
    with (dest/'execution.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        target=dest/'component_result.json'
        if target.exists():
            result=json.loads(target.read_text())
            if result['manifest_sha256']!=admission['manifest_sha256'] or result['checkpoint']!=spec['checkpoint']:
                raise ValueError('Existing result identity differs')
            if result.get('implementation_sha256')!=implementation:
                raise ValueError('Existing result uses a different scoring implementation')
            if hashlib.sha256(Path(result['prediction_path']).read_bytes()).hexdigest()!=result['prediction_sha256']:
                raise ValueError('Existing predictions changed')
            return
        from unified_paper_gpu_admission import reserve_for_current_command,release_current_reservation
        from unified_paper_host_admission import reserve_for_current_command as reserve_host
        reserve_host(dict(key=f'ood_author:{a.model}:{shared_task}',entrypoint=Path(__file__).name))
        reserve_for_current_command();torch.set_num_threads(2)
        from run_unified_paper_global import make_encoder
        encoder=make_encoder(spec,'xray_bone' if a.task=='rsna_bone_age_test' else 'cryo' if a.task.startswith('cryo_') else 'xray',224,224)
        # NewFormalGlobalEncoder otherwise silently selects a dataset resize256/crop224.
        # All inputs here already contain the full author field at224; preserve it.
        if hasattr(encoder,'crop_size'):encoder.crop_size=224;encoder.resize_size=224
        data=Inputs(a.task,manifest);cache=dest/'features.npy'
        try:
            features=extract(encoder,data,cache);del encoder;torch.cuda.empty_cache();release_current_reservation()
            metrics,predictions=score(a.task,data,features)
            prediction=dest/'predictions.json';save(prediction,predictions)
            save(target,dict(protocol=PROTOCOL,task=shared_task,model=a.model,checkpoint=spec['checkpoint'],
                manifest=str(source),manifest_sha256=admission['manifest_sha256'],task_admission=admission,
                metrics=metrics,prediction_path=str(prediction),n_samples=len(data.records),
                implementation_sha256=implementation,
                encoder_frozen=True,head='none; author k=1 nearest neighbor' if a.task.startswith('cryo_') else 'StandardScaler+Ridge(alpha=1)',
                test_tuned=False,input_policy='full field224; no spatial crop; model-published channel normalization',
                prediction_sha256=hashlib.sha256(prediction.read_bytes()).hexdigest()))
            del features
        finally:
            # This bank has no other consumer; retain predictions and provenance.
            cache.unlink(missing_ok=True)

if __name__=='__main__':main()
