"""Official-style instance segmentation for the 7 FM-ID segmentation datasets (user 2026-12-01).

Same frozen-backbone DINOHoVerNet head and HoVer post-processing as the BBBC038 official task
(`run_unified_paper_bbbc038_official.py`); only the dataset, split and official metric change.

Protocol (predeclared; no validation or test selection):
  * train on the dataset's official train split, test on its official test split (FM-ID split ids);
  * fixed budget 4150 optimizer steps, batch 8, random 256 crops (= BBBC038 official: 50 ep x 83 steps),
    final step kept, fg .5 / energy .4 post-processing;
  * metrics: the full common set (AJI, Dice, AP, CellposeStyleAP*, SEG, bPQ, mPQ, F1@0.5) plus the
    dataset's official headline metric (see OFFICIAL below).
Deviations from the official challenges are listed in DEVIATIONS and written into every result.
"""
import argparse,hashlib,json,math,os,sys,time
from pathlib import Path
PY=os.environ.get('UNIFIED_PAPER_PYTHON','/mnt/huawei_deepcad/eval_envs/retest_20260918_v2/bin/python')
if sys.executable!=PY:os.execv(PY,[PY,'-u',__file__,*sys.argv[1:]])
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts'),'/mnt/huawei_deepcad/benchmark_model']
os.environ['DINOV3_CODE_ROOT']=str(ROOT)
import cv2,numpy as np,torch
from collections import defaultdict
from dinov3.eval.bio_segmentation.instance_seg import train as trainer
from dinov3.eval.bio_segmentation.instance_seg.model import DINOHoVerNet
from dinov3.eval.bio_segmentation.metrics import accumulate_instance_metrics
from dinov3.eval.bio_segmentation.metrics.instance import _compute_pq_single_class,_get_instance_ids
OUT=ROOT/'outputs/02_eval_runs/unified_paper'
SEG_ROOT=Path(os.environ.get('UNIFIED_PAPER_BENCHMARK_ROOT','/mnt/huawei_deepcad/benchmark'))/'segmentation'  # collaborator: same env as the BBBC038 official task
STEPS=4150;BATCH=8;BIG_PIX=16_000_000;BLOCK=2048
MM_CACHE=next((Path(q) for q in [os.environ.get('INSTSEG_MM_CACHE',''),'/data_2/suxin/runs/instseg_mm_cache_20261201','/data/xuzijing/instseg_fm_lyx_20261201/mm_cache'] if q and Path(q).parent.is_dir()),
              ROOT/'outputs/02_eval_runs/instseg_official_mm_cache')  # default: repo-local; build once with --model __prepare_mm_cache__
# cell -> (loader dataset name, FM-ID split protocol, num_types incl. background)
CELLS={
 'cellpose':('cellpose','official-train540-test68',0),
 'tissuenet':('tissuenet','formal-static-v1',0),
 'livecell':('livecell','formal-static-v1',0),
 'monuseg':('monuseg','formal-static-v1',0),
 'pannuke_f1':('pannuke','pannuke-fold1-train-fold2-val-fold3-test',6),
 'pannuke_f2':('pannuke','pannuke-fold2-train-fold1-val-fold3-test',6),
 'pannuke_f3':('pannuke','pannuke-fold3-train-fold2-val-fold1-test',6),
 'conic':('conic','official-baseline-fold0-nested-v1',7),
 'multimodal_cellseg':('multimodal_cellseg','neurips22-author-public52-v2',0),
}
OFFICIAL={
 'cellpose':'CellposeStyleAP50 (Cellpose: AP = TP/(TP+FP+FN) at IoU 0.5; mean over 0.5..0.95 also kept)',
 'tissuenet':'F1@0.5 mean over images (Mesmer/TissueNet F1, one-to-one IoU>=0.5)',
 'livecell':'COCO mask AP[.50:.95] (pycocotools, maxDets 2000; score = mean fg probability per instance)',
 'monuseg':'AJI (MoNuSeg 2018 challenge)',
 'pannuke':'mPQ (per-class nanmean over images, then mean over 5 classes) and bPQ (PanNuke official)',
 'conic':'mPQ+ (dataset-aggregated per-class PQ, mean over 6 classes) and multi-class R2 of counts (CoNIC 2022)',
 'multimodal_cellseg':'F1@0.5 per image, mean and median (NeurIPS 2022 Cell Segmentation challenge)',
}
DEVIATIONS={
 'all':'Frozen backbone + linear-cost HoVerNet head with a fixed 4150-step budget, not the challenge entrants\' fully trained pipelines; single test-time pass, no TTA.',
 'cellpose':'Official cyto train (540) / test (68); no cyto2 extra data.',
 'tissuenet':'Nuclear target (same as FM-ID); Mesmer also reports whole-cell. F1 uses one-to-one IoU>=0.5 matching, not deepcell-toolbox split/merge-aware matching.',
 'livecell':'GT for COCO eval is rasterized from the official polygons (overlaps flattened, as in every FM-ID LIVECell result).',
 'monuseg':'FM-ID MoNuSeg split (official test14).',
 'pannuke':'Official 3-fold rotation; reported per rotation and averaged.',
 'conic':'Challenge test labels are hidden (Grand Challenge); test = official baseline fold-0 development holdout (1018 patches).',
 'multimodal_cellseg':'Author-released public test set (52 images incl. 2 WSI); not the hidden final-phase leaderboard. The 2 WSI (Tonsil 20000^2, Adenoid) are predicted and scored in non-overlapping ~2048 blocks (cells cut by block edges count in both GT and prediction); slide F1 pools TP/FP/FN over its blocks. Common metrics (AJI/AP/PQ/SEG/Dice) are over the 50 regular images only; the WSI blocks get the official F1 only.',
}
def sha_file(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<24),b''):h.update(b)
    return h.hexdigest()
def dump(p,d):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(d,indent=2)+'\n');tmp.replace(p)

class InstanceView(torch.utils.data.Dataset):
    """(image, semantic, instance) at native resolution for any FM-ID segmentation loader."""
    def __init__(self,base,name):self.base=base;self.name=name;self.cache=None
    def __len__(self):return len(self.base)
    def preload(self):self.cache=[self._get(i) for i in range(len(self.base))]
    def __getitem__(self,i):return self.cache[i] if self.cache is not None else self._get(i)
    def _get(self,i):
        out=self.base[i]
        if len(out)==3:
            img,sem,inst=out
        else:
            img=out[0]
            if self.name=='multimodal_cellseg':
                m=cv2.imread(self.base.mask_paths[i],cv2.IMREAD_UNCHANGED)
                if m.ndim==3:m=m[:,:,0]
                inst=torch.from_numpy(m.astype(np.int64))
            else:inst=torch.from_numpy(np.asarray(self.base.get_instance_map(i)).astype(np.int64))
            sem=(inst>0).long()
        assert img.shape[-2:]==inst.shape[-2:],(img.shape,inst.shape)
        return img,sem.long(),inst.long()

def build_split(cell,split,do_normalize):
    name,protocol,_=CELLS[cell]
    if name=='cellpose':
        from dinov3.eval.bio_segmentation.datasets.cellpose_instance import CellposeInstanceDataset,_collect_pairs
        from dinov3.eval.bio_segmentation.scripts.run_linear_probe_pipeline import _resolve_data_root
        root=_resolve_data_root(SEG_ROOT,'cellpose')
        pairs=_collect_pairs(str(root),['train' if split=='train' else 'test'])
        imgs,masks=zip(*pairs)
        return InstanceView(CellposeInstanceDataset(list(imgs),list(masks),size=None,augment=False,do_normalize=do_normalize),name)
    from dinov3.eval.bio_segmentation.feature_extractor import _build_dataset
    from dinov3.eval.bio_segmentation.scripts.run_linear_probe_pipeline import _resolve_data_root
    root=_resolve_data_root(SEG_ROOT,name)
    base=_build_dataset(name,str(root),split,None,augment=False,do_normalize=do_normalize,dataset_split_protocol=protocol)
    if name=='multimodal_cellseg' and split=='train' and (MM_CACHE/'READY.json').exists():return MMCached(base)
    return InstanceView(base,name)

class MMCached(torch.utils.data.Dataset):
    """Multimodal train set from raw-array .npy copies (written by --prepare-mm-cache, equality-checked against the
    loader); same float conversion / normalization as BioSegDataset.__getitem__ at native size, no augmentation."""
    def __init__(self,base):
        self.base=base;ready=json.loads((MM_CACHE/'READY.json').read_text())
        assert ready['images']==list(base.img_paths) and ready['masks']==list(base.mask_paths)
    def __len__(self):return len(self.base)
    def __getitem__(self,i):
        from dinov3.utils.bio_io import _normalize_to_float32
        img=np.array(np.load(MM_CACHE/f'{i:04d}_img.npy',mmap_mode='r'))
        if img.ndim==2:img=np.stack([img]*3,axis=-1)
        elif img.shape[2]==4:img=img[:,:,:3]
        t=torch.from_numpy(_normalize_to_float32(img)).permute(2,0,1).float()
        if self.base.do_normalize:t=(t-self.base.rgb_mean)/self.base.rgb_std
        inst=torch.from_numpy(np.load(MM_CACHE/f'{i:04d}_inst.npy').astype(np.int64))
        return t,(inst>0).long(),inst

def prepare_mm_cache():
    base=build_split('multimodal_cellseg','train',False).base if not (MM_CACHE/'READY.json').exists() else None
    if base is None:print('cache ready');return
    MM_CACHE.mkdir(parents=True,exist_ok=True);view=InstanceView(base,'multimodal_cellseg')
    for i in range(len(base)):
        raw=base.load_image(base.img_paths[i]);np.save(MM_CACHE/f'{i:04d}_img.npy',raw)
        m=cv2.imread(base.mask_paths[i],cv2.IMREAD_UNCHANGED)
        if m.ndim==3:m=m[:,:,0]
        np.save(MM_CACHE/f'{i:04d}_inst.npy',m)
        if i%100==0:print('cached',i,flush=True)
    (MM_CACHE/'READY.json').write_text(json.dumps(dict(images=list(base.img_paths),masks=list(base.mask_paths),created=time.time())))
    c=MMCached(base)
    for i in list(range(0,len(base),97))+[len(base)-1]:
        a,b=view[i],c[i]
        assert all(torch.equal(x,y) for x,y in zip(a,b)),i
    print('cache verified equal on',len(range(0,len(base),97))+1,'samples')

def instance_classes(inst,sem):
    ids=_get_instance_ids(inst);cls={}
    for k in ids:
        v=sem[inst==k];v=v[v>0]
        cls[int(k)]=int(np.bincount(v).argmax()) if v.size else 0
    return cls
def split_by_class(inst,cls,c):
    keep=[k for k,v in cls.items() if v==c]
    return np.where(np.isin(inst,keep),inst,0)
def f1_parts(p,g):
    _,_,_,tp,fp,fn=_compute_pq_single_class(p,g,0.5);return tp,fp,fn
def fast_f1_parts(p,g,thr=0.5):
    """TP/FP/FN at IoU>=thr from sparse overlap counts; greedy by IoU like _compute_pq_single_class."""
    pi=np.unique(p);pi=pi[pi>0];gi=np.unique(g);gi=gi[gi>0]
    if len(pi)==0 or len(gi)==0:return 0,len(pi),len(gi)
    pa=dict(zip(*np.unique(p[p>0],return_counts=True)));ga=dict(zip(*np.unique(g[g>0],return_counts=True)))
    m=(p>0)&(g>0);pairs,inter=np.unique(np.stack([g[m].astype(np.int64),p[m].astype(np.int64)],1),axis=0,return_counts=True)
    iou=inter/np.array([ga[a]+pa[b]-c for (a,b),c in zip(pairs,inter)],dtype=np.float64)
    used_g=set();used_p=set();tp=0
    for k in np.argsort(-iou):
        if iou[k]<thr:break
        a,b=int(pairs[k][0]),int(pairs[k][1])
        if a in used_g or b in used_p:continue
        used_g.add(a);used_p.add(b);tp+=1
    return tp,len(pi)-tp,len(gi)-tp

def pq_parts(p,g):
    """TP, FP, FN, summed IoU of TPs at IoU>0.5 (unique matching)."""
    pq,sq,rq,tp,fp,fn=_compute_pq_single_class(p,g,0.5);return tp,fp,fn,sq*tp

def main():
    from unified_paper_gpu_admission import reserve_for_current_command
    reserve_for_current_command()
    p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--cell',choices=list(CELLS),required=True)
    p.add_argument('--seed',type=int,choices=range(5),required=True);p.add_argument('--smoke',action='store_true');a=p.parse_args()
    if a.model=='__prepare_mm_cache__':prepare_mm_cache();return
    name,protocol,num_types=CELLS[a.cell];family=name if name!='pannuke' else 'pannuke'
    spec=next(m for m in json.loads((OUT/'config.json').read_text())['models'] if m['model']==a.model)
    out=OUT/'results'/a.model/'instseg_official'/a.cell/(f'seed{a.seed}'+('_smoke' if a.smoke else ''));out.mkdir(parents=True,exist_ok=True)
    if (out/'component_result.json').exists():return
    torch.set_num_threads(2)
    if name=='monuseg':  # FM-ID v4 MoNuSeg identity lock: official train30 / extra val7 / official test14
        mf=SEG_ROOT/'monuseg/extracted/monuseg2018_train30_extra7val_test14_manifest.json'
        assert sha_file(mf)=='52dd206e30f91238666b80e5b99501bb3111f79129c8e6400d91a2895a3632ec'
        os.environ.update(DINOV3_MONUSEG_MANIFEST_FILE=mf.name,DINOV3_MONUSEG_MANIFEST_SHA256=sha_file(mf),
                          DINOV3_MONUSEG_COUNTS=json.dumps(dict(train=30,val=7,test=14)));os.environ.pop('DINOV3_MONUSEG_LEGACY',None)
    trainer.DATASET_NUM_TYPES[name]=num_types
    train_ds=build_split(a.cell,'train',False);test_ds=build_split(a.cell,'test',True)
    if name in ('monuseg','cellpose'):train_ds.preload()  # small sets; avoid re-parsing XML/PNG per crop
    if a.smoke:
        paths=getattr(test_ds.base,'img_paths',[]) if hasattr(test_ds,'base') else []
        test_ds=torch.utils.data.Subset(test_ds,list(range(min(4,len(test_ds))))+[i for i,q in enumerate(paths) if '/WSI/' in q])
    steps_per_epoch=len(train_ds)//BATCH
    assert steps_per_epoch>0
    epochs=max(1,math.ceil((60 if a.smoke else STEPS)/steps_per_epoch))
    max_batches=None
    if steps_per_epoch*epochs>(60 if a.smoke else STEPS) and epochs==1:max_batches=60 if a.smoke else STEPS
    print('DATA',a.cell,'train',len(train_ds),'test',len(test_ds),'steps/epoch',steps_per_epoch,'epochs',epochs,flush=True)
    trainer._build_instance_dataset=lambda args,split,do_normalize=True:train_ds if split=='train' else test_ds
    original_builder=trainer.build_dino_hovernet
    def build(**kwargs):
        if spec['kind']=='biodino':
            from omegaconf import OmegaConf
            arch=OmegaConf.load(spec['train_config']).student.arch
            kwargs['layers']=[{'vit_small':11,'vit_base':11,'vit_large':23,'vit_huge2':31,'vit_7b':39}[arch]]
            model=original_builder(**kwargs)
        else:
            from run_fm_companion_rules import FMSpatialBackbone
            from run_new_fm_v4_detection_20261016 import NewSpatialBackbone,MODELS
            from run_unified_paper_ctc import new_spatial_backbone_class
            cls=new_spatial_backbone_class(NewSpatialBackbone) if a.model in MODELS else FMSpatialBackbone
            backbone=cls(a.model)
            model=DINOHoVerNet(backbone,layers=[0],freeze_backbone=True,num_types=num_types,feature_size=32,embed_proj=384).cuda()
            model._extract=lambda images:[backbone.get_intermediate_layers(images,n=1,reshape=True)[0].clone()]
        assert not any(q.requires_grad for q in model.backbone.parameters())
        digest=hashlib.sha256()
        for k,t in model.decoder.state_dict().items():digest.update(k.encode());digest.update(t.detach().cpu().numpy().tobytes())
        dump(out/'head_initialization.json',dict(seed=a.seed,sha256=digest.hexdigest(),trainable_encoder_parameters=0))
        return model
    trainer.build_dino_hovernet=build
    records=[];store={}
    @torch.inference_mode()
    def evaluate(model,base_ds,device,nt,crop_size,stride,patch_size,max_images=None,tta=False,fg_thresh=.5,energy_thresh=.4):
        model.eval();P=[];G=[];PS=[];GS=[];coco=[]
        def units():
            for src in range(len(base_ds)):
                image,gsem,truth=base_ds[src];H,W=truth.shape[-2:]
                if H*W<=BIG_PIX:yield src,image,gsem,truth,False;continue
                # whole-slide test images (Multimodal Tonsil 20000^2, Adenoid): non-overlapping ~2048 blocks, scored per block,
                # F1 pooled per slide (one full-slide HoVer post-process needs >400 GB RAM)
                def cuts(n):
                    c=list(range(0,n,BLOCK))
                    if len(c)>1 and n-c[-1]<256:c.pop()
                    return c+[n]
                ys,xs=cuts(H),cuts(W)
                for y0,y1 in zip(ys,ys[1:]):
                    for x0,x1 in zip(xs,xs[1:]):
                        yield src,image[:,y0:y1,x0:x1].contiguous(),gsem[y0:y1,x0:x1],truth[y0:y1,x0:x1],True
        units_meta={}
        for i,(src,image,gsem,truth,is_block) in enumerate(units()):
            units_meta[i]=is_block
            logits=trainer.sliding_window_predict(model,image.to(device),crop_size=crop_size,stride=stride,patch_size=patch_size,num_types=nt,tta=tta)
            pred,psem=trainer.postprocess(logits['np'],logits['hv'],logits['tp'],fg_thresh=fg_thresh,energy_thresh=energy_thresh)
            pred=pred.astype(np.int32);truth=truth.numpy().astype(np.int32)
            block=units_meta.get(i,False)
            if block:  # WSI block: official F1 only (pairwise AJI/AP/PQ over thousands of cells per block is quadratic)
                tp,fp,fn=fast_f1_parts(pred,truth);m={}
            else:
                m=accumulate_instance_metrics([pred],[truth]);tp,fp,fn=f1_parts(pred,truth)
            m['F1@0.5']=2*tp/(2*tp+fp+fn) if (tp+fp+fn) else 1.0
            rec=dict(index=i,source_index=src,tp=tp,fp=fp,fn=fn,n_gt=int(len(_get_instance_ids(truth))),n_pred=int(len(_get_instance_ids(pred))),metrics=m)
            if nt>0:
                gcls=instance_classes(truth,gsem.numpy());pcls=instance_classes(pred,np.asarray(psem))
                rec['per_class']={}
                for c in range(1,nt):
                    gc=split_by_class(truth,gcls,c);pc=split_by_class(pred,pcls,c)
                    tp_,fp_,fn_,iou_=pq_parts(pc,gc)
                    rec['per_class'][c]=dict(tp=tp_,fp=fp_,fn=fn_,iou_sum=float(iou_),n_gt=sum(v==c for v in gcls.values()),n_pred=sum(v==c for v in pcls.values()))
            if name=='livecell':
                lg=np.asarray(logits['np'],dtype=np.float32);e=np.exp(lg-lg.max(0));prob=(e[1]/e.sum(0))
                coco.append((truth,pred,prob))
            rec['wsi_block']=bool(block);records.append(rec)
            if not block:P.append(pred);G.append(truth)
            if (i+1)%20==0:print('TEST',a.model,a.cell,a.seed,i+1,'units of',len(base_ds),'images',flush=True)
        res=accumulate_instance_metrics(P,G);extra={}
        pool=defaultdict(lambda:[0,0,0])
        for r in records:
            q=pool[r['source_index']];q[0]+=r['tp'];q[1]+=r['fp'];q[2]+=r['fn']
        f1=[2*t/(2*t+f+n) if (t+f+n) else 1.0 for t,f,n in (pool[k] for k in sorted(pool))];res['n_test_units']=len(records);res['F1@0.5']=float(np.mean(f1));res['F1@0.5_median']=float(np.median(f1))
        if nt>0:
            C=range(1,nt)
            # PanNuke official: per-class PQ per image, nan when the class has no GT in that image; nanmean over images, mean over classes
            per=[]
            for c in C:
                v=[]
                for r in records:
                    q=r['per_class'][c]
                    if q['n_gt']==0:continue
                    den=q['tp']+.5*q['fp']+.5*q['fn'];v.append((q['iou_sum']/q['tp'] if q['tp'] else 0.)*(q['tp']/den if den else 0.))
                per.append(float(np.mean(v)) if v else float('nan'))
            res['mPQ_pannuke_official']=float(np.nanmean(per));extra['PQ_per_class_imagewise']=per
            # CoNIC mPQ+: aggregate TP/FP/FN/IoU over the whole test set per class
            agg=[]
            for c in C:
                tp=sum(r['per_class'][c]['tp'] for r in records);fp=sum(r['per_class'][c]['fp'] for r in records)
                fn=sum(r['per_class'][c]['fn'] for r in records);iou=sum(r['per_class'][c]['iou_sum'] for r in records)
                den=tp+.5*fp+.5*fn;agg.append((iou/tp if tp else 0.)*(tp/den if den else 0.))
            res['mPQ+']=float(np.mean(agg));extra['PQ+_per_class']=agg
            from sklearn.metrics import r2_score
            r2=[]
            for c in C:
                y=[r['per_class'][c]['n_gt'] for r in records];yh=[r['per_class'][c]['n_pred'] for r in records]
                r2.append(float(r2_score(y,yh)) if np.var(y)>0 else float('nan'))
            res['R2_counts_multiclass']=float(np.nanmean(r2));extra['R2_counts_per_class']=r2
        if name=='livecell':
            from pycocotools import mask as mu
            from pycocotools.coco import COCO
            from pycocotools.cocoeval import COCOeval
            gt=dict(images=[],annotations=[],categories=[dict(id=1,name='cell')]);dt=[];aid=1
            for i,(truth,pred,prob) in enumerate(coco):
                h,w=truth.shape;gt['images'].append(dict(id=i,height=h,width=w))
                for k in _get_instance_ids(truth):
                    r=mu.encode(np.asfortranarray((truth==k).astype(np.uint8)));area=float(mu.area(r));r['counts']=r['counts'].decode()
                    gt['annotations'].append(dict(id=aid,image_id=i,category_id=1,segmentation=r,area=area,iscrowd=0,bbox=list(map(float,mu.toBbox(r)))));aid+=1
                for k in _get_instance_ids(pred):
                    mk=pred==k;r=mu.encode(np.asfortranarray(mk.astype(np.uint8)));r['counts']=r['counts'].decode()
                    dt.append(dict(image_id=i,category_id=1,segmentation=r,score=float(prob[mk].mean())))
            cg=COCO();cg.dataset=gt;cg.createIndex()
            if dt:
                cd=cg.loadRes(dt);E=COCOeval(cg,cd,'segm');E.params.maxDets=[100,500,2000];E.evaluate();E.accumulate();E.summarize()
                res['COCO_mask_AP']=float(E.stats[0]);res['COCO_mask_AP50']=float(E.stats[1]);res['COCO_mask_AP75']=float(E.stats[2])
            else:res['COCO_mask_AP']=res['COCO_mask_AP50']=res['COCO_mask_AP75']=0.0
        np.savez_compressed(out/'predictions.npz',**{f'p{i}':x.astype(np.uint16 if x.max()<65535 else np.int32) for i,x in enumerate(P)})
        dump(out/'per_image_metrics.json',records)
        store['test']=res;store['extra']=extra
        return res
    trainer.evaluate=evaluate
    argv=['--dataset',name,'--data-root',str(SEG_ROOT),'--checkpoint',spec['checkpoint'],'--train-config',spec.get('train_config','not_applicable'),
          '--output-dir',str(out),'--layers','0','--freeze-backbone','--epochs',str(epochs),'--batch-size',str(BATCH),'--seed',str(a.seed),
          '--num-workers','2','--selection-mode','final_epoch']
    if max_batches:argv+=['--max-train-batches',str(max_batches)]
    args=trainer.parse_args(argv)
    invocation=dict(model=a.model,checkpoint=spec['checkpoint'],cell=a.cell,dataset=name,split_protocol=protocol,num_types=num_types,seed=a.seed,
        n_train=len(train_ds),n_test=len(test_ds),epochs=epochs,steps_per_epoch=steps_per_epoch,target_steps=STEPS,recipe=vars(args),
        official_metric=OFFICIAL[family],deviations=[DEVIATIONS['all'],DEVIATIONS[family]],protocol_id='fmid-instseg-official-v1-20261201',
        feature_policy='One final frozen feature map; same HoVerNet decoder as bbbc038_official. FM published normalization/channels via the CTC/BBBC038 spatial adapter.',
        selection='Predeclared fixed budget, final step; no validation or test selection',smoke=a.smoke)
    dump(out/'invocation.json',invocation)
    print('START INSTSEG',a.model,a.cell,a.seed,flush=True)
    result=trainer.run(args)
    assert 'test' in store and len({r['source_index'] for r in records})==len(test_ds)
    dump(out/'component_result.json',{**invocation,'task':'instance_segmentation','metrics':store['test'],'metrics_per_class':store['extra'],'global_steps':result['_meta']['global_steps'],
        'head_sha256':sha_file(out/'best_head.pth'),'predictions_sha256':sha_file(out/'predictions.npz'),'training_result':str(out/'results.json'),'completed_at':time.time()})
    print('COMPLETE INSTSEG',a.model,a.cell,a.seed,{k:v for k,v in store['test'].items() if not isinstance(v,list)},flush=True)
if __name__=='__main__':main()
