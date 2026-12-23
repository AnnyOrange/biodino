"""Within-dataset paired Trackastra pilot. Run from the pinned hxw workspace."""
import ast, hashlib, io, json, math, pickle, sys, time
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import torch
from torch import nn
from trackastra.utils import blockwise_causal_norm, blockwise_sum
from trackastra.data.data import CTCData, collate_sequence_padding
from trackastra.data.wrfeat import WRFeatures, build_windows
from trackastra.model import TrackingTransformer, Trackastra
from trackastra.model.predict import predict_windows

PIN = '2428c87519a7eb6e06af8211f6255c64b3af0132'
CONFIG = dict(coord_dim=2, feat_dim=7, d_model=256, num_encoder_layers=5, num_decoder_layers=5,
              dropout=0.01, pos_embed_per_dim=32, feat_embed_per_dim=8, window=6,
              spatial_pos_cutoff=256, attn_positional_bias='rope', attn_positional_bias_n_spatial=16,
              attn_dist_mode='v0', causal_norm='quiet_softmax')
STEPS = 1024
BATCH = 8

def upstream_loss():
    # Load just the unmodified training step, without wandb, git, or Lightning initialization.
    assert json.loads(Path('counterfactual.commit.json').read_text())['sha'] == PIN
    path = Path('counterfactual/scripts/train.py')
    tree = ast.parse(path.read_text())
    cls = next(c for c in tree.body if isinstance(c, ast.ClassDef) and c.name=='WrappedLightningModule')
    fn = next(f for f in cls.body if isinstance(f, ast.FunctionDef) and f.name=='_common_step')
    namespace = dict(torch=torch, np=np, blockwise_causal_norm=blockwise_causal_norm, blockwise_sum=blockwise_sum)
    exec(compile(ast.Module([fn], type_ignores=[]), str(path), 'exec'), namespace)
    return namespace['_common_step']

def inputs(d, split, arm):
    root = Path('objects') / f'{d}_{split}'
    with root.with_suffix('.pkl').open('rb') as f:
        frames = pickle.load(f)
    with np.load(root.with_suffix('.truth.npz')) as z:
        keys, sha = z['keys'], str(z['archive_sha'])
    assert len(keys) == sum(map(len,frames))
    if arm=='none':
        return frames, None, dict(data_sha=sha)
    with np.load(Path('features') / arm / (root.name+'.npz')) as z:
        assert str(z['tag']) == arm and str(z['archive_sha']) == sha
        # Join once. Only frame-wise raster order and feature values survive this step.
        lut = {tuple(k): i for i,k in enumerate(z['keys'])}
        order = [lut[tuple(k)] for k in keys]
        x = z['x']
        assert len(x)==len(lut)==len(set(order))==len(order) and np.isfinite(x).all()
        meta = dict(data_sha=sha,encoder_sha=str(z['weight_sha']),encoder_cfg=str(z['cfg_sha']),
                    extract_code=str(z['code_sha']),channels=x.shape[1])
    return frames, torch.as_tensor(x[order],device='cuda'), meta

def training_data(d,frames,seed):
    with np.load('objects/'+d+'_02.truth.npz') as z:
        ids, tracks = z['keys'][:,1], z['tracks']
    parents = {k: p for k,_,_,p in tracks}
    family = np.eye(len(tracks), dtype=bool)
    number = {k:i for i,k in enumerate(parents)}
    for k,p in parents.items():
        while p:
            family[number[k],number[p]] = family[number[p],number[k]] = True
            p = parents[p]
    group = np.asarray([number[k] for k in ids])
    dataset = object.__new__(CTCData)
    dataset.ndim, dataset.window_size, dataset.max_tokens, dataset.return_dense = 2,6,2048,False
    _,aug,crop = dataset._setup_features_augs_wrfeat(2,'wrfeat',3,(256,256))
    for i,a in enumerate([crop]+list(aug.augmentations)):
        a._rng.seed(50000+seed*100+i)
    dataset.augmenter, dataset.cropper, dataset.windows = aug,crop,[]
    offsets = np.cumsum([0]+list(map(len,frames)))
    for start in range(len(frames)-5):
        win = WRFeatures.concat(frames[start:start+6])
        if not len(win):
            continue
        # Row numbers for gathering embeddings only. Neither IDs nor indices enter the transformer.
        idx = np.arange(offsets[start], offsets[start+6])
        win.labels = idx
        g = group[idx]
        A = family[g[:,None],g[None,:]]
        dataset.windows.append(dict(labels=idx,wrfeat=win,img=None,mask=None,timepoints=win.timepoints,assoc_matrix=A))
    return dataset

def train(d,arm,seed,steps):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision('high')
    frames,bank,meta = inputs(d,'02',arm)
    dataset = training_data(d,frames,seed)
    net = TrackingTransformer(**CONFIG).cuda()
    proj = None
    params = list(net.parameters())
    if bank is not None:
        with torch.random.fork_rng(devices=[0]):
            proj = nn.Linear(bank.shape[1],7).cuda()
        params += list(proj.parameters())
    common = upstream_loss()
    obj = SimpleNamespace(model=net,criterion=nn.BCEWithLogitsLoss(reduction='none'),
                          criterion_softmax=nn.BCELoss(reduction='none'),div_upweight=2.,
                          delta_cutoff=2,causal_norm='quiet_softmax')
    opt = torch.optim.AdamW(params,lr=1e-4,weight_decay=1e-5,fused=True)
    start = time.monotonic()
    audit = hashlib.sha256()
    for i in range(steps):
        if i%32==0 and Path('STOP').exists():
            raise InterruptedError('STOP')
        mult = min((i+1)/(steps*.1),1.) if i<steps*.1 else .5*(1+math.cos(math.pi*(i-steps*.1)/(steps*.9)))
        opt.param_groups[0]['lr'] = 1e-4*mult
        samples = [dataset._getitem_wrfeat(j) for j in np.random.randint(len(dataset.windows),size=BATCH)]
        batch = collate_sequence_padding(samples)
        audit.update(batch['coords'].numpy().tobytes())
        batch = {k:v.cuda() for k,v in batch.items()}
        idx = batch.pop('labels')
        if proj is not None:
            batch['features'] = batch['features'] + proj(bank[idx].float())
        opt.zero_grad(set_to_none=True)
        loss = common(obj,batch)['loss']
        assert torch.isfinite(loss)
        loss.backward()
        opt.step()
        if (i+1)%128==0 or i in (0,15,steps-1):
            print(d,arm,seed,i+1,round(loss.item(),6),round(time.monotonic()-start,2),
                  torch.cuda.max_memory_allocated()//2**20,'MiB',audit.hexdigest()[:12],flush=True)
    return net.eval(),proj,meta,audit.hexdigest()

@torch.no_grad()
def infer(d,arm,net,proj,meta):
    frames,bank,provenance = inputs(d,'01',arm)
    assert meta == provenance
    if proj is not None:
        delta = proj(bank.float()).cpu().numpy()
        ptr = 0
        for f in frames:
            fused = f.features_stacked + delta[ptr:ptr+len(f)]
            f.features = {'fused':fused}
            ptr += len(f)
        assert ptr==len(delta)
    quiet = lambda it,**kwargs: it
    windows = build_windows(frames,6,progbar_class=quiet,as_torch=True)
    preds = predict_windows(windows,frames,net,spatial_dim=2,batch_size=1,progbar_class=quiet)
    graph = Trackastra._track_from_predictions(None,preds,mode='greedy')
    assert [n['id'] for n in preds['nodes']] == list(range(sum(map(len,frames))))
    assert all(graph.in_degree(v)<=1 and graph.out_degree(v)<=2 for v in graph)
    edges = np.array(sorted(graph.edges()),dtype=np.int64).reshape(-1,2)
    return edges

if __name__=='__main__':
    d,arm,seed_s,mode = sys.argv[1:]
    seed = int(seed_s)
    assert mode in ('pilot','smoke') and 0<=seed<8
    out = Path(mode)/d/arm/seed_s
    out.mkdir(parents=True,exist_ok=False)
    net,proj,meta,draws = train(d,arm,seed,STEPS if mode=='pilot' else 3)
    if mode=='pilot':
        torch.save(dict(net=net.state_dict(),proj=proj.state_dict() if proj else None),out/'final.pt')
    edges = infer(d,arm,net,proj,meta)
    np.save(out/'edges.npy',edges)
    print('inferred',len(edges),flush=True)
    if mode=='pilot':
        from scoring import score
        scores = score(d,edges)
        print(scores)
        info = dict(dataset=d,arm=arm,seed=seed,train='02',evaluate='01',updates=STEPS,batch=BATCH,
                    model=net.config,metadata=meta,upstream=PIN,paired_draws=draws,
                    pilot_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),**scores)
        (out/'result.tmp').write_text(json.dumps(info,indent=2,allow_nan=False))
        (out/'result.tmp').replace(out/'result.json')
