"""Matched-token, official-split segmentation linear probe (2026-12-24).

extract: one frozen final-layer map per official image, SAME token grid for every ViT.
probe  : choose LR/WD without touching test, then test the chosen setting with 5 seeds.

Rules fixed before any test score was seen
 * token grid: 256px sets 18x18, 512px sets 37x37, MoNuSeg(768) 55x55 = the grids the patch-14
   models already had; input side = grid*patch. Cytoself (CNN, stride 4) keeps its native map.
 * normalization: each model's own published/training mean and std.
 * selection: official val when released (LIVECell, TissueNet, PanNuke rotation, Multimodal tuning set);
   otherwise 5-fold CV inside the official training set (Cellpose, MoNuSeg, CoNIC grouped by source),
   then refit on the complete official training set. MoNuSeg's 7 extra images are not used.
 * same LR x WD grid for all models, criterion = mIoU, last epoch, test read once per seed.
"""
import argparse, csv, hashlib, json, os, sys, time
from pathlib import Path
ROOT = Path(os.environ.get('SEG_ROOT') or Path(__file__).resolve().parents[1])
BENCH = Path('/mnt/huawei_deepcad/benchmark_model')
sys.path[:0] = [str(ROOT), str(ROOT/'scripts'), str(BENCH)]
os.environ.setdefault('DINOV3_CODE_ROOT', str(ROOT))
import numpy as np, torch, torch.nn.functional as F

SEG = Path('/mnt/huawei_deepcad/benchmark/segmentation')
# dataset: (canonical label side, resize mode, token grid, classes, class weights)
DATA = {'cellpose': (512, 'pad', 37, 2, 'none'), 'livecell': (512, 'pad', 37, 2, 'none'),
        'multimodal_cellseg': (512, 'pad', 37, 2, 'none'), 'monuseg': (768, 'pad', 55, 2, 'none'),
        'conic': (256, 'stretch', 18, 7, 'sqrt_inverse'), 'pannuke': (256, 'stretch', 18, 6, 'none'),
        'tissuenet': (256, 'stretch', 18, 2, 'none')}
COUNTS = {'cellpose': dict(train=432, val=108, test=68), 'livecell': dict(train=3253, val=570, test=1564),
          'multimodal_cellseg': dict(train=1000, val=101, test=52), 'monuseg': dict(train=30, test=14),
          'conic': dict(train=3469, val=494, test=1018), 'pannuke': dict(fold1=2656, fold2=2523, fold3=2722),
          'tissuenet': None}
RULE = ('uni', 'gigapath', 'hoptimus0', 'cytoself')
ADAPT = ('musk', 'virchow', 'chief', 'gpfm', 'deepcellmorpho')
PATCH = dict(uni=16, gigapath=16, hoptimus0=14, genbio_pathfm=16, musk=16, virchow=14, chief=32, gpfm=14, deepcellmorpho=16)
LRS, WDS, EPOCHS, BS = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2), (1e-4, 1e-3), 20, 32
CONFIGS = [(lr, wd) for lr in LRS for wd in WDS]; DEFAULT = (1e-3, 1e-4)
PROTO = 'seg-matched-token-official-split-v1-20261224'

def dataset(ds, part):
    from dinov3.eval.bio_segmentation.feature_extractor import _build_dataset
    from dinov3.eval.bio_segmentation.scripts.run_linear_probe_pipeline import _resolve_data_root
    root = _resolve_data_root(SEG, ds); side, mode = DATA[ds][:2]; proto = 'legacy'
    if ds == 'monuseg':
        from dinov3.eval.bio_segmentation.datasets.monuseg_official import official_paths
        m = root/'monuseg2018_train30_extra7val_test14_manifest.json'
        os.environ.update(DINOV3_MONUSEG_MANIFEST_FILE=m.name, DINOV3_MONUSEG_MANIFEST_SHA256=hashlib.sha256(m.read_bytes()).hexdigest(),
                          DINOV3_MONUSEG_COUNTS=json.dumps(dict(train=30, val=7, test=14)))
        os.environ.pop('DINOV3_MONUSEG_LEGACY', None)
    if ds == 'conic': proto = 'official-baseline-fold0-nested-v1'
    if ds == 'multimodal_cellseg': proto = 'neurips22-author-public52-v2'
    if ds == 'pannuke':
        proto = 'pannuke-fold1-train-fold2-val-fold3-test'; part = dict(fold1='train', fold2='val', fold3='test')[part]
    return _build_dataset(ds, str(root), part, side, resize_mode=mode, augment=False, do_normalize=False, dataset_split_protocol=proto)

def parts(ds): return ('fold1', 'fold2', 'fold3') if ds == 'pannuke' else ('train', 'test') if ds == 'monuseg' else ('train', 'val', 'test')

class Encoder:
    """images in [0,1] at canonical size -> [B,D,g,g] with g fixed by the dataset."""
    def __init__(s, model, checkpoint=None, config=None):
        s.model = model; s.kind = 'rule' if model in RULE else 'adapter' if model in ADAPT else 'genbio' if model == 'genbio_pathfm' else 'dino'
        s.side = None
        if s.kind == 'rule':
            from benchmark_eval.rules_features import RuleFMFeatures
            s.net = RuleFMFeatures(model, 'cuda:0', 'last')
            if model != 'cytoself': assert s.net.patch_size == PATCH[model]
        elif s.kind == 'dino':
            from omegaconf import OmegaConf
            from dinov3.eval.bio_segmentation.model_utils import load_dinov3_backbone
            assert 'evalfp32' in Path(config).name
            crops = OmegaConf.load(config).crops
            s.mean, s.std = list(crops.rgb_mean), list(crops.rgb_std)
            s.net = load_dinov3_backbone(checkpoint, train_config_path=config, device=torch.device('cuda'), freeze=True)
            assert next(s.net.parameters()).dtype == torch.float32; s.patch = s.net.patch_size
        else:
            from run_new_fm_v4_linear_20261016 import NewEncoder
            s.net = NewEncoder(model, 'cuda:0', 8); s.mean, s.std = s.net.mean, s.net.std
        s.patch = PATCH.get(model, getattr(s, 'patch', 4))

    def set_grid(s, g):
        s.side = g*s.patch
        if s.kind != 'adapter' : return
        a = s.net.adapter; a.input_size = s.side
        if s.model == 'gpfm': a.model.set_input_size(img_size=(s.side, s.side))
        if s.model == 'chief':
            for i, layer in enumerate(a.model.layers):
                k = 2**max(i-1, 0); n = s.side//4//k
                layer.set_input_size(feat_size=(n, n), window_size=7)
            a.model.cuda()
        if s.model == 'musk':
            b = a.model.beit3; v = b.vision_embed; v.img_size = (s.side, s.side); v.patch_shape = (g, g); v.num_patches = g*g
            e = b.encoder.embed_positions.A
            if not hasattr(s, 'pos0'): s.pos0 = e.weight.data.clone()
            assert s.pos0.shape[0] == 2+1+24*24, s.pos0.shape
            p = s.pos0[3:].reshape(1, 24, 24, -1).permute(0, 3, 1, 2).float()
            p = F.interpolate(p, (g, g), mode='bicubic', align_corners=False).permute(0, 2, 3, 1).reshape(g*g, -1) if g != 24 else s.pos0[3:]
            e.weight = torch.nn.Parameter(torch.cat((s.pos0[:3], p.to(s.pos0.dtype))), requires_grad=False)

    @torch.inference_mode()
    def __call__(s, x):
        x = x[:, :3].cuda(non_blocking=True).float().clamp(0, 1)
        if x.shape[1] < 3: x = torch.cat((x, x[:, -1:].expand(-1, 3-x.shape[1], -1, -1)), 1)
        if s.model == 'cytoself': return s.net(x).float()
        g = s.side//s.patch
        if x.shape[-1] != s.side: x = F.interpolate(x, size=(s.side, s.side), mode='bilinear', align_corners=False)
        if s.kind == 'rule': y = s.net(x)
        else:
            with torch.autocast('cuda', dtype=torch.bfloat16):
                if s.kind == 'adapter':
                    a = s.net.adapter; _, t, grid = a.tokens(a.preprocess(x)); assert grid == (g, g), (grid, g)
                    y = t.transpose(1, 2).reshape(len(x), -1, g, g)
                else:
                    x = (x-x.new_tensor(s.mean).view(1, 3, 1, 1))/x.new_tensor(s.std).view(1, 3, 1, 1)
                    if s.kind == 'genbio':
                        t = s.net.model.forward_with_patches(x)[1]; y = t.transpose(1, 2).reshape(len(x), -1, g, g)
                    else: y = s.net.get_intermediate_layers(x, n=1, reshape=True, return_class_token=False)[0]
        assert y.shape[-2:] == (g, g), y.shape
        return y.float()

def extract(a):
    torch.manual_seed(0); np.random.seed(0); torch.set_num_threads(2)
    enc = Encoder(a.model, a.checkpoint, a.config)
    for ds in a.datasets:
        out = a.cache/a.model/ds; out.mkdir(parents=True, exist_ok=True); done = out/'COMPLETE.json'
        if done.exists(): print('have', a.model, ds, flush=True); continue
        side, _, g, _, _ = DATA[ds]; enc.set_grid(g); info = {}; t0 = time.time()
        for part in parts(ds):
            d = dataset(ds, part); n = len(d)
            if COUNTS[ds]: assert n == COUNTS[ds][part], (ds, part, n)
            if a.limit: n = min(n, a.limit)
            bs = max(1, a.batch*(37*37)//(g*g)) if a.model not in ('cytoself',) else a.batch
            sub = torch.utils.data.Subset(d, range(n)); feat = None
            sem = np.lib.format.open_memmap(out/f'{part}.sem.npy', 'w+', np.uint8, (n, side, side)); i = 0
            for b in torch.utils.data.DataLoader(sub, batch_size=bs, num_workers=a.workers):
                y = enc(b[0]); assert torch.isfinite(y).all()
                y = y.cpu().numpy().astype(np.float16); assert np.isfinite(y).all(), 'float16 overflow'
                if feat is None: feat = np.lib.format.open_memmap(out/f'{part}.feat.npy', 'w+', np.float16, (n,)+y.shape[1:])
                feat[i:i+len(y)] = y; sem[i:i+len(y)] = b[1].numpy().astype(np.uint8); i += len(y)
            assert i == n; feat.flush(); sem.flush(); info[part] = dict(n=n, shape=list(feat.shape))
            print(a.model, ds, part, feat.shape, f'{time.time()-t0:.0f}s', flush=True)
        done.write_text(json.dumps(dict(protocol=PROTO, model=a.model, dataset=ds, parts=info, input_side=enc.side if a.model != 'cytoself' else side,
            patch=enc.patch, limit=a.limit, checkpoint=str(a.checkpoint), config=str(a.config), mean=[float(v) for v in getattr(enc, 'mean', None) or []],
            std=[float(v) for v in getattr(enc, 'std', None) or []], code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            seconds=time.time()-t0), indent=1))

def scores(cm):
    cm = cm.double(); tp = cm.diag(); fp = cm.sum(0)-tp; fn = cm.sum(1)-tp; ok = (tp+fp+fn) > 0
    return dict(mIoU=float((tp/(tp+fp+fn+1e-8))[ok].mean()), mDice=float((2*tp/(2*tp+fp+fn+1e-8))[ok].mean()),
                dice=[float(v) for v in 2*tp/(2*tp+fp+fn+1e-8)])

class Pool:
    def __init__(s, d, names, gpu_gb):
        f = [np.load(d/f'{p}.feat.npy', mmap_mode='r') for p in names]; m = [np.load(d/f'{p}.sem.npy', mmap_mode='r') for p in names]
        n = sum(len(x) for x in f); s.x = torch.empty((n,)+f[0].shape[1:], dtype=torch.float16); s.y = torch.empty((n,)+m[0].shape[1:], dtype=torch.uint8); i = 0
        for x, y in zip(f, m):
            for j in range(0, len(x), 256):
                k = len(x[j:j+256]); s.x[i:i+k] = torch.from_numpy(np.array(x[j:j+256])); s.y[i:i+k] = torch.from_numpy(np.array(y[j:j+256])); i += k
        if s.x.numel()*2 < gpu_gb*2**30: s.x = s.x.cuda(); s.y = s.y.cuda()
    def get(s, i):
        i = torch.as_tensor(i).to(s.x.device); return s.x[i].cuda().float(), s.y[i].cuda().long()

def train(pool, idx, nc, mode, configs, seed):
    from dinov3.eval.bio_segmentation.linear_probe import LinearSegHead, _compute_class_weights
    idx = np.asarray(idx); w = None
    if mode != 'none': w = _compute_class_weights(pool.y[torch.as_tensor(idx).to(pool.y.device)].cpu().numpy(), num_classes=nc, ignore_index=255, mode=mode)[0].cuda()
    heads, opts, sch = [], [], []
    for lr, wd in configs:
        torch.manual_seed(seed); h = LinearSegHead(pool.x.shape[1], nc, .1).cuda().train(); o = torch.optim.AdamW(h.parameters(), lr=lr, weight_decay=wd)
        heads.append(h); opts.append(o); sch.append(torch.optim.lr_scheduler.CosineAnnealingLR(o, T_max=EPOCHS))
    g = torch.Generator().manual_seed(seed); step = 0; size = tuple(pool.y.shape[1:])
    for _ in range(EPOCHS):
        order = idx[torch.randperm(len(idx), generator=g).numpy()]
        for j in range(0, len(order), BS):
            x, y = pool.get(order[j:j+BS]); step += 1
            for h, o in zip(heads, opts):
                torch.cuda.manual_seed(seed*1000003+step)  # every head sees the same dropout, whatever else is co-trained
                loss = F.cross_entropy(h(x, out_size=size), y, weight=w, ignore_index=255); o.zero_grad(); loss.backward(); o.step()
        for c in sch: c.step()
    return [h.eval() for h in heads]

@torch.inference_mode()
def evaluate(pool, idx, heads, nc, keep=None):
    cms = [torch.zeros(nc*nc, dtype=torch.long, device='cuda') for _ in heads]; size = tuple(pool.y.shape[1:]); per = [[] for _ in heads]
    for j in range(0, len(idx), BS):
        x, y = pool.get(idx[j:j+BS])
        for k, h in enumerate(heads):
            p = h(x, out_size=size).argmax(1)
            for q, t in zip(p, y):
                ok = t != 255; c = torch.bincount(t[ok]*nc+q[ok], minlength=nc*nc); cms[k] += c
                if keep: per[k].append(c.cpu().numpy())
    if keep: np.savez_compressed(keep, **{f'cm{k}': np.stack(v) for k, v in enumerate(per)})
    return [scores(c.view(nc, nc)) for c in cms]

def folds(ds, n):
    from sklearn.model_selection import GroupKFold, KFold
    if ds == 'conic':
        ids = np.concatenate([dataset('conic', p).indices for p in ('train', 'val')]); assert len(ids) == n
        info = next((SEG/'conic/extracted').rglob('patch_info.csv')); rows = [r[0].strip() for r in csv.reader(info.open())][1:]
        src = np.array([rows[i].split('-')[0] for i in ids]); sp = list(GroupKFold(5).split(ids, groups=src))
        assert all(not set(src[a]) & set(src[b]) for a, b in sp); return sp
    return list(KFold(5, shuffle=True, random_state=0).split(np.arange(n)))

def probe(a):
    torch.set_num_threads(4); torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
    for ds in a.datasets:
        d = a.cache/a.model/ds; assert (d/'COMPLETE.json').exists(), d; nc, mode = DATA[ds][3:]
        rot = [('fold1', 'fold2', 'fold3'), ('fold2', 'fold1', 'fold3'), ('fold3', 'fold2', 'fold1')] if ds == 'pannuke' else [None]
        for r in rot:
            out = a.out/a.model/ds/('-'.join(r) if r else 'official'); out.mkdir(parents=True, exist_ok=True)
            if (out/'result.json').exists(): print('have', out, flush=True); continue
            t0 = time.time()
            if ds in ('cellpose', 'monuseg', 'conic'):
                pool = Pool(d, [p for p in parts(ds) if p != 'test'], a.gpu_gb); n = len(pool.x); rows = []
                for tr, va in folds(ds, n): rows.append([s['mIoU'] for s in evaluate(pool, va, train(pool, tr, nc, mode, CONFIGS, 0), nc)])
                val = np.mean(rows, 0); how = '5-fold CV inside the official training set, then refit on all of it'; idx = np.arange(n); test = 'test'
            else:
                tr, va, test = r or ('train', 'val', 'test'); pool = Pool(d, [tr], a.gpu_gb); idx = np.arange(len(pool.x))
                vp = Pool(d, [va], 0); rows = [[s['mIoU'] for s in evaluate(vp, np.arange(len(vp.x)), train(pool, idx, nc, mode, CONFIGS, 0), nc)]]
                val = np.array(rows[0]); how = 'official validation split'; del vp
            assert np.isfinite(val).all(); best = CONFIGS[int(np.argmax(np.round(val, 6)))]  # ties: smaller LR, then smaller WD
            sel = dict(protocol=PROTO, model=a.model, dataset=ds, rotation=r, selection=how, criterion='mIoU', grid=[list(c) for c in CONFIGS],
                       val_mIoU=val.tolist(), folds=rows, chosen=list(best), n_train=len(idx))
            (out/'selection.json').write_text(json.dumps(sel, indent=1))  # written before test is opened
            tp = Pool(d, [test], 0); res = dict(chosen=[], default=[])
            for seed in range(5):
                s = evaluate(tp, np.arange(len(tp.x)), train(pool, idx, nc, mode, [best, DEFAULT], seed), nc, out/f'test_cm_seed{seed}.npz')
                res['chosen'].append(s[0]); res['default'].append(s[1])
            m = {k: [100*x['mDice'] for x in v] for k, v in res.items()}
            sel.update(test=res, n_test=len(tp.x), mDice={k: [float(np.mean(v)), float(np.std(v, ddof=1))] for k, v in m.items()}, epochs=EPOCHS, batch=BS,
                       default=list(DEFAULT), extraction=json.loads((d/'COMPLETE.json').read_text()), seconds=time.time()-t0)
            (out/'result.tmp').write_text(json.dumps(sel, indent=1)); (out/'result.tmp').replace(out/'result.json')
            print('RESULT', a.model, ds, r, 'chosen', best, 'mDice', sel['mDice'], f"{sel['seconds']:.0f}s", flush=True); del pool, tp; torch.cuda.empty_cache()

if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('action', choices=('extract', 'probe', 'both')); p.add_argument('--model', required=True)
    p.add_argument('--datasets', nargs='+', default=list(DATA)); p.add_argument('--cache', type=Path, required=True); p.add_argument('--out', type=Path)
    p.add_argument('--checkpoint'); p.add_argument('--config'); p.add_argument('--batch', type=int, default=4, help='images per batch at 37x37 tokens')
    p.add_argument('--workers', type=int, default=4); p.add_argument('--limit', type=int, default=0); p.add_argument('--gpu-gb', type=float, default=12)
    a = p.parse_args()
    if a.action != 'probe': extract(a)
    if a.action == 'extract': sys.exit()
    import gc; gc.collect(); torch.cuda.empty_cache(); print('GPU MiB before probe', torch.cuda.memory_allocated()>>20, flush=True); probe(a)
