"""Round 2 of seg_matched_official_20261224: wider LR, last vs even4 layers, 18 vs 36 grid for 256px sets.
Every candidate is chosen on official validation / CV inside official train; only the chosen one is tested (5 seeds)."""
import argparse, hashlib, json, os, shutil, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import seg_matched_official_20261224 as V
import numpy as np, torch, torch.nn.functional as F
PROTO = 'seg-matched-token-official-split-v2-20261224'
CFG = [(lr, wd) for lr in (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1) for wd in (1e-4, 1e-3)]
def grids(model, ds): return [0] if model == 'cytoself' else [18, 36] if V.DATA[ds][2] == 18 else [V.DATA[ds][2]]
def even4(n):
    from dinov3.eval.bio_frozen_eval.external_fm_protocol import even4_indices  # DINOv3 rule, 24 blocks -> 4,11,17,23
    return list(even4_indices(n))

class Enc4(V.Encoder):
    """returns [shallow..deep] concatenated; the last `last_dim` channels equal the round-1 feature."""
    def __init__(s, model, *a):
        super().__init__(model, *a); s.cap = {}; s.checked = {}
        if s.kind == 'rule' and model != 'cytoself':
            s.n4 = V.Encoder.__new__(V.Encoder); from benchmark_eval.rules_features import RuleFMFeatures
            s.net.close(); s.net = RuleFMFeatures(model, 'cuda:0', 'even4'); assert s.net.layer_record['layer_indices'] == even4(len(s.net.blocks)), s.net.layer_record
            s.layers = s.net.layer_record['layer_indices']
        elif s.kind == 'dino': s.layers = even4(s.net.n_blocks)
        elif model == 'cytoself': s.layers = ['last']
        else:
            m = s.net.model.backbone if s.kind == 'genbio' else s.net.model
            if model == 'chief': mods, s.layers = list(m.layers), [0, 1, 2, 3]
            else:
                b = m.beit3.encoder.layers if model == 'musk' else m.blocks; s.layers = even4(len(b)); mods = [b[i] for i in s.layers]
            for k, mod in enumerate(mods):
                mod.register_forward_hook(lambda _m, _i, o, k=k: s.cap.__setitem__(k, o[0] if isinstance(o, (tuple, list)) else o))
    @torch.inference_mode()
    def __call__(s, x):
        if s.model == 'cytoself': y = super().__call__(x); s.last_dim = y.shape[1]; return y
        g = s.side//s.patch
        if s.kind == 'dino':
            x = x[:, :3].cuda().float().clamp(0, 1)
            if x.shape[1] < 3: x = torch.cat((x, x[:, -1:].expand(-1, 3-x.shape[1], -1, -1)), 1)
            if x.shape[-1] != s.side: x = F.interpolate(x, size=(s.side, s.side), mode='bilinear', align_corners=False)
            x = (x-x.new_tensor(s.mean).view(1, 3, 1, 1))/x.new_tensor(s.std).view(1, 3, 1, 1)
            with torch.autocast('cuda', dtype=torch.bfloat16): t = s.net.get_intermediate_layers(x, n=s.layers, reshape=True, return_class_token=False)
            y = torch.cat([v.float() for v in t], 1); s.last_dim = t[-1].shape[1]; return y
        s.cap = {}; y = super().__call__(x)
        if s.kind == 'rule': s.last_dim = y.shape[1]//4; return y
        m = s.net.model.backbone if s.kind == 'genbio' else s.net.model; out = []
        with torch.autocast('cuda', dtype=torch.bfloat16):
            for k in range(4):
                t = s.cap[k]
                if s.model == 'chief':
                    if k == 3: out.append(y); continue
                    out.append(F.interpolate(t.float().permute(0, 3, 1, 2), size=(g, g), mode='bilinear', align_corners=False, antialias=True)); continue
                t = (m.beit3.encoder.layer_norm if s.model == 'musk' else m.norm)(t); t = t[:, -g*g:].float()
                t = t.reshape(len(x), 3, g*g, -1).permute(0, 1, 3, 2).reshape(len(x), -1, g, g) if s.kind == 'genbio' else t.transpose(1, 2).reshape(len(x), -1, g, g)
                out.append(t)
        s.last_dim = y.shape[1]
        if g not in s.checked:
            d = float((out[-1]-y).norm()/y.norm()); s.checked[g] = d; print('tap check', s.model, g, d, flush=True); assert d < 1e-2
        return torch.cat(out, 1)

def extract(enc, a, ds, g):
    out = a.cache/a.model/f'{ds}_g{g}'; done = out/'COMPLETE.json'
    if done.exists(): return out
    out.mkdir(parents=True, exist_ok=True); side = V.DATA[ds][0]; enc.set_grid(g or 16); info = {}; t0 = time.time()
    for part in V.parts(ds):
        d = V.dataset(ds, part); n = len(d)
        if V.COUNTS[ds]: assert n == V.COUNTS[ds][part]
        if a.limit: n = min(n, a.limit); d = torch.utils.data.Subset(d, range(n))
        bs = max(1, a.batch*1369//(g*g)) if g else 8; feat = None; i = 0
        sem = np.lib.format.open_memmap(out/f'{part}.sem.npy', 'w+', np.uint8, (n, side, side))
        for b in torch.utils.data.DataLoader(d, batch_size=min(bs, 64), num_workers=a.workers):
            y = enc(b[0]).cpu().numpy(); assert np.abs(y).max() < 65000; y = y.astype(np.float16)
            if feat is None: feat = np.lib.format.open_memmap(out/f'{part}.feat.npy', 'w+', np.float16, (n,)+y.shape[1:])
            feat[i:i+len(y)] = y; sem[i:i+len(y)] = b[1].numpy().astype(np.uint8); i += len(y)
        assert i == n; feat.flush(); sem.flush(); info[part] = [n]+list(feat.shape[1:]); del feat, sem
        print(a.model, ds, g, part, info[part], f'{time.time()-t0:.0f}s', flush=True)
    done.write_text(json.dumps(dict(protocol=PROTO, parts=info, last_dim=enc.last_dim, layers=enc.layers, limit=a.limit, patch=enc.patch, input_side=enc.side if g else side,
        mean=[float(v) for v in getattr(enc, 'mean', None) or []], checkpoint=str(a.checkpoint), config=str(a.config), code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())))
    return out

class Pool:
    ex = ThreadPoolExecutor(12)
    def __init__(s, d, names, gpu_gb):
        s.last = json.loads((d/'COMPLETE.json').read_text())['last_dim']; s.f = [np.load(d/f'{p}.feat.npy', mmap_mode='r') for p in names]
        s.y = torch.from_numpy(np.concatenate([np.load(d/f'{p}.sem.npy') for p in names])).cuda(); s.start = np.cumsum([0]+[len(x) for x in s.f]); s.n = int(s.start[-1])
        s.D = s.f[0].shape[1]; s.gpu = None
        if sum(x.nbytes for x in s.f) < gpu_gb*2**30: s.gpu = torch.cat([torch.from_numpy(np.array(x)) for x in s.f]).cuda()
    def one(s, i): k = int(np.searchsorted(s.start, i, 'right'))-1; return np.array(s.f[k][i-s.start[k]])
    def put(s, buf, j, i): k = int(np.searchsorted(s.start, i, 'right'))-1; buf[j] = s.f[k][i-s.start[k]]
    def batches(s, order, last_only=False):
        # same samples, order and values as the original; copies go straight into reused pinned buffers
        ix = [order[j:j+V.BS] for j in range(0, len(order), V.BS)]
        if s.gpu is None and not hasattr(s, 'pin'): s.pin = [torch.from_numpy(np.empty((V.BS,)+s.f[0].shape[1:], s.f[0].dtype)).pin_memory() for _ in range(3)]
        q = []
        def ask(n):
            if s.gpu is not None: return None
            t = s.pin[n % 3]; v = t.numpy(); return t, [Pool.ex.submit(s.put, v, j, int(i)) for j, i in enumerate(ix[n])]
        for j, b in enumerate(ix):
            while len(q) < 2 and j+len(q) < len(ix): q.append(ask(j+len(q)))
            r = q.pop(0); t = torch.as_tensor(np.asarray(b)).cuda()
            if r is None: x = s.gpu[t].float()
            else: [f.result() for f in r[1]]; x = r[0][:len(b)].cuda().float()
            yield x, s.y[t].long(); del x

def view(x, layer, last): return x[:, -last:] if layer == 'last' else x

def train(pool, idx, nc, mode, cands, seed):
    from dinov3.eval.bio_segmentation.linear_probe import LinearSegHead, _compute_class_weights
    idx = np.asarray(idx); w = None; H = []
    if mode != 'none': w = _compute_class_weights(pool.y[torch.as_tensor(idx).cuda()].cpu().numpy(), num_classes=nc, ignore_index=255, mode=mode)[0].cuda()
    for layer, lr, wd in cands:
        torch.manual_seed(seed); h = LinearSegHead(pool.last if layer == 'last' else pool.D, nc, .1).cuda().train(); o = torch.optim.AdamW(h.parameters(), lr=lr, weight_decay=wd)
        H.append((layer, h, o, torch.optim.lr_scheduler.CosineAnnealingLR(o, T_max=V.EPOCHS)))
    g = torch.Generator().manual_seed(seed); step = 0; size = tuple(pool.y.shape[1:])
    for _ in range(V.EPOCHS):
        x = None
        for x, y in pool.batches(idx[torch.randperm(len(idx), generator=g).numpy()]):
            step += 1
            for layer, h, o, _c in H:
                torch.cuda.manual_seed(seed*1000003+step); loss = F.cross_entropy(h(view(x, layer, pool.last), out_size=size), y, weight=w, ignore_index=255)
                o.zero_grad(); loss.backward(); o.step(); del loss
            del x
        for h in H: h[3].step()
    return [(layer, h.eval()) for layer, h, _, _ in H]

@torch.inference_mode()
def evaluate(pool, idx, heads, nc, keep=None):
    cm = [torch.zeros(nc*nc, dtype=torch.long, device='cuda') for _ in heads]; size = tuple(pool.y.shape[1:]); per = []
    for x, y in pool.batches(np.asarray(idx)):
        for k, (layer, h) in enumerate(heads):
            p = h(view(x, layer, pool.last), out_size=size).argmax(1); B = len(p); ok = y != 255
            code = (torch.arange(B, device='cuda').view(-1, 1, 1)*nc*nc+y*nc+p)[ok]; c = torch.bincount(code, minlength=B*nc*nc).view(B, -1); cm[k] += c.sum(0)
            if keep: per.append(c.cpu().numpy())
    if keep: np.savez_compressed(keep, cm=np.concatenate(per))
    return [V.scores(c.view(nc, nc)) for c in cm]

def run(a):
    enc = None; torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True; torch.set_num_threads(4)
    layers = ['last'] if a.model == 'cytoself' else ['last', 'even4']; C = [(l,)+c for l in layers for c in CFG]
    for ds in a.datasets:
        nc, mode = V.DATA[ds][3:]; G = grids(a.model, ds)
        rot = [('fold1', 'fold2', 'fold3'), ('fold2', 'fold1', 'fold3'), ('fold3', 'fold2', 'fold1')] if ds == 'pannuke' else [None]
        outs = [a.out/a.model/ds/('-'.join(r) if r else 'official') for r in rot]
        if all((o/'result.json').exists() for o in outs): print('have', ds, flush=True); continue
        dirs = {}
        for g in G:
            p = a.cache/a.model/f'{ds}_g{g}'
            if not (p/'COMPLETE.json').exists() and enc is None: enc = Enc4(a.model, a.checkpoint, a.config)
            dirs[g] = extract(enc, a, ds, g)
        import gc; enc = None; gc.collect(); torch.cuda.empty_cache()
        for r, out in zip(rot, outs):
            if (out/'result.json').exists(): continue
            out.mkdir(parents=True, exist_ok=True); t0 = time.time(); val = {}
            if ds in ('cellpose', 'monuseg', 'conic'): trp, test, how = [p for p in V.parts(ds) if p != 'test'], 'test', '5-fold CV inside official train, refit on all of it'
            else: tr, va, test = r or ('train', 'val', 'test'); trp, how = [tr], 'official validation split'
            for g in G:
                pool = Pool(dirs[g], trp, a.gpu_gb)
                if how.startswith('5'): rows = [[s['mIoU'] for s in evaluate(pool, v, train(pool, t, nc, mode, C, 0), nc)] for t, v in (V.folds(ds, pool.n) if not a.limit else V.folds('cellpose', pool.n))]
                else: vp = Pool(dirs[g], [va], 0); rows = [[s['mIoU'] for s in evaluate(vp, np.arange(vp.n), train(pool, np.arange(pool.n), nc, mode, C, 0), nc)]]; del vp
                val[g] = np.mean(rows, 0); assert np.isfinite(val[g]).all(); print('VAL', a.model, ds, r, g, f'{val[g].max():.4f}', C[int(val[g].argmax())], f'{time.time()-t0:.0f}s', flush=True); del pool; torch.cuda.empty_cache()
            allv = [(g, c, float(val[g][k])) for g in G for k, c in enumerate(C)]; best = allv[int(np.argmax([round(v[2], 6) for v in allv]))]
            sel = dict(protocol=PROTO, model=a.model, dataset=ds, rotation=r, selection=how, criterion='mIoU', candidates=[[g, *c, v] for g, c, v in allv], chosen=dict(grid=best[0], layers=best[1][0], lr=best[1][1], wd=best[1][2], val_mIoU=best[2]))
            (out/'selection.json').write_text(json.dumps(sel, indent=1))
            pool, tp = Pool(dirs[best[0]], trp, a.gpu_gb), Pool(dirs[best[0]], [test], 0); res = []
            for seed in range(5): res += evaluate(tp, np.arange(tp.n), train(pool, np.arange(pool.n), nc, mode, [best[1]], seed), nc, out/f'test_cm_seed{seed}.npz')
            m = [100*x['mDice'] for x in res]; sel.update(test=res, n_train=pool.n, n_test=tp.n, mDice=[float(np.mean(m)), float(np.std(m, ddof=1))], extraction={str(g): json.loads((dirs[g]/'COMPLETE.json').read_text()) for g in G}, seconds=time.time()-t0)
            (out/'result.tmp').write_text(json.dumps(sel, indent=1)); (out/'result.tmp').replace(out/'result.json')
            print('RESULT', a.model, ds, r, sel['chosen'], sel['mDice'], f"{sel['seconds']:.0f}s", flush=True); del pool, tp; torch.cuda.empty_cache()
        if not a.keep: [shutil.rmtree(d) for d in dirs.values()]

if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--model', required=True); p.add_argument('--datasets', nargs='+', default=['monuseg', 'cellpose', 'conic', 'multimodal_cellseg', 'pannuke', 'tissuenet', 'livecell'])
    p.add_argument('--cache', type=Path, required=True); p.add_argument('--out', type=Path, required=True); p.add_argument('--checkpoint'); p.add_argument('--config'); p.add_argument('--batch', type=int, default=4)
    p.add_argument('--workers', type=int, default=4); p.add_argument('--limit', type=int, default=0); p.add_argument('--gpu-gb', type=float, default=10); p.add_argument('--keep', action='store_true'); run(p.parse_args())
