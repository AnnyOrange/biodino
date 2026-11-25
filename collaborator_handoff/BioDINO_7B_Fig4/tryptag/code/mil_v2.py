#!/usr/bin/env python3
"""TrypTag v2: pack features, train M0/M1/M2(/M3) MIL + record-template heads, export predictions.

pack : per-plate npz -> construct-ordered fp16 arrays + index (cells per construct, field id)
train: one configuration; early stopping on Dev only; writes per-construct predictions for all splits
"""
from __future__ import annotations
import argparse, glob, json, math, os, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score


# ---------------------------------------------------------------- pack
def pack(a):
    """Per-plate npz -> construct-ordered fp16 arrays + index. One stream at a time to bound host RAM
    (7B: each stream is ~2.8M cells x 8192 x 2 B = ~46 GB; peak ~2x one stream)."""
    labels = [json.loads(l) for l in open(a.labels)]
    order = {(x['gene'], x['tag']): i for i, x in enumerate(labels)}
    files = sorted(f for f in glob.glob(str(Path(a.features) / '*.npz')) if not f.endswith('.tmp.npz'))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    per = {i: [] for i in range(len(labels))}
    off = 0; plates_done = []; sizes = []
    for f in files:
        keys = np.load(f)['keys']
        sizes.append(len(keys))
        for j, (g, t, field, cell) in enumerate(keys):
            per[order[(g, t)]].append((off + j, field))
        off += len(keys); plates_done.append(Path(f).stem)
    streams = ['pgray', 'pgreen', 'ref'] + (['grid'] if a.grid else [])
    for s_ in streams:
        first = next(np.load(f)[s_] for f, n in zip(files, sizes) if n)
        mm = np.lib.format.open_memmap(out / f'{s_}.npy', mode='w+', dtype=np.float16, shape=(off,) + first.shape[1:])
        o = 0
        for f, n in zip(files, sizes):
            if n:
                mm[o:o + n] = np.load(f)[s_]
            o += n
        mm.flush(); del mm
    idx = np.full((len(labels), 256), -1, np.int64)
    fid = np.full((len(labels), 256), -1, np.int8)
    for i, cells in per.items():
        fields = sorted({f for _, f in cells})
        fmap = {f: k for k, f in enumerate(fields)}
        for k, (row, f) in enumerate(cells[:256]):
            idx[i, k] = row; fid[i, k] = fmap[f]
    np.save(out / 'idx.npy', idx); np.save(out / 'fid.npy', fid)
    json.dump(dict(plates=plates_done, cells=off, constructs_with_cells=int((idx[:, 0] >= 0).sum())),
              open(out / 'pack.json', 'w'))
    print('packed', off, 'cells', int((idx[:, 0] >= 0).sum()), 'constructs')


def pack_v1(a):
    """32-cell screening pack from v1 per-model caches (+ v1-format extraction of missing constructs)."""
    labels = [json.loads(l) for l in open(a.labels)]
    order = {(x['gene'], x['tag']): i for i, x in enumerate(labels)}
    smap = {'pgray': 'bio_mng_gray3', 'ref': 'bio_phase_dna', 'pgreen': 'bio_mng_only'}
    chunks = {s: [] for s in smap}; per = {i: [] for i in range(len(labels))}; off = 0; bad = 0
    for root in a.v1dirs.split(','):
        for f in sorted(glob.glob(str(Path(root) / 'bio_mng_gray3' / '*.npz'))):
            plate = Path(f).name
            ds = {s: np.load(Path(root) / m / plate) for s, m in smap.items()}
            keys = ds['pgray']['keys']
            if any(not np.array_equal(ds[s]['keys'], keys) for s in smap):
                bad += 1; continue
            for s in smap:
                chunks[s].append(ds[s]['features'])
            for j, (g, t, field, cell) in enumerate(keys):
                if (g, t) in order:
                    per[order[(g, t)]].append((off + j, field))
            off += len(keys)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for s in smap:
        np.save(out / f'{s}.npy', np.concatenate(chunks[s]))
    idx = np.full((len(labels), 256), -1, np.int64); fid = np.full((len(labels), 256), -1, np.int8)
    for i, cells in per.items():
        fmap = {f: k for k, f in enumerate(sorted({f for _, f in cells}))}
        for k, (row, f) in enumerate(cells[:256]):
            idx[i, k] = row; fid[i, k] = fmap[f]
    np.save(out / 'idx.npy', idx); np.save(out / 'fid.npy', fid)
    json.dump(dict(cells=off, key_mismatch_plates=bad, constructs_with_cells=int((idx[:, 0] >= 0).sum())),
              open(out / 'pack.json', 'w'))
    print('packed v1', off, 'cells', int((idx[:, 0] >= 0).sum()), 'constructs; key-mismatch plates', bad)


# ---------------------------------------------------------------- model
class MIL(nn.Module):
    def __init__(self, K, T, dp, dr, use_ref, use_attn, d_p=96, d_r=32, drop=0.1):
        super().__init__()
        self.use_ref, self.use_attn = use_ref, use_attn
        linear = not use_attn and not use_ref
        self.pp = nn.Identity() if linear else nn.Sequential(nn.LayerNorm(dp), nn.Linear(dp, d_p if use_ref else 128), nn.GELU())
        if use_ref:
            self.pr = nn.Sequential(nn.LayerNorm(dr), nn.Linear(dr, d_r), nn.GELU())
        D = dp if linear else 128
        self.drop = nn.Dropout(drop)
        if use_attn:
            self.att_v = nn.Linear(D, 64); self.att_u = nn.Linear(D, 64); self.att_w = nn.Linear(64, K)
            self.mix = nn.Linear(2 * D, D)
        self.node_w = nn.Parameter(torch.randn(K, D) * 0.02); self.node_b = nn.Parameter(torch.zeros(K))
        self.tmpl = nn.ModuleDict({k: nn.Linear(D + K, n) for k, n in T.items()})
        self.K = K

    def forward(self, xp, xr, fid):
        # xp [B,N,dp], fid [B,N] (-1 pad). returns node logits [B,K], template logits dict, construct rep
        h = self.pp(xp)
        if self.use_ref:
            h = torch.cat([h, self.pr(xr)], -1)
        h = self.drop(h)
        B, N, D = h.shape
        valid = fid >= 0
        nf = int(fid.max().item()) + 1
        reps, counts = 0, 0
        if self.use_attn:
            a = self.att_w(torch.tanh(self.att_v(h)) * torch.sigmoid(self.att_u(h)))  # [B,N,K]
        for f in range(nf):
            m = (fid == f)                                   # [B,N]
            has = m.any(1).float()                           # [B]
            if has.sum() == 0:
                continue
            mf = m.float().unsqueeze(-1)
            mean = (h * mf).sum(1) / mf.sum(1).clamp_min(1)  # [B,D]
            if self.use_attn:
                al = a.masked_fill(~m.unsqueeze(-1), -1e4).softmax(1)          # [B,N,K]
                att = torch.einsum('bnk,bnd->bkd', al, h)                      # [B,K,D]
                r = self.mix(torch.cat([att, mean.unsqueeze(1).expand_as(att)], -1))
            else:
                r = mean.unsqueeze(1).expand(B, self.K, D)
            reps = reps + r * has.view(B, 1, 1); counts = counts + has
        rep = reps / counts.clamp_min(1).view(B, 1, 1)       # [B,K,D] fields equally weighted
        logits = (rep * self.node_w).sum(-1) + self.node_b
        g = torch.cat([rep.mean(1), logits], -1)
        return logits, {k: hd(g) for k, hd in self.tmpl.items()}


# ---------------------------------------------------------------- helpers
def macro_ap(y, p, nodes_mask):
    aps = []
    for j in np.where(nodes_mask)[0]:
        v = y[:, j] >= 0
        if v.sum() and y[v, j].sum() > 0 and (y[v, j] == 0).sum() > 0:
            aps.append(average_precision_score(y[v, j], p[v, j]))
    return float(np.mean(aps)) if aps else float('nan')


def main_train(a):
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = torch.device('cuda')
    P = Path(a.pack)
    labels = [json.loads(l) for l in open(a.labels)]
    nodes = json.load(open(a.nodes))['nodes']
    K = len(nodes)
    idx = np.load(P / 'idx.npy'); fid = np.load(P / 'fid.npy')
    if a.max_cells < 256:  # label-blind subsample: first cells in hash order per field, round robin
        idx2 = np.full_like(idx, -1); fid2 = np.full_like(fid, -1)
        for i in range(len(idx)):
            v = np.where(idx[i] >= 0)[0]
            if not len(v):
                continue
            order = sorted(v, key=lambda k: (np.sum(fid[i, :k] == fid[i, k]), fid[i, k]))[:a.max_cells]
            idx2[i, :len(order)] = idx[i, order]; fid2[i, :len(order)] = fid[i, order]
        idx, fid = idx2, fid2
    has_cells = idx[:, 0] >= 0
    split = np.array([x['split'] for x in labels])
    genes = np.array([x['gene'] for x in labels])
    Y = np.array([x['y'] for x in labels], np.float32)
    fit_pool = np.where((split == 'fit') & has_cells)[0]
    if a.subset_genes:
        keep = set(json.load(open(a.subset_genes)))
        fit_pool = np.array([i for i in fit_pool if genes[i] in keep])
    train_genes = set(genes[fit_pool])
    gw = {}
    for i in fit_pool:
        gw[genes[i]] = gw.get(genes[i], 0) + 1
    w = np.array([1.0 / gw[genes[i]] for i in fit_pool], np.float32)
    # node trainability: positives and negatives present among training genes
    trainable = np.array([(Y[fit_pool, j] == 1).sum() > 0 and (Y[fit_pool, j] == 0).sum() > 0 for j in range(K)])
    # record templates with >= min_support distinct training genes
    T, tmpl_index = {}, {}
    for lvl in ('rec_lw', 'rec_loc', 'rec_full'):
        sup = {}
        for i in fit_pool:
            sup.setdefault(labels[i][lvl], set()).add(genes[i])
        keep = sorted([r for r, gs in sup.items() if len(gs) >= a.min_support])
        tmpl_index[lvl] = {r: k for k, r in enumerate(keep)}
        T[lvl] = len(keep) + 1  # last = OTHER
    def tclass(lvl, i):
        return tmpl_index[lvl].get(labels[i][lvl], T[lvl] - 1)
    TY = {lvl: np.array([tclass(lvl, i) for i in range(len(labels))]) for lvl in T}

    streams = {}
    def load(name):
        arr = np.load(P / f'{name}.npy', mmap_mode='r')
        if a.feat_on_gpu:  # chunked upload: no full host copy
            t = torch.empty(arr.shape, dtype=torch.float16, device=dev)
            for s0 in range(0, arr.shape[0], 262144):
                t[s0:s0 + 262144] = torch.from_numpy(np.ascontiguousarray(arr[s0:s0 + 262144])).to(dev)
            return t
        return arr  # shared page cache across parallel runs; gathered per batch
    streams['p'] = load(a.protein)
    use_ref = a.model in ('M2',)
    if use_ref:
        streams['r'] = load('ref')
    dp = int(streams['p'].shape[1])
    idx_t = torch.from_numpy(idx); fid_t = torch.from_numpy(fid.astype(np.int64))

    def batch(ids):
        ii = idx_t[ids]; ff = fid_t[ids]
        flat = ii.clamp_min(0).view(-1)
        def gather(src):
            if isinstance(src, torch.Tensor):
                return src[flat.to(src.device)].view(len(ids), -1, dp).float()
            fn = flat.numpy(); order = np.argsort(fn, kind='stable'); out = np.empty((len(fn), dp), np.float16)
            out[order] = src[fn[order]]
            return torch.from_numpy(out).to(dev, non_blocking=True).view(len(ids), -1, dp).float()
        xp = gather(streams['p'])
        xr = gather(streams['r']) if use_ref else None
        # per-cell L2 normalisation of the frozen feature (cls||mean are concatenated -> normalise jointly)
        xp = F.normalize(xp, dim=-1) * math.sqrt(dp) / 8
        if use_ref:
            xr = F.normalize(xr, dim=-1) * math.sqrt(dp) / 8
        return xp, xr, ff.to(dev)

    if a.model == 'M0':
        model = MIL(K, T, dp, dp, False, False, drop=0.0).to(dev)
    else:
        model = MIL(K, T, dp, dp, use_ref, True, drop=a.dropout).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    Yt = torch.from_numpy(Y)
    tw = torch.tensor(trainable)

    def predict(ids):
        model.eval(); outs, touts = [], {k: [] for k in T}
        with torch.no_grad():
            for s in range(0, len(ids), 128):
                b = ids[s:s + 128]
                lg, tl = model(*batch(b))
                outs.append(torch.sigmoid(lg).cpu())
                for k in T:
                    touts[k].append(tl[k].softmax(-1).cpu())
        model.train()
        return torch.cat(outs).numpy(), {k: torch.cat(v).numpy() for k, v in touts.items()}

    dev_ids = np.where((split == 'dev') & has_cells)[0]
    quant = trainable.copy()
    best, best_ep, bad, hist = -1, -1, 0, []
    t0 = time.time()
    for ep in range(a.epochs):
        perm = np.random.permutation(len(fit_pool))
        tot = 0
        for s in range(0, len(perm), a.bs):
            sel = fit_pool[perm[s:s + a.bs]]
            ww = torch.from_numpy(w[perm[s:s + a.bs]]).to(dev)
            lg, tl = model(*batch(sel))
            yb = Yt[sel].to(dev)
            m = (yb >= 0) & tw.to(dev).unsqueeze(0)
            bce = F.binary_cross_entropy_with_logits(lg, yb.clamp_min(0), reduction='none')
            loss = ((bce * m).sum(1) * ww).sum() / (m.sum(1).float() * ww).sum().clamp_min(1) * K / max(1, int(tw.sum()))
            for k in T:
                ce = F.cross_entropy(tl[k], torch.from_numpy(TY[k][sel]).to(dev), reduction='none')
                loss = loss + a.tmpl_weight * (ce * ww).sum() / ww.sum()
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); tot += float(loss)
        pd, td = predict(dev_ids)
        ap = macro_ap(Y[dev_ids], pd, quant)
        tacc = float((td['rec_lw'].argmax(1) == TY['rec_lw'][dev_ids]).mean())
        score = ap + a.sel_tmpl * tacc
        hist.append(dict(ep=ep, loss=tot, dev_macro_ap=ap, dev_lw_top1=tacc, sec=time.time() - t0))
        print(json.dumps(hist[-1]), flush=True)
        if score > best + 1e-4:
            best, best_ep, bad = score, ep, 0
            torch.save(model.state_dict(), Path(a.out) / 'model.pt')
        else:
            bad += 1
            if bad >= a.patience:
                break
    model.load_state_dict(torch.load(Path(a.out) / 'model.pt'))
    all_ids = np.where(has_cells)[0]
    pn, pt = predict(all_ids)
    np.savez_compressed(Path(a.out) / 'pred.npz', ids=all_ids, node_prob=pn.astype(np.float32),
                        **{f't_{k}': pt[k].astype(np.float32) for k in T})
    json.dump(dict(args=vars(a), best_ep=best_ep, best_score=best, hist=hist, trainable=trainable.tolist(),
                   templates={k: list(tmpl_index[k]) for k in T}, n_train_constructs=len(fit_pool),
                   n_train_genes=len(train_genes)), open(Path(a.out) / 'run.json', 'w'))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    q = sub.add_parser('pack')
    q.add_argument('--labels', required=True); q.add_argument('--features', required=True)
    q.add_argument('--out', required=True); q.add_argument('--grid', action='store_true')
    q = sub.add_parser('pack_v1')
    q.add_argument('--labels', required=True); q.add_argument('--v1dirs', required=True); q.add_argument('--out', required=True)
    q = sub.add_parser('train')
    q.add_argument('--pack', required=True); q.add_argument('--labels', required=True)
    q.add_argument('--nodes', required=True); q.add_argument('--out', required=True)
    q.add_argument('--model', choices=['M0', 'M1', 'M2'], default='M2')
    q.add_argument('--protein', default='pgray', choices=['pgray', 'pgreen'])
    q.add_argument('--lr', type=float, default=1e-3); q.add_argument('--wd', type=float, default=1e-2)
    q.add_argument('--dropout', type=float, default=0.1)
    q.add_argument('--epochs', type=int, default=100); q.add_argument('--patience', type=int, default=12)
    q.add_argument('--bs', type=int, default=64); q.add_argument('--seed', type=int, default=0)
    q.add_argument('--max-cells', type=int, default=256)
    q.add_argument('--min-support', type=int, default=3)
    q.add_argument('--tmpl-weight', type=float, default=0.5)
    q.add_argument('--sel-tmpl', type=float, default=0.5)
    q.add_argument('--subset-genes', default='')
    q.add_argument('--feat-on-gpu', action='store_true')
    a = p.parse_args()
    if a.cmd == 'pack':
        pack(a)
    elif a.cmd == 'pack_v1':
        pack_v1(a)
    else:
        Path(a.out).mkdir(parents=True, exist_ok=True)
        main_train(a)
