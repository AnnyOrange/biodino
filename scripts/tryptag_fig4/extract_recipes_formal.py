#!/usr/bin/env python3
"""Addendum H screening: per-cell BioPano features for every input recipe (geometry x intensity x normalisation).

Cells: each construct's first manifest field, <=32 cells (hash order of ROI ids, same as round 1).
CPU workers read the 16-bit field once and return raw 440-px crops (uint16 -> int32) + field statistics.
GPU builds every variant from the same raw crop:
  geometry   G1 440->224 | G2 440->256 | G3 440 native padded to 448 | G4 central 256-px native window
  intensity  I1 round-1 8-bit (field pct phase 2-98, mNG field-median..+4500, DNA 2-99.5; quantised to 8 bit)
             I2 float, per-crop per-channel 1-99 percentile (pretraining-faithful)
             I3 float, phase/DNA per-crop 1-99 percentile, mNG absolute window (field median..+4500)
  norm       IMG (ImageNet mean/std) | BIO (BioPano training mean/std)
Protein stream [0,mNG,0]: G x I x N = 24 variants. Reference stream [phase,0,DNA]: G x {I1, I2(=I3)} x N = 16.
Output per plate: <plate>.npz with one fp16 [n,2048] array per variant + keys.
"""
from __future__ import annotations
import argparse, csv, hashlib, io, json, os, sys, time, zipfile
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

REPO = Path('/data/xuzijing/dinov3')
CKPT = Path('/data/xuzijing/checkpoints/20tb/l/cooldown/20tb_distill_lw5/ema/training_79543/teacher_checkpoint.pth')
CFG = Path('/data/xuzijing/result/20tb/l/cooldown/20tb_distill_lw5/source/config.yaml')
HALF = 220
NORMS = {'IMG': ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
         'BIO': ((0.43700109438633017, 0.4152422629198214, 0.4177610059272783),
                 (0.34138578574532263, 0.34111549859535956, 0.3432925245219299))}
GEOMS = ('G1', 'G2', 'G3', 'G4'); INTS = ('I1', 'I2', 'I3')


def stable(x):
    return hashlib.sha256(x.encode()).hexdigest()


class Fields(torch.utils.data.Dataset):
    def __init__(self, tasks):
        self.tasks = tasks; self.zips = {}

    def __len__(self):
        return len(self.tasks)

    def __getitem__(self, i):
        archive, name, key, cap = self.tasks[i]
        z = self.zips.get(archive)
        if z is None:
            for v in self.zips.values():
                v.close()
            self.zips = {archive: zipfile.ZipFile(archive)}; z = self.zips[archive]
        try:
            rois = list(csv.DictReader(io.StringIO(z.read(name[:-4] + '_roisCells.txt').decode()), delimiter='\t'))
            rois = sorted(rois, key=lambda r: stable(name + ':' + r['cell']))[:cap]
            with Image.open(io.BytesIO(z.read(name))) as im:
                pages = []
                for p in range(3):
                    im.seek(p); pages.append(np.asarray(im).astype(np.int32))
            st = []
            sub = [p[::8, ::8] for p in pages]
            ph_lo, ph_hi = np.percentile(sub[0], (2, 98)); mg_lo = float(np.median(sub[1])); dn_lo, dn_hi = np.percentile(sub[2], (2, 99.5))
            fill = [float(ph_lo), mg_lo, float(dn_lo)]                    # round-1 padding values
            h, w = pages[0].shape
            crops = np.empty((len(rois), 3, 2 * HALF, 2 * HALF), np.int32); cells = []
            for j, r in enumerate(rois):
                x = int(round(float(r['xCentre']))); y = int(round(float(r['yCentre'])))
                x0, y0 = x - HALF, y - HALF
                for c in range(3):
                    out = np.full((2 * HALF, 2 * HALF), fill[c], np.int32)
                    sx0, sx1, sy0, sy1 = max(0, x0), min(w, x0 + 2 * HALF), max(0, y0), min(h, y0 + 2 * HALF)
                    if sx1 > sx0 and sy1 > sy0:
                        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = pages[c][sy0:sy1, sx0:sx1]
                    crops[j, c] = out
                cells.append(str(r['cell']))
            stats = np.array([ph_lo, ph_hi, mg_lo, dn_lo, dn_hi], np.float32)
            return key, name, crops, cells, stats, ''
        except Exception as exc:
            return key, name, np.zeros((0, 3, 2 * HALF, 2 * HALF), np.int32), [], np.zeros(5, np.float32), repr(exc)


def collate(b):
    return b[0]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--manifest', required=True); p.add_argument('--out', required=True)
    p.add_argument('--shard', type=int, required=True); p.add_argument('--nshards', type=int, required=True)
    p.add_argument('--workers', type=int, default=6); p.add_argument('--limit-plates', type=int, default=0)
    p.add_argument('--formal', action='store_true', help='<=8 fields, ceil(256/n_fields) cells per field (round-1 formal rule)')
    p.add_argument('--only', default='', help='comma list of variant names to compute (default: all 40)')
    a = p.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in open(a.manifest)]
    by = {}
    for r in rows:
        by.setdefault(r['plate'], []).append(r)
    plates = [pl for i, pl in enumerate(sorted(by)) if i % a.nshards == a.shard]
    if a.limit_plates:
        plates = plates[:a.limit_plates]
    sys.path.insert(0, str(REPO))
    from dinov3.eval.bio_segmentation.model_utils import load_dinov3_backbone
    from dinov3.eval.bio_frozen_eval.encoder import maybe_init_dist_for_dcp
    dev = torch.device('cuda'); maybe_init_dist_for_dcp(CKPT)
    bb = load_dinov3_backbone(str(CKPT), str(CFG), device=dev, freeze=True).eval()
    norms = {k: (torch.tensor(m, device=dev).view(1, 3, 1, 1), torch.tensor(s, device=dev).view(1, 3, 1, 1)) for k, (m, s) in NORMS.items()}

    @torch.inference_mode()
    def enc(x):
        outs = []
        bs = 48 if x.shape[-1] > 300 else 192
        for i in range(0, len(x), bs):
            with torch.autocast('cuda', dtype=torch.bfloat16):
                (patch, cls), = bb.get_intermediate_layers(x[i:i + bs], n=1, reshape=True, return_class_token=True, norm=True)
            outs.append(torch.cat([cls.float(), patch.float().mean((2, 3))], 1).half())
        return torch.cat(outs).cpu().numpy()

    def pct(x, lo, hi):  # per-sample per-channel percentile rescale, x [n,c,h,w] float
        n, c = x.shape[:2]; flat = x.reshape(n, c, -1)
        stride = 8 if x.shape[-1] > 300 else 4                       # torch.quantile input-size limit
        q = torch.quantile(flat[:, :, ::stride], torch.tensor([lo, hi], device=x.device), dim=2)   # [2,n,c]
        l, h = q[0][..., None, None], q[1][..., None, None]
        return ((x - l) / (h - l).clamp_min(1e-6)).clamp(0, 1)

    def geometry(img, g):   # img [n,c,440,440] in [0,1]
        if g == 'G1':
            return F.interpolate(img, size=(224, 224), mode='bilinear', align_corners=False, antialias=True)
        if g == 'G2':
            return F.interpolate(img, size=(256, 256), mode='bilinear', align_corners=False, antialias=True)
        if g == 'G3':
            return F.pad(img, (4, 4, 4, 4), mode='replicate')
        return img[:, :, HALF - 128:HALF + 128, HALF - 128:HALF + 128]

    wanted = set(a.only.split(',')) if a.only else None

    def want(name):
        return wanted is None or name in wanted

    def build(raw, stats):
        """raw [n,3,440,440] float (16-bit counts); stats [n,5]. Returns dict variant -> features."""
        ph, mg, dn = raw[:, 0:1], raw[:, 1:2], raw[:, 2:3]
        s = stats[:, :, None, None]
        q8 = lambda t: torch.floor(t * 255) / 255                     # round 1 used uint8 truncation
        i1_ph = q8(((ph - s[:, 0:1]) / (s[:, 1:2] - s[:, 0:1]).clamp_min(1)).clamp(0, 1))
        i1_mg = q8(((mg - s[:, 2:3]) / 4500.0).clamp(0, 1))
        i1_dn = q8(((dn - s[:, 3:4]) / (s[:, 4:5] - s[:, 3:4]).clamp_min(1)).clamp(0, 1))
        abs_mg = ((mg - s[:, 2:3]) / 4500.0).clamp(0, 1)
        feats = {}
        for g in GEOMS:
            if wanted is not None and not any(w.split('_')[1] == g for w in wanted):
                continue
            # percentile variants are computed on the geometry's own source window (pre-resize)
            src = raw if g != 'G4' else raw[:, :, HALF - 128:HALF + 128, HALF - 128:HALF + 128]
            p2 = pct(src, 0.01, 0.99)
            if g == 'G4':
                p2 = F.pad(p2, (HALF - 128,) * 4)            # place back so geometry() can slice uniformly
            chans = {'I1': (i1_ph, i1_mg, i1_dn), 'I2': (p2[:, 0:1], p2[:, 1:2], p2[:, 2:3]), 'I3': (p2[:, 0:1], abs_mg, p2[:, 2:3])}
            for it, (cph, cmg, cdn) in chans.items():
                z = torch.zeros_like(cmg)
                prot = geometry(torch.cat([z, cmg, z], 1), g)
                ref = geometry(torch.cat([cph, z, cdn], 1), g) if it in ('I1', 'I2') else None
                for nk, (m, sd) in norms.items():
                    if want(f'P_{g}_{it}_{nk}'):
                        feats[f'P_{g}_{it}_{nk}'] = enc((prot - m) / sd)
                    if ref is not None and want(f'R_{g}_{it}_{nk}'):
                        feats[f'R_{g}_{it}_{nk}'] = enc((ref - m) / sd)
        return feats

    print(f'shard {a.shard}/{a.nshards} plates {len(plates)}', flush=True)
    for pi, plate in enumerate(plates):
        target = out / f'{plate}.npz'
        if target.exists():
            continue
        t0 = time.time()
        if a.formal:
            tasks = [(r['archive'], f, (r['gene'], r['tag']), -(-256 // len(r['fields'][:8]))) for r in by[plate] for f in r['fields'][:8]]
        else:
            tasks = [(r['archive'], r['fields'][0], (r['gene'], r['tag']), 32) for r in by[plate]]
        dl = torch.utils.data.DataLoader(Fields(tasks), batch_size=1, num_workers=a.workers, collate_fn=collate, prefetch_factor=2)
        keys, parts, errors = [], {}, []
        buf, bst = [], []

        def flush():
            if not buf:
                return
            raw = torch.from_numpy(np.concatenate(buf)).to(dev).float()
            st = torch.from_numpy(np.concatenate(bst)).to(dev)
            for k, v in build(raw, st).items():
                parts.setdefault(k, []).append(v)
            buf.clear(); bst.clear()

        for key, name, crops, cells, stats, err in dl:
            if err:
                errors.append([key[0], key[1], name, err]); continue
            if not len(crops):
                continue
            buf.append(crops); bst.append(np.repeat(stats[None], len(crops), 0))
            keys.extend([(key[0], key[1], name, c) for c in cells])
            if sum(len(b) for b in buf) >= 128:
                flush()
        flush()
        tmp = out / f'{plate}.{os.getpid()}.tmp.npz'
        np.savez(tmp, keys=np.array(keys, dtype=str).reshape(-1, 4), errors=np.array(errors, dtype=str),
                 **{k: np.concatenate(v) for k, v in parts.items()})
        os.replace(tmp, target)
        print(f'{pi + 1}/{len(plates)} {plate} cells={len(keys)} errors={len(errors)} variants={len(parts)} sec={time.time() - t0:.0f}', flush=True)
    (out / f'DONE_shard{a.shard}').write_text('ok\n')


if __name__ == '__main__':
    main()
