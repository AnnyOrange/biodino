#!/usr/bin/env python3
"""Frozen BioPano per-cell features for TrypTag v2 (all constructs, <=8 fields, <=256 cells).

CPU DataLoader workers decode fields -> uint8 crops (phase, mNG, DNA; 440 px, same
contrast rule as v1).  GPU resizes the full crop to 224 (no centre crop, so the
flagellum/periphery is kept) and encodes three streams with ImageNet normalisation:
  pgray : mNG copied to RGB            -> cls||meanpatch (2048) + 4x4 patch grid (16x1024)
  pgreen: [0, mNG, 0]                   -> cls||meanpatch (2048)
  ref   : [phase, 0, DNA]               -> cls||meanpatch (2048)
Output: one npz per plate (atomic), fp16.
"""
from __future__ import annotations
import argparse, csv, hashlib, io, json, math, os, sys, time, zipfile
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

# Backbone paths come from the command line (--repo/--ckpt/--config); see README.
HALF = 220
MAX_CELLS = 256
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def stable(x):
    return hashlib.sha256(x.encode()).hexdigest()


def contrast(a, lo, hi):
    return (np.clip((a.astype(np.float32) - lo) / max(hi - lo, 1), 0, 1) * 255).astype(np.uint8)


def crop(a, x, y, fill):
    h, w = a.shape
    x0, y0, x1, y1 = x - HALF, y - HALF, x + HALF, y + HALF
    out = np.full((2 * HALF, 2 * HALF), fill, dtype=np.float32)
    sx0, sx1, sy0, sy1 = max(0, x0), min(w, x1), max(0, y0), min(h, y1)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = a[sy0:sy1, sx0:sx1]
    return out


class Fields(torch.utils.data.Dataset):
    def __init__(self, tasks):
        self.tasks = tasks
        self.zips = {}

    def __len__(self):
        return len(self.tasks)

    def __getitem__(self, i):
        archive, name, cap, key = self.tasks[i]
        z = self.zips.get(archive)
        if z is None:
            if len(self.zips) > 4:
                for v in self.zips.values():
                    v.close()
                self.zips.clear()
            z = self.zips[archive] = zipfile.ZipFile(archive)
        try:
            rois = list(csv.DictReader(io.StringIO(z.read(name[:-4] + '_roisCells.txt').decode()), delimiter='\t'))
            rois = sorted(rois, key=lambda r: stable(name + ':' + r['cell']))[:cap]
            if not rois:
                return key, name, np.zeros((0, 3, 2 * HALF, 2 * HALF), np.uint8), [], ''
            with Image.open(io.BytesIO(z.read(name))) as im:
                pages = []
                for p in range(3):
                    im.seek(p); pages.append(np.asarray(im).astype(np.float32))
            phase, mng, dna = pages
            phs, mgs, dns = phase[::8, ::8], mng[::8, ::8], dna[::8, ::8]
            ph_lo, ph_hi = np.percentile(phs, (2, 98))
            mg_lo = float(np.median(mgs)); mg_hi = mg_lo + 4500.0
            dn_lo, dn_hi = np.percentile(dns, (2, 99.5))
            out = np.empty((len(rois), 3, 2 * HALF, 2 * HALF), np.uint8)
            cells = []
            for j, r in enumerate(rois):
                x = int(round(float(r['xCentre']))); y = int(round(float(r['yCentre'])))
                out[j, 0] = contrast(crop(phase, x, y, ph_lo), ph_lo, ph_hi)
                out[j, 1] = contrast(crop(mng, x, y, mg_lo), mg_lo, mg_hi)
                out[j, 2] = contrast(crop(dna, x, y, dn_lo), dn_lo, dn_hi)
                cells.append(str(r['cell']))
            return key, name, out, cells, ''
        except Exception as exc:  # recorded, never silently dropped
            return key, name, np.zeros((0, 3, 2 * HALF, 2 * HALF), np.uint8), [], repr(exc)


def collate(b):
    return b[0]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--gpu', type=int, required=True)
    p.add_argument('--shard', type=int, required=True)
    p.add_argument('--nshards', type=int, required=True)
    p.add_argument('--workers', type=int, default=16)
    p.add_argument('--batch', type=int, default=128)
    p.add_argument('--repo', type=Path, required=True, help='dinov3 repository root (importable as dinov3)')
    p.add_argument('--ckpt', type=Path, required=True, help='backbone checkpoint (teacher_checkpoint.pth or equivalent)')
    p.add_argument('--config', type=Path, required=True, help='training/eval config yaml of the backbone (fp8 MUST be disabled)')
    p.add_argument('--archives-dir', type=Path, default=None, help='directory holding <plate>_processed.zip (overrides manifest paths)')
    p.add_argument('--grid', action='store_true', help='also store a 4x4 patch grid of the protein stream (not used by the primary result)')
    a = p.parse_args()
    REPO, CKPT, CFG = a.repo, a.ckpt, a.config
    a.out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in a.manifest.open()]
    if a.archives_dir is not None:
        for r in rows:
            r['archive'] = str(a.archives_dir / Path(r['archive']).name)
    by_plate = {}
    for r in rows:
        by_plate.setdefault(r['plate'], []).append(r)
    plates = [pl for i, pl in enumerate(sorted(by_plate)) if i % a.nshards == a.shard]
    sys.path.insert(0, str(REPO))
    from dinov3.eval.bio_segmentation.model_utils import load_dinov3_backbone
    if not CKPT.exists() or not CFG.exists():
        raise FileNotFoundError((CKPT, CFG))
    import yaml
    _cfg = yaml.safe_load(open(CFG))
    _fp8 = (_cfg.get('student', {}) or {}).get('fp8_enabled', False)
    if _fp8:
        raise SystemExit('Refusing to run: student.fp8_enabled is true in the config. Set it to false for evaluation (see README).')
    dev = torch.device(f'cuda:{a.gpu}')
    torch.cuda.set_device(dev)
    from dinov3.eval.bio_frozen_eval.encoder import maybe_init_dist_for_dcp
    maybe_init_dist_for_dcp(CKPT)
    bb = load_dinov3_backbone(str(CKPT), str(CFG), device=dev, freeze=True).eval()
    mean, std = MEAN.to(dev), STD.to(dev)

    @torch.inference_mode()
    def enc(x, grid):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            (patch, cls), = bb.get_intermediate_layers(x, n=1, reshape=True, return_class_token=True, norm=True)
        patch = patch.float(); cls = cls.float()
        g = torch.cat([cls, patch.mean((2, 3))], 1)
        gr = F.adaptive_avg_pool2d(patch, 4).flatten(2).transpose(1, 2) if grid else None
        return g, gr

    print(f'shard {a.shard}/{a.nshards} gpu {a.gpu} plates {len(plates)}', flush=True)
    for pi, plate in enumerate(plates):
        target = a.out / f'{plate}.npz'
        if target.exists():
            continue
        t0 = time.time()
        tasks = []
        for r in by_plate[plate]:
            nf = len(r['fields']); cap = math.ceil(MAX_CELLS / nf)
            for f in r['fields']:
                tasks.append((r['archive'], f, cap, (r['gene'], r['tag'])))
        with zipfile.ZipFile(by_plate[plate][0]['archive']) as zz:
            offs = {n: zz.getinfo(n).header_offset for _, n, _, _ in tasks}
        tasks.sort(key=lambda t: offs[t[1]])   # sequential reads within the archive
        dl = torch.utils.data.DataLoader(Fields(tasks), batch_size=1, num_workers=a.workers,
                                         collate_fn=collate, prefetch_factor=4, persistent_workers=False)
        keys, G, Gg, R, GRID, errors = [], [], [], [], [], []
        buf, bkeys = [], []

        def flush():
            if not buf:
                return
            x = torch.from_numpy(np.concatenate(buf)).to(dev, non_blocking=True).float().div_(255)
            x = F.interpolate(x, size=(224, 224), mode='bilinear', align_corners=False, antialias=True)
            ph, mg, dn = x[:, 0:1], x[:, 1:2], x[:, 2:3]
            z = torch.zeros_like(mg)
            for i in range(0, len(x), a.batch):
                s = slice(i, i + a.batch)
                g1, gr = enc((torch.cat([mg[s]] * 3, 1) - mean) / std, a.grid)
                g2, _ = enc((torch.cat([z[s], mg[s], z[s]], 1) - mean) / std, False)
                g3, _ = enc((torch.cat([ph[s], z[s], dn[s]], 1) - mean) / std, False)
                G.append(g1.half().cpu().numpy()); Gg.append(g2.half().cpu().numpy())
                R.append(g3.half().cpu().numpy())
                if a.grid:
                    GRID.append(gr.half().cpu().numpy())
            keys.extend(bkeys); buf.clear(); bkeys.clear()

        n = 0
        for key, name, arr, cells, err in dl:
            if err:
                errors.append([key[0], key[1], name, err]); print('FIELD_ERROR', plate, name, err, flush=True)
            if len(arr):
                buf.append(arr); bkeys.extend([(key[0], key[1], name, c) for c in cells]); n += len(arr)
                if n >= 512:
                    flush(); n = 0
        flush()
        tmp = target.with_suffix('.tmp.npz')
        np.savez(tmp, pgray=np.concatenate(G) if G else np.zeros((0, 2048), np.float16),
                 pgreen=np.concatenate(Gg) if Gg else np.zeros((0, 2048), np.float16),
                 ref=np.concatenate(R) if R else np.zeros((0, 2048), np.float16),
                 grid=np.concatenate(GRID) if GRID else np.zeros((0, 16, 1), np.float16),
                 keys=np.array(keys, dtype=str).reshape(-1, 4), errors=np.array(errors, dtype=str))
        os.replace(tmp, target)
        print(f'{pi + 1}/{len(plates)} {plate} cells={len(keys)} errors={len(errors)} sec={time.time() - t0:.1f}', flush=True)
    (a.out / f'DONE_shard{a.shard}').write_text('ok\n')


if __name__ == '__main__':
    main()
