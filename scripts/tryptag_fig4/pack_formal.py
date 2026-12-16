#!/usr/bin/env python3
"""Formal (<=256 cells) pack for the selected recipe: pgreen.npy / ref.npy / idx / fid like mil_v2.pack."""
import glob, json, sys
from pathlib import Path
import numpy as np
P, R, out = sys.argv[1], sys.argv[2], Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
L = [json.loads(l) for l in open('labels_v2.jsonl')]; order = {(x['gene'], x['tag']): i for i, x in enumerate(L)}
files = sorted(f for f in glob.glob('recipes_formal/*.npz') if '.tmp.' not in f)
sizes = [len(np.load(f)['keys']) for f in files]; N = sum(sizes)
mp = np.lib.format.open_memmap(out / 'pgreen.npy', mode='w+', dtype=np.float16, shape=(N, 2048))
mr = np.lib.format.open_memmap(out / 'ref.npy', mode='w+', dtype=np.float16, shape=(N, 2048))
per = {i: [] for i in range(len(L))}; off = 0
for f, n in zip(files, sizes):
    d = np.load(f); mp[off:off + n] = d[P]; mr[off:off + n] = d[R]
    for j, (g, t, field, cell) in enumerate(d['keys']):
        per[order[(g, t)]].append((off + j, field))
    off += n
mp.flush(); mr.flush()
idx = np.full((len(L), 256), -1, np.int64); fid = np.full((len(L), 256), -1, np.int8)
for i, cells in per.items():
    fmap = {f: k for k, f in enumerate(sorted({f for _, f in cells}))}
    for k, (r, f) in enumerate(cells[:256]):
        idx[i, k] = r; fid[i, k] = fmap[f]
np.save(out / 'idx.npy', idx); np.save(out / 'fid.npy', fid)
json.dump(dict(cells=N, protein=P, reference=R, constructs_with_cells=int((idx[:, 0] >= 0).sum())), open(out / 'pack.json', 'w'))
print('formal pack', N, P, R)
