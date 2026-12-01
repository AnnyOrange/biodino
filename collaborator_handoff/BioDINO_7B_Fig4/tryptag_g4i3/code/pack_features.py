#!/usr/bin/env python3
"""Pack per-shard features (encode_cells.py) into the MIL training layout used by mil.py:
  <pack>/pgreen.npy  protein-stream features [n_cells, D] (fp16)   (name kept for compatibility: --protein pgreen)
  <pack>/ref.npy     reference-stream features [n_cells, D]
  <pack>/idx.npy     [n_constructs, 256] row ids per construct (-1 = padding), construct order = metadata/labels.jsonl
  <pack>/fid.npy     [n_constructs, 256] field index of each cell
Usage: python pack_features.py --features features/ --labels metadata/labels.jsonl --out pack/
"""
import argparse, glob, json
from pathlib import Path
import numpy as np
p = argparse.ArgumentParser(); p.add_argument('--features', required=True); p.add_argument('--labels', required=True); p.add_argument('--out', required=True)
a = p.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
L = [json.loads(l) for l in open(a.labels)]; order = {(x['gene'], x['tag']): i for i, x in enumerate(L)}
files = sorted(f for f in glob.glob(str(Path(a.features) / '*.npz')) if not f.endswith('.tmp.npz'))
sizes = [len(np.load(f)['keys']) for f in files]; N = sum(sizes); D = np.load(files[0])['protein'].shape[1]
mp = np.lib.format.open_memmap(out / 'pgreen.npy', mode='w+', dtype=np.float16, shape=(N, D))
mr = np.lib.format.open_memmap(out / 'ref.npy', mode='w+', dtype=np.float16, shape=(N, D))
per = {i: [] for i in range(len(L))}; off = 0
for f, n in zip(files, sizes):
    d = np.load(f); mp[off:off + n] = d['protein']; mr[off:off + n] = d['reference']
    for j, (g, t, field, cell, k) in enumerate(d['keys']):
        per[order[(g, t)]].append((int(k), off + j, field))
    off += n
mp.flush(); mr.flush()
idx = np.full((len(L), 256), -1, np.int64); fid = np.full((len(L), 256), -1, np.int8)
for i, cells in per.items():
    cells.sort(); fmap = {f: k for k, f in enumerate(sorted({f for _, _, f in cells}))}
    for k, (_, r, f) in enumerate(cells[:256]):
        idx[i, k] = r; fid[i, k] = fmap[f]
np.save(out / 'idx.npy', idx); np.save(out / 'fid.npy', fid)
json.dump(dict(cells=int(N), dim=int(D), constructs_with_cells=int((idx[:, 0] >= 0).sum())), open(out / 'pack.json', 'w'))
print('packed', N, 'cells, dim', D)
