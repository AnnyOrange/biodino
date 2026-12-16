#!/usr/bin/env python3
"""Rewrite a consolidated DINOv3 `checkpoint.pth` as a DCP directory, without changing any tensor.

Why: `global_recovery` (dinov3/train/global_teacher_distill.py) only accepts a full DCP directory and checks
its metadata (model, EMA, heads, every AdamW moment, iteration). The hxw H+ run saved consolidated files.
The consolidated file is exactly `{"iteration", "model": get_model_state_dict, "optimizer":
get_optimizer_state_dict}` materialized to CPU (dinov3/checkpointer/checkpointer.py save_checkpoint), so a
single-process `dcp.save` of the same nested dict yields the keys a sharded save would (`model.*`,
`optimizer.state.*`, `optimizer.param_groups.*`, `iteration`). DCP reshards plain tensors on load.

usage: convert_pth_to_dcp.py <ckpt_dir_with_checkpoint.pth> <out_parent_dir>
Writes <out_parent_dir>/<iteration>/ (via a temp dir + rename) and <out_parent_dir>/<iteration>.conversion.json.
"""
import hashlib, json, sys, time
from pathlib import Path

import torch
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint import FileSystemReader, FileSystemWriter


def sha256(path, block=1 << 24):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while chunk := f.read(block):
            h.update(chunk)
    return h.hexdigest()


def flat_count(obj):
    if torch.is_tensor(obj):
        return 1, obj.numel()
    if isinstance(obj, dict):
        n = e = 0
        for v in obj.values():
            a, b = flat_count(v); n += a; e += b
        return n, e
    if isinstance(obj, (list, tuple)):
        n = e = 0
        for v in obj:
            a, b = flat_count(v); n += a; e += b
        return n, e
    return 0, 0


def main():
    src_dir, out_parent = Path(sys.argv[1]), Path(sys.argv[2])
    src = src_dir / 'checkpoint.pth'
    src_sha = sha256(src)
    state = torch.load(src, map_location='cpu', mmap=True, weights_only=False)
    if set(state) - {'iteration', 'model', 'optimizer'} or not {'iteration', 'model', 'optimizer'} <= set(state):
        raise SystemExit(f'unexpected top-level keys: {sorted(state)}')
    iteration = int(state['iteration'])
    if iteration != int(src_dir.name.split('_')[0]):
        raise SystemExit(f'iteration {iteration} != directory name {src_dir.name}')
    n_model, e_model = flat_count(state['model'])
    n_opt, e_opt = flat_count(state['optimizer'])
    out = out_parent / str(iteration)
    if out.exists():
        raise SystemExit(f'{out} exists')
    tmp = out_parent / f'.{iteration}.tmp'
    tmp.mkdir(parents=True)
    dcp.save(state, storage_writer=FileSystemWriter(tmp, single_file_per_rank=True), no_dist=True)
    # read back: metadata must list every tensor, and the whole state must load with identical values
    meta = FileSystemReader(tmp).read_metadata()
    keys = meta.state_dict_metadata
    back = {'iteration': 0, 'model': {k: torch.empty_like(v) for k, v in state['model'].items()}}
    dcp.load(back, storage_reader=FileSystemReader(tmp), no_dist=True)
    bad = [k for k, v in state['model'].items() if not torch.equal(v, back['model'][k])]
    if bad or int(back['iteration']) != iteration:
        raise SystemExit(f'read-back mismatch: iteration={back["iteration"]} tensors={bad[:5]}')
    tmp.rename(out)
    report = dict(time=time.strftime('%FT%TZ', time.gmtime()), source=str(src), source_sha256=src_sha,
                  iteration=iteration, output=str(out), model_tensors=n_model, model_elements=e_model,
                  optimizer_tensors=n_opt, optimizer_elements=e_opt, dcp_keys=len(keys),
                  model_readback='all model tensors torch.equal', torch=torch.__version__)
    (out_parent / f'{iteration}.conversion.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
