#!/usr/bin/env python3
"""Backbone-only copies of the remaining S+/B / scale-order test checkpoints, for CTC on suxin (user 2026-11-10:
"测试太慢了，把suxin也用上测试吧").

The FM-ID loaders (dinov3/checkpointer.init_model_from_checkpoint_for_evals via
dinov3/eval/bio_segmentation/model_utils.load_dinov3_backbone) read
  full training checkpoint.pth : key 'model', keep only 'teacher.backbone.*'
  EMA teacher_checkpoint.pth   : key 'teacher', keep only 'backbone.*'
So we keep EXACTLY those tensors under the same key (nothing else is ever read by these evaluations); the backbone the
evaluator builds is bit-identical.  Every output is reloaded and compared tensor-by-tensor (torch.equal, dtype, shape)
with the source before its manifest row is written.
usage: extract_eval_backbones_for_suxin_20261110.py <out_dir> <model=checkpoint=train_config> ...
"""
import hashlib, json, shutil, sys, time
from pathlib import Path

import torch


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(16 << 20), b''):
            h.update(b)
    return h.hexdigest()


def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / 'manifest.json'
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    for arg in sys.argv[2:]:
        model, ckpt, cfg = arg.split('=')
        if model in manifest:
            continue
        ckpt, cfg = Path(ckpt), Path(cfg)
        src = torch.load(ckpt, map_location='cpu', weights_only=False, mmap=True)
        if 'teacher' in src:
            key, prefix = 'teacher', 'backbone.'
        elif 'model' in src:
            key, prefix = 'model', 'teacher.backbone.'
        else:
            raise SystemExit(f'{model}: unknown checkpoint layout {list(src)[:5]}')
        kept = {k: v.clone() for k, v in src[key].items() if k.startswith(prefix)}
        if not kept:
            raise SystemExit(f'{model}: no {prefix}* tensors under {key!r}')
        dst = out / f'{model}.pth'
        tmp = dst.with_suffix('.pth.tmp')
        torch.save({key: kept}, tmp)
        back = torch.load(tmp, map_location='cpu', weights_only=False)[key]
        assert set(back) == set(kept), model
        for k, v in src[key].items():
            if k.startswith(prefix):
                w = back[k]
                assert w.dtype == v.dtype and w.shape == v.shape and torch.equal(w, v), (model, k)
        tmp.rename(dst)
        shutil.copy2(cfg, out / f'{model}.config.yaml')
        manifest[model] = dict(source_checkpoint=str(ckpt), source_sha256=sha(ckpt), source_bytes=ckpt.stat().st_size,
                               source_key=key, kept_prefix=prefix, tensors=len(kept),
                               backbone_file=dst.name, backbone_sha256=sha(dst), backbone_bytes=dst.stat().st_size,
                               train_config=str(cfg), train_config_sha256=sha(cfg),
                               check='every kept tensor torch.equal to the source (dtype, shape, values)', created=time.time())
        manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
        print(model, len(kept), dst.stat().st_size, flush=True)
        del src, kept, back


if __name__ == '__main__':
    main()
