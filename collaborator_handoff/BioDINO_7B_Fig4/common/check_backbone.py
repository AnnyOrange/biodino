#!/usr/bin/env python3
"""Step 0: check that your 7B backbone loads the way all three experiments will load it.

Usage:
  python common/check_backbone.py --repo $DINOV3_REPO --ckpt $MODEL_7B_CKPT --config $MODEL_7B_CONFIG [--gpu 0]
Checks: student.fp8_enabled is false; depth 40, embed_dim 4096, patch 16; a forward pass on a 224x224 and a
256x256 dummy batch returns CLS (4096) and patch tokens; EmbryoNet's intermediate layers (19/29/39 for 40 blocks) are accessible.
"""
import argparse, sys
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--repo', required=True); p.add_argument('--ckpt', required=True); p.add_argument('--config', required=True)
    p.add_argument('--gpu', type=int, default=0)
    a = p.parse_args()
    import yaml
    cfg = yaml.safe_load(open(a.config))
    fp8 = (cfg.get('student') or {}).get('fp8_enabled', False)
    print('student.arch       :', (cfg.get('student') or {}).get('arch'))
    print('student.fp8_enabled:', fp8)
    if fp8:
        sys.exit('FAIL: set student.fp8_enabled: false in the config (fp8 changes the features; an earlier 7B evaluation was void because of this).')
    sys.path.insert(0, str(Path(a.repo)))
    import torch
    from dinov3.eval.bio_segmentation.model_utils import load_dinov3_backbone
    dev = torch.device(f'cuda:{a.gpu}')
    bb = load_dinov3_backbone(a.ckpt, a.config, device=dev, freeze=True).eval()
    depth = len(bb.blocks); dim = bb.embed_dim; patch = getattr(bb, 'patch_size', None)
    print(f'depth={depth} embed_dim={dim} patch_size={patch} param_dtype={next(bb.parameters()).dtype}')
    ok = (depth == 40 and dim == 4096 and patch == 16)
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        for s in (224, 256):
            x = torch.randn(2, 3, s, s, device=dev)
            (patch_t, cls), = bb.get_intermediate_layers(x, n=1, reshape=True, return_class_token=True, norm=True)
            print(f'input {s}: cls {tuple(cls.shape)}, patch {tuple(patch_t.shape)}')
        layers = [depth // 2 - 1, 3 * depth // 4 - 1, depth - 1]      # EmbryoNet rule: 24 -> 11/17/23, 40 -> 19/29/39
        outs = bb.get_intermediate_layers(torch.randn(1, 3, 256, 256, device=dev), n=layers, reshape=False, return_class_token=True)
        print(f'EmbryoNet layers {layers} patch tokens:', [tuple(o[0].shape) for o in outs])
    print(f'GPU memory peak: {torch.cuda.max_memory_allocated(dev) / 2**30:.1f} GiB')
    print('PASS' if ok else 'WARNING: expected depth 40 / embed_dim 4096 / patch 16 — tell us before running the experiments')


if __name__ == '__main__':
    main()
