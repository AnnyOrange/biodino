#!/usr/bin/env python3
"""Extract frozen QPI features for a DINOv3-style backbone (handoff version).

Identical to our extraction of BioPanorama (scripts/qpi_fig4_20261116/
extract_qpi_features.py, function load_biopano + the 'biopano' branch):
  Dinov3CkptEncoder(n_last_blocks=1, use_avgpool=True, autocast bf16,
                    resize 256 -> centre crop 224, ImageNet normalisation,
                    channel_policy='auto'), PIL .convert('RGB') (grey -> RGB),
  final-block CLS concatenated with final-block patch-token mean,
  L2-normalised, stored as float16 under key 'mean'.
For a ViT-7B (embed_dim 4096, 40 blocks) the vector has 8192 dims.

Only paths and the backbone are parameters. The MorphoGenie VAE branch was
removed: the four MorphoGenie baselines are shipped as features in data/.
No target labels are used for extraction (labels are only stored).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qpi_common import (RESERVED, check_identity_against_package, env_path, default_feature_dir,
                        default_new_encoder, files_for, label_for)


class Images(Dataset):
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as im:
            im = im.convert('RGB')
            return index, im.copy()


def sha256_file(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def fp8_guard(config: Path):
    """Refuse to run when student.fp8_enabled is true (after merging the repo defaults,
    exactly as load_dinov3_backbone does). An earlier official-7B evaluation of ours was
    invalidated because the copied training config had fp8 matmuls enabled."""
    from omegaconf import OmegaConf
    from dinov3.configs import get_default_config
    raw = OmegaConf.load(str(config))
    merged = OmegaConf.merge(get_default_config(), raw)
    flags = {
        'config_yaml': OmegaConf.select(raw, 'student.fp8_enabled', default=None),
        'merged_with_defaults': OmegaConf.select(merged, 'student.fp8_enabled', default=None),
    }
    if any(bool(v) for v in flags.values()):
        raise SystemExit(f'Refusing to run: student.fp8_enabled is true ({flags}) in {config}. '
                         'Set student.fp8_enabled: false for evaluation (see README).')
    return dict(fp8=flags, arch=str(OmegaConf.select(merged, 'student.arch', default='')))


def load_backbone(repo: Path, ckpt: Path, config: Path, device: str):
    os.environ['DINOV3_CODE_ROOT'] = str(repo)
    sys.path.insert(0, str(repo))
    guard = fp8_guard(config)
    from dinov3.eval.bio_frozen_eval.encoder import Dinov3CkptEncoder
    encoder = Dinov3CkptEncoder(
        checkpoint=ckpt, train_config=config, device=device,
        n_last_blocks=1, use_avgpool=True, autocast_dtype=torch.bfloat16,
        image_size=224, resize_size=256, channel_policy='auto',
    )
    backbone = getattr(encoder.model, 'backbone', None)
    info = dict(guard)
    if backbone is not None:
        info.update(embed_dim=int(getattr(backbone, 'embed_dim', -1)),
                    n_blocks=int(len(getattr(backbone, 'blocks', []))))
    return encoder, info


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--task', choices=['CCy', 'LC', 'Batches', 'TCells'], required=True)
    p.add_argument('--encoder', default=default_new_encoder(),
                   help='name written into <encoder>_to_<task>.npz (default $QPI_NEW_ENCODER or BioDINO7B)')
    p.add_argument('--qpi-root', type=Path, default=env_path('QPI_DATA_ROOT', None),
                   help='MorphoGenie QPI ProcessedDatasets dir ($QPI_DATA_ROOT)')
    p.add_argument('--repo', type=Path, default=env_path('DINOV3_REPO', None),
                   help='dinov3 repository root ($DINOV3_REPO)')
    p.add_argument('--ckpt', type=Path, default=env_path('QPI_CKPT', None),
                   help='backbone checkpoint: consolidated .pth or DCP dir ($QPI_CKPT)')
    p.add_argument('--config', type=Path, default=env_path('QPI_CONFIG', None),
                   help='backbone config yaml, student.fp8_enabled must be false ($QPI_CONFIG)')
    p.add_argument('--out-dir', type=Path, default=default_feature_dir(),
                   help='feature directory ($QPI_FEATURE_DIR, default <package>/data/features)')
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--skip-ckpt-sha', action='store_true', help='do not hash the checkpoint file')
    args = p.parse_args()
    for name in ('qpi_root', 'repo', 'ckpt', 'config'):
        if getattr(args, name) is None:
            p.error(f'--{name.replace("_", "-")} (or its environment variable) is required')
    if args.encoder in RESERVED:
        p.error(f'encoder name {args.encoder!r} is reserved for the shipped features {sorted(RESERVED)}')

    torch.manual_seed(1)
    np.random.seed(1)
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    paths = files_for(args.qpi_root, args.task)
    labels = np.array([label_for(args.qpi_root, path, args.task) for path in paths])
    rel_paths = np.array([str(path.relative_to(args.qpi_root)) for path in paths])
    check_identity_against_package(args.task, rel_paths, labels)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    target = args.out_dir / f'{args.encoder}_to_{args.task}.npz'
    if target.exists():
        print(f'Already exists: {target}', flush=True)
        return
    model, info = load_backbone(args.repo, args.ckpt, args.config, device)
    loader = DataLoader(Images(paths), batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers, pin_memory=True,
                        collate_fn=lambda batch: ([x[0] for x in batch], [x[1] for x in batch]))
    means = []
    start = time.time()
    for step, (indices, images) in enumerate(loader):
        means.append(model.encode_pil(images))
        if step % 25 == 0:
            print(f'{args.encoder}->{args.task} {min((step + 1) * args.batch_size, len(paths))}/{len(paths)} '
                  f'{time.time() - start:.1f}s', flush=True)
    mean_features = np.concatenate(means)
    if len(mean_features) != len(paths):
        raise RuntimeError('Feature count mismatch')
    if not np.all(np.isfinite(mean_features.astype(np.float32))):
        raise RuntimeError('Non-finite features')
    if 'embed_dim' in info and mean_features.shape[1] != 2 * info['embed_dim']:
        raise RuntimeError(f'Expected CLS+patch-mean = 2*embed_dim, got {mean_features.shape}')
    payload = dict(paths=rel_paths, labels=labels, mean=mean_features)
    temp = target.with_suffix('.npz.tmp')
    with temp.open('wb') as f:
        np.savez_compressed(f, **payload)
    os.replace(temp, target)
    sha = hashlib.sha256(target.read_bytes()).hexdigest()
    meta = dict(encoder=args.encoder, task=args.task, count=len(paths),
                feature_shape=list(mean_features.shape), checkpoint=str(args.ckpt),
                checkpoint_sha256=(None if args.skip_ckpt_sha or not args.ckpt.is_file()
                                   else sha256_file(args.ckpt)),
                config=str(args.config), config_sha256=sha256_file(args.config),
                backbone=info, output_sha256=sha, elapsed_seconds=time.time() - start,
                transform='bio_frozen_eval_256_resize_224_crop',
                readout='Dinov3CkptEncoder n_last_blocks=1 use_avgpool bf16; CLS+patch-mean; L2; fp16',
                device=(torch.cuda.get_device_name(0) if device.startswith('cuda') else 'cpu'),
                torch=torch.__version__, python=platform.python_version())
    target.with_suffix('.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(json.dumps(meta), flush=True)


if __name__ == '__main__':
    main()
