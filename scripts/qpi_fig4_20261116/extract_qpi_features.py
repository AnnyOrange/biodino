#!/usr/bin/env python3
"""Extract frozen QPI features with explicit image identities.

Each invocation handles one encoder and one target dataset. No target labels are
used during feature extraction. The MorphoGenie branch records both its sampled
10-D code (used by the released inference script) and posterior mean.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


ROOT = Path('/home/suxin/usb_device/fig4_ood_20261113')
QPI = ROOT / 'MorphoGenie/QPI/ProcessedDatasets'
OUT = ROOT / 'eval/qpi_fig4_20261116/features'
MODELS = ROOT / 'eval/qpi_fig4_20261116/official_models'
BIO_REPO = Path('/data_2/suxin/runs/lw5_ood_transfer_20261110/cryo_random_repo')
BIO_ASSETS = Path('/data_2/suxin/runs/lw5_ood_transfer_20261110/assets/lw5_79543')


def files_for(task: str) -> list[Path]:
    roots = {'CCy': 'CCy', 'LC': 'LC/Selected',
             'Batches': 'Batches/WithCellTypes', 'TCells': 'T-Cells'}
    base = QPI / roots[task]
    paths = sorted(base.rglob('*.png'))
    if not paths:
        raise FileNotFoundError(f'No PNGs under {base}')
    return paths


def label_for(path: Path, task: str) -> str:
    if task == 'Batches':
        return path.relative_to(QPI / 'Batches/WithCellTypes').parts[1]
    return path.relative_to(QPI / {'CCy': 'CCy', 'LC': 'LC/Selected',
                                    'TCells': 'T-Cells'}[task]).parts[0]


class Images(Dataset):
    def __init__(self, paths, mode):
        self.paths = paths
        self.mode = mode
        self.official_transform = transforms.Compose([
            transforms.Resize((256, 256)), transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as im:
            im = im.convert('RGB')
            return (index, self.official_transform(im) if self.mode == 'morphogenie' else im.copy())


def load_morphogenie(source: str, device: str):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from gan_training.models.dvae import FactorVAE256
    model = FactorVAE256(c_dim=10, nc=3, infodistil_mode=True)
    path = MODELS / source / 'VAE/chkpts/last'
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    state = checkpoint['model_states']['VAE']
    fixed = {}
    for key, value in state.items():
        new = key.replace('decode.', 'decoder.layer.').replace('encode.', 'encoder.layer.')
        if new in fixed:
            raise RuntimeError(f'duplicate key: {new}')
        fixed[new] = value
    model.load_state_dict(fixed, strict=True)
    return model.to(device).eval(), path


def load_biopano(device: str):
    os.environ['DINOV3_CODE_ROOT'] = str(BIO_REPO)
    sys.path.insert(0, str(BIO_REPO))
    from dinov3.eval.bio_frozen_eval.encoder import Dinov3CkptEncoder
    ckpt = BIO_ASSETS / 'teacher_checkpoint.pth'
    configs = sorted(BIO_ASSETS.glob('*.yaml'))
    if len(configs) != 1:
        raise RuntimeError(f'Expected one BioPanorama config, found {configs}')
    encoder = Dinov3CkptEncoder(
        checkpoint=ckpt, train_config=configs[0], device=device,
        n_last_blocks=1, use_avgpool=True, autocast_dtype=torch.bfloat16,
        image_size=224, resize_size=256, channel_policy='auto',
    )
    return encoder, ckpt, configs[0]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--task', choices=['CCy', 'LC', 'Batches', 'TCells'], required=True)
    p.add_argument('--encoder', choices=['BioPanorama', 'CCy', 'LC', 'CPA', 'EMT'], required=True)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--out-dir', type=Path, default=OUT)
    args = p.parse_args()
    torch.manual_seed(1)
    np.random.seed(1)
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    paths = files_for(args.task)
    labels = np.array([label_for(path, args.task) for path in paths])
    rel_paths = np.array([str(path.relative_to(QPI)) for path in paths])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    target = args.out_dir / f'{args.encoder}_to_{args.task}.npz'
    if target.exists():
        print(f'Already exists: {target}', flush=True)
        return
    if args.encoder == 'BioPanorama':
        model, ckpt, config = load_biopano(device)
        mode = 'biopano'
        batch_size = args.batch_size
    else:
        model, ckpt = load_morphogenie(args.encoder, device)
        config = None
        mode = 'morphogenie'
        batch_size = args.batch_size
    loader = DataLoader(Images(paths, mode), batch_size=batch_size,
                        shuffle=False, num_workers=args.workers,
                        pin_memory=True, collate_fn=(lambda batch: ([x[0] for x in batch],
                            [x[1] for x in batch])) if mode == 'biopano' else None)
    batches, means = [], []
    start = time.time()
    for step, batch in enumerate(loader):
        if mode == 'biopano':
            indices, images = batch
            features = model.encode_pil(images)
            means.append(features)
        else:
            indices, tensor = batch
            # The released inference transform adds uniform noise after
            # normalization. We use a fixed seed here and retain the mean too.
            tensor = tensor + torch.rand(tensor.shape) / 128.0
            tensor = tensor.to(device, non_blocking=True)
            with torch.inference_mode():
                sample, mean, _ = model(tensor, encode_only=True)
            batches.append(sample.float().cpu().numpy().astype(np.float32))
            means.append(mean.float().cpu().numpy().astype(np.float32))
        if step % 25 == 0:
            print(f'{args.encoder}->{args.task} {min((step + 1)*batch_size,len(paths))}/{len(paths)} '
                  f'{time.time()-start:.1f}s', flush=True)
    mean_features = np.concatenate(means)
    if len(mean_features) != len(paths):
        raise RuntimeError('Feature count mismatch')
    payload = dict(paths=rel_paths, labels=labels, mean=mean_features)
    if batches:
        payload['sample'] = np.concatenate(batches)
    temp = target.with_suffix('.npz.tmp')
    with temp.open('wb') as f:
        np.savez_compressed(f, **payload)
    os.replace(temp, target)
    sha = hashlib.sha256(target.read_bytes()).hexdigest()
    meta = dict(encoder=args.encoder, task=args.task, count=len(paths),
                feature_shape=list(mean_features.shape), checkpoint=str(ckpt),
                config=str(config) if config else None, output_sha256=sha,
                elapsed_seconds=time.time()-start, transform=('official_256_norm_plus_seeded_noise'
                if mode == 'morphogenie' else 'bio_frozen_eval_256_resize_224_crop'))
    target.with_suffix('.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(json.dumps(meta), flush=True)


if __name__ == '__main__':
    main()
