#!/usr/bin/env python3
"""Prepare an isolated eight-GPU H+ resume from the complete 5855 checkpoint."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

from omegaconf import OmegaConf


OLD = Path('/home/xzj/storage/merged/hs6_sbh_20tb_hxw_20261027')
SOURCE = Path('/data/xzj_checkpoint_offload/biodino_hs6_weights/20TB/Hplus/baseline_hxw/training_run')
ROOT = Path('/data/xzj_checkpoint_offload/biodino_hs6_weights/20TB/Hplus/continuation_8gpu_hxw')
OUTPUT = ROOT / 'training_run'
SOURCE_CONFIG_SHA256 = 'f4272b8e48ae0be2bce267cde552cb6f9f9097746f9f0528dc009b06bc8eccf3'
SOURCE_CHECKPOINT_BYTES = 17780596879


def write(path, payload):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(payload, indent=2) + '\n')
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--microbatch', type=int, choices=(16, 32, 64), required=True)
    parser.add_argument('--num-workers', type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    accumulation = 1024 // (8 * args.microbatch)
    source_config = SOURCE / 'config.yaml'
    source_checkpoint = SOURCE / 'ckpt/5855/checkpoint.pth'
    assert hashlib.sha256(source_config.read_bytes()).hexdigest() == SOURCE_CONFIG_SHA256
    assert source_checkpoint.is_file() and source_checkpoint.stat().st_size == SOURCE_CHECKPOINT_BYTES
    assert os.statvfs(ROOT.parent).f_bavail * os.statvfs(ROOT.parent).f_frsize > 120 * 2**30

    ROOT.mkdir(exist_ok=True)
    OUTPUT.mkdir(exist_ok=True)
    checkpoint_dir = OUTPUT / 'ckpt/5855'
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    linked_checkpoint = checkpoint_dir / 'checkpoint.pth'
    if not linked_checkpoint.exists():
        os.link(source_checkpoint, linked_checkpoint)
    assert linked_checkpoint.samefile(source_checkpoint)

    config = OmegaConf.load(source_config)
    config.train.batch_size_per_gpu = args.microbatch
    config.train.num_workers = args.num_workers
    config.optim.gradient_accumulation_steps = accumulation
    config.train.output_dir = str(OUTPUT)
    config_path = ROOT / 'hplus_8gpu.yaml'
    OmegaConf.save(config, config_path)
    assert config.train.batch_size_per_gpu * 8 * config.optim.gradient_accumulation_steps == 1024

    old_plan = json.loads((OLD / 'plan.json').read_text())
    model = next(row.copy() for row in old_plan['models'] if row['name'] == 'hplus')
    model.update(gpus=list(range(8)), microbatch=args.microbatch, accumulation=accumulation,
                 config=str(config_path), output=str(OUTPUT), port=29883)
    plan = {**old_plan, 'models': [model], 'tmp_dir': '/tmp/hs6_hplus8',
            'training_hyperparameters': f'H+ continuation from 5855; eight GPUs, microbatch {args.microbatch}, accumulation {accumulation}, effective batch 1024; real batch {8 * args.microbatch}.',
            'local_loss_caveat': f'Per-rank KoLeo microbatch {args.microbatch} and Sinkhorn real batch {8 * args.microbatch} differ from the earlier H+ run (32 and 128).',
            'storage': 'Isolated output on /data; initial checkpoint is hardlinked to the original complete 5855 checkpoint.',
            'data_loader_workers_per_rank': args.num_workers}
    write(ROOT / 'plan.json', plan)
    write(ROOT / 'PREFLIGHT_PASSED.json',
          dict(time=time.time(), source_checkpoint=str(source_checkpoint),
               source_checkpoint_bytes=SOURCE_CHECKPOINT_BYTES,
               source_config_sha256=SOURCE_CONFIG_SHA256,
               resume_update=5856, gpus=list(range(8)), effective_batch=1024,
               microbatch=args.microbatch, accumulation=accumulation,
               data_loader_workers_per_rank=args.num_workers))
    status_path = ROOT / 'status.json'
    if status_path.exists():
        status = json.loads(status_path.read_text())
        row = status['models']['hplus']
        row.setdefault('reconfigurations', []).append(dict(time=time.time(),
            microbatch=args.microbatch, accumulation=accumulation,
            data_loader_workers_per_rank=args.num_workers,
            prior_failures=row.get('failures', 0)))
        row['failures'] = 0
        write(status_path, status)
    print(json.dumps(dict(plan=str(ROOT / 'plan.json'), config=str(config_path),
                          output=str(OUTPUT), checkpoint=str(linked_checkpoint))))


if __name__ == '__main__':
    main()
