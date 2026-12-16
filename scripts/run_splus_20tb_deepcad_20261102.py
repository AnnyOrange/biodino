#!/usr/bin/env python3
"""Resume the verified S+ 20TB optimizer checkpoint on deepcad GPUs 1,4,6,7."""

import argparse
import glob
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time


ROOT = Path('/mnt/huawei_deepcad/dinov3')
OUT = Path('/mnt/liyixin22/20tb_splus_deepcad_20261102')
SOURCE = Path('/mnt/huawei_deepcad/biodino_checkpoints/20TB/Splus/continued_main')
PYTHON = '/home/deepcad/anaconda3/envs/dinov3/bin/python'
POOLS = (
    ('1tb', '/mnt/huawei_blm/DATA/webds_micro_100k_by_channel_patched_shuffle/filtered_mixed_train_w*.tar', 326, 0.09),
    ('4tb', '/mnt/huawei_blm/DATA/4TB/wds_patched_shuffle/filtered_mixed_train*.tar', 1251, 0.21),
    ('15tb_r0', '/mnt/huawei_blm/DATA/15TB_from_20TB/filtered_projection_20TB_nested-r0*.tar', 3671, 0.5581),
    ('15tb_r9', '/mnt/huawei_blm/DATA/15TB_from_20TB/filtered_projection_20TB_nested-r9*.tar', 283, 0.1419),
)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def prepare(microbatch, probe):
    if microbatch not in (64, 128, 256):
        raise ValueError('Expected four GPUs and effective batch 1024')
    counts = {name: len(glob.glob(pattern)) for name, pattern, _, _ in POOLS}
    for name, _, expected, _ in POOLS:
        if counts[name] != expected:
            raise ValueError(f'{name} has {counts[name]} tar files, expected {expected}')
    copied = OUT / 'ckpt/3415/checkpoint.pth'
    original = SOURCE / 'ckpt/3415/checkpoint.pth'
    if not copied.is_file() or copied.stat().st_size != original.stat().st_size:
        raise ValueError('Missing or incomplete copied optimizer checkpoint')
    if digest(copied) != digest(original):
        raise ValueError('Copied optimizer checkpoint SHA256 differs from original')
    if digest(OUT / 'source_config.yaml') != digest(SOURCE / 'config.yaml'):
        raise ValueError('Copied training config differs from original')
    init = Path('/mnt/huawei_deepcad/weights/dinov3_vits16plus_pretrain_lvd1689m-4057cbaa.pth')
    if not init.is_file():
        raise FileNotFoundError(init)
    data = 'mixwds_robust:' + '||'.join(f'{weight}={pattern}' for _, pattern, _, weight in POOLS) + '::pct=1,99'
    command = [PYTHON, '-m', 'torch.distributed.run', '--nproc_per_node=4',
               '--master_port=32042', 'dinov3/train/train.py',
               '--config-file', str(OUT / 'source_config.yaml'), '--output-dir', str(OUT),
               '--expected-start-iteration', '3416' if probe else '3417',
               'train.dataset_path=' + data,
               'student.resume_from_teacher_chkpt=' + str(init),
               f'train.batch_size_per_gpu={microbatch}',
               f'optim.gradient_accumulation_steps={256 // microbatch}',
               'checkpointing.max_to_keep=null',
               'evaluation.eval_period_iterations=0']
    if probe:
        command.extend(['train.max_updates=3417', 'checkpointing.period=1'])
    plan = dict(time=time.time(), source_config=str(SOURCE / 'config.yaml'),
                source_config_sha256=digest(SOURCE / 'config.yaml'),
                source_checkpoint=str(original), source_checkpoint_sha256=digest(original),
                pools=counts, gpu_ids=[1, 4, 6, 7], microbatch_per_gpu=microbatch,
                gradient_accumulation_steps=256 // microbatch,
                effective_batch=1024, probe=probe, command=command)
    return command, plan


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--microbatch', type=int, choices=(64, 128, 256), required=True)
    parser.add_argument('--probe', action='store_true')
    args = parser.parse_args()
    command, plan = prepare(args.microbatch, args.probe)
    filename = 'probe_plan.json' if args.probe else 'plan.json'
    (OUT / filename).write_text(json.dumps(plan, indent=2) + '\n')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='1,4,6,7', PYTHONPATH=str(ROOT),
               PYTHONUNBUFFERED='1', OMP_NUM_THREADS='4', MALLOC_ARENA_MAX='4',
               PYTORCH_ALLOC_CONF='expandable_segments:True')
    print(json.dumps(dict(probe=args.probe, microbatch=args.microbatch,
                          effective_batch=1024, pools=plan['pools'])), flush=True)
    raise SystemExit(subprocess.run(command, cwd=ROOT, env=env).returncode)


if __name__ == '__main__':
    main()
