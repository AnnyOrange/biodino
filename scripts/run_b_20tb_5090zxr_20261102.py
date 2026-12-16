#!/usr/bin/env python3
"""Resume the verified 20TB B optimizer checkpoint on 5090-zxr GPUs 4-7."""

import argparse
import glob
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time


ROOT = Path('/mnt/huawei_deepcad/dinov3')
SOURCE = Path('/mnt/huawei_deepcad/biodino_checkpoints/20TB/B/continued_main')
OUT = Path('/mnt/liyixin22/20tb_b_5090zxr_20261102')
PYTHON = '/home/lxy/miniconda3/envs/dinov3/bin/python'
CONFIG_SHA256 = '8922fc719c677c76deb87aca978510d31a6e62efc12c6933e27f4d6c831414a9'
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
    if 256 % microbatch:
        raise ValueError('Four GPUs must maintain effective batch 1024')
    counts = {name: len(glob.glob(pattern)) for name, pattern, _, _ in POOLS}
    for name, _, expected, _ in POOLS:
        if counts[name] != expected:
            raise ValueError(f'{name}: expected {expected} tar files, found {counts[name]}')
    config = OUT / 'source_config.yaml'
    if digest(config) != CONFIG_SHA256 or digest(SOURCE / 'config.yaml') != CONFIG_SHA256:
        raise ValueError('B/3415 configuration SHA256 mismatch')
    original = SOURCE / 'ckpt/3415/checkpoint.pth'
    copied = OUT / 'ckpt/3415/checkpoint.pth'
    if copied.stat().st_size != original.stat().st_size or digest(copied) != digest(original):
        raise ValueError('B/3415 optimizer checkpoint copy mismatch')
    init = Path('/mnt/huawei_deepcad/weights/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth')
    if not init.is_file():
        raise FileNotFoundError(init)
    complete = [int(path.name) for path in (OUT / 'ckpt').iterdir()
                if path.name.isdigit() and (path / 'checkpoint.pth').is_file()]
    latest = max(complete, default=-1)
    if probe and latest != 3415:
        raise ValueError(f'Probe requires only the original 3415 checkpoint, found {latest}')
    if not probe and latest < 3416:
        raise ValueError('Formal training requires the verified 3416 probe checkpoint')
    data = 'mixwds_robust:' + '||'.join(f'{weight}={pattern}' for _, pattern, _, weight in POOLS) + '::pct=1,99'
    command = [PYTHON, '-m', 'torch.distributed.run', '--nproc_per_node=4',
               '--master_port=32044', 'dinov3/train/train.py',
               '--config-file', str(config), '--output-dir', str(OUT),
               '--expected-start-iteration', str(latest + 1),
               'train.dataset_path=' + data,
               'student.resume_from_teacher_chkpt=' + str(init),
               f'train.batch_size_per_gpu={microbatch}',
               f'optim.gradient_accumulation_steps={256 // microbatch}',
               'checkpointing.max_to_keep=null',
               'evaluation.eval_period_iterations=0']
    if probe:
        command.extend(['train.max_updates=3417', 'checkpointing.period=1'])
    return command, dict(time=time.time(), source_config=str(SOURCE / 'config.yaml'),
                         config_sha256=CONFIG_SHA256, source_checkpoint=str(original),
                         checkpoint_sha256=digest(original), pools=counts,
                         gpu_ids=[4, 5, 6, 7], microbatch_per_gpu=microbatch,
                         gradient_accumulation_steps=256 // microbatch,
                         effective_batch=1024, probe=probe, command=command)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--microbatch', type=int, choices=(32, 64, 128, 256), required=True)
    parser.add_argument('--probe', action='store_true')
    args = parser.parse_args()
    command, plan = prepare(args.microbatch, args.probe)
    (OUT / ('probe_plan.json' if args.probe else 'plan.json')).write_text(
        json.dumps(plan, indent=2) + '\n')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='4,5,6,7', PYTHONPATH=str(ROOT),
               PYTHONUNBUFFERED='1', OMP_NUM_THREADS='4', MALLOC_ARENA_MAX='4',
               PYTORCH_ALLOC_CONF='expandable_segments:True')
    print(json.dumps(dict(probe=args.probe, microbatch=args.microbatch,
                          effective_batch=1024, pools=plan['pools'])), flush=True)
    raise SystemExit(subprocess.run(command, cwd=ROOT, env=env).returncode)


if __name__ == '__main__':
    main()
