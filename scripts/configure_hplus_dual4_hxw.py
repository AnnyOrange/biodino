#!/usr/bin/env python3
"""Split the HXW H+ campaign into a resumed seed0 and a fresh seed1."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import time

from omegaconf import OmegaConf


ROOT = Path('/data/xzj_checkpoint_offload/biodino_hs6_weights/20TB/Hplus/continuation_8gpu_hxw')
SEED1 = ROOT.parent / 'seed1_4gpu_hxw'
WEIGHTS = Path('/data/weights/dinov3_vith16plus_pretrain_lvd1689m-7c1da9a5.pth')
CHECKPOINT = ROOT / 'training_run/ckpt/13663/checkpoint.pth'


def write_json(path, payload):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(payload, indent=2) + '\n')
    os.replace(temporary, path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    assert CHECKPOINT.is_file() and CHECKPOINT.stat().st_size == 17780597007
    assert WEIGHTS.is_file() and WEIGHTS.stat().st_size > 3_000_000_000
    assert not SEED1.exists(), f'Fresh seed1 directory already exists: {SEED1}'
    old_plan = ROOT / 'plan.json'
    old_config = ROOT / 'hplus_8gpu.yaml'
    plan = json.loads(old_plan.read_text())
    assert len(plan['models']) == 1 and plan['models'][0]['name'] == 'hplus'
    assert plan['models'][0]['gpus'] == list(range(8))

    shutil.copy2(old_plan, ROOT / 'plan_before_dual4.json')
    training_config = ROOT / 'training_run/config.yaml'
    if training_config.is_file():
        shutil.copy2(training_config, ROOT / 'training_run/config_before_dual4.yaml')

    SEED1.mkdir()
    (SEED1 / 'training_run').mkdir()
    configs = []
    for seed, output, config_path in (
        (0, ROOT / 'training_run', ROOT / 'hplus_seed0_4gpu.yaml'),
        (1, SEED1 / 'training_run', SEED1 / 'hplus_seed1_4gpu.yaml'),
    ):
        config = OmegaConf.load(old_config)
        config.train.batch_size_per_gpu = 64
        config.train.seed = seed
        config.train.output_dir = str(output)
        config.optim.gradient_accumulation_steps = 4
        assert config.train.batch_size_per_gpu * 4 * config.optim.gradient_accumulation_steps == 1024
        OmegaConf.save(config, config_path)
        configs.append(config_path)

    base = plan['models'][0]
    seed0 = {**base, 'seed': 0, 'gpus': [0, 1, 2, 3],
             'microbatch': 64, 'accumulation': 4, 'real_batch': 256,
             'config': str(configs[0])}
    seed1 = {**base, 'name': 'hplus_seed1', 'seed': 1, 'gpus': [4, 5, 6, 7],
             'microbatch': 64, 'accumulation': 4, 'real_batch': 256,
             'config': str(configs[1]), 'output': str(SEED1 / 'training_run'),
             'port': 29884}
    plan['models'] = [seed0, seed1]
    plan['training_hyperparameters'] = (
        'Two independent H+ seeds on four GPUs each; microbatch 64, '
        'gradient accumulation 4, effective batch 1024. Seed0 resumes the '
        'complete 13663 checkpoint after earlier 4/8-GPU training; seed1 '
        'starts from the same pretrained H+ initialization at update 0.'
    )
    plan['local_loss_caveat'] = (
        'Seed0 used different rank-local KoLeo/Sinkhorn group sizes before '
        'this transition; it is not a full-run identical-distribution repeat of seed1.'
    )
    write_json(old_plan, plan)
    status_path = ROOT / 'status.json'
    status = json.loads(status_path.read_text())
    status['models']['hplus']['failures'] = 0
    write_json(status_path, status)
    write_json(ROOT / 'DUAL4_TRANSITION.json', {
        'time': time.time(), 'seed0_resume_checkpoint': str(CHECKPOINT),
        'seed0_previous_config_sha256': digest(old_config),
        'seed0_new_config_sha256': digest(configs[0]),
        'seed1_config_sha256': digest(configs[1]),
        'seed1_pretrained_weights': str(WEIGHTS),
        'seed0_gpus': seed0['gpus'], 'seed1_gpus': seed1['gpus'],
        'effective_global_batch': 1024,
        'caveat': plan['local_loss_caveat'],
    })
    print(json.dumps({'plan': str(old_plan), 'seed0': str(configs[0]),
                      'seed1': str(configs[1])}))


if __name__ == '__main__':
    main()
