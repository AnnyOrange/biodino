#!/usr/bin/env python3
"""Four H+ CLS global-recovery arms forked from one full H+ state (user plan 2026-11-09, hxw, 4 GPUs per arm).

Base = the exact resolved config of the hxw H+ continuation (training_run/config.yaml, SHA 6b9b4dca...).
Only these fields change:
  external_distill  global_recovery, CLS readout (dinov3/train/global_teacher_distill.py), per-arm teachers
  batch layout      4 GPUs x microbatch x accumulation = global batch 1024 (8-GPU run: 8 x 64 x 2)
  checkpointing     full DCP state + EMA export every 1024 updates from the fork, keep ALL (max_to_keep null)
  train.max_updates fork + 2048 + 1 (exclusive bound) -> saves at fork+1024 and fork+2048
usage: make_arm_configs.py <workdir> <fork_iteration> <microbatch> <loss_weight> [--smoke ARM N]
"""
import argparse, copy, json
from pathlib import Path

from omegaconf import OmegaConf

BASE = Path('/data/xzj_checkpoint_offload/biodino_hs6_weights/20TB/Hplus/continuation_8gpu_hxw/training_run/config.yaml')
ARMS = {  # name -> (teachers, gpus); user 2026-11-10: 4 GPUs per arm, two arms at a time (A+C first, then B+D)
    'A_cls_official_hplus': (['official_hplus'], '0,1,2,3'),
    'C_cls_official_hplus_hoptimus0': (['official_hplus', 'hoptimus0'], '4,5,6,7'),
    # user 2026-11-10: B and D replaced (the old B/D configs stay on disk, never launched):
    'B_cooldown_only': ([], '0,1,2,3'),                              # pure LR cooldown, no distillation
    # user 2026-11-11: D runs alone on all 8 hxw GPUs (B moved to 5090-zxr); 8 x 32 x 4 = 1024, 256 per micro-step
    'D_lw5_cooldown_official_hplus': (['official_hplus'], '0,1,2,3,4,5,6,7'),  # exact 20TB L lw5 recipe, H+ teacher
}
MICROBATCH_OVERRIDE = {'D_lw5_cooldown_official_hplus': 32}
# Recipe per arm.  'global_cls' = global_recovery CLS readout (A, C);  'none' = no external objective (B);
# 'lw5' = the 20TB L lw5 79543 recipe (outputs/01_training_runs/cooldown_20261013/20tb_distill_cooldown_len4880_
# dv3only_lw5/config.yaml): external_distill spatial_recovery, cls 1 + patch 1 (64 patches), loss_weight 5,
# ridge .1, momentum .995, warmup 32, solve_every 8, frozen official teacher at the global-crop size (256).
RECIPE = {'A_cls_official_hplus': 'global_cls', 'C_cls_official_hplus_hoptimus0': 'global_cls',
          'B_cooldown_only': 'none', 'D_lw5_cooldown_official_hplus': 'lw5'}
COOLDOWN = {'B_cooldown_only', 'D_lw5_cooldown_official_hplus'}
OFFICIAL_HPLUS = '/data/weights/dinov3_vith16plus_pretrain_lvd1689m-7c1da9a5.pth'
# The 8-GPU H+ run had 8 x 64 = 512 images per micro-step (the Sinkhorn/KoLeo batch); 4 GPUs give 4 x microbatch.
GLOBAL_BATCH, GPUS_PER_ARM, UPDATES, PERIOD = 1024, 4, 2048, 1024


def build(workdir, fork, microbatch, loss_weight, arm, max_updates, out_dir):
    cfg = OmegaConf.load(BASE)
    microbatch = MICROBATCH_OVERRIDE.get(arm, microbatch)
    n_gpus = len(ARMS[arm][1].split(','))
    accumulation = GLOBAL_BATCH // (n_gpus * microbatch)
    assert accumulation * n_gpus * microbatch == GLOBAL_BATCH
    teachers = ARMS[arm][0]
    cfg.train.batch_size_per_gpu = microbatch
    cfg.optim.gradient_accumulation_steps = accumulation
    cfg.train.output_dir = str(out_dir)
    cfg.train.max_updates = max_updates
    cfg.checkpointing.period = PERIOD
    cfg.checkpointing.max_to_keep = None          # keep every full state (user requirement)
    if 'keep_every' in cfg.checkpointing:
        del cfg.checkpointing['keep_every']
    cfg.checkpointing.sharded = True              # global_recovery only resumes from DCP
    cfg.checkpointing.save_final = True
    cfg.checkpointing.period_origin_iteration = fork
    cfg.evaluation.eval_period_iterations = PERIOD
    if arm in COOLDOWN:
        # lw5 cooldown block, only the window changes: linear over the arm's 2048 updates, lr -> min_lr (1e-6),
        # EMA momentum -> 1, weight decay keeps its schedule, teacher temperature frozen at its fork value.
        cfg.optim.cooldown = OmegaConf.create(dict(
            enabled=True, start_iteration=fork + 1, length=UPDATES, shape='linear', lr_final=None,
            momentum_final=None, wd_mode='continue', teacher_temp_mode='freeze'))
    recipe = RECIPE[arm]
    if recipe == 'none':
        cfg.external_distill = OmegaConf.create(dict(enabled=False))
    elif recipe == 'lw5':
        cfg.external_distill = OmegaConf.create(dict(
            enabled=True, mode='spatial_recovery', loss_weight=float(loss_weight), cls_weight=1.0, patch_weight=1.0,
            patches=64, ridge=0.1, momentum=0.995, warmup=32, solve_every=8,
            teachers=[dict(name='official_hplus', kind='dinov3', weights=OFFICIAL_HPLUS,
                           img_size=int(cfg.crops.global_crops_size), mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225], weight=1.0)]))
    else:
      cfg.external_distill = OmegaConf.create(dict(
        enabled=True, mode='global_recovery', teacher_manifest=str(workdir / 'teacher_manifest.json'),
        teacher_name='', teacher_names=teachers, teacher_weights=[1.0] * len(teachers), teachers=[],
        teacher_chunk_size=2, global_readout='cls', cls_weight=1.0, patchmean_weight=0.0, patch_weight=0.0,
        loss_weight=float(loss_weight), ridge=0.1, momentum=0.98, warmup=32, solve_every=8,
        resume_origin_iteration=fork, start_update=fork + 1, ramp_updates=256))
    if 'joint_teacher' in cfg:
        cfg.joint_teacher.enabled = False
    return cfg


def main():
    p = argparse.ArgumentParser()
    p.add_argument('workdir', type=Path); p.add_argument('fork', type=int); p.add_argument('microbatch', type=int)
    p.add_argument('loss_weight', type=float); p.add_argument('--smoke', nargs=2, metavar=('ARM', 'UPDATES'))
    p.add_argument('--arms', nargs='+', help='only (re)write these arms; plan file is merged, others untouched')
    a = p.parse_args()
    arms = [a.smoke[0]] if a.smoke else (a.arms or list(ARMS))
    made = {}
    for arm in arms:
        if a.smoke:
            out = a.workdir / 'smoke' / arm
            max_updates = a.fork + 1 + int(a.smoke[1])
        else:
            out = a.workdir / 'arms' / arm
            max_updates = a.fork + UPDATES + 1
        cfg = build(a.workdir, a.fork, a.microbatch, a.loss_weight, arm, max_updates, out)
        out.mkdir(parents=True, exist_ok=True)
        path = out / 'arm_config.yaml'
        OmegaConf.save(cfg, path)
        made[arm] = dict(config=str(path), gpus=ARMS[arm][1], teachers=ARMS[arm][0], max_updates=max_updates,
                         recipe=RECIPE[arm], cooldown=arm in COOLDOWN)
    plan_file = a.workdir / ('smoke_plan.json' if a.smoke else 'arms_plan.json')
    if a.arms and plan_file.exists():
        made = {**json.loads(plan_file.read_text())['arms'], **made}
    plan_file.write_text(json.dumps(dict(
        fork=a.fork, microbatch=a.microbatch, accumulation=GLOBAL_BATCH // (GPUS_PER_ARM * a.microbatch),
        global_batch=GLOBAL_BATCH, loss_weight=a.loss_weight, base=str(BASE), arms=made), indent=2) + '\n')
    print(json.dumps(made, indent=1))


if __name__ == '__main__':
    main()
