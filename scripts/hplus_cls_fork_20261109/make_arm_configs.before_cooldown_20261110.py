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
    'B_cls_history_hplus_7807': (['history_hplus_7807'], '0,1,2,3'),
    'D_cls_official_hplus_genbio_pathfm': (['official_hplus', 'genbio_pathfm'], '4,5,6,7'),
}
# The 8-GPU H+ run had 8 x 64 = 512 images per micro-step (the Sinkhorn/KoLeo batch); 4 GPUs give 4 x microbatch.
GLOBAL_BATCH, GPUS_PER_ARM, UPDATES, PERIOD = 1024, 4, 2048, 1024


def build(workdir, fork, microbatch, loss_weight, arm, max_updates, out_dir):
    cfg = OmegaConf.load(BASE)
    accumulation = GLOBAL_BATCH // (GPUS_PER_ARM * microbatch)
    assert accumulation * GPUS_PER_ARM * microbatch == GLOBAL_BATCH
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
    a = p.parse_args()
    arms = [a.smoke[0]] if a.smoke else list(ARMS)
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
        made[arm] = dict(config=str(path), gpus=ARMS[arm][1], teachers=ARMS[arm][0], max_updates=max_updates)
    (a.workdir / ('smoke_plan.json' if a.smoke else 'arms_plan.json')).write_text(json.dumps(dict(
        fork=a.fork, microbatch=a.microbatch, accumulation=GLOBAL_BATCH // (GPUS_PER_ARM * a.microbatch),
        global_batch=GLOBAL_BATCH, loss_weight=a.loss_weight, base=str(BASE), arms=made), indent=2) + '\n')
    print(json.dumps(made, indent=1))


if __name__ == '__main__':
    main()
