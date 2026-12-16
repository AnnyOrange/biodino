#!/usr/bin/env python3
"""H+ multi-teacher PHI-S pair on 5090-zxr (main building), forked from the same full H+ state 16591.

user 2026-11-10: zxr 8 GPUs train, tests move to 3090-qi; PHI-S as a NEW objective next to lw5 (lw5 untouched).
Both arms = lw5 recipe (cooldown + CLS & patch recoverability, loss_weight 5, ridge .1, momentum .995, warmup 32,
solve_every 8, 64 patches) with three frozen teachers (official H+, H-optimus-0, GenBio-PathFM, weight 1 each),
differing ONLY in teacher balancing:
  E_mt3_lw5weights   weighting=inverse_variance   (the lw5 stream; scale-sensitive across teachers)
  F_mt3_phis         weighting=phis               (PHI-S, = per-teacher isotropic normalisation under MSE)
Base = the hxw H+ continuation config (SHA 6b9b4dca...), only these fields change: data paths -> the
byte-identical main-building copies (/mnt/huawei_blm/DATA, 5531 shards checked name+size vs hxw), init weight
path, batch layout, checkpointing (keep ALL full states), cooldown, external_distill.
usage: make_arm_configs_zxr.py <workdir> <fork> <gpus_per_arm> <microbatch> [--smoke ARM N]
"""
import argparse, json
from pathlib import Path

from omegaconf import OmegaConf

BASE = Path('/mnt/huawei_deepcad/dinov3/outputs/01_training_runs/hplus_cls_fork_20261109/teachers/'
            'hxw_hplus_continuation_config.yaml')
DATA = ('mixwds_robust:0.09=/mnt/huawei_blm/DATA/webds_micro_100k_by_channel_patched_shuffle/filtered_mixed_train_w*.tar'
        '||0.21=/mnt/huawei_blm/DATA/4TB/wds_patched_shuffle/filtered_mixed_train*.tar'
        '||0.5581=/mnt/huawei_blm/DATA/15TB_from_20TB/filtered_projection_20TB_nested-r0*.tar'
        '||0.1419=/mnt/huawei_blm/DATA/15TB_from_20TB/filtered_projection_20TB_nested-r9*.tar::pct=1,99')
HXW_DATA = ('mixwds_robust:0.09=/data/microscopy-100k-patched/filtered_mixed_train_w*.tar'
            '||0.21=/home/xzj/storage/merged/4TB/wds_patched_shuffle/filtered_mixed_train*.tar'
            '||0.5581=/home/xzj/storage/merged/15TB_from_20TB/filtered_projection_20TB_nested-r0*.tar'
            '||0.1419=/home/xzj/storage/merged/15TB_from_20TB/filtered_projection_20TB_nested-r9*.tar::pct=1,99')
INIT = '/mnt/huawei_deepcad/weights/dinov3_vith16plus_pretrain_lvd1689m-7c1da9a5.pth'
TEACHERS = ['official_hplus', 'hoptimus0', 'genbio_pathfm']
ARMS = {'E_mt3_lw5weights': 'inverse_variance', 'F_mt3_phis': 'phis',
        'B_cooldown_only': None,   # user 2026-11-11: B (pure cooldown, no distillation) moved here from hxw
        # user 2026-11-11 "复刻 L": a pure-SSL H+ trunk at lower LR (L's own trunk ran 74,663 updates at its peak LR and kept
        # improving; H+ at 1e-4 declined after 19,519), plus a 4880-update pure-SSL cooldown from 16591 (= the H+ analogue of
        # L's 20tb_cooldown_len4880, e.g. ck77103).  Same 61-epoch cosine schedule as every other run; only optim.lr scales it.
        'T_ssl_lr5e5_trunk': None,
        'G_ssl_cooldown4880': None,
        # user 2026-11-11: D (exact 20TB L lw5 recipe, official H+ teacher) moved here from hxw: spatial_recovery CLS+patch,
        # loss_weight 5, ridge .1, momentum .995, 64 patches, 2048-update linear cooldown; 8 x 32 x 4 as E/F
        'D_lw5_cooldown_official_hplus': 'lw5',
        # user 2026-11-11: extend the cooldown to L's 4880 updates (restart from the same fork 16591; E/F end states are annealed to
        # lr 1e-6 so they cannot simply be continued) and control F's distillation pressure: F's raw distillation loss was 2.15 vs
        # E's 0.25 at the same nominal weight 5 -> weight 5 * 0.25/2.15 = 0.58 ~ 0.6 gives F the same total pressure as E.
        'E4880_mt3_lw5weights': 'inverse_variance',
        'F4880_mt3_phis_w0p6': 'phis'}
# per-arm overrides: base lr, cooldown length (None = no cooldown), max updates after the fork (None = open-ended),
# full-state period and EMA-export period (both counted from the fork, aligned to the old 976 grid: 16591 + 976k)
ARM_RUN = {'E4880_mt3_lw5weights': dict(lr=None, cooldown=4880, updates=4880, period=976, eval_period=976, loss_weight=5.0),
           'F4880_mt3_phis_w0p6': dict(lr=None, cooldown=4880, updates=4880, period=976, eval_period=976, loss_weight=0.6),
           'T_ssl_lr5e5_trunk': dict(lr=5e-5, cooldown=None, updates=None, period=976, eval_period=976),   # 976: B lost 1.5 h to a SIGKILL before its first save
           'G_ssl_cooldown4880': dict(lr=None, cooldown=4880, updates=4880, period=976, eval_period=976)}
GLOBAL_BATCH, UPDATES, PERIOD = 1024, 2048, 1024


def build(workdir, fork, gpus, microbatch, arm, max_updates, out_dir, smoke):
    cfg = OmegaConf.load(BASE)
    if cfg.train.dataset_path != HXW_DATA:
        raise SystemExit('base config data path changed; refusing to remap')
    accumulation = GLOBAL_BATCH // (gpus * microbatch)
    assert accumulation * gpus * microbatch == GLOBAL_BATCH
    cfg.train.dataset_path = DATA
    cfg.student.resume_from_teacher_chkpt = INIT
    cfg.train.batch_size_per_gpu = microbatch
    cfg.optim.gradient_accumulation_steps = accumulation
    cfg.train.output_dir = str(out_dir)
    cfg.train.max_updates = max_updates
    run = ARM_RUN.get(arm, dict(lr=None, cooldown=UPDATES, updates=UPDATES, period=PERIOD, eval_period=PERIOD))
    if run['lr'] is not None:
        cfg.optim.lr = run['lr']
    if run['updates'] is None and not smoke:
        cfg.train.max_updates = None
    cfg.checkpointing.period = run['period']
    cfg.checkpointing.max_to_keep = None
    if 'keep_every' in cfg.checkpointing:
        del cfg.checkpointing['keep_every']
    cfg.checkpointing.sharded = True
    cfg.checkpointing.save_final = True
    cfg.checkpointing.period_origin_iteration = fork
    cfg.evaluation.eval_period_iterations = run['eval_period']
    cfg.optim.cooldown = OmegaConf.create(dict(
        enabled=(not smoke) and run['cooldown'] is not None, start_iteration=fork + 1, length=run['cooldown'] or UPDATES,
        shape='linear', lr_final=None, momentum_final=None, wd_mode='continue', teacher_temp_mode='freeze'))
    if ARMS[arm] == 'lw5':
        cfg.external_distill = OmegaConf.create(dict(
            enabled=True, mode='spatial_recovery', loss_weight=5.0, cls_weight=1.0, patch_weight=1.0, patches=64,
            ridge=0.1, momentum=0.995, warmup=32, solve_every=8,
            teachers=[dict(name='official_hplus', kind='dinov3', weights=INIT, img_size=int(cfg.crops.global_crops_size),
                           mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225], weight=1.0)]))
        if 'joint_teacher' in cfg:
            cfg.joint_teacher.enabled = False
        return cfg
    if ARMS[arm] is None:
        cfg.external_distill = OmegaConf.create(dict(enabled=False))
        if 'joint_teacher' in cfg:
            cfg.joint_teacher.enabled = False
        return cfg
    cfg.external_distill = OmegaConf.create(dict(
        enabled=True, mode='phis_spatial_recovery', weighting=ARMS[arm],
        teacher_manifest=str(workdir / 'teacher_manifest_phis.json'), teacher_names=TEACHERS,
        teacher_weights=[1.0] * len(TEACHERS), loss_weight=float(run.get('loss_weight', 5.0)), cls_weight=1.0, patch_weight=1.0, patches=64,
        ridge=0.1, momentum=0.995, warmup=32, solve_every=8))
    if 'joint_teacher' in cfg:
        cfg.joint_teacher.enabled = False
    return cfg


def main():
    p = argparse.ArgumentParser()
    p.add_argument('workdir', type=Path); p.add_argument('fork', type=int)
    p.add_argument('gpus', type=int); p.add_argument('microbatch', type=int)
    p.add_argument('--smoke', nargs=2, metavar=('ARM', 'UPDATES'))
    p.add_argument('--arms', nargs='+', help='only write these arms; arms_plan.json is merged')
    a = p.parse_args()
    arms = [a.smoke[0]] if a.smoke else (a.arms or list(ARMS))
    made = {}
    for arm in arms:
        out = a.workdir / ('smoke' if a.smoke else 'arms') / arm
        n = ARM_RUN.get(arm, {}).get('updates', UPDATES) if arm in ARM_RUN else UPDATES
        max_updates = (int(a.smoke[1]) if a.smoke else (a.fork + n + 1 if n else None))
        cfg = build(a.workdir, a.fork, a.gpus, a.microbatch, arm, max_updates, out, bool(a.smoke))
        out.mkdir(parents=True, exist_ok=True)
        OmegaConf.save(cfg, out / 'arm_config.yaml')
        made[arm] = dict(config=str(out / 'arm_config.yaml'), weighting=ARMS[arm], teachers=TEACHERS,
                         max_updates=max_updates)
    plan_file = a.workdir / ('smoke_plan.json' if a.smoke else 'arms_plan.json')
    if a.arms and plan_file.exists():
        made = {**json.loads(plan_file.read_text())['arms'], **made}
    plan_file.write_text(json.dumps(dict(
        fork=a.fork, gpus_per_arm=a.gpus, microbatch=a.microbatch,
        accumulation=GLOBAL_BATCH // (a.gpus * a.microbatch), global_batch=GLOBAL_BATCH, base=str(BASE),
        arms=made), indent=2) + '\n')
    print(json.dumps(made, indent=1))


if __name__ == '__main__':
    main()
