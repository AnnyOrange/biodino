"""Materialize the authorized four-teacher continuation configuration."""
import copy
import glob
import hashlib
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'outputs/01_training_runs/joint_teacher_corrca_20tb_nogram74663_qi_20261102'
ORIGIN = ROOT / 'outputs/01_training_runs/HS6_L_robust_biosafe256_gb1024_lr1e4_wu3_tw30_nosig_e61x4098_20tb_route2_mix009_021_0604_0096_8x5090zxr_20260924'
COMPARISON = ROOT / 'outputs/01_training_runs/cooldown_20261013/20tb_distill_cooldown_len4880/config.yaml'
POOLS = [
    (.09, '/mnt/huawei_blm/DATA/webds_micro_100k_by_channel_patched_shuffle/filtered_mixed_train_w*.tar', 326),
    (.21, '/mnt/huawei_blm/DATA/4TB/wds_patched_shuffle/filtered_mixed_train*.tar', 1251),
    (.5581, '/mnt/huawei_blm/DATA/15TB_from_20TB/filtered_projection_20TB_nested-r0*.tar', 3671),
    (.1419, '/mnt/huawei_blm/DATA/15TB_from_20TB/filtered_projection_20TB_nested-r9*.tar', 283),
]


def main():
    RUN.mkdir(parents=True, exist_ok=True)
    if (RUN / 'plan.json').exists():
        raise RuntimeError('Do not overwrite an initialized campaign')
    cfg = yaml.safe_load(COMPARISON.read_text())
    # Preserve original global step, AdamW and cooldown, including teacher temperature.
    cfg['train'].update(batch_size_per_gpu=16, output_dir=str(RUN / 'train'), num_workers=2,
        max_updates=79544, checkpointing=True,
        checkpointing_full=True, pin_memory=False, prefetch_factor=1, monitor_gradient_norm=True)
    cfg['optim']['gradient_accumulation_steps'] = 8
    counts = {pattern: len(glob.glob(pattern)) for _, pattern, _ in POOLS}
    for _, pattern, expected in POOLS:
        if counts[pattern] != expected:
            raise ValueError(f'{pattern}: {counts[pattern]} shards, expected {expected}')
    cfg['train']['dataset_path'] = 'mixwds_robust:' + '||'.join(
        f'{weight}={pattern}' for weight, pattern, _ in POOLS) + '::pct=1,99'
    cfg.setdefault('external_distill', {})['enabled'] = False
    cfg.setdefault('recovery', {})['enabled'] = False
    cfg['joint_teacher'] = dict(enabled=True, teacher_manifest=str(RUN / 'teacher_manifest.json'),
        target_artifact=str(RUN / 'calibration/joint_target.pth'), teacher_chunk_size=2,
        loss_weight=1., ramp_updates=256, start_update=74664)
    cfg['evaluation']['eval_period_iterations'] = 488
    cfg['checkpointing'].update(period=244, max_to_keep=3, keep_every=1952)
    (RUN / 'config.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
    smoke = copy.deepcopy(cfg)
    smoke['train'].update(output_dir=str(RUN / 'smoke_train'), max_updates=74666)
    smoke['evaluation']['eval_period_iterations'] = 1
    smoke['checkpointing'].update(period=1, max_to_keep=2, keep_every=99999999)
    (RUN / 'smoke.yaml').write_text(yaml.safe_dump(smoke, sort_keys=False))
    record = dict(
        method='four image-only SSL teachers, full joint covariance CorrCA, fixed target, direct CLS+meanpatch',
        initialization='no-GRAM/74663 full student/EMA/AdamW resume; absolute steps; matched late lw2/lw5 cooldown',
        origin_checkpoint=str(ORIGIN / 'ckpt/74663/checkpoint.pth'),
        comparison_config=str(COMPARISON), data_relocation_counts=counts,
        teacher_names=['dinov3l', 'hoptimus0', 'genbio_pathfm', 'openpath'],
        historical_lw5_role='comparison only; excluded from initialization, joint covariance and teacher pool',
        alignment='One fixed orthogonal coordinate alignment to initial student; preserves target similarities, does not select stable directions.',
        calibration=dict(training_pairs=16384, heldout_training_pairs=2048, joint_feature_dim=17408,
                         joint_variance_rank_cap=4096, student_target_dim=2048, variance_rtol=1e-5),
        training=dict(updates=4880, first_update=74664, last_update=79543,
                      global_batch=1024, microbatch=16, world_size=8, accumulation=8,
                      schedule='matched original linear cooldown', export_every=488,
                      optimizer_checkpoint_every=244, full_activation_recomputation=True),
        limitations=[
            'Activation recomputation added for memory; preserve original 16x8x8 layout.',
            'Calibration adds training-only compute; same optimizer-update budget is not same total teacher FLOPs.',
            'CorrCA stability does not guarantee semantic utility or +5.',
            'OpenPath pretraining contains PCam/CAMELYON sources; overlap must be disclosed.'],
        code_snapshot_pending=True)
    source = ORIGIN / 'ckpt/74663/checkpoint.pth'
    with source.open('rb') as stream:
        record['origin_sha256'] = hashlib.file_digest(stream, 'sha256').hexdigest()
    if not record['origin_sha256'].startswith('f67ed7fcb6484837'):
        raise ValueError('Original no-GRAM checkpoint differs from pinned historical launch')
    for name in ('train', 'smoke_train'):
        checkpoint = RUN / name / 'ckpt/74663/checkpoint.pth'
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        if not checkpoint.exists():
            checkpoint.symlink_to(source)
    (RUN / 'provenance.json').write_text(json.dumps(record, indent=2, ensure_ascii=False) + '\n')
    print(RUN)


if __name__ == '__main__':
    main()
