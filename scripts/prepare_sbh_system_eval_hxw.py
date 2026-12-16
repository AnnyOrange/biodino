#!/usr/bin/env python3
"""Relocate the locked hxw screening campaign onto the system disk."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil


OLD = Path('/home/xzj/storage/merged/hs6_sbh_20tb_hxw_20261027')
ROOT = Path('/home/xzj/biodino_archive/temporary_evaluation/20TB/sbh')
REPO = Path('/home/xzj/biodino_archive/evaluation/screening45_8k/workspace/repo')
RUNS = {
    'splus': Path('/data/xzj_checkpoint_offload/biodino_hs6_weights/20TB/Splus/baseline_hxw/training_run'),
    'b': Path('/data/xzj_checkpoint_offload/biodino_hs6_weights/20TB/B/baseline_hxw/training_run'),
    'hplus': Path('/data/xzj_checkpoint_offload/biodino_hs6_weights/20TB/Hplus/baseline_hxw/training_run'),
}


def digest(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def relocate(value: str) -> str:
    for model, run in RUNS.items():
        value = value.replace(str(OLD / 'runs' / model) + '/', str(run) + '/')
        value = value.replace(str(OLD / 'configs' / f'{model}.yaml'),
                              str(ROOT / 'configs' / f'{model}.yaml'))
    return value


def main() -> None:
    source_bytes = (OLD / 'evaluation/campaign_manifest.json').read_bytes()
    original_sha = hashlib.sha256(source_bytes).hexdigest()
    if original_sha != '36a2eb04d5bdc64bcf79f83a27052ed3ac577e45f1fcf5fc18c44d70b3d12669':
        raise RuntimeError('Source campaign changed; inspect before relocating')
    manifest = json.loads(source_bytes)
    policy = json.loads((OLD / 'evaluation_capacity_20261030/policy.json').read_bytes())
    if manifest['protocol_id'] != 'SCREENING45_E50_SEED0_CANONICAL_8K_20261024' or len(manifest['tasks']) != 1066:
        raise RuntimeError('Unexpected campaign protocol or task count')
    if (ROOT / 'evaluation/campaign_manifest.json').exists():
        raise RuntimeError('System-disk campaign already exists')
    for relative, expected in manifest['source_sha256'].items():
        if digest(REPO / relative) != expected:
            raise RuntimeError(f'Locked evaluator changed: {relative}')
    print('Locked evaluator fingerprint verified', flush=True)
    (ROOT / 'configs').mkdir(parents=True, exist_ok=True)
    for model, run in RUNS.items():
        destination = ROOT / 'configs' / f'{model}.yaml'
        shutil.copy2(run / 'config.yaml', destination)
    for number, asset in enumerate(manifest['checkpoint_assets'], 1):
        asset['path'] = relocate(asset['path'])
        asset['config'] = relocate(asset['config'])
        path = Path(asset['path'])
        config = Path(asset['config'])
        if path.stat().st_size != asset['bytes'] or digest(path) != asset['sha256']:
            raise RuntimeError(f'EMA weight mismatch: {path}')
        if digest(config) != asset['config_sha256']:
            raise RuntimeError(f'Train config mismatch: {config}')
        adapter = ROOT / 'evaluation/adapters' / asset['arm'] / str(asset['checkpoint']) / 'checkpoint.pth'
        adapter.parent.mkdir(parents=True, exist_ok=True)
        adapter.symlink_to(path)
        print(f'Verified EMA {number}/{len(manifest["checkpoint_assets"])}: {asset["arm"]} {asset["checkpoint"]}', flush=True)
    for task in manifest['tasks']:
        task['command'] = [relocate(value) for value in task['command']]
        if any(str(OLD) in value for value in task['command']):
            raise RuntimeError(f'Unrelocated task path: {task["key"]}')
    manifest['repo'] = str(REPO)
    manifest['deployment_root'] = str(ROOT / 'evaluation')
    manifest['private_cache_root'] = str(ROOT / 'cache')
    manifest['storage_relocation'] = {
        'source_manifest_sha256': original_sha,
        'reason': 'Temporary system-disk evaluation while hxw USB storage is unreadable',
        'result_destination_after_recovery': str(OLD / 'evaluation'),
        'training_paused': True,
    }
    (ROOT / 'evaluation').mkdir(parents=True, exist_ok=True)
    (ROOT / 'cache').mkdir(parents=True, exist_ok=True)
    policy_path = ROOT / 'evaluation_capacity_20261030/policy.json'
    policy_path.parent.mkdir(parents=True, exist_ok=True)
    policy['user_request'] = 'Temporary system-disk evaluation on all eight hxw GPUs; training paused'
    policy_path.write_text(json.dumps(policy, indent=2) + '\n')
    (ROOT / 'evaluation/campaign_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(f'Ready: {ROOT / "evaluation"}', flush=True)


if __name__ == '__main__':
    main()
