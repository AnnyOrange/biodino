#!/usr/bin/env python3
"""Evaluate exported S+/B/H+ EMA checkpoints with the locked hxw X-ray protocol."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import time


CAMPAIGN = Path('/home/xzj/storage/merged/hs6_sbh_20tb_hxw_20261027')
RESULTS = Path('/home/xzj/storage/merged/biodino_evaluation_results/20TB')
SOURCE = Path('/home/xzj/biodino_archive/evaluation/screening45_8k/workspace/repo')
PYTHON = '/home/xzj/miniconda3/envs/dinov3/bin/python'
CUDA_LIBS = (
    '/home/xzj/miniconda3/envs/dinov3/lib/python3.11/site-packages/nvidia/cuda_runtime/lib',
    '/home/xzj/miniconda3/envs/dinov3/lib/python3.11/site-packages/nvidia/cuda_cupti/lib',
)
MODELS = {'splus': 'Splus', 'b': 'B', 'hplus': 'Hplus'}


def valid_result(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        row = json.loads(path.read_text())
        return (row.get('xray_n_slices') == 992 and row.get('xray_n_volumes') == 124
                and row.get('xray_ood_id_bank') == 2100
                and row.get('xray_ood_id_test') == 900
                and all(math.isfinite(value) for key, value in row.items()
                        if key.startswith('xray_') and isinstance(value, float)))
    except (OSError, ValueError, TypeError):
        return False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('--campaign', type=Path, default=CAMPAIGN)
    parser.add_argument('--results', type=Path, default=RESULTS)
    args = parser.parse_args()
    if args.gpu not in range(4):
        raise ValueError('OOD workers are assigned only to hxw GPU 0-3')
    campaign = args.campaign
    root = campaign / 'evaluation/ood_v4'
    for name in ('claims', 'logs', 'failures'):
        (root / name).mkdir(parents=True, exist_ok=True)
    manifest = json.loads((campaign / 'evaluation/campaign_manifest.json').read_text())
    points = sorted({(task['arm'].removeprefix('20tb_'), task['checkpoint'])
                     for task in manifest['tasks']},
                    key=lambda item: (-item[1], item[0]))
    env = os.environ.copy()
    env.update(DINOV3_ROOT=str(SOURCE), PYTHONPATH=str(SOURCE),
               CUDA_VISIBLE_DEVICES=str(args.gpu), OMP_NUM_THREADS='1',
               OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')
    env['LD_LIBRARY_PATH'] = ':'.join(CUDA_LIBS) + (':' + env['LD_LIBRARY_PATH'] if env.get('LD_LIBRARY_PATH') else '')
    for model, step in points:
        output_root = args.results / MODELS[model] / 'baseline_hxw/ood_v4'
        model_name = f'20tb_{model}_xray'
        cell = output_root / model_name / str(step)
        result = cell / 'last_result.json'
        if valid_result(result):
            shutil.rmtree(cell / 'features', ignore_errors=True)
            continue
        key = f'{model}_{step}'
        claim = root / 'claims' / key
        try:
            claim.mkdir()
        except FileExistsError:
            continue
        try:
            adapter = campaign / 'evaluation/adapters' / f'20tb_{model}' / str(step) / 'checkpoint.pth'
            if not adapter.is_file():
                raise FileNotFoundError(adapter)
            cmd = [PYTHON, '-u', '-m', 'dinov3.eval.eval_ood.dinov3_runner',
                   '--model-name', model_name, '--ckpt-root', str(adapter.parents[1]),
                   '--ckpt-iter', str(step), '--train-config', str(campaign / 'configs' / f'{model}.yaml'),
                   '--output-dir', str(output_root), '--benchmark-root', '/data/benchmark',
                   '--ood-root', '/data/benchmark/ood', '--tasks', 'xray', '--device', 'cuda:0',
                   '--batch-size', '64', '--num-workers', '2', '--n-last-blocks', '1',
                   '--autocast-dtype', 'bf16', '--resize-size', '256', '--crop-size', '224',
                   '--xray-input-mode', 'three_slices', '--xray-slices-per-volume', '8',
                   '--id-max-samples', '3000', '--id-datasets', 'bloodmnist', 'bbbc048',
                   'cyclops', '--seed', '0']
            log_path = root / 'logs' / f'{key}.log'
            with log_path.open('w') as log:
                code = subprocess.run(cmd, env=env, cwd=SOURCE, stdout=log,
                                      stderr=subprocess.STDOUT).returncode
            if code or not valid_result(result):
                raise RuntimeError(f'returncode={code}, valid_result={valid_result(result)}')
            shutil.rmtree(cell / 'features', ignore_errors=True)
            print(f'PASS {key} gpu={args.gpu}', flush=True)
        except Exception as exc:
            (root / 'failures' / f'{key}.json').write_text(json.dumps({'error': str(exc)}) + '\n')
            print(f'FAIL {key}: {exc}', flush=True)
        finally:
            claim.rmdir()
        time.sleep(1)


if __name__ == '__main__':
    main()
