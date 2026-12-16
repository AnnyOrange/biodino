#!/usr/bin/env python3
"""Register hxw S+/B/H+ EMA points for isolated, single-seed V4-ID evaluation."""

import argparse
import hashlib
import json
from pathlib import Path


MODEL_NAMES = {'20tb_splus': 'splus', '20tb_b': 'b', '20tb_hplus': 'hplus'}


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + '\n')


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--campaign', type=Path, required=True)
    parser.add_argument('--workspace', type=Path, required=True)
    parser.add_argument('--template', type=Path, required=True)
    args = parser.parse_args()
    campaign, repo = args.campaign.resolve(), args.workspace.resolve()
    root = repo / 'outputs/02_eval_runs/unified_paper'
    manifest = json.loads((campaign / 'campaign_manifest.json').read_text())
    capacity = json.loads((campaign.parent / 'evaluation_capacity_20261030/policy.json').read_text())
    assets = {(a['arm'], a['checkpoint']): a for a in manifest['checkpoint_assets']}
    templates = json.loads(args.template.read_text())['tasks']
    template_by_dataset = {t['dataset']: t for t in templates
                           if t['model'] == 'biodino_1tb_l' and t['entrypoint'] == 'run_unified_paper_global.py'}
    points = {}
    for task in manifest['tasks']:
        arm, step = task['arm'], task['checkpoint']
        if (arm, step) in points:
            continue
        model = f'biodino_{arm}_ck{step}'
        command = task['command']
        checkpoint = Path(command[command.index('--checkpoint') + 1])
        config = campaign.parent / 'configs' / f'{MODEL_NAMES[arm]}.yaml'
        if not checkpoint.is_file() or not config.is_file():
            raise FileNotFoundError((checkpoint, config))
        asset = assets[arm, step]
        stat = checkpoint.stat()
        if (str(checkpoint) != asset['path'] or stat.st_size != asset['bytes']
                or stat.st_mtime_ns != asset['mtime_ns']
                or sha256(config) != asset['config_sha256']):
            raise ValueError(f'Checkpoint asset changed: {arm}/{step}')
        points[arm, step] = dict(model=model, arm=arm, checkpoint=str(checkpoint),
                                 train_config=str(config), kind='biodino', step=step,
                                 min_free_mib=8000,
                                 checkpoint_sha256=asset['sha256'],
                                 train_config_sha256=asset['config_sha256'])
    models = [points[key] for key in sorted(points)]
    write(root / 'config.json', dict(scope='bio-eval-union-v4; 20TB S+/B/H+; seed0 only',
                                    protocol='bio-eval-union-v4', models=models,
                                    training_seeds=[0]))
    jobs = []
    for model in models:
        for dataset, template in sorted(template_by_dataset.items()):
            job = json.loads(json.dumps(template).replace('biodino_1tb_l', model['model']))
            job['result'] = str(root / 'results' / model['model'] / 'global' / dataset / 'component_result.json')
            job['log'] = str(root / 'logs' / f"{job['key']}.log")
            job['allowed_hosts'] = []
            profile = capacity['tasks'].get(f"{model['arm']}/{job['task']}/{dataset}", {})
            job['host_peak_mib'] = max(12288 if model['arm'] == '20tb_hplus' else 8192,
                                       int(profile.get('ram_mib', 8192)))
            job['expected_peak_mib'] = max(2048, int(profile.get('reserve_mib', 2048) * 1.2))
            jobs.append(job)
    order = {'20tb_b': 0, '20tb_splus': 1, '20tb_hplus': 2}
    jobs.sort(key=lambda job: (order[next(m['arm'] for m in models
                                          if m['model'] == job['model'])],
                               job['model'], job['dataset']))
    write(root / 'global_queue.json', dict(tasks=jobs, scope='Formal V4-ID global tasks, seed0'))
    write(root / 'pilot_queue.json', dict(tasks=[next(t for t in jobs
                                                      if t['model'] == 'biodino_20tb_splus_ck3415'
                                                      and t['dataset'] == 'bloodmnist')],
                                         scope='One real formal pilot, seed0'))
    print(json.dumps(dict(models=len(models), global_tasks=len(jobs),
                          pilot='biodino_20tb_splus_ck3415/bloodmnist')))


if __name__ == '__main__':
    main()
