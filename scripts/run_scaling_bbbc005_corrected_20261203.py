#!/usr/bin/env python3
"""Register, run and verify corrected BBBC005 for the scaling checkpoint pool."""
import argparse
import json
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / 'outputs/02_eval_runs'
RUN = EVAL / 'scaling_bbbc005_corrected_20261203'
ANCHOR_MODELS = {
    '1tb_original_retest_ck1024': ('1TB', 'l20tb_selected29_20261019'),
    '5090route2_ck16591': ('L', '20tb_route2_union_v4_online_20260928'),
}
ANCHOR_DATASETS = ('breastmnist', 'chammi-cp-task1')
PRIORITY = {
    '1000TB': {'ck487'}, '100TB': {'seed3_ck5999', 'ck19499'},
    '1TB': {'DDP ck45999', 'DDP ck25999'}, '5TB': {'no-GRAM ck42345', 'ck26351'},
    'L': {'ck47823', 'ck74663'}, 'S+': {'ck3415', 'ck7319'}, 'B': {'ck7319'},
    'H+': {'ck27327', 'T ck21471'}, '7B': {'ld098 ck21503 1106', 'ld098 ck21503 seed0',
                                            'ld094 ck2047 qi', 'ld094 ck4095 qi'},
}


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2) + '\n')
    temporary.replace(path)


def prepare():
    from build_scaling_monotonicity_20261203 import candidates, source

    qi_7b = EVAL / '7b_ld094_qi_20261130'
    qi = qi_7b / 'bundle/paper/config.json'
    registry = {}
    for path in (source.MAIN.parent / 'config.json',
                 EVAL / 'seven_family_100tb_1pb_20261029/config.json',
                 source.QI.parent / 'config.json', qi):
        registry.update({spec['model']: spec for spec in read(path)['models']})
    scores, locations = candidates()
    inventory, models, jobs = [], [], []
    for group, points in scores.items():
        for name in points:
            if ' E4880 ' in name:
                continue
            paths = locations[group, name]
            if isinstance(paths, Path):
                paths = (paths,)
            result_dirs = [path for path in paths if path.is_dir()]
            source_id = next((path.name for path in result_dirs if path.name in registry), '')
            spec = dict(registry.get(source_id, {}))
            item = dict(group=group, name=name, model=source_id, sources=[str(path) for path in paths],
                        priority=name in PRIORITY.get(group, ()), status='checkpoint_not_registered_here')
            inventory.append(item)
            if not spec:
                continue
            item['checkpoint'] = spec['checkpoint']
            if not Path(spec['train_config']).is_file():
                item['status'] = 'unavailable_train_config'
                continue
            retained = [path / 'global/bbbc005/component_result.json' for path in result_dirs]
            retained = [path for path in retained if path.is_file()]
            if retained:
                from verify_main11_bbbc005_corrected import SPLIT_SHA

                for path in retained:
                    row = read(path)
                    if (row.get('split_sha256') == SPLIT_SHA and row.get('model') == source_id
                            and row.get('checkpoint') == spec['checkpoint']
                            and row.get('probe') == 'StandardScaler+Ridge(alpha=1)'
                            and (row.get('n_train'), row.get('n_test')) == (7675, 1925)):
                        item.update(status='existing_corrected', result=str(path))
                        break
            if item['status'] == 'existing_corrected':
                continue
            is_7b = spec['checkpoint'].startswith('/home/bbnc/7b_ld094_qi_20261130/')
            if not os.access(spec['checkpoint'], os.R_OK) and spec['checkpoint'].startswith('/mnt/liyixin22/'):
                mirror = Path('/home/bbnc/7b_ld094_qi_20261130/share/liyixin22')
                replacement = mirror / Path(spec['checkpoint']).relative_to('/mnt/liyixin22')
                if os.access(replacement, os.R_OK):
                    spec['checkpoint'] = str(replacement)
            if not os.access(spec['checkpoint'], os.R_OK):
                item['status'] = 'checkpoint_unavailable'
                continue
            item.update(status='queued', result=str(RUN / 'results' / source_id / 'global/bbbc005/component_result.json'))
            models.append(spec)
            jobs.append(dict(key=f'scaling_bbbc005__{source_id}', family='global', task='regression',
                             dataset='bbbc005', model=source_id, entrypoint=Path(__file__).name,
                             args=['evaluate', '--model', source_id, '--dataset', 'bbbc005'],
                             result=str(Path(item['result']).with_name('verified.json')),
                             requires=[spec['checkpoint'], spec['train_config']],
                             expected_peak_mib=18500 if is_7b else 8500,
                             sort=[0 if item['priority'] else 1]))
    RUN.mkdir(parents=True, exist_ok=True)
    write(RUN / 'inventory.json', inventory)
    write(RUN / 'config.json', {'models': models})
    write(RUN / 'jobs.json', {'jobs': jobs})
    write(RUN / 'caps.json', {'_slots': 1, '_max_jobs': 4, '_max_load_frac': 0.75, '_threads': 2, '_nice': 15})
    print(f'{len(jobs)} queued, {sum(item["status"] == "existing_corrected" for item in inventory)} already corrected, '
          f'{len(inventory)} candidates')


def register_anchors():
    config = read(RUN / 'config.json')
    queue = read(RUN / 'jobs.json')
    inventory = read(RUN / 'inventory.json')
    for model, (group, source) in ANCHOR_MODELS.items():
        archive = EVAL / source / 'cells'
        row = read(archive / f'{model}__classification__breastmnist/component_result.json')
        spec = dict(model=model, checkpoint=row['checkpoint'], train_config=row['train_config'],
                    kind='biodino', min_free_mib=8000)
        for path in (spec['checkpoint'], spec['train_config']):
            if not os.access(path, os.R_OK):
                raise ValueError(f'Cannot read {path}')
        if not any(item['model'] == model for item in config['models']):
            config['models'].append(spec)
        for dataset in (*ANCHOR_DATASETS, 'bbbc005'):
            folder = RUN / 'results' / model / 'global' / dataset
            key = f'scaling_anchor__{model}__{dataset}'
            if any(job['key'] == key for job in queue['jobs']):
                continue
            queue['jobs'].append(dict(key=key, family='global',
                                      task='regression' if dataset == 'bbbc005' else 'classification',
                                      dataset=dataset, model=model, entrypoint=Path(__file__).name,
                                      args=['evaluate', '--model', model, '--dataset', dataset],
                                      result=str(folder / 'verified.json'),
                                      requires=[spec['checkpoint'], spec['train_config']],
                                      expected_peak_mib=8500, sort=[0 if dataset == 'bbbc005' else -1]))
            if dataset == 'bbbc005':
                inventory.append(dict(group=group, name=model, model=model, sources=[str(archive)],
                                      status='queued', priority=True, checkpoint=spec['checkpoint'],
                                      result=str(folder / 'component_result.json')))
    write(RUN / 'config.json', config)
    write(RUN / 'inventory.json', inventory)
    write(RUN / 'jobs.json', queue)


def verify_classification(directory, spec, dataset):
    result = read(directory / 'component_result.json')
    reference = read(EVAL / 'unified_paper/results/biodino_20tb_l/global' / dataset / 'component_result.json')
    if (result['model'], result['checkpoint'], result['dataset']) != (spec['model'], spec['checkpoint'], dataset):
        raise ValueError(f'Unexpected model, weights or dataset in {directory}')
    for field in ('split_sha256', 'n_train', 'n_test', 'probe', 'image_size', 'resize_size', 'solver_seed'):
        if result[field] != reference[field]:
            raise ValueError(f'{field} differs from the current protocol in {directory}')
    return {field: result[field] for field in ('split_sha256', 'balanced_accuracy')}


def evaluate(args, runner_args):
    import sys

    import run_unified_paper_global as global_eval
    from dinov3.eval.bio_frozen_eval import encoder
    from verify_main11_bbbc005_corrected import verify

    spec = next(model for model in read(RUN / 'config.json')['models'] if model['model'] == args.model)
    directory = RUN / 'results' / args.model / 'global' / args.dataset
    if '7b' in args.model:
        original_loader = encoder.load_dinov3_backbone

        def load_on_cpu_then_move(checkpoint, train_config, device, freeze=True):
            return original_loader(checkpoint, train_config, device='cpu', freeze=freeze).to(device)

        encoder.load_dinov3_backbone = load_on_cpu_then_move
    global_eval.OUT = RUN
    sys.argv[1:] = runner_args
    global_eval.main()
    try:
        if args.dataset == 'bbbc005':
            checked = verify(directory, spec)
            verified = {'r2': checked[6], 'mae': checked[7], 'split_sha256': checked[8]}
        else:
            verified = verify_classification(directory, spec, args.dataset)
    except (OSError, ValueError):
        result = directory / 'component_result.json'
        if result.is_file():
            result.replace(directory / 'component_result.rejected.json')
        raise
    write(directory / 'verified.json', verified)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('prepare', 'register-anchors', 'evaluate'))
    parser.add_argument('--model')
    parser.add_argument('--dataset', choices=('bbbc005', *ANCHOR_DATASETS))
    options = parser.parse_args()
    if options.mode == 'prepare':
        prepare()
    elif options.mode == 'register-anchors':
        register_anchors()
    else:
        evaluate(options, ['--model', options.model, '--dataset', options.dataset])
