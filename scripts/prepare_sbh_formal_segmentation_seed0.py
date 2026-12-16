#!/usr/bin/env python3
"""Prepare disk-bounded seed0 V4-ID dense feature and E20/E50 head queues."""

import argparse
import hashlib
import json
from pathlib import Path


SPECS = [
    ('cellpose', 'formal-static-v1', 512, 'pad', 'none', (432, 108, 68)),
    ('conic', 'official-baseline-fold0-nested-v1', 256, 'stretch', 'sqrt_inverse', (3469, 494, 1018)),
    ('livecell', 'formal-static-v1', 512, 'pad', 'none', (3253, 570, 1564)),
    ('monuseg', 'formal-static-v1', 768, 'pad', 'none', (30, 7, 14)),
    ('multimodal_cellseg', 'neurips22-author-public52-v2', 512, 'pad', 'none', (1000, 101, 52)),
    ('pannuke', 'pannuke-fold1-train-fold2-val-fold3-test', 256, 'stretch', 'none', (2656, 2523, 2722)),
    ('pannuke', 'pannuke-fold2-train-fold1-val-fold3-test', 256, 'stretch', 'none', (2523, 2656, 2722)),
    ('pannuke', 'pannuke-fold3-train-fold2-val-fold1-test', 256, 'stretch', 'none', (2722, 2523, 2656)),
    ('tissuenet', 'formal-static-v1', 256, 'stretch', 'none', (2580, 3118, 1324)),
]
MONUSEG_SHA = '52dd206e30f91238666b80e5b99501bb3111f79129c8e6400d91a2895a3632ec'


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2) + '\n')
    temp.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workspace', type=Path, required=True)
    args = parser.parse_args()
    repo = args.workspace.resolve()
    out = repo / 'outputs/02_eval_runs/unified_paper'
    benchmark = Path('/data/benchmark/segmentation')
    manifest = benchmark / 'monuseg/extracted/monuseg2018_train30_extra7val_test14_manifest.json'
    if sha(manifest) != MONUSEG_SHA:
        raise ValueError('Authoritative MoNuSeg 30/7/14 source manifest differs')
    corrected = out / 'multimodal_official_readiness.json'
    ready = json.loads(corrected.read_text())
    if ready['protocol'] != 'neurips22-author-public52-v2':
        raise ValueError('Corrected Multimodal CellSeg protocol missing')
    for role in ('train', 'val', 'test'):
        path = out / 'manifests/neurips22-author-public52-v2' / f'{role}.csv'
        if sha(path) != ready['manifest_sha256'][role]:
            raise ValueError(f'Corrected Multimodal CellSeg {role} manifest differs')
    models = json.loads((out / 'config.json').read_text())['models']
    cells, cache_jobs, head_jobs = [], [], []
    for model in models:
        for dataset, split, image_size, resize, weight, values in SPECS:
            name = model['model']
            folder = out / 'segmentation_cache_recovery' / name / dataset / split
            recipe = folder / 'invocation_manifest.json'
            counts = dict(zip(('train', 'val', 'test'), values))
            source_hashes = {str(manifest): MONUSEG_SHA} if dataset == 'monuseg' else {}
            write(recipe, dict(model=model, dataset=dataset, split=split,
                               expected_counts=counts, template_invocation=str(recipe),
                               template_source_hashes=source_hashes,
                               protocol='bio-eval-union-v4', seed_policy='user_requested_seed0_only',
                               feature_readout='last spatial layer', feature_microbatch=2,
                               probe_batch_size=32, probe_budgets=[20, 50],
                               best_head='validation mIoU each epoch; earliest epoch on ties'))
            completion = folder / 'cache_complete.json'
            cell = dict(model=name, dataset=dataset, split=split, cell=str(folder),
                        invocation=str(recipe), validation=str(corrected) if dataset ==
                        'multimodal_cellseg' else str(recipe), existing=[],
                        caches={role: str(folder / 'cache' / f'{role}.npz')
                                for role in ('train', 'val', 'test')},
                        cache_ready=False, cache_completion=str(completion),
                        requires_fresh_training=True, result_family='segmentation',
                        input_spec=dict(data_root_base=str(benchmark), image_size=image_size,
                                        resize_mode=resize), class_weight_mode=weight,
                        source_file_fingerprints=source_hashes)
            index = len(cells)
            cells.append(cell)
            key = f'{name}__spatial_cache__{dataset}__{split}'
            cache_jobs.append(dict(key=key, model=name, dataset=dataset,
                                   task='segmentation_cache_recovery', split=split,
                                   entrypoint='run_unified_paper_biodino_segmentation_cache.py',
                                   args=['--cell-index', str(index)], claim_key=key,
                                   min_free_mib=16000 if model['arm'] == '20tb_hplus' else 8000,
                                   expected_peak_mib=7000 if model['arm'] == '20tb_hplus' else 4000,
                                   host_peak_mib=32768 if dataset in ('livecell', 'pannuke') else 16384,
                                   result=str(completion), log=str(out / 'logs' / f'{key}.log')))
            for budget in (20, 50):
                key = f'{name}__segmentation__{dataset}__{split}__E{budget}_seed0'
                head_jobs.append(dict(key=key, model=name, dataset=dataset,
                                      task='segmentation', split=split, fold='fixed',
                                      budget=budget, seed=0,
                                      entrypoint='run_unified_paper_segmentation.py',
                                      args=['--cell-index', str(index), '--budget',
                                            str(budget), '--seed', '0'],
                                      requires=[str(completion)],
                                      claim_key=f'segmentation_{name}_{dataset}_{split}',
                                      min_free_mib=3500, expected_peak_mib=2500,
                                      host_peak_mib=32768 if dataset in ('livecell', 'pannuke') else 16384,
                                      result=str(out / 'results' / name / 'segmentation' /
                                                 dataset / split / f'E{budget}' / 'seed0' /
                                                 'component_result.json'),
                                      log=str(out / 'logs' / f'{key}.log')))
    write(out / 'biodino_segmentation_inventory.json',
          dict(scope='Formal V4-ID S+/B/H+ seed0, corrected Multimodal', cells=cells))
    write(out / 'segmentation_queue.json', dict(tasks=head_jobs))
    write(out / 'segmentation_cache_plan.json', dict(tasks=cache_jobs))
    write(out / 'segmentation_cache_queue.json', dict(tasks=[]))
    print(json.dumps(dict(models=len(models), cells=len(cells), cache_jobs=len(cache_jobs),
                          head_jobs=len(head_jobs))))


if __name__ == '__main__':
    main()
