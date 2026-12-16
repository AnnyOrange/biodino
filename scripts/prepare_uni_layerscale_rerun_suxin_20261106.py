#!/usr/bin/env python3
"""Stage the UNI LayerScale-fix rerun (all current ID tasks) for the suxin H100 mirror.

Writes, under outputs/02_eval_runs/uni_layerscale_rerun_20261106/stage/ (mirrored onto the
suxin bwrap view of /mnt/huawei_deepcad/dinov3):
  - outputs/02_eval_runs/unified_paper/fm_segmentation_inventory.json : canonical inventory with
    the 9 UNI cells pointed at FRESH cache folders (old caches were built with the broken loader)
  - .../segmentation_cache_recovery/uni/segmentation/<ds>/<split>/unified_recipe.json : the 6
    existing unified recipes copied verbatim, plus cellpose/conic/monuseg recipes built exactly
    like scripts/admit_unified_fm_spatial_gaps.py from the biodino_1tb_l template cells
  - uni_jobs.json : every current-scope UNI ID job (entrypoint/args/deps), no OOD/CTC/NuCLS/spheroid
Nothing in the canonical main-building unified_paper directory is modified.
"""
import copy, hashlib, json
from pathlib import Path

ROOT = Path('/mnt/huawei_deepcad/dinov3')
OUT = ROOT / 'outputs/02_eval_runs/unified_paper'
CAMPAIGN = ROOT / 'outputs/02_eval_runs/uni_layerscale_rerun_20261106'
STAGE = CAMPAIGN / 'stage'
SOUT = STAGE / 'outputs/02_eval_runs/unified_paper'
MODEL = 'uni'
SCOPE_EXCLUDE = {'film_age', 'xray_chest', 'ood_author_task_v2', 'bbbc041'}  # OOD items, not in current ID scope
ENTRY_FAMILIES = {'global_queue.json', 'lc25000_grouped_queue.json', 'retrieval_queue.json',
                  'hpa_retrieval_queue.json', 'rxrx1_retrieval_queue.json', 'rxrx3_retrieval_queue.json',
                  'detection_queue.json', 'native_detection_queue.json', 'bbbc038_official_queue.json'}


def read(p):
    return json.loads(Path(p).read_text())


def write(p, v):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(v, indent=2, ensure_ascii=False) + '\n')


def main():
    jobs = []
    for name in sorted(ENTRY_FAMILIES):
        for t in read(OUT / name).get('tasks', []):
            if t.get('model') != MODEL or t.get('dataset') in SCOPE_EXCLUDE:
                continue
            jobs.append(dict(key=t['key'], family=name.replace('_queue.json', ''), task=t.get('task'),
                             dataset=t.get('dataset'), seed=t.get('seed'), entrypoint=t['entrypoint'],
                             args=t['args'], result=t['result'], requires=[],
                             expected_peak_mib=max(int(t.get('expected_peak_mib', 0)), int(t.get('min_free_mib', 8000)))))
    # Native CTC: 5 folds x 5 downstream seeds, run from a dedicated root on suxin so the resident
    # input verification (SHARED != canonical root) is enforced. Gated on CTC_READY.
    ctc_root = '/data_2/suxin/runs/fm_uni_layerscale_rerun_20261106/ctcroot'
    for t in read(OUT / 'ctc_queue.json')['tasks']:
        if t.get('model') != MODEL:
            continue
        jobs.append(dict(key=t['key'], family='ctc', task='cell_tracking', dataset='ctc', fold=t['fold'], seed=t['seed'],
                         entrypoint=t['entrypoint'], args=t['args'], root=ctc_root,
                         result=f"{ctc_root}/outputs/02_eval_runs/unified_paper/results/{MODEL}/ctc/fold{t['fold']}/seed{t['seed']}/component_result.json",
                         requires=[str(CAMPAIGN / 'CTC_READY')], expected_peak_mib=8000))
    keys = {j['key'] for j in jobs}
    # lc25000 grouped classification reuses the lc25000 retrieval feature file.
    for j in jobs:
        if j['entrypoint'] == 'run_unified_paper_lc25000_grouped.py':
            j['requires'] = [str(OUT / 'results/uni/retrieval_clustering/lc25000/component_result.json')]
        if j['entrypoint'] == 'run_unified_paper_rxrx1.py':  # packed core archive must be fully transferred
            j['requires'] = [str(OUT / 'prepared_inputs/rxrx1_v4_complete_core.zip')]
    # Native box detection: seeds 1-4 reuse the seed0 validation search.
    bccd0 = next((j['result'] for j in jobs if j['key'] == 'uni__native_box__bccd__seed0'), None)
    for j in jobs:
        if bccd0 and j['key'].startswith('uni__native_box__bccd__seed') and j['result'] != bccd0:
            j['requires'] = [bccd0]
        # Gate jobs that need inputs staged after the initial transfer (markers written on suxin).
        if j['family'] in ('detection', 'native_detection', 'bbbc038_official'):
            j['requires'] = j['requires'] + [str(CAMPAIGN / 'INPUTS_READY')]

    # Segmentation: fresh caches for all 9 UNI cells.
    inventory = read(OUT / 'fm_segmentation_inventory.json')
    biodino = read(OUT / 'biodino_segmentation_inventory.json')['cells']
    staged_recipes = {}
    for index, cell in enumerate(inventory['cells']):
        if cell['model'] != MODEL:
            continue
        ds, split = cell['dataset'], cell['split']
        family = 'multimodal_cellseg' if ds == 'multimodal_cellseg' else 'segmentation'
        folder = (OUT / 'segmentation_cache_recovery' / MODEL / ds / split if ds == 'multimodal_cellseg'
                  else OUT / 'segmentation_cache_recovery' / MODEL / 'segmentation' / ds / split)
        recipe_path = folder / 'unified_recipe.json'
        if Path(cell['invocation']).name == 'unified_recipe.json':
            assert Path(cell['invocation']) == recipe_path, (cell['invocation'], recipe_path)
            recipe = read(recipe_path)
        else:  # cellpose / conic / monuseg: same construction as admit_unified_fm_spatial_gaps.py
            spec = next(m for m in read(OUT / 'config.json')['models'] if m['model'] == MODEL)
            ref = next(c for c in biodino if c['model'] == 'biodino_1tb_l' and c['dataset'] == ds and c['split'] == split)
            cmd = read(ref['invocation'])['command']; arg = lambda k: cmd[cmd.index(k) + 1]
            input_spec = dict(data_root_base=arg('--data-root-base'), image_size=int(arg('--feature-img-size')),
                              resize_mode=arg('--resize-mode'))
            assert input_spec == cell['input_spec'], (ds, input_spec, cell['input_spec'])
            assert arg('--probe-class-weight-mode') == cell['class_weight_mode'], ds
            recipe = dict(model=spec, dataset=ds, split=split, expected_counts=read(ref['validation'])['expected_counts'],
                          template_invocation=ref['invocation'], template_validation=ref['validation'],
                          feature_readout='last spatial layer; existing published-model normalization/channel/size adapter',
                          feature_batch_size=2, probe_batch_size=32, probe_budgets=[20, 50], training_seeds=[0, 1, 2, 3, 4],
                          seed_semantics='head initialization, dropout and shuffle; fixed cached members',
                          rerun_reason='UNI LayerScale loader fix 2026-11-06; previous caches from retest_20260918 used the broken load')
            cell['validation'] = ref['validation']
        staged_recipes[str(recipe_path)] = recipe
        write(STAGE / recipe_path.relative_to(ROOT), recipe)
        cell.update(cell=str(folder), invocation=str(recipe_path), existing=[], cache_ready=False,
                    cache_completion=str(folder / 'cache_complete.json'),
                    caches={part: str(folder / 'cache' / ds / MODEL / f'{part}.npz') for part in ('train', 'val', 'test')})
        cache_key = f'uni__spatial_cache_rerun__{ds}__{split}'
        jobs.append(dict(key=cache_key, family='segmentation_cache', task='segmentation_cache', dataset=ds,
                         entrypoint='run_unified_paper_fm_segmentation_cache.py', args=['--cell-index', str(index)],
                         result=cell['cache_completion'], requires=[str(CAMPAIGN / 'SEG_STAGE_READY')], expected_peak_mib=12000))
        for budget in (20, 50):
            for seed in range(5):
                jobs.append(dict(key=f'uni__segmentation__{ds}__{split}__E{budget}_seed{seed}', family='segmentation',
                                 task='segmentation', dataset=ds, split=split, budget=budget, seed=seed,
                                 entrypoint='run_unified_paper_segmentation.py',
                                 args=['--inventory-file', str(OUT / 'fm_segmentation_inventory.json'), '--cell-index', str(index),
                                       '--budget', str(budget), '--seed', str(seed)],
                                 result=str(OUT / 'results' / MODEL / cell.get('result_family', 'segmentation') / ds / split
                                            / f'E{budget}' / f'seed{seed}' / 'component_result.json'),
                                 requires=[cell['cache_completion']], expected_peak_mib=6000))
    write(SOUT / 'fm_segmentation_inventory.json', inventory)
    assert len({j['key'] for j in jobs}) == len(jobs)
    summary = {}
    for j in jobs:
        summary[j['family']] = summary.get(j['family'], 0) + 1
    write(STAGE / 'uni_jobs.json', dict(model=MODEL, created='2026-11-06', reason='UNI LayerScale loader fix rerun',
                                        loader_fix_sha256=read(ROOT / 'dinov3/eval/bio_frozen_eval/external_fm_source_hashes.json')['files'],
                                        jobs=jobs, counts=summary))
    print(json.dumps(dict(n_jobs=len(jobs), counts=summary), indent=1))


if __name__ == '__main__':
    main()
