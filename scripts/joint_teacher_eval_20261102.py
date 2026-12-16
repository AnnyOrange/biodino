"""Frozen downstream protocol and append-only discovery for joint-teacher training.

This module performs metadata work only. It never launches an evaluation.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import json
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / 'outputs/01_training_runs/joint_teacher_corrca_20tb_nogram74663_qi_20261102/train'
OUT = ROOT / 'outputs/02_eval_runs/joint_teacher_corrca_20261102'
TEMPLATE = ROOT / 'outputs/02_eval_runs/seven_family_100tb_1pb_20261029'
PYTHON = '/mnt/huawei_deepcad/eval_envs/retest_20260918_v2/bin/python'
BASELINE = ROOT / 'outputs/02_eval_runs/l20tb_selected29_20261019/assets/20tb_distill_lw5'
REFERENCE = ROOT / 'outputs/01_training_runs/HS6_L_robust_biosafe256_gb1024_lr1e4_wu3_tw30_nosig_e15_5tb_mix1m03_5tv107_8x5090zxr_20260907'
ALLOWED = {'5090-zxr'}  # qi's eight devices are reserved for this campaign's training.
MAIN_FAMILIES = ('classification', 'regression', 'retrieval', 'clustering', 'segmentation')
SCOPE = ('Fixed 55 task/dataset cells: five primary families (50 cells), with native '
         'detection and detection proxies reported separately. Segmentation E20; '
         'native E10; proxy E5; prescribed seeds 0-4 and PanNuke three folds. '
         'Corrected LC25000 grouped split and Multimodal author-public52. '
         'Not complete V4; not numerically interchangeable with historical43 or screening45 E50.')


def read(path):
    return json.loads(Path(path).read_text())


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def signature(path):
    s = Path(path).stat()
    return dict(size=s.st_size, mtime_ns=s.st_mtime_ns, inode=s.st_ino)


def identify(model, checkpoint, config, step, role, origin_checkpoint=None):
    checkpoint, config = Path(checkpoint).resolve(), Path(config).resolve()
    before = signature(checkpoint)
    digest = sha(checkpoint)
    if signature(checkpoint) != before:
        raise RuntimeError(f'Checkpoint is still changing: {checkpoint}')
    return dict(model=model, checkpoint=str(checkpoint), train_config=str(config),
                checkpoint_sha256=digest, train_config_sha256=sha(config),
                checkpoint_stat=before, kind='biodino', step=step, min_free_mib=8000,
                role=role, origin_checkpoint=origin_checkpoint,
                phase_optimizer_updates=step - origin_checkpoint if role == 'new_stage' and origin_checkpoint is not None else 0,
                selection_note='Frozen before this campaign; no test-based checkpoint selection.')


def verify_sources(out):
    for name, expected in read(out / 'scientific_source_hashes.json').items():
        if sha(name) != expected:
            raise RuntimeError(f'Scientific source changed; audit required: {name}')


def teacher_provenance(train):
    """Carry the declared external pretraining limits without changing test membership."""
    manifest = Path(train).parent / 'teacher_manifest.json'
    if not manifest.exists():
        return dict(status='teacher_manifest_not_yet_present', path=str(manifest))
    payload = read(manifest)
    teachers, limits = [], []
    for teacher in payload['teachers']:
        provenance = teacher.get('provenance', {})
        teachers.append(dict(name=teacher['name'], weights_sha256=teacher.get('weights_sha256'),
                             provenance=provenance))
        overlap = provenance.get('known_evaluation_overlap')
        if overlap:
            limits.append(dict(teacher=teacher['name'], known_evaluation_overlap=overlap,
                               affected_locked_datasets=['pcam'] if 'pcam' in overlap.lower() else [],
                               independent_generalization_claim_allowed=False))
    return dict(status='declared_manifest_provenance', teacher_manifest=str(manifest),
                teacher_manifest_sha256=sha(manifest), teachers=teachers,
                evaluation_claim_limits=limits,
                scoring_policy='Preserve all55 locked cells and scores; overlapping-source cells are descriptive, not independent-generalization evidence.')


def prioritize_tasks(tasks, models):
    """New exports lead old controls within the canonical queue's seed tier.

    Keep full task coverage. A small fixed classification task provides each new
    export's first scored check; no task is dropped and active jobs are untouched.
    """
    by_name = {model['model']: model for model in models}
    def order(task):
        model = by_name[task['model']]
        new_stage = model.get('role') == 'new_stage'
        return (task['task'] in ('box_detection', 'detection_proxy'),
                not new_stage,
                not (task['task'] == 'classification' and task['dataset'] == 'breastmnist'),
                model['step'] if new_stage else task['model'] != 'joint_corrca_baseline_lw5_79543')
    tasks.sort(key=order)


def initialize(out=OUT, train=TRAIN):
    out, train = Path(out).resolve(), Path(train).resolve()
    for sub in ('locks', 'states', 'logs', 'results', 'template'):
        (out / sub).mkdir(parents=True, exist_ok=True)
    if (out / 'config.json').exists():
        if read(out / 'campaign.json')['training_root'] != str(train):
            raise ValueError('Refusing to change an existing campaign training root')
        verify_sources(out)
        return
    source_hashes = read(TEMPLATE / 'scientific_source_hashes.json')
    for name, expected in source_hashes.items():
        if sha(name) != expected:
            raise RuntimeError(f'Existing scientific protocol is not intact: {name}')
    source_cfg = read(TEMPLATE / 'config.json')
    old = source_cfg['models'][0]['model']
    tasks = [t for t in read(TEMPLATE / 'queue.json')['tasks'] if t['model'] == old]
    cells = [c for c in read(TEMPLATE / 'biodino_segmentation_inventory.json')['cells'] if c['model'] == old]
    assert len(tasks) == 115 and len(cells) == 9
    recipes = {c['invocation']: read(c['invocation']) for c in cells}
    ref = Path('/home/lxy/20tb_expanded_tasks_20261029/all55_scores.csv')
    protocol = [dict(family=r['family'], dataset=r['dataset']) for r in csv.DictReader(ref.open())]
    assert len(protocol) == 55 and sum(r['family'] in MAIN_FAMILIES for r in protocol) == 50
    cfg = copy.deepcopy(source_cfg)
    cfg.update(scope=SCOPE, models=[], tasks=[t for t in cfg['tasks']
               if any(t['dataset'] == r['dataset'] and t['task'] == r['family'] for r in protocol)],
               main_families=list(MAIN_FAMILIES), supplementary_families=['native_detection', 'detection_proxy'])
    write(out / 'template/frozen.json', dict(model=old, tasks=tasks, cells=cells, recipes=recipes,
                                            source_root=str(TEMPLATE), protocol=protocol))
    write(out / 'native_detection_config.json', read(TEMPLATE / 'native_detection_config.json'))
    write(out / 'scientific_source_hashes.json', source_hashes)
    write(out / 'campaign.json', dict(training_root=str(train), origin_checkpoint=74663,
          final_checkpoint=79543, total_optimizer_updates=4880,
          expected_first_export=75151, required_observation_checkpoints=[76615],
          evaluation_priority='new-stage primary tasks before historical controls within each unchanged seed tier; every115-job protocol retained',
          checkpoint_numbering='absolute zero-based iteration; new updates = checkpoint -74663',
          scope=SCOPE, evaluation_hosts=sorted(ALLOWED), launch_authorized=False,
          baseline_reference_note='Historical strong5TB no-GRAM/19519, not registry5TB/26351.',
          template_sha256=sha(out / 'template/frozen.json')))
    write(out / 'biodino_segmentation_inventory.json', dict(cells=[], scope=SCOPE))
    write(out / 'queue.json', dict(tasks=[], scope=SCOPE))
    write(out / 'config.json', cfg)


def add_model(out, spec):
    """Publish config/inventory before queue, preserving existing model indexes."""
    out = Path(out)
    cfg, inv, queue = (read(out / n) for n in
                       ('config.json', 'biodino_segmentation_inventory.json', 'queue.json'))
    existing = next((m for m in cfg['models'] if m['model'] == spec['model']), None)
    if existing:
        if existing['checkpoint_sha256'] != spec['checkpoint_sha256']:
            raise ValueError('An already registered checkpoint changed')
        if sum(t['model'] == spec['model'] for t in queue['tasks']) == 115:
            return False
        # Config and inventory publish before queue. Recover an interrupted
        # publication without losing or renumbering any earlier model's cells.
        own_cells = [i for i, c in enumerate(inv['cells']) if c['model'] == spec['model']]
        if own_cells and own_cells != list(range(own_cells[0], len(inv['cells']))):
            raise RuntimeError('Interrupted registration is not the inventory tail; audit needed')
        cfg['models'] = [m for m in cfg['models'] if m['model'] != spec['model']]
        inv['cells'] = [c for c in inv['cells'] if c['model'] != spec['model']]
        queue['tasks'] = [t for t in queue['tasks'] if t['model'] != spec['model']]
    frozen = read(out / 'template/frozen.json')
    if sha(out / 'template/frozen.json') != read(out / 'campaign.json')['template_sha256']:
        raise ValueError('Frozen evaluation template changed')
    old, new = frozen['model'], spec['model']
    def remap(value):
        if isinstance(value, str):
            return value.replace(frozen['source_root'], str(out)).replace(old, new)
        if isinstance(value, list): return [remap(v) for v in value]
        if isinstance(value, dict): return {k: remap(v) for k, v in value.items()}
        return value
    offset = len(inv['cells'])
    for source in frozen['cells']:
        cell = remap(source)
        cell.update(existing=[], cache_ready=False, cache_revision='Fresh extraction; fixed same55 protocol.')
        recipe = remap(frozen['recipes'][source['invocation']])
        recipe['model'] = spec
        if cell['dataset'] == 'multimodal_cellseg':
            assert cell['split'] == 'neurips22-author-public52-v2'
            assert recipe['expected_counts'] == dict(train=1000, val=101, test=52)
        write(cell['invocation'], recipe)
        inv['cells'].append(cell)
    for source in frozen['tasks']:
        task = remap(source)
        task.update(entrypoint='run_unified_paper_joint_teacher_20261102.py',
                    args=['--campaign', str(out), '--job-key', task['key']],
                    allowed_hosts=sorted(ALLOWED))
        args = task['runner_args']
        if '--cell-index' in args:
            i = args.index('--cell-index') + 1
            args[i] = str(int(args[i]) + offset)
        task['runner_args'] = [a for a in args if a != '--recover-existing']
        queue['tasks'].append(task)
    cfg['models'].append(spec)
    prioritize_tasks(queue['tasks'], cfg['models'])
    assert len({t['key'] for t in queue['tasks']}) == len(queue['tasks'])
    write(out / 'config.json', cfg)
    write(out / 'biodino_segmentation_inventory.json', inv)
    write(out / 'queue.json', queue)
    return True


def prepare_baselines(out=OUT):
    registered = {m['model']: m for m in read(out / 'config.json')['models']}
    definitions = [
        ('joint_corrca_baseline_lw5_79543', BASELINE / 'teacher_checkpoint.pth', BASELINE / 'config.yaml', 79543, 'historical_lw5_control'),
        ('joint_corrca_reference_5tb_19519', REFERENCE / 'eval/training_19519/teacher_checkpoint.pth', REFERENCE / 'config.yaml', 19519, 'strong_5tb_reference'),
    ]
    for name, checkpoint, config, step, role in definitions:
        if name in registered:
            add_model(out, registered[name])
        else:
            spec = identify(name, checkpoint, config, step, role)
            if role == 'historical_lw5_control':
                assert spec['checkpoint_sha256'] == 'f63544ca11ab72d7c3e05b5765c613ebc9d6374ba45ee5ca0c619eaa2f4cc423'
            add_model(out, spec)


def discover(out=OUT, min_age=30):
    """Require two identical observations, age and a stable hash before enqueue."""
    out = Path(out)
    train = Path(read(out / 'campaign.json')['training_root'])
    statefile = out / 'discovery.json'
    state = read(statefile) if statefile.exists() else dict(observations={})
    cfg = read(out / 'config.json')
    known = {m['model']: m for m in cfg['models']}
    added, pending = [], []
    for checkpoint in sorted((train / 'eval').glob('training_*/teacher_checkpoint.pth')):
        step = int(checkpoint.parent.name.split('_')[-1])
        model = f'joint_corrca_phase_ck{step}'
        if model in known:
            add_model(out, known[model])
            continue
        sig = signature(checkpoint)
        old = state['observations'].get(str(checkpoint))
        state['observations'][str(checkpoint)] = sig
        config = train / 'config.yaml'
        if old != sig or sig['size'] == 0 or time.time_ns() - sig['mtime_ns'] < min_age * 1e9 or not config.is_file():
            pending.append(dict(step=step, reason='Await stable checkpoint and training config'))
            continue
        spec = identify(model, checkpoint, config, step, 'new_stage', read(out / 'campaign.json')['origin_checkpoint'])
        spec['training_provenance'] = teacher_provenance(train)
        add_model(out, spec)
        added.append(model)
    state.update(time=time.time(), added=added, pending=pending)
    write(statefile, state)
    return state
