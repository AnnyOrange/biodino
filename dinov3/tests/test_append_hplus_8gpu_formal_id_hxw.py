import importlib.util
import json
import os
from pathlib import Path
import time


SCRIPT = Path(__file__).resolve().parents[2] / 'scripts/append_hplus_8gpu_formal_id_hxw.py'


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data) + '\n')


def test_new_ema_export_adds_one_formal_point_once(tmp_path):
    spec = importlib.util.spec_from_file_location('append_hplus_formal', SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.RUN = tmp_path / 'run'
    module.OUT = tmp_path / 'out'
    module.MIN_WEIGHT_BYTES = 1
    run, out = module.RUN, module.OUT
    reference = module.REFERENCE
    write(out / 'config.json', dict(models=[dict(model=reference, arm='20tb_hplus',
        step=5855, kind='biodino')], selected_models=[reference], selection=dict(hplus_steps=[5855])))
    write(out / 'selected_ema_steps.json', dict(selected_models=[reference]))
    cells = []
    for index in range(9):
        recipe = out / 'segmentation_cache_recovery' / reference / f'data{index}' / 'invocation_manifest.json'
        write(recipe, dict(model=dict(model=reference, step=5855), dataset=f'data{index}'))
        cells.append(dict(model=reference, dataset=f'data{index}', split='fixed', invocation=str(recipe)))
    write(out / 'biodino_segmentation_inventory.json', dict(cells=cells))
    for filename, count in zip(module.QUEUES, (29, 7, 18, 9)):
        jobs = []
        for index in range(count):
            cell_index = index // 2 if filename == 'segmentation_queue.json' else index
            args = ['--cell-index', str(cell_index)] if filename.startswith('segmentation_') else []
            jobs.append(dict(key=f'{reference}_{filename}_{index}', model=reference,
                             args=args, result=str(out / 'results' / reference / f'{filename}_{index}')))
        write(out / filename, dict(tasks=jobs))
    write(run / 'hplus_8gpu.yaml', dict(train=dict(batch_size_per_gpu=16)))
    skipped = run / 'training_run/eval/training_6343/teacher_checkpoint.pth'
    selected = run / 'training_run/eval/training_6831/teacher_checkpoint.pth'
    skipped.parent.mkdir(parents=True)
    selected.parent.mkdir(parents=True)
    skipped.write_bytes(b'old')
    selected.write_bytes(b'checkpoint')
    old_time = time.time() - 180
    os.utime(selected, (old_time, old_time))

    assert [row['step'] for row in module.run_once()] == [6831]
    assert module.run_once() == []
    config = json.loads((out / 'config.json').read_text())
    assert len(config['models']) == 2
    assert config['selected_models'][-1] == 'biodino_20tb_hplus_ck6831'
    assert len(json.loads((out / 'biodino_segmentation_inventory.json').read_text())['cells']) == 18
    for filename, count in zip(module.QUEUES, (29, 7, 18, 9)):
        jobs = json.loads((out / filename).read_text())['tasks']
        assert len(jobs) == count * 2
        assert all(row['model'] == 'biodino_20tb_hplus_ck6831' for row in jobs[count:])
        if filename.startswith('segmentation_'):
            assert all(int(row['args'][1]) >= 9 for row in jobs[count:])
    recipe = out / 'segmentation_cache_recovery/biodino_20tb_hplus_ck6831/data0/invocation_manifest.json'
    assert json.loads(recipe.read_text())['model']['step'] == 6831
