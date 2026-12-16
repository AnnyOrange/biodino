"""Freeze and summarize the FM canonical ledger without changing evaluation state."""
import csv
import hashlib
import io
import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / 'outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924'


def main():
    source = REPORT / 'fm_canonical_paper_results.csv'
    data = source.read_bytes()
    rows = list(csv.DictReader(io.StringIO(data.decode())))
    from unified_paper_film_reporting import apply_film_results
    config = json.loads((ROOT / 'outputs/02_eval_runs/unified_paper/config.json').read_text())
    models = {model['model']: model for model in config['models']}
    film = {(r['model'], r['task'], r['dataset'], r['budget'], r['fold']): r
            for r in rows if r['dataset'] == 'film_age'}
    apply_film_results(ROOT, film, [], models)
    verified_film = []
    for key, row in film.items():
        if int(row['completed_seeds']) == 5 and row.get('protocol_verified') in (True, 'True'):
            row.update(metric_status='complete', status='部分完成', display_status='Complete')
            verified_film.append(key[0])
    verified_dense = []
    verified_segmentation = []
    results = ROOT / 'outputs/02_eval_runs/unified_paper/results'
    for row in rows:
        if row['metric_status'] == 'complete':
            continue
        if row['task'] == 'detection_proxy':
            paths = [results / row['model'] / 'detection_proxy' / row['dataset'] /
                     f'seed{seed}' / 'component_result.json' for seed in range(5)]
            if not all(path.is_file() for path in paths):
                continue
            payloads = [json.loads(path.read_text()) for path in paths]
            if not all(payload.get('seed') == seed and payload.get('batch_size') == 8 and
                       payload.get('epochs') == 5 and payload.get('model') == row['model'] and
                       Path(payload.get('prediction_path', '')).is_file() and
                       math.isfinite(payload.get('test_patch_f1', float('nan')))
                       for seed, payload in enumerate(payloads)):
                continue
            if len({payload['test_ids_sha256'] for payload in payloads}) != 1:
                continue
            verified_dense.append((row['model'], row['dataset']))
        elif row['task'] == 'segmentation':
            family = 'segmentation_refit' if row['model'] == 'genbio_pathfm' else 'segmentation'
            paths = [results / row['model'] / family / row['dataset'] / row['split_id'] /
                     f"E{row['budget']}" / f'seed{seed}' / 'component_result.json'
                     for seed in range(5)]
            if not all(path.is_file() for path in paths):
                continue
            payloads = [json.loads(path.read_text()) for path in paths]
            if not all(payload.get('model') == row['model'] and payload.get('dataset') == row['dataset'] and
                       payload.get('budget') == int(row['budget']) and payload.get('seed') == seed and
                       payload.get('sample_manifest_status') == 'verified' and
                       Path(payload.get('prediction_path', '')).is_file() and
                       Path(payload.get('sample_manifest', '')).is_file() and
                       hashlib.sha256(Path(payload['sample_manifest']).read_bytes()).hexdigest() ==
                       payload.get('sample_manifest_sha256') and
                       math.isfinite(payload.get('test', {}).get(row['metric'], float('nan')))
                       for seed, payload in enumerate(payloads)):
                continue
            manifests = [json.loads(Path(payload['sample_manifest']).read_text()) for payload in payloads]
            if len({json.dumps(manifest['samples'], sort_keys=True) for manifest in manifests}) != 1:
                continue
            verified_segmentation.append((row['model'], row['dataset'], row['budget']))
        else:
            continue
        row.update(completed_seeds='5', metric_status='complete', status='部分完成',
                   display_status='Complete', protocol_verified='True',
                   raw_result_path=json.dumps([str(path) for path in paths]))
    now = datetime.now(timezone.utc)
    out = REPORT / 'audits' / ('fm_remaining_' + now.strftime('%Y%m%dT%H%M%SZ'))
    out.mkdir(parents=True, exist_ok=False)
    (out / source.name).write_bytes(data)

    def write(name, records, fields):
        with (out / name).open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(records)

    pending = [r for r in rows if r['metric_status'] != 'complete']
    write('remaining_metric_rows.csv', pending, list(rows[0]))
    groups = defaultdict(list)
    for r in rows:
        groups[r['domain'], r['task'] if r['domain'] == 'ID' else r['dataset']].append(r)
    summary = []
    for (domain, name), group in sorted(groups.items()):
        c = Counter(r['metric_status'] for r in group)
        summary.append(dict(domain=domain, task_or_dataset=name, total=len(group),
                            complete=c['complete'], partial=c['partial'], missing=c['missing'],
                            remaining=len(group)-c['complete']))
    write('task_dataset_summary.csv', summary, list(summary[0]))
    cells = {}
    for r in pending:
        key = tuple(r[k] for k in ['domain', 'model', 'task', 'dataset', 'budget', 'fold'])
        if key not in cells:
            cells[key] = {k: r[k] for k in ['domain', 'model', 'task', 'dataset', 'budget', 'fold',
                                          'required_seeds', 'completed_seeds', 'reason']}
            cells[key]['missing_seed_count'] = max(0, int(r['required_seeds'])-int(r['completed_seeds']))
            cells[key]['metric_rows'] = 0
        cells[key]['metric_rows'] += 1
    write('remaining_cells.csv', list(cells.values()), list(next(iter(cells.values()))))
    metadata = dict(generated_utc=now.isoformat(), source=str(source),
                    source_sha256=hashlib.sha256(data).hexdigest(), rows=len(rows),
                    models=len({r['model'] for r in rows}),
                    verified_film_models=sorted(verified_film),
                    verified_dense_cells=verified_dense,
                    verified_segmentation_cells=verified_segmentation,
                    note='Canonical ledger snapshot with targeted five-seed raw-result validation for Film Age, detection proxy and segmentation. Other rows are not a fresh raw-result or process audit. Complete means metric repetitions complete; paired statistics can remain pending. Seed deficits are per task/budget/fold, not deduplicated GPU jobs. Protocol-blocked cells remain in denominator.')
    (out / 'snapshot.json').write_text(json.dumps(metadata, indent=2)+'\n')
    lines = ['# FM ID/OOD remaining work', '', metadata['generated_utc'], '', metadata['note'], '',
             '| Domain | Task/dataset | Complete | Total | Remaining |', '|---|---|---:|---:|---:|']
    lines += [f"| {r['domain']} | {r['task_or_dataset']} | {r['complete']} | {r['total']} | {r['remaining']} |" for r in summary]
    lines += ['', 'Protocol blocker: OpenPath/PCam pretraining overlap. Spheroid uses the author patch split accepted on 2026-10-31; its spatial overlap must be disclosed.',
              'Expanded inventory still includes 38 candidate families without an admitted evaluation protocol; these are outside the registered FM rows.',
              'See remaining_cells.csv for model, dataset, budget, fold, repeat deficit and original reason.']
    (out / 'README.md').write_text('\n'.join(lines)+'\n')
    print(out)
    print(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    main()
