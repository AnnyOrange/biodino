#!/usr/bin/env python3
"""Reconcile the supplied 7B reports and build E20 and Fig. 3 comparison tables."""
import ast
import csv
import ctypes
import hashlib
import io
import itertools
import json
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path
import re
import statistics
import tarfile

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / 'outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924'
INPUT = REPORT / '7b_collab'
ARCHIVE_NAME = 'dino_vae_7b_e4880ld094_26383.tar.zst'
PREVIOUS = REPORT / 'collab_7b_e4880_ld094_20261124'
OUT = REPORT / '7b_collab_unified_20261125'
FM = REPORT / 'fm18_idtongji'
ID94 = 'e4880ld094_26383'
ID98 = 'E4880_26383'
BASELINE_L = 'biodino_20tb_lw5_best'
OPENPATH_PCAM = ROOT / 'outputs/02_eval_runs/unified_paper/diagnostics/openpath_pcam_pretraining_overlap/component_result.json'
OLD_POINTS = ('13311', '21503', '29695', '37887', '46079')
TASKS = {
    '分类': 'classification', '回归': 'regression', '检索': 'retrieval',
    '聚类': 'clustering', '分割': 'segmentation', '检测': 'detection_proxy',
    '跟踪': 'cell_tracking', '三维检测': 'centroid_detection_3d',
    '检测/分类/分割': 'nuclei_detection_segmentation',
}
PRIMARY = {
    'classification': 'balanced_accuracy', 'regression': 'r2', 'retrieval': 'recall_at_1',
    'clustering': 'nmi', 'segmentation': 'mDice', 'detection_proxy': 'test_patch_f1',
}
REGRESSION = ('bbbc005', 'bbbc013', 'conic-cell-count', 'livecell-cell-count', 'allen-cell-volume')
R2_POINTS = (
    '21503', 'dinov3_22527', 'dinov3_23551', 'history13311_22527', 'history13311_23551',
    'dinov3_hoptimus0_22527', 'dinov3_hoptimus0_23551', 'dinov3_pathfm_22527',
    'dinov3_pathfm_23551', 'ctrl_22527', 'ctrl_23551',
)
FIELDS = [
    'point', 'checkpoint_step', 'campaign', 'domain', 'task', 'dataset', 'metric', 'budget',
    'fold', 'seed', 'seed_set', 'aggregation', 'value', 'sd', 'unit', 'direction',
    'evidence', 'protocol', 'n_train', 'n_test', 'split_sha256', 'result_sha256',
    'source', 'source_line',
]
METRIC_NAMES = {
    'balanced accuracy': 'balanced_accuracy', 'macro-AUROC': 'macro_auc', 'MAE': 'mae',
    'Recall@1': 'recall_at_1', 'NMI': 'nmi', 'mDice': 'mDice', 'TRA': 'TRA',
    'patch F1': 'test_patch_f1', 'DSB mean precision': 'dsb_mean_precision',
    'bbox AP50:95': 'bbox_ap_50_95', 'F1': 'centroid_f1', 'AP50:95': 'bbox_ap_50_95',
    'precision': 'precision', 'recall': 'recall', 'ari': 'ari',
    'cluster_accuracy': 'cluster_accuracy', 'auroc': 'auroc',
}
GLOBAL_METRICS = {
    'accuracy', 'label_accuracy', 'balanced_accuracy', 'macro_f1', 'micro_f1',
    'macro_auc', 'micro_auc', 'macro_average_precision', 'micro_average_precision',
    'r2', 'spearman', 'mae', 'wortmannin_r2', 'wortmannin_spearman', 'wortmannin_mae',
    'ly294002_r2', 'ly294002_spearman', 'ly294002_mae',
}
def sha(data):
    return hashlib.sha256(data).hexdigest()


def relative(path):
    return str(path.relative_to(REPORT))


def read_csv(path):
    with path.open(encoding='utf-8', newline='') as handle:
        return list(csv.DictReader(handle))


def write_csv(name, rows, fields=None):
    with (OUT / name).open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def tables(text):
    """Yield one-based source line numbers with the clean cells of each Markdown table."""
    block = []
    for number, line in enumerate(text.splitlines(), 1):
        if not line.startswith('|'):
            if block:
                yield block
                block = []
            continue
        cells = [cell.strip().replace('**', '') for cell in line.strip().strip('|').split('|')]
        if all(re.fullmatch(r'[:\s-]+', cell) for cell in cells):
            continue
        block.append((number, cells))
    if block:
        yield block


def table_by_header(text, header):
    (match,) = [block for block in tables(text) if block[0][1][:len(header)] == header]
    return match


def read_delivery():
    raw = (INPUT / ARCHIVE_NAME).read_bytes()
    lib = ctypes.CDLL('libzstd.so.1')
    lib.ZSTD_decompressBound.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
    lib.ZSTD_decompressBound.restype = ctypes.c_ulonglong
    lib.ZSTD_decompress.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t]
    lib.ZSTD_decompress.restype = ctypes.c_size_t
    lib.ZSTD_isError.argtypes = [ctypes.c_size_t]
    lib.ZSTD_isError.restype = ctypes.c_uint
    bound = lib.ZSTD_decompressBound(raw, len(raw))
    if not 0 < bound < 128 * 1024 * 1024:
        raise ValueError(f'Unexpected archive size bound: {bound}')
    buffer = ctypes.create_string_buffer(bound)
    size = lib.ZSTD_decompress(buffer, bound, raw, len(raw))
    if lib.ZSTD_isError(size):
        raise ValueError('Invalid collaborator zstd archive')
    with tarfile.open(fileobj=io.BytesIO(buffer.raw[:size])) as archive:
        members = {}
        for member in archive:
            if member.isfile():
                folder, name = member.name.split('/', 1)
                assert folder == ARCHIVE_NAME[:-8]
                assert name not in members and '..' not in Path(name).parts
                members[name] = archive.extractfile(member).read()
    return raw, members


def markdown_matrix(text, header):
    block = table_by_header(text, header)
    columns = block[0][1]
    points = columns[len(header):]
    stop = next((i for i, point in enumerate(points) if point in ('最佳', '完成情况')), len(points))
    points = points[:stop]
    for line, fields in block[1:]:
        assert len(fields) == len(columns), (line, fields)
        for point, value in zip(points, fields[len(header):]):
            yield line, fields[:len(header)], point, value


def canonical_metric(label):
    label = label.replace('（', '(').replace('）', ')').strip(' ↑↓')
    return next(value for key, value in METRIC_NAMES.items() if label == key or label.startswith(key + ' ') or label.startswith(key + '('))


def primary_rows(text, header):
    for line, (family, dataset, label), point, value in markdown_matrix(text, header):
        task = TASKS[family]
        dataset = dataset.rstrip(' *')
        if dataset == 'bbbc038-official':
            task = 'instance_segmentation'
        if dataset == 'bccd':
            task = 'box_detection'
        yield line, point, task, dataset, canonical_metric(label), Decimal(value)


def result(point, campaign, domain, task, dataset, metric, value, source, line, **details):
    step = re.search(r'(\d{4,5})$', point)
    unit = 'raw' if metric.endswith('mae') or metric in ('silhouette_cosine',) else 'fraction'
    if task == 'detection_proxy':
        unit = 'percent'
    row = {
        'point': point, 'checkpoint_step': step[1] if step else '', 'campaign': campaign,
        'domain': domain, 'task': task, 'dataset': dataset, 'metric': metric, 'value': str(value),
        'unit': unit, 'direction': 'lower' if metric.endswith('mae') else 'higher',
        'source': source, 'source_line': line, 'evidence': 'reported',
    }
    row.update(details)
    assert set(row) <= set(FIELDS), row
    return row


def report_cohort(point, task, multi=False):
    if task in ('classification', 'regression', 'retrieval', 'source_detection'):
        return dict(seed_set='deterministic', aggregation='reported_result')
    if multi:
        return dict(
            seed_set='4' if task == 'cell_tracking' else '0-4',
            aggregation='five_fold_mean' if task == 'cell_tracking' else 'seed_mean',
        )
    if task == 'centroid_detection_3d':
        return dict(seed_set='0-4' if point == ID94 else 'bundled_per_protocol',
                    aggregation='seed_mean')
    return dict(seed=0, seed_set='0', aggregation='reported_result')


def reported_main(row, campaign, source, multi=False):
    line, point, task, ds, metric, value = row
    details = report_cohort(point, task, multi)
    if task == 'segmentation':
        details.update(budget='E20/E50 mean', fold='three rotations' if ds == 'pannuke' else '',
                       aggregation='reported_budget_mean')
    elif task == 'instance_segmentation':
        details.update(budget='50', fold='stage1+stage2', aggregation='stage_mean')
    elif task == 'cell_tracking':
        details.update(fold='0-4', aggregation='five_fold_mean')
    elif task == 'nuclei_detection_segmentation':
        details.update(fold='2-5', aggregation='four_fold_mean')
    return result(point, campaign, 'ID', task, ds, metric, value, source, line, **details)


def report_1106(text):
    source = '7b_collab/1106.md'
    cohort = 'ssl_ld098_1106'
    rows = [reported_main(row, cohort, source, multi=True)
            for row in primary_rows(text, ['任务类', '数据集', '指标'])]
    for b in ('20', '50'):
        for line, (ds,), point, value in markdown_matrix(text, [f'数据集（E{b}）']):
            rows.append(result(point, cohort, 'ID', 'segmentation', ds, 'mDice', Decimal(value),
                               source, line, budget=b, seed_set='0-4',
                               fold='three rotations' if ds == 'pannuke' else '',
                               aggregation='seed_mean'))
    for line, (fold,), point, value in markdown_matrix(text, ['BBBC038 实例分割（DSB mean precision）']):
        rows.append(result(point, cohort, 'ID', 'instance_segmentation', 'bbbc038-official',
                           'dsb_mean_precision', Decimal(value), source, line, budget='50', fold=fold,
                           seed_set='0-4', aggregation='seed_mean'))
    for block in tables(text):
        if block[0][1] != ['数据集', '指标', *OLD_POINTS]:
            continue
        for line, (ds, label, *values) in block[1:]:
            task = 'detection_proxy' if ds in ('bbbc038', 'conic', 'livecell') else 'clustering'
            for point, value in zip(OLD_POINTS, values):
                mean, sd = map(Decimal, value.split('±'))
                metric = canonical_metric(label)
                if task == 'detection_proxy' and metric in ('precision', 'recall'):
                    metric = f'test_patch_{metric}'
                rows.append(result(point, cohort, 'ID', task, ds, metric, mean, source, line,
                                   sd=str(sd), seed_set='0-4', aggregation='seed_mean'))
    optional = {
        'X-ray / PXCT (kNN10)': ('OOD', 'source_detection', 'xray', 'auroc', '', 'deterministic'),
        'Cryo-EM (kNN10)': ('OOD', 'source_detection', 'cryo', 'auroc', '', 'deterministic'),
        'Spheroid LSFM （三维中心检测）': ('ID', 'centroid_detection_3d', 'spheroid_lsfm', 'centroid_f1', '', 'bundled_per_protocol'),
        'NuCLS（只有第 4、5 折，共 2–5 折）': ('ID', 'nuclei_detection_segmentation', 'nucls_qc', 'bbox_ap_50_95', '4-5', 'unspecified'),
    }
    block = table_by_header(text, ['数据集', '指标', *OLD_POINTS, '完成情况'])
    for line, (original, _, *values, status) in block[1:]:
        domain, task, ds, metric, folds, seeds = optional[original]
        for point, value in zip(OLD_POINTS, values):
            rows.append(result(point, cohort, domain, task, ds, metric, Decimal(value), source, line,
                               fold=folds, seed_set=seeds, aggregation='fold_mean_partial' if status == '部分' else 'reported_result'))
    return rows


def report_r2(text):
    return [
        result(point, 'seed0_1112_1120', 'ID', 'regression', fields[0].rstrip(' †'), 'r2',
               Decimal(value), '7b_collab/1112.md', line, seed_set='deterministic',
               aggregation='reported_result')
        for line, fields in table_by_header(text, ['数据集', '21503', 'A 22527'])[1:]
        for point, value in zip(R2_POINTS, fields[1:])
    ]


def report_1113(text):
    block = table_by_header(text, ['数据集', '官方 7B MAE（我们）', '官方 7B MAE（合作方）'])
    scope = 'regression_protocol_audit_1113'
    rows = []
    for line, (ds, collab_mae, peer_mae, _, collab_r2, rerun, prior) in block[1:]:
        values = (
            ('official_7b_collaborator_21503_config', 'mae', collab_mae, 'reported_result'),
            ('official_7b_peer_in_collaborator_report', 'mae', peer_mae, 'reported_peer_reference'),
            ('official_7b_collaborator_21503_config', 'r2', collab_r2, 'reported_result'),
            ('21503', 'mae', rerun, 'rerun'),
            ('21503', 'mae', prior, 'historical_reference'),
        )
        rows.extend(result(point, scope, 'ID', 'regression', ds, metric, Decimal(value),
                           '7b_collab/1113.md', line, seed_set='deterministic', aggregation=agg)
                    for point, metric, value, agg in values)
    return rows


def dictated(line):
    block = line[line.index('{'):]
    return json.loads(block) if line.startswith('COMPLETE {"') else ast.literal_eval(block)


def log_observations(members):
    prefix = 'eval/acceptance/'
    jobs = {
        Path(name).stem: json.loads(content)
        for name, content in members.items() if name.startswith(prefix + 'jobs/') and name.endswith('.json')
    }
    assert len(jobs) == 79 and all(j['status'] == 'PASS' and j['exit_code'] == 0 for j in jobs.values())
    identity = json.loads(members[prefix + 'identity.json'])
    data_report = json.loads(members[prefix + 'data_report.json'])
    assert data_report['status'] == 'PASS' and data_report['checked'] == data_report['required']
    rows = []
    for key, receipt in sorted(jobs.items()):
        log_path = prefix + 'logs/' + key + '.log'
        content = members[log_path].decode('utf-8')
        source = f'7b_collab/{ARCHIVE_NAME}!/{log_path}'
        row_count_before = len(rows)

        def add(task, ds, values, line, *, seed='', fold='', budget='', n_test='', **meta):
            for metric, value in values.items():
                rows.append(result(
                    ID94, 'ld094_e4880_logs', 'ID', task, ds, metric, value, source, line,
                    evidence='log', seed=seed, seed_set=str(seed) if seed != '' else 'deterministic',
                    aggregation='single_fit', budget=budget, fold=fold, n_test=n_test,
                    result_sha256=receipt['result_sha256'], **meta,
                ))

        for line_number, line in enumerate(content.splitlines(), 1):
            if 'COMPLETE' not in line:
                continue
            if '__global__' in key and line.startswith('COMPLETE {'):
                obj = dictated(line)
                add(obj['task'], obj['dataset'], {k: v for k, v in obj.items() if k in GLOBAL_METRICS},
                    line_number, protocol=obj['protocol'], n_train=obj['n_train'],
                    n_test=obj['n_test'], split_sha256=obj['split_sha256'])
            elif key.endswith('__global__lc25000') and line.startswith('COMPLETE biodino_7b lc25000 '):
                add('classification', 'lc25000', dictated(line), line_number)
            elif key.startswith('seg_') and line.startswith('COMPLETE biodino_7b '):
                _, _, ds, b, seed, value = line.split()
                path_ds, split, path_b, *_ = receipt['artifacts'][0].split('/segmentation/')[1].split('/')
                assert (ds, 'E' + b) == (path_ds, path_b)
                add('segmentation', ds, {'mDice': float(value)}, line_number,
                    seed=int(seed), budget=b, fold=split)
            elif '__retrieval_clustering__' in key:
                ds = key.split('__')[-1]
                if 'CLUSTER COMPLETE biodino_7b' in line or line.startswith('COMPLETE CLUSTER biodino_7b'):
                    stem = line.split('{', 1)[0].split()
                    if '{' in line:
                        seed = int(stem[-1])
                        values = dictated(line)
                    else:
                        seed, value = stem[-2:]
                        values = {'nmi': float(value)}
                    add('clustering', ds, values, line_number, seed=int(seed))
                elif '{' in line and 'recall_at_1' in line:
                    add('retrieval', ds, dictated(line), line_number)
            elif '__detection_proxy__' in key and line.startswith('COMPLETE biodino_7b '):
                _, _, seed, value = line.split()
                ds = key.split('__')[2]
                add('detection_proxy', ds, {'test_patch_f1': float(value)}, line_number, seed=int(seed), budget='5')
            elif '__native_box__' in key and line.startswith('COMPLETE NATIVE BOX '):
                obj = dictated(line)
                add('box_detection', key.split('__')[2], {k: v for k, v in obj.items() if k.startswith('bbox_ap')},
                    line_number, seed=0, budget='10', n_test=obj['evaluated_images'])
            elif '__bbbc038_official__' in key and line.startswith('COMPLETE '):
                obj = dictated(line)
                for stage in ('stage1', 'stage2'):
                    add('instance_segmentation', 'bbbc038-official', obj[stage]['metrics'],
                        line_number, seed=0, fold=stage, budget='50', n_test=obj[stage]['n_test'])
            elif '__nucls_qc__' in key and line.startswith('COMPLETE NUCLS '):
                obj = dictated(line)
                fold = re.search(r'fold(\d)', key)[1]
                values = {k: v for k, v in obj.items() if k.startswith(('bbox_ap', 'matched_mask', 'matched_classification', 'detection_f1'))}
                add('nuclei_detection_segmentation', 'nucls_qc', values, line_number,
                    seed=0, fold=fold, budget='10', n_test=obj['evaluated_images'])
            elif '__ctc__' in key and line.startswith('COMPLETE {'):
                add('cell_tracking', 'ctc', dictated(line), line_number,
                    seed=0, fold=re.search(r'fold(\d)', key)[1])
            elif '__spheroid_official__' in key and line.startswith('SEED COMPLETE '):
                obj = dictated(line)
                obj['centroid_f1'] = obj.pop('f1')
                add('centroid_detection_3d', 'spheroid_lsfm',
                    {k: obj[k] for k in ('centroid_f1', 'precision', 'recall')},
                    line_number, seed=int(line.split('{')[0].split()[-1]))
        assert len(rows) > row_count_before or key.startswith('cache_'), key
    return rows, jobs, identity, data_report


def result_key(row):
    return tuple(str(row.get(field, '')) for field in FIELDS[:12])


def deduplicate(rows):
    unique = {}
    for row in rows:
        key = result_key(row)
        previous = unique.get(key)
        if previous:
            assert Decimal(previous['value']) == Decimal(row['value']), (previous, row)
            if 'sd' not in row:
                continue
        unique[key] = row
    return list(unique.values())


def within_rounding(actual, displayed):
    shown = Decimal(displayed)
    return abs(float(actual) - float(shown)) <= 0.5 * 10 ** shown.as_tuple().exponent + 1e-10


def compare_reports(a, b):
    def index(rows):
        return {tuple(row[1:5]): row[5] for row in rows}
    left, right = index(a), index(b)
    overlap = left.keys() & right.keys()
    different = [key for key in sorted(overlap) if left[key] != right[key]]
    return {'left_cells': len(left), 'right_cells': len(right), 'shared': len(overlap),
            'different': [list(key) + [str(left[key]), str(right[key])] for key in different]}


def measured_aggregates(log_rows, latest_main):
    """Aggregate only over the stated seed/fold axes. Preserve exact single fits separately."""
    grouped = defaultdict(list)
    for row in log_rows:
        key = (row['task'], row['dataset'], row['metric'], row['budget'])
        grouped[key].append(row)
    values = {}
    audit = []
    for (task, ds, metric, b), rows in grouped.items():
        is_cluster = task == 'clustering'
        is_spheroid = task == 'centroid_detection_3d'
        if is_cluster or is_spheroid:
            assert {row['seed'] for row in rows} == set(range(5)), (ds, metric)
        cohorts = {}
        if not is_spheroid:
            matching = [float(row['value']) for row in rows if row['seed'] in ('', 0)]
            if matching:
                cohorts['publication'] = matching
        if is_cluster or is_spheroid:
            cohorts['five_seed'] = [float(row['value']) for row in rows]
        for cohort, samples in cohorts.items():
            entry = dict(value=statistics.mean(samples), sd=statistics.stdev(samples) if cohort == 'five_seed' else '',
                         source=';'.join(sorted({row['source'] for row in rows})))
            values[task, ds, metric, b, cohort] = entry
    for _, point, task, ds, metric, shown in latest_main:
        if point != ID94:
            continue
        budget = {'detection_proxy': '5', 'instance_segmentation': '50',
                  'box_detection': '10', 'nuclei_detection_segmentation': '10'}.get(task, '')
        cohort = 'five_seed' if task == 'centroid_detection_3d' else 'publication'
        if task == 'segmentation':
            actual = statistics.mean(values[task, ds, metric, b, cohort]['value'] for b in ('20', '50'))
        elif (task, ds, metric, budget, cohort) in values:
            actual = values[task, ds, metric, budget, cohort]['value']
        else:
            audit.append({'task': task, 'dataset': ds, 'metric': metric, 'reported': str(shown),
                          'from_log': '', 'status': 'report_only'})
            continue
        audit.append({'task': task, 'dataset': ds, 'metric': metric, 'reported': str(shown),
                      'from_log': actual, 'status': 'within_rounding' if within_rounding(actual, str(shown)) else 'different'})
    assert len(audit) == 59
    assert all(row['status'] != 'different' for row in audit), [row for row in audit if row['status'] == 'different']
    return values, audit


def reference_scores(fm_names):
    reference = {'mean': {}, 'seed0': {}}
    models = fm_names + [BASELINE_L]
    for row in read_csv(FM / 'fm18_id_mean_std_long.csv'):
        task, ds, m, metric, b = (row[k] for k in ('task', 'dataset', 'model', 'metric', 'budget'))
        if not row['value'] or m not in models or row['invalid_reason']:
            continue
        if task == 'segmentation' and ds == 'pannuke' and row['fold'] != 'mean_of_3_rotations':
            continue
        if task == 'instance_segmentation' and ds == 'bbbc038-official':
            b = '50'
        reference['mean'].setdefault((task, ds, metric, b, m), []).append(float(row['value']))
    # The canonical BCCD table pre-dates the replacement of the UNI fits.
    fixed_uni = ROOT / 'outputs/02_eval_runs/unified_paper/results/uni/native_box/bccd'
    scores = [json.loads((fixed_uni / f'seed{i}/component_result.json').read_text())['metrics']['bbox_ap_50_95']
              for i in range(5)]
    reference['mean']['box_detection', 'bccd', 'bbox_ap_50_95', '', 'uni'] = scores
    scope = set(PRIMARY) | {'instance_segmentation', 'box_detection', 'cell_tracking',
                            'nuclei_detection_segmentation', 'centroid_detection_3d'}
    for row in read_csv(REPORT / 'paper_results.csv'):
        t, ds, m, metric, b = (row[k] for k in ('task', 'dataset', 'model', 'metric', 'budget'))
        if t not in scope or m not in models or not row['value'] or row['domain'] != 'ID':
            continue
        if m == 'uni' and t in ('nuclei_detection_segmentation', 'centroid_detection_3d'):
            continue  # UNI's older runs in these scopes did not load LayerScale.
        if t == 'instance_segmentation' and ds == 'bbbc038-official':
            b = '50'
        key = (t, ds, metric, b, m)
        if t in ('nuclei_detection_segmentation', 'centroid_detection_3d'):
            reference['mean'].setdefault(key, []).append(float(row['value']))
        if t in ('classification', 'regression', 'retrieval'):
            reference['seed0'].setdefault(key, []).append(float(row['value']))
            continue
        seeds = dict(zip(json.loads(row['seed_ids'] or '[]'), json.loads(row['seed_values'] or '[]')))
        if 0 in seeds:
            reference['seed0'].setdefault(key, []).append(float(seeds[0]))
    reference['seed0']['box_detection', 'bccd', 'bbox_ap_50_95', '', 'uni'] = scores[:1]
    livecell = ROOT / 'outputs/02_eval_runs/unified_paper/results/dinov2/segmentation/livecell/formal-static-v1/E20/seed0/component_result.json'
    reference['seed0']['segmentation', 'livecell', 'mDice', '20', 'dinov2'] = [
        float(json.loads(livecell.read_text())['test']['mDice'])
    ]
    openpath = json.loads(OPENPATH_PCAM.read_text())
    assert (openpath['model'], openpath['dataset'], openpath['pretraining_test_overlap']) == ('openpath', 'pcam', True)
    for scores_by_task in reference.values():
        scores_by_task['classification', 'pcam', 'balanced_accuracy', '', 'openpath'] = [
            openpath['balanced_accuracy']
        ]
    # Allen's MAE is in each component even though the reporting table selects R².
    for row in read_csv(REPORT / 'paper_results.csv'):
        if row['dataset'] != 'allen-cell-volume' or row['model'] not in models or row['metric'] != 'r2':
            continue
        path = Path(row['raw_result_path'] or row['result'])
        if path.is_file():
            data = json.loads(path.read_text())
            reference['mean']['regression', 'allen-cell-volume', 'mae', '', row['model']] = [data['mae']]
    return {mode: {key: statistics.mean(vals) for key, vals in rows.items()}
            for mode, rows in reference.items()}


def build_points(rows, log_values):
    points = defaultdict(dict)
    for row in rows:
        scope = row['campaign']
        if scope not in ('ssl_ld098_1106', 'seed0_1112_1120'):
            continue
        if row['aggregation'] == 'fold_mean_partial' or row.get('fold') in ('stage1', 'stage2'):
            continue
        key = (row['task'], row['dataset'], row['metric'], row.get('budget', ''))
        points[scope, row['point']][key] = dict(value=float(row['value']), source=row['source'])
    for (task, ds, metric, budget, cohort), value in log_values.items():
        if cohort == 'five_seed':
            points['ld094_five_seed_from_logs', ID94][task, ds, metric, ''] = value
        if cohort == 'publication' or task == 'centroid_detection_3d':
            normalized_budget = budget if task in ('segmentation', 'instance_segmentation') else ''
            key = (task, ds, metric, normalized_budget)
            points['seed0_1112_1120', ID94][key] = value
    return points


def comparison_keys(points):
    anchor = points['seed0_1112_1120', ID94]
    return {
        task: sorted(key for key in anchor if key[0] == task and key[2] in (metric, 'macro_auc')
                     and key[3] == ('20' if task == 'segmentation' else ''))
        for task, metric in PRIMARY.items()
    }


def score_group(keys, point_data, ref, fm_names, scale):
    value = statistics.mean(point_data[key]['value'] for key in keys) * scale
    scores = {}
    for fm in [*fm_names, BASELINE_L]:
        if all((*key, fm) in ref for key in keys):
            scores[fm] = statistics.mean(ref[(*key, fm)] for key in keys) * scale
    fms = {name: score for name, score in scores.items() if name != BASELINE_L}
    if keys[0][2] == 'mae':
        best = min(fms, key=fms.get)
        delta = fms[best] - value
    else:
        best = max(fms, key=fms.get)
        delta = value - fms[best]
    return dict(n=len(keys), score=value, best_fm=best, best_fm_score=fms[best], delta_vs_best_fm=delta,
                fm_count=len(fms), L_lw5=scores.get(BASELINE_L, ''),
                datasets=';'.join(key[1] for key in keys))


def make_comparisons(points, ref, fm_names):
    groups = comparison_keys(points)
    assert [len(v) for v in groups.values()] == [25, 5, 7, 7, 7, 3]
    cell_rows, summaries, missing = [], [], []
    supp = {
        ('instance_segmentation', 'bbbc038-official', 'dsb_mean_precision', '50'),
        ('cell_tracking', 'ctc', 'TRA', ''),
        ('box_detection', 'bccd', 'bbox_ap_50_95', ''),
        ('centroid_detection_3d', 'spheroid_lsfm', 'centroid_f1', ''),
        *(('nuclei_detection_segmentation', 'nucls_qc', metric, '') for metric in
          ('bbox_ap_50_95', 'detection_f1_iou50', 'matched_mask_dice_pooled', 'matched_classification_accuracy')),
    }
    for (campaign, point), observations in sorted(points.items()):
        for task, keys in groups.items():
            if campaign == 'ld094_five_seed_from_logs' and task != 'clustering':
                continue
            for key in keys:
                if key not in observations:
                    missing.append(dict(campaign=campaign, point=point, task=task, dataset=key[1], metric=key[2],
                                        budget=key[3], reason='No observed value at this budget/metric'))
            if all(key in observations for key in keys):
                scale = 1 if task == 'detection_proxy' else 100
                for mode in ('mean', 'seed0') if campaign == 'seed0_1112_1120' else ('mean',):
                    summary = score_group(keys, observations, ref[mode], fm_names, scale)
                    assert summary['fm_count'] == len(fm_names), (task, mode, summary)
                    summaries.append(dict(campaign=campaign, point=point, task=task, budget=keys[0][3],
                                          fm_reference=mode, **summary))
        keys = set(itertools.chain.from_iterable(groups.values())) | supp | {
            ('regression', d, 'mae', '') for d in REGRESSION
        }
        for key in sorted(keys & observations.keys()):
            t, d, metric, b = key
            scale = 1 if t == 'detection_proxy' or metric == 'mae' else 100
            modes = ('mean', 'seed0') if campaign == 'seed0_1112_1120' and t != 'centroid_detection_3d' else ('mean',)
            for mode in modes:
                if not any((*key, fm) in ref[mode] for fm in fm_names):
                    continue
                cell_rows.append(dict(campaign=campaign, point=point, task=t, dataset=d, metric=metric,
                                      budget=b, fm_reference=mode, evidence=observations[key]['source'],
                                      **score_group([key], observations, ref[mode], fm_names, scale)))
    for point in (ID94, ID98):
        for task, ds, metric in (('box_detection', 'bbbc041', 'bbox_ap_50_95'),
                                 ('bone_age_regression', 'xray_bone', 'mae'),
                                 ('box_detection', 'xray_chest', 'rsna_mean_precision')):
            missing.append(dict(campaign='seed0_1112_1120', point=point, task=task, dataset=ds, metric=metric,
                                budget='', reason='No receipt or result in the supplied 20 Nov delivery'))
    for metric in ('detection_f1_iou50', 'matched_mask_dice_pooled'):
        missing.append(dict(campaign='seed0_1112_1120', point=ID98, task='nuclei_detection_segmentation',
                            dataset='nucls_qc', metric=metric, budget='', reason='AP is published; no fold logs or secondary metrics'))
    for point in (ID94, ID98):
        repeats = (
            ('segmentation', 'all_7_E20', 'mDice', '20', '7 datasets, including 3 PanNuke rotations'),
            ('detection_proxy', 'all_3', 'test_patch_f1', '5', '3 datasets'),
            ('instance_segmentation', 'bbbc038-official', 'dsb_mean_precision', '50', 'both stages'),
            ('nuclei_detection_segmentation', 'nucls_qc', 'bbox_ap_50_95', '10', 'folds 2–5; also return F1 and matched Dice'),
            ('cell_tracking', 'ctc', 'TRA', '', 'folds 0–4; also return per-domain values'),
            ('box_detection', 'bccd', 'bbox_ap_50_95', '10', 'official test'),
        )
        for task, ds, metric, b, coverage in repeats:
            missing.append(dict(campaign='seed0_1112_1120', point=point, task=task, dataset=ds,
                                metric=metric, budget=b, reason=f'No downstream seeds 1–4 in the delivery ({coverage})'))
    missing.append(dict(campaign='seed0_1112_1120', point=ID98, task='clustering', dataset='all_7',
                        metric='nmi', budget='', reason='No individual or aggregate values for seeds 1–4'))
    return groups, cell_rows, summaries, missing


SUBSETS = {
    'classification': (
        ('breastmnist', 'chammi-cp-task1', 'chammi-hpa-task1', 'chammi-hpa-task2',
         'midog25-atypical', 'organamnist', 'organcmnist', 'pcam'),
        ('breastmnist', 'chammi-cp-task1', 'chammi-hpa-task1', 'midog25-atypical', 'organamnist', 'pcam'),
    ),
    'retrieval': (('rxrx3-core',), ('crc-val-he-7k', 'lc25000', 'rxrx3-core')),
    'clustering': (('lc25000', 'rxrx1-cross'), ('crc-val-he-7k', 'lc25000', 'rxrx1-cross'),
                   ('crc-val-he-7k', 'lc25000', 'rxrx1-cross', 'rxrx3-core')),
    'segmentation': (('cellpose',), ('cellpose', 'tissuenet'), ('cellpose', 'livecell', 'tissuenet')),
    'detection_proxy': (('bbbc038',),),
}


def make_subsets(points, groups, refs, fm_names):
    rows = []
    for (campaign, point), observations in sorted(points.items()):
        if point not in (ID94, ID98):
            continue
        for t, dataset_groups in SUBSETS.items():
            for datasets in dataset_groups:
                keys = [key for key in groups[t] if key[1] in datasets]
                assert len(keys) == len(datasets)
                if not all(key in observations for key in keys):
                    continue
                scale = 1 if t == 'detection_proxy' else 100
                for mode in ('mean', 'seed0') if campaign == 'seed0_1112_1120' else ('mean',):
                    rows.append(dict(campaign=campaign, point=point, task=t, budget=keys[0][3],
                                     fm_reference=mode, **score_group(keys, observations, refs[mode], fm_names, scale)))
    return rows


LABELS = {
    'classification': '分类', 'regression': '回归 R²', 'retrieval': '检索',
    'clustering': '聚类', 'segmentation': '语义分割 E20', 'detection_proxy': '检测代理',
}


def fnum(value, digits=2):
    return f'{value:.{digits}f}' if value != '' else '待补'


def one(rows, **where):
    matches = [row for row in rows if all(row[k] == v for k, v in where.items())]
    assert len(matches) == 1, (where, len(matches))
    return matches[0]


def report_markdown(summaries, cells, subsets, audit):
    campaign = 'seed0_1112_1120'

    def cell_value(rows, **filters):
        matches = [row for row in rows if all(row[k] == v for k, v in filters.items())]
        return fnum(matches[0]['score']) if matches else '待补'

    lines = [
        '# 合作方 BioDINO 7B 结果总表',
        '',
        '更新于 2026-11-25。合并 [7b_collab 原件](../7b_collab/) 的五份报告和一个归档，'
        '包含 19 个不同训练点；官方 7B 一致性实验和 ck21503 重跑作为独立记录。'
        '每条分数保留来源和行号。归档作业日志保留原始 fold、seed、预算和回执哈希。'
        '两份标有 `-1` 的旧稿保留来源记录，其重合的逐项成绩已经对账。',
        '',
        '## 成绩入口',
        '',
        '- [Fig. 3 主图八模型逐项成绩](FIG3_MAIN_PANEL.md) · [主图成绩 CSV](fig3_main_panel_scores.csv)。',
        '- [逐数据集排名与补测计划](FIG3_RANKINGS.md) · [逐模型名次 CSV](fig3_dataset_rankings.csv)。',
        '- [合作方统一长表](collaborator_results_long.csv)（含 E20/E50 分项、R²/MAE、原始日志指标、补充 OOD）。',
        '- [逐数据集 Fig. 3 对比](fig3_cells.csv) · [六类全量摘要](fig3_family_scores.csv) · [探索性固定子集](fig3_subsets.csv)。',
        '- [参考模型逐项值](fig3_reference_cells.csv) · [缺项清单](fig3_gaps.csv) · [来源清单](sources.csv) · [合并审计](audit.json)。',
        '- [ld094 报告和日志逐项对账](ld094_log_reconciliation.csv)。',
        '',
        '## 这次找回的结果',
        '',
        '- **11-06 纯 SSL 五个点**有单独的 E20 和 E50，语义分割、聚类和检测代理均有 seed0–4 均值。'
        'E20/E50 各 35 格，BBBC038 两阶段另有 10 格。CTC 用五折的 seed4；11-12 后的 CTC 用 seed0。'
        '旧 NuCLS 只包含 fold4–5，两折结果单独保存。',
        '- **11-12 CLS 组和起点**有 11 点 × 5 项共 **55 格实测 R²**，取自合作方报告的三位小数。'
        '这批数据覆盖对照组及 A/B/C/D 两个存点。11-20 新点中另有 **ld094 E4880 的五项精确 R²**。'
        'ld098 E4880、ld094 两个 SSL 点和另外四个 11-06 SSL 点暂缺实测 R²。',
        '- **11-13 官方 7B 核对**保留两边的 MAE、合作方 R² 与 ck21503 重跑。'
        '官方权重的 BBBC005 MAE 为 6.106 与 7.18，Allen 体积为 0.1209 与 0.1184。'
        '两份官方权重结果分别保留。预处理差异是合作方提出的待核实解释。',
        '- **11-20 ld094 E4880**有 E20 和 E50 各九个日志（七数据集，PanNuke 三个轮换），'
        '七个聚类数据集均有五个种子的 NMI，Spheroid 也有五个种子。'
        '报告的聚类主表仅取 seed0，Spheroid F1 用五 seed 均值。'
        'NuCLS 四折、CTC 五折、BBBC038 的两个 stage 和 BCCD 仍只有 seed0 的原始日志。',
        '',
        '## Fig. 3 六类全量对照',
        '',
        '分类 25 项（含 PCam）、回归 5 项、检索 7 项、聚类 7 项、语义分割 E20 7 项、检测代理 3 项。'
        '类内数据集等权，分数 ×100，检测代理已是百分制。分类的 ChestMNIST 用 macro AUROC。'
        'OpenPath 的 PCam 使用同一官方划分的诊断分数，已知预训练重叠。'
        '检测和分割中 7B 的下游 seed0 与 FM 五 seed 均值是描述性对照。'
        'CSV 另有 FM 的 seed0 结果。回归只用实测 R²。语义分割只使用 E20。',
        '',
        '| 任务 | ld094 E4880 | ld098 E4880 | L lw5 | 最佳 FM |',
        '|---|---:|---:|---:|---|',
    ]
    for task, label in LABELS.items():
        row = one(summaries, campaign=campaign, point=ID94, task=task, fm_reference='mean')
        right = cell_value(summaries, campaign=campaign, point=ID98, task=task, fm_reference='mean')
        lines.append(f"| {label} | {fnum(row['score'])} | {right} | {fnum(row['L_lw5'])} | "
                     f"{row['best_fm']} {fnum(row['best_fm_score'])} |")
    cluster_5 = one(summaries, campaign='ld094_five_seed_from_logs', point=ID94,
                    task='clustering', fm_reference='mean')
    lines.extend([
        '',
        f"ld094 的聚类改用五 seed 均值后为 **{fnum(cluster_5['score'])}**，"
        f"相对 FM 最佳 **{cluster_5['delta_vs_best_fm']:+.2f} pp**。"
        'ld098 当前只有 seed0 汇总可用于这项两臂对照。完整任务族有缺项时留空。',
        '',
        '## Fig. 3 已核对的补充任务',
        '',
        'BBBC038、NuCLS、CTC 和 BCCD 对比均取下游 seed0。NuCLS 与 Spheroid 排除旧版 UNI。'
        'Spheroid 的 ld094 有五个种子的日志，seed3 为 0。ld098 用合作方报告的汇总值。',
        '',
        '| 指标 | ld094 | ld098 | L lw5 | 最佳有效 FM |',
        '|---|---:|---:|---:|---|',
    ])
    additional = (
        ('instance_segmentation', 'bbbc038-official', 'dsb_mean_precision', 'BBBC038 DSB mean precision', 'seed0'),
        ('nuclei_detection_segmentation', 'nucls_qc', 'bbox_ap_50_95', 'NuCLS 框 AP50:95', 'seed0'),
        ('nuclei_detection_segmentation', 'nucls_qc', 'detection_f1_iou50', 'NuCLS 检测 F1@IoU50', 'seed0'),
        ('nuclei_detection_segmentation', 'nucls_qc', 'matched_mask_dice_pooled', 'NuCLS 匹配掩膜 Dice', 'seed0'),
        ('cell_tracking', 'ctc', 'TRA', 'CTC TRA，五折均值', 'seed0'),
        ('box_detection', 'bccd', 'bbox_ap_50_95', 'BCCD 框 AP50:95', 'seed0'),
        ('centroid_detection_3d', 'spheroid_lsfm', 'centroid_f1', 'Spheroid 3D 质心 F1', 'mean'),
    )
    for task, ds, metric, label, mode in additional:
        where = dict(campaign=campaign, task=task, dataset=ds, metric=metric, fm_reference=mode)
        row = one(cells, point=ID94, **where)
        right = cell_value(cells, point=ID98, **where)
        lines.append(f"| {label} | {fnum(row['score'])} | {right} | {fnum(row['L_lw5'])} | "
                     f"{row['best_fm']} {fnum(row['best_fm_score'])} |")
    lines.extend([
        '',
        'BBBC041、RSNA Bone Age 和 RSNA 肺炎在两次 E4880 的交付里仍无成绩。'
        'BBBC041 用冻结主干与统一检测协议，骨龄用 official validation MAE（月），'
        '便于与 FM18 源表对接。NuCLS、CTC、BBBC038 其余种子可从已有 seed0 补齐。',
        '',
        '## 事后筛选的固定子集',
        '',
        '以下组合沿用最近讨论，同一行对两版 7B 和全部 FM 用相同数据集。'
        '候选子集由已见测试成绩选出。这里的差值对照 FM 多 seed 均值。'
        '主图的随机任务按双方 seed0 对齐。CSV 也保留每组的绝对分数、参照模型及数据集全名。',
        '',
        '| 任务与数据集 | ld094 | ld098 |',
        '|---|---:|---:|',
    ])
    compact = (
        ('classification', SUBSETS['classification'][0], '分类 8 项，含 PCam'),
        ('retrieval', SUBSETS['retrieval'][0], 'RxRx3-core 检索'),
        ('clustering', SUBSETS['clustering'][1], 'CRC-VAL-HE-7K、LC25000、RxRx1-cross 聚类'),
        ('segmentation', SUBSETS['segmentation'][1], 'Cellpose + TissueNet，E20'),
        ('detection_proxy', SUBSETS['detection_proxy'][0], 'BBBC038 检测代理'),
    )
    for task, ds, label in compact:
        where = dict(campaign=campaign, task=task, datasets=';'.join(sorted(ds)), fm_reference='mean')
        hits = [row for row in subsets if all(row[k] == v for k, v in where.items())]
        by_point = {row['point']: f"{row['delta_vs_best_fm']:+.2f}" for row in hits}
        lines.append(f"| {label} | {by_point.get(ID94, '待补')} | {by_point.get(ID98, '待补')} |")
    two_clusters = ';'.join(SUBSETS['clustering'][0])
    cluster_seed0 = one(subsets, campaign=campaign, point=ID94, task='clustering',
                        datasets=two_clusters, fm_reference='mean')
    cluster_seed_mean = one(subsets, campaign='ld094_five_seed_from_logs', point=ID94, task='clustering',
                            datasets=two_clusters, fm_reference='mean')
    lines.extend([
        '',
        f"ld094 的 LC25000 + RxRx1-cross 两项聚类用 seed0 对照 FM 五 seed 均值，领先 **{cluster_seed0['delta_vs_best_fm']:+.2f} pp**。"
        f"改用五 seed 对五 seed 为 **{cluster_seed_mean['delta_vs_best_fm']:+.2f} pp**，排名会翻转。",
        '',
        '固定 Fig. 3 单一 checkpoint 时，当前可以优先保留 **ld094**，它同时有 E20、R² 与 NuCLS 次要指标的原始证据。'
        'ld098 的三项聚类子集领先更大，作为同子集对照保留。'
        '需要合作方优先回传 **ld098 每个分割数据集的 E20 日志或成品 JSON，以及五项实测 R²**。'
        '两个 E4880 分支都用了病理教师，H&E 重叠风险随数据集披露。',
        '',
        '## 对账记录',
        '',
        f"- 压缩包内 {audit['archive_members']} 个文件，{audit['jobs_pass']} 个 PASS 回执，包括 9 个分割缓存作业。"
        f"验收记录的输入哈希覆盖 {audit['data_files_checked']:,} 个文件。"
        f"原始日志能核对的 {audit['ld094_exact_or_rounded_matches']} 个报告主指标全部在显示精度内一致。"
        f"其余 {audit['ld094_report_only_primary_cells']} 个沿用报告表。",
        '- 11-06 与 11-12 的 ck21503 记录是不同评测批次。'
        '例如聚类和检测从多 seed 均值切换到 seed0；两个批次分开保留。'
        '合作方内部百分位随候选集改变，原始报告保留各自口径。',
        '- 生成入口为仓库 `scripts/build_7b_collab_unified_20261125.py`。',
    ])
    return '\n'.join(lines) + '\n'


def main():
    fm_names = json.loads((FM / 'summary.json').read_text())['models']
    payload, members = read_delivery()
    assert sha((PREVIOUS / ARCHIVE_NAME).read_bytes()) == sha(payload)
    text = {p.name: p.read_text() for p in sorted(INPUT.glob('*.md'))}
    assert set(text) == {'1106.md', '1106-1.md', '1112.md', '1112-1.md', '1113.md'}
    parse_old = lambda s: list(primary_rows(s, ['任务类', '数据集', '指标']))
    parse_new = lambda s: list(primary_rows(s, ['family', 'dataset', 'metric']))
    latest_name = 'reports/e4880_ld094_scores_15pts.md'
    latest = parse_new(members[latest_name].decode('utf-8'))
    assert len(latest) == 15 * 59
    report_checks = {}
    ood_header = ['数据集', '指标', *OLD_POINTS, '完成情况']
    early_ood = list(markdown_matrix(text['1106-1.md'], ood_header))
    final_ood = list(markdown_matrix(text['1106.md'], ood_header))
    assert [row[1:] for row in early_ood] == [row[1:] for row in final_ood]
    report_checks['1106_variant_ood'] = {'shared': len(final_ood), 'different': []}
    pairs = [
        ('1106_variant', parse_old(text['1106-1.md']), parse_old(text['1106.md']), 5 * 56),
        ('1112_variant', parse_new(text['1112-1.md']), parse_new(text['1112.md']), 11 * 59),
        ('1112_to_1120', parse_new(text['1112.md']), latest, 11 * 59),
    ]
    for name in ('reports/E4880_from21503_REPORT.md', 'reports/SSL_LD094_REPORT.md'):
        other = parse_new(members[name].decode('utf-8'))
        pairs.append((name, other, latest, len(other)))
    for name, a, b, expected in pairs:
        report_checks[name] = compare_reports(a, b)
        assert report_checks[name]['shared'] == expected and not report_checks[name]['different'], report_checks[name]
    raw, jobs, identity, data_report = log_observations(members)
    logs, log_audit = measured_aggregates(raw, latest)
    historical = report_1106(text['1106.md'])
    r2 = report_r2(text['1112.md'])
    assert len(r2) == 55
    # Prefer the user's original November 12 report for its 11 columns.
    original_1112 = parse_new(text['1112.md'])
    points_1112 = {row[1] for row in original_1112}
    results = historical + r2 + report_1113(text['1113.md'])
    results += [reported_main(row, 'seed0_1112_1120', '7b_collab/1112.md') for row in original_1112]
    latest_source = f'7b_collab/{ARCHIVE_NAME}!/{latest_name}'
    results += [reported_main(row, 'seed0_1112_1120', latest_source) for row in latest if row[1] not in points_1112]
    result_rows = deduplicate(results + raw)
    counts = Counter(row['status'] for row in log_audit)
    assert len({row['point'] for row in result_rows if row['campaign'] != 'regression_protocol_audit_1113'}) == 19
    refs = reference_scores(fm_names)
    points = build_points(result_rows, logs)
    groups, cells, summaries, missing = make_comparisons(points, refs, fm_names)
    subsets = make_subsets(points, groups, refs, fm_names)
    seen_keys = {key for cohort in points.values() for key in cohort}
    reference_rows = [
        dict(fm_reference=mode, task=t, dataset=d, metric=m, budget=b, model=model, value=value)
        for mode, values in refs.items()
        for (t, d, m, b, model), value in sorted(values.items()) if (t, d, m, b) in seen_keys
    ]
    audit = dict(
        archive_sha256=sha(payload), archive_matches_existing_copy=True, archive_members=len(members),
        jobs_pass=len(jobs), cache_jobs=sum(k.startswith('cache_') for k in jobs),
        data_files_checked=data_report['checked'], data_lock_sha256=data_report['input_lock_sha256'],
        ld094_checkpoint_sha256=identity['checkpoint_sha256'], ld094_train_config_sha256=identity['train_config_sha256'],
        report_checks=report_checks, ld094_exact_or_rounded_matches=counts['within_rounding'],
        ld094_report_only_primary_cells=counts['report_only'],
        rows=len(result_rows), raw_log_rows=len(raw), fig3_cell_rows=len(cells), fig3_family_rows=len(summaries),
        fig3_gap_rows=len(missing), seed0_vs_multiseed_ck21503=compare_reports(parse_old(text['1106.md']), original_1112),
    )
    source_roles = {
        '1106.md': 'Preferred SSL report with E20/E50, seed variation and historical OOD',
        '1106-1.md': 'Earlier SSL report; main 56 scores match 1106.md across all points',
        '1112.md': 'Preferred CLS report with 55 observed R² values',
        '1112-1.md': 'Earlier CLS report; main 59 scores match 1112.md across all points',
        '1113.md': 'Official 7B two-protocol MAE check and ck21503 rerun',
        ARCHIVE_NAME: 'Four extra points and original ld094 log/receipt evidence; existing archive matches',
    }
    sources = [dict(source=relative(path), sha256=sha(path.read_bytes()), bytes=path.stat().st_size,
                    role=source_roles[path.name]) for path in sorted(INPUT.iterdir()) if path.name in source_roles]
    for name, data in sorted(members.items()):
        sources.append(dict(source=f'7b_collab/{ARCHIVE_NAME}!/{name}', sha256=sha(data),
                            bytes=len(data), role='archive member'))
    for path in (FM / 'fm18_id_mean_std_long.csv', REPORT / 'paper_results.csv'):
        sources.append(dict(source=relative(path), sha256=sha(path.read_bytes()),
                            bytes=path.stat().st_size, role='FM and 20TB L reference'))
    sources.append(dict(source=str(OPENPATH_PCAM), sha256=sha(OPENPATH_PCAM.read_bytes()),
                        bytes=OPENPATH_PCAM.stat().st_size, role='OpenPath PCam diagnostic with known pretraining overlap'))
    summary = report_markdown(summaries, cells, subsets, audit)
    OUT.mkdir(exist_ok=True)
    write_csv('collaborator_results_long.csv', result_rows, FIELDS)
    write_csv('fig3_cells.csv', cells)
    write_csv('fig3_family_scores.csv', summaries)
    write_csv('fig3_reference_cells.csv', reference_rows)
    write_csv('fig3_subsets.csv', subsets)
    write_csv('fig3_gaps.csv', missing)
    write_csv('ld094_log_reconciliation.csv', log_audit)
    write_csv('sources.csv', sources)
    (OUT / 'audit.json').write_text(json.dumps(audit, indent=2, ensure_ascii=False) + '\n')
    (OUT / 'README.md').write_text(summary)
    print(json.dumps({k: v for k, v in audit.items() if k.endswith('rows') or k in
                      ('jobs_pass', 'ld094_exact_or_rounded_matches', 'ld094_report_only_primary_cells')}, indent=2))


if __name__ == '__main__':
    main()
