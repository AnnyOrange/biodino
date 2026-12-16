#!/usr/bin/env python3
"""Tabulate the 18 FM ID results as score +/- SD from existing outputs only (no model reruns).

SD source per task:
- deterministic probes (classification, regression, retrieval): SD of the existing grouped
  test-set bootstrap (2000 draws, same settings/seed as the formal statistics). Cached draws
  are reused for retrieval and ChestMNIST; classification/regression draws are regenerated
  with the identical generator and checked against the stored percentile CI.
- seeded heads (segmentation, clustering, detection proxy, native box/instance tasks):
  SD (ddof=1) across the five downstream seeds already stored in paper_results.csv.
CTC, NuCLS-QC and Spheroid are outside the current ID scope and are not tabulated.
"""
import csv, hashlib, json, sys
from pathlib import Path
import numpy as np

ROOT = Path('/mnt/huawei_deepcad/dinov3')
sys.path.insert(0, str(ROOT / 'scripts'))
import unified_paper_global_statistics as gstat  # noqa: E402

UP = ROOT / 'outputs/02_eval_runs/unified_paper'
MASTER = ROOT / 'outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924'
OUTDIR = MASTER / 'fm18_idtongji'
HANDOFF = ROOT / 'outputs/collaborator_handoff/BioDINO_7B/test/tasks.csv'
FM_CONFIG = Path('/mnt/liyixin22/fm/config.json')
# Results produced by a verified-broken model load are kept in the long CSV but shown as invalid.
REFERENCE_MODELS = ['biodino_20tb_lw5_best']
# Cells the master table counts incompletely although all five seed results exist on disk and verify; read directly.
# (model, dataset, split, budget): dinov2/LiveCell/E20 -- the master table only counted seeds 1-4.
DIRECT_FIVE_SEED = [('dinov2', 'livecell', 'formal-static-v1', 20)]
# Detection-proxy cells with all five seed files on disk but only part counted in the master table (same lag as above).
DIRECT_FIVE_SEED_DETECTION = [('biodino_20tb_lw5_best', 'livecell')]


def direct_detection(model, dataset):
    """Seeds 0-4 of a detection proxy: identity (model/dataset/seed), E5 B8 recipe and the retained prediction file are checked."""
    values = []
    for seed in range(5):
        path = UP / 'results' / model / 'detection_proxy' / dataset / f'seed{seed}' / 'component_result.json'
        r = json.loads(path.read_text())
        assert r.get('seed') == seed and int(r.get('epochs')) == 5 and int(r.get('batch_size')) == 8, path
        assert Path(r['prediction_path']).is_file(), f'{path}: prediction file'
        values.append(float(r['test_patch_f1']))
    return values


def direct_five_seed(model, dataset, split, budget):
    """Read seeds 0-4 from their component_result.json after checking identity, budget, test ids and files."""
    base = UP / 'results' / model / 'segmentation' / dataset / split / f'E{budget}'
    values, test_ids = [], None
    for seed in range(5):
        path = base / f'seed{seed}' / 'component_result.json'
        r = json.loads(path.read_text())
        assert r.get('seed') == seed and r.get('budget') == budget and r.get('model') == model and r.get('dataset') == dataset, path
        manifest = Path(r['sample_manifest'])
        assert manifest.is_file() and sha(manifest) == r['sample_manifest_sha256'], f'{path}: sample manifest'
        assert Path(r['prediction_path']).is_file(), f'{path}: prediction file'
        ids = json.loads(manifest.read_text())
        ids = ids.get('samples', ids.get('test', ids.get('records', ids)))
        ids = [x['sample_id'] if isinstance(x, dict) and 'sample_id' in x else x for x in (ids if isinstance(ids, list) else sorted(ids))]
        test_ids = test_ids or ids
        assert ids == test_ids, f'{path}: test samples differ from seed0'  # identical samples and order for every seed
        values.append(float(r['test']['mDice']))
    return values, len(test_ids)
DISPLAY = {'biodino_20tb_lw5_best': 'BioDINO-20TB-L'}
INVALID_MODELS = {}  # UNI was re-run after the LayerScale loader fix (2026-11-06); nothing is marked invalid now
EXCLUDED_TASKS = {'nuclei_detection_segmentation', 'centroid_detection_3d'}  # NuCLS-QC / Spheroid stay out of this table
PRIMARY = {'classification': 'balanced_accuracy', 'regression': 'r2', 'retrieval': 'recall_at_1',
           'clustering': 'nmi', 'segmentation': 'mDice', 'detection_proxy': 'test_patch_f1',
           'instance_segmentation': 'dsb_mean_precision', 'box_detection': 'bbox_ap_50_95', 'cell_tracking': 'TRA'}
EXTRA = {('regression', 'mae')}
EXCLUDED_CELLS = {('openpath', 'pcam')}  # pretraining overlap; not an applicable comparison cell
FAMILY = {'classification': '分类', 'regression': '回归', 'retrieval': '检索', 'clustering': '聚类',
          'segmentation': '语义分割', 'detection_proxy': '检测代理',
          'instance_segmentation': '实例分割', 'box_detection': '框检测', 'cell_tracking': '跟踪(CTC)'}

SETTINGS = json.loads((UP / 'config.json').read_text())['statistics']
gstat.SETTINGS.update(SETTINGS)
REPS, SEED = SETTINGS['bootstrap_replicates'], SETTINGS['random_seed']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def global_draws(a):
    """Identical generator/weights to unified_paper_global_statistics.bootstrap, returning draws."""
    rng = np.random.default_rng(SEED); draws = []; g = len(a['data'])
    for start in range(0, REPS, 128):
        n = min(128, REPS - start); w = np.zeros((n, g))
        for ix in a['strata']:
            w[:, ix] = rng.multinomial(len(ix), np.full(len(ix), 1 / len(ix)), size=n)
        v = gstat.metric(gstat.sums(a['data'], w, a['strata']), a['metric'])
        draws.extend(v[np.isfinite(v)].tolist())
    return np.asarray(draws)


def cached_draws(path, key, prediction_path):
    with np.load(path) as z:
        signature = json.loads(str(z['signature'])); draws = z[key].copy()
    digests = signature['prediction_sha256']
    digests = digests if isinstance(digests, list) else [digests]
    if digests[0] != sha(prediction_path):
        raise ValueError(f'stale cached draws {path}')
    return draws[np.isfinite(draws)]


def retrieval_draws(model, dataset):
    """Same query-group weights as unified_paper_retrieval_statistics.compute_draws (per column)."""
    raw = json.loads((UP / 'results' / model / 'retrieval_clustering' / dataset / 'retrieval_result.json').read_text())
    pred = Path(raw['prediction_path'])
    if sha(pred) != raw['prediction_sha256']:
        raise ValueError('retrieval prediction hash mismatch')
    cache = UP / 'statistics/retrieval/draws' / f'{model}__{dataset}.npz'
    if cache.exists():
        try:
            return cached_draws(cache, 'bootstrap', pred)
        except ValueError:
            pass
    with np.load(pred) as z:
        groups = z['group_id'].copy(); scores = z['recall_at_1'].astype(float)
    names, code = np.unique(groups, return_inverse=True)
    succ = np.zeros(len(names)); size = np.zeros(len(names))
    np.add.at(succ, code, scores); np.add.at(size, code, 1)
    if abs(succ.sum() / size.sum() - raw['metrics']['recall_at_1']) > 1e-12:
        raise ValueError('retrieval point mismatch')
    rng = np.random.default_rng(SEED); n = len(names); out = []
    for start in range(0, REPS, 64):
        w = rng.multinomial(n, np.full(n, 1 / n), size=min(64, REPS - start))
        out.append((w @ succ) / (w @ size))
    return np.concatenate(out)


def bootstrap_sd(row):
    task, dataset, metric = row['task'], row['dataset'], row['metric']
    if task == 'retrieval':
        draws = retrieval_draws(row['model'], dataset)
    elif dataset == 'chestmnist':
        ci = json.loads((UP / 'statistics' / f"{row['model']}__chestmnist__ci.json").read_text())
        draws = cached_draws(UP / 'statistics/multilabel_draws' / f"{row['model']}.npz",
                             'draws', ci['prediction_path'])
    else:
        # The formal statistics CI file records the exact prediction file it was computed from.
        a = gstat.load(UP / 'statistics' / f"{row['model']}__{dataset}__ci.json"); a['metric'] = metric
        draws = global_draws(a)
    if len(draws) < 0.95 * REPS:
        raise ValueError('too many degenerate bootstrap draws')
    lo, hi = np.quantile(draws, [.025, .975])
    ref_lo, ref_hi = row['ci_low'], row['ci_high']
    if ref_lo == '':  # paper_results snapshot lacks the CI; use the formal statistics file
        sub = 'retrieval/' if task == 'retrieval' else ''
        stored = json.loads((UP / 'statistics' / f"{sub}{row['model']}__{dataset}__ci.json").read_text())['metrics'][metric]
        ref_lo, ref_hi = stored['ci_low'], stored['ci_high']
    ci_match = abs(lo - float(ref_lo)) < 1e-9 and abs(hi - float(ref_hi)) < 1e-9
    return float(np.std(draws, ddof=1)), len(draws), float(lo), float(hi), ci_match


def safe_bootstrap(row):
    try:
        return bootstrap_sd(row)
    except Exception as e:
        return repr(e)


def main():
    OUTDIR.mkdir(parents=True, exist_ok=True)
    # The master table is regenerated by other jobs and drops the FM CTC reconciliation; redo it so this table never depends on timing.
    sys.path.insert(0, str(ROOT / 'scripts'))
    import reconcile_fm_ctc_results_20261105 as ctc_reconcile
    ctc_reconcile.main()
    fms = [m['model'] for m in json.loads(FM_CONFIG.read_text())['models'] if m['kind'] == 'fm']
    # 20TB L reference point (late lw5 @79,543) shown beside the 18 FMs; same score/SD pipeline.
    cols = list(REFERENCE_MODELS) + fms
    scope = {(r['task'], r['dataset']) for r in csv.DictReader(HANDOFF.open())
             if r['domain'] == 'ID' and r['task'] not in EXCLUDED_TASKS}
    rows = [r for r in csv.DictReader((MASTER / 'paper_results.csv').open())
            if r['model'] in cols and (r['task'], r['dataset']) in scope
            and (r['metric'] == PRIMARY.get(r['task'])
                 or (r['dataset'] == 'chestmnist' and r['metric'] == 'macro_auc')
                 or (r['task'], r['metric']) in EXTRA)]
    rows = [r for r in rows if not (r['dataset'] == 'chestmnist' and r['metric'] == 'balanced_accuracy')]
    direct = {}
    for model, dataset, split, budget in DIRECT_FIVE_SEED:
        values, n_test = direct_five_seed(model, dataset, split, budget)
        direct[(model, dataset, str(budget))] = (values, n_test)
        for r in rows:
            if (r['model'], r['dataset'], r['budget'], r['task'], r['metric']) == (model, dataset, str(budget), 'segmentation', 'mDice'):
                r['value'] = str(sum(values) / 5); r['seed_values'] = json.dumps(values)
                r['metric_status'] = 'complete'; r['_direct'] = f'read directly from seed0-4 result files (n_test={n_test}); master table counted 4 seeds'
    for model, dataset in DIRECT_FIVE_SEED_DETECTION:
        values = direct_detection(model, dataset)
        for r in rows:
            if (r['model'], r['dataset'], r['task'], r['metric']) == (model, dataset, 'detection_proxy', 'test_patch_f1'):
                r['value'] = str(sum(values) / 5); r['seed_values'] = json.dumps(values); r['metric_status'] = 'complete'
                r['_direct'] = 'read directly from seed0-4 result files; master table counted fewer seeds'
    snapshot = sorted({r['snapshot_utc'] for r in rows})
    from multiprocessing import Pool
    need = [r for r in rows if r['value'] != '' and r['metric_status'] == 'complete' and not r['seed_values'].strip('[] ')]
    with Pool(16) as pool:
        computed = dict(zip([id(r) for r in need], pool.map(safe_bootstrap, need, chunksize=1)))
    out, problems = [], []
    for r in rows:
        rec = dict(invalid_reason=INVALID_MODELS.get(r['model'], ''), model=r['model'], family=FAMILY[r['task']], task=r['task'], dataset=r['dataset'],
                   budget=r['budget'], fold=r['fold'], metric=r['metric'], value='', sd='',
                   sd_source='', n_values='', ci_low=r['ci_low'], ci_high=r['ci_high'],
                   check='', source=r['result'] or r['raw_result_path'])
        if r['value'] == '' or r['metric_status'] != 'complete':
            rec['check'] = f"missing: metric_status={r['metric_status']}"; out.append(rec); continue
        rec['value'] = float(r['value'])
        seeds = json.loads(r['seed_values'] or '[]')
        try:
            if seeds:
                seeds = [float(x) for x in seeds]
                n_seeds = len(seeds)
                if abs(np.mean(seeds) - rec['value']) > 1e-9:
                    raise ValueError('value != mean(seeds)')
                rec.update(sd=float(np.std(seeds, ddof=1)), sd_source=f'downstream_{n_seeds}seed_SD',
                           n_values=n_seeds, check='ok' if n_seeds == 5 else f'only_{n_seeds}_seeds',
                           seed_values=json.dumps(seeds))
                if r.get('_direct'):
                    rec['check'] = 'override: ' + r['_direct']
            else:
                res = computed[id(r)]
                if isinstance(res, str):
                    raise RuntimeError(res)
                sd, n, lo, hi, match = res
                rec.update(sd=sd, sd_source='test_bootstrap_SD', n_values=n,
                           check='ok' if match else f'ci_recomputed[{lo:.6f},{hi:.6f}]!=stored')
        except Exception as e:  # keep the value, flag the SD as unavailable
            rec['check'] = f'error: {e!r}'; problems.append(rec)
        out.append(rec)

    # PanNuke: average the three rotations per seed, then SD across seeds.
    for budget in ('20', '50'):
        for m in cols:
            parts = [x for x in out if x['model'] == m and x['dataset'] == 'pannuke'
                     and x['budget'] == budget and x.get('seed_values')]
            if len(parts) == 3:
                per_seed = np.mean([json.loads(x['seed_values']) for x in parts], axis=0)
                out.append(dict(model=m, family='语义分割', task='segmentation', dataset='pannuke',
                                budget=budget, fold='mean_of_3_rotations', metric='mDice',
                                value=float(per_seed.mean()), sd=float(np.std(per_seed, ddof=1)),
                                sd_source='downstream_5seed_SD', n_values=5, ci_low='', ci_high='',
                                check='ok', source='derived from the three PanNuke rotation rows'))

    columns = ['model', 'family', 'task', 'dataset', 'budget', 'fold', 'metric', 'value', 'sd',
               'sd_source', 'n_values', 'ci_low', 'ci_high', 'check', 'invalid_reason', 'source']
    with (OUTDIR / 'fm18_id_mean_std_long.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction='ignore'); w.writeheader(); w.writerows(out)

    # Wide markdown: one row per task cell, one column per FM; PanNuke shown as rotation mean.
    def label(x):
        s = x['dataset']
        if x['budget']:
            s += f" E{x['budget']}"
        if x['fold'] not in ('', 'fixed', 'mean_of_3_rotations') and x['dataset'] != 'pannuke':
            s += f" {x['fold']}"
        return s
    table = [x for x in out if not (x['dataset'] == 'pannuke' and x['fold'] != 'mean_of_3_rotations')
             and not (x['task'], x['metric']) in EXTRA]
    keys = []
    for x in table:
        k = (x['family'], label(x), x['metric'])
        if k not in keys:
            keys.append(k)
    order = list(FAMILY.values()); keys.sort(key=lambda k: (order.index(k[0]), k[1]))
    cell = {(x['family'], label(x), x['metric'], x['model']): x for x in table}
    scale = lambda x: 1.0 if x['metric'] == 'test_patch_f1' else 100.0  # report fractions as %
    lines = ['# 18 个 FM 与 20TB L 的 ID 结果：分数 ± SD', '',
             f'- 来源：`paper_results.csv` 快照 {snapshot[0] if snapshot else "?"} 至 {snapshot[-1] if snapshot else "?"}；只读已有结果，没有重跑模型。',
             '- 分类、回归、检索：SD 为测试集 bootstrap（2000 次，按已记录分组重抽，与正式统计同一随机种子）的标准差。',
             '- 分割、聚类、检测：SD 为 5 个下游 seed 的标准差（ddof=1）；PanNuke 先对三个轮换取平均再算 seed SD。',
             '- 分数除检测代理 F1（已是百分数）外均 ×100 显示。`—` 表示缺项。不含 NuCLS-QC、Spheroid。',
             '- OpenPath / PCam 的 `—` 是因预训练重叠而排除，不属于待补项。',
             '- 第一列 `BioDINO-20TB-L` 是晚期 lw5 @79,543（历史上按测试结果选出的代表点，描述性比较）。† 表示该格只有不足 5 个下游 seed。',
             '- UNI：2026-11-06 发现加载时丢失全部 LayerScale 参数，旧结果作废；表中是修复后在 suxin 重测的结果，见 `ANOMALY_REVIEW.md`。',
             '- dinov2 的 LiveCell 分割 E20：汇总表只认了 seed 1–4，已核对 5 个 seed 的结果文件（测试样本、顺序、预测文件均一致）后直接读取 seed 0–4 计算；差别约 0.005 个点。',
             '- 跟踪(CTC)：每折 4 个留出域的 TRA 均值，5 个下游 seed 的均值 ± SD；† 为不足 5 个 seed。',
             '- CTC 的 18 个 FM × 5 折 × 5 seed（450 项）均通过协议对账；其中 3 项采用 FM 归档中的有效结果，未在 suxin 重跑。',
             '- 两种 SD 含义不同，不能直接互比；详见 `fm18_id_mean_std_long.csv` 的 `sd_source` 列。', '']
    current = None
    for k in keys:
        if k[0] != current:
            current = k[0]
            lines += ['', f'## {current}', '', '| 数据集 | 指标 | ' + ' | '.join(DISPLAY.get(m, m) for m in cols) + ' |',
                      '|---|---|' + '---|' * len(cols)]
        vals = []
        for m in cols:
            x = cell.get(k + (m,))
            if m in INVALID_MODELS:
                vals.append('无效')
            elif not x or x['value'] == '':
                vals.append('—')
            elif x['sd'] == '':
                vals.append(f"{x['value'] * scale(x):.1f} ± ?")
            else:
                mark = '†' if x['check'].startswith('only_') else ''
                vals.append(f"{x['value'] * scale(x):.1f} ± {x['sd'] * scale(x):.1f}{mark}")
        lines.append(f'| {k[1]} | {k[2]} | ' + ' | '.join(vals) + ' |')
    (OUTDIR / 'FM18_ID_MEAN_STD.md').write_text('\n'.join(lines) + '\n')

    # ---- family-level comparison: dataset-equal mean per family, 20TB L vs the 18 FMs ----
    ref = REFERENCE_MODELS[0]
    fam_keys = {}
    for k in keys:
        if k[2] in ('mae',):
            continue
        family = k[0] + (' ' + k[1].split(' ')[-1] if k[0] == '语义分割' else '')  # E20 / E50 split
        fam_keys.setdefault(family, []).append(k)
    def val(m, k):
        x = cell.get(k + (m,))
        return None if (not x or x['value'] == '') else x['value'] * scale(x)
    summ = ['# 20TB L（晚期 lw5 @79,543）与 18 个 FM：任务族对比', '',
            '- 每个任务族内各数据集等权平均（×100；检测代理 F1 本身是百分数）；语义分割 E20/E50 分开；PanNuke 先对三个轮换取平均；回归取 R²。',
            '- 只在该族每个数据集都有分数的模型之间比较。UNI 已在修复加载错误后重测并参与比较；OpenPath 的 PCam 因预训练重叠被排除，所以 OpenPath 在含 PCam 的分类族里不参与。',
            '- 20TB L 是历史上按测试结果选出的代表点，下面是描述性比较；不同任务族之间不能相加成总分。', '',
            '| 任务族 | 数据集数 | 20TB L | 最好的 FM | FM 中位数 | 20TB L 名次 | 胜过的 FM 数 | 逐数据集：胜过 FM 最好 / 胜过 FM 中位数 |',
            '|---|---:|---:|---|---:|---:|---:|---|']
    for family, ks in fam_keys.items():
        scores = {}
        for m in cols:
            if m in INVALID_MODELS:
                continue
            vs = [val(m, k) for k in ks]
            if all(v is not None for v in vs):
                scores[m] = sum(vs) / len(vs)
        if ref not in scores:
            summ.append(f'| {family} | {len(ks)} | 缺项 | | | | | |'); continue
        fm_scores = {m: v for m, v in scores.items() if m != ref}
        ranked = sorted(scores.items(), key=lambda kv: -kv[1])
        rank = [m for m, _ in ranked].index(ref) + 1
        best_m, best_v = max(fm_scores.items(), key=lambda kv: kv[1])
        median = float(np.median(list(fm_scores.values())))
        beaten = sum(1 for v in fm_scores.values() if scores[ref] > v)
        wins_best = wins_med = used = 0
        for k in ks:
            r = val(ref, k); others = [val(m, k) for m in fms if m not in INVALID_MODELS and val(m, k) is not None]
            if r is None or not others:
                continue
            used += 1; wins_best += r > max(others); wins_med += r > float(np.median(others))
        summ.append(f'| {family} | {len(ks)} | {scores[ref]:.1f} | {best_m} {best_v:.1f} | {median:.1f} | {rank}/{len(scores)} | '
                    f'{beaten}/{len(fm_scores)} | {wins_best}/{used} · {wins_med}/{used} |')

    # CTC is reported per held-out fold in the detailed table. Build its five-fold
    # family row explicitly so the overview cannot say "缺项" when the fold rows
    # and all five downstream seeds have passed reconciliation.
    ctc_keys = [k for k in keys if k[0] == FAMILY['cell_tracking']]
    if len(ctc_keys) == 5:
        ctc_scores = {}
        for m in cols:
            if m in INVALID_MODELS:
                continue
            values = [val(m, k) for k in ctc_keys]
            if all(v is not None for v in values):
                ctc_scores[m] = float(np.mean(values))
        if ref in ctc_scores:
            ctc_fm_scores = {m: v for m, v in ctc_scores.items() if m != ref}
            ctc_rank = sorted(ctc_scores, key=lambda m: -ctc_scores[m]).index(ref) + 1
            ctc_best_model, ctc_best_value = max(ctc_fm_scores.items(), key=lambda kv: kv[1])
            ctc_median = float(np.median(list(ctc_fm_scores.values())))
            ctc_beaten = sum(ctc_scores[ref] > v for v in ctc_fm_scores.values())
            ctc_wins_best = ctc_wins_median = 0
            for k in ctc_keys:
                reference_value = val(ref, k)
                fm_values = [val(m, k) for m in fms if m not in INVALID_MODELS and val(m, k) is not None]
                if reference_value is not None and fm_values:
                    ctc_wins_best += reference_value > max(fm_values)
                    ctc_wins_median += reference_value > float(np.median(fm_values))
            ctc_line = (f'| 跟踪(CTC) | 5 folds | {ctc_scores[ref]:.1f} | '
                        f'{ctc_best_model} {ctc_best_value:.1f} | {ctc_median:.1f} | '
                        f'{ctc_rank}/{len(ctc_scores)} | {ctc_beaten}/{len(ctc_fm_scores)} | '
                        f'{ctc_wins_best}/5 · {ctc_wins_median}/5 |')
            for i, line in enumerate(summ):
                if line.startswith('| 跟踪(CTC) |'):
                    summ[i] = ctc_line
                    break
    summ += ['', '逐数据集的分数 ± SD 见 `FM18_ID_MEAN_STD.md`（第一列为 BioDINO-20TB-L）。']
    (OUTDIR / 'FM18_VS_20TB_L_FAMILY_SUMMARY.md').write_text('\n'.join(summ) + '\n')

    expected = len(keys) * len(fms)
    filled = sum(1 for k in keys for m in fms if (x := cell.get(k + (m,))) and x['value'] != '')
    with_sd = sum(1 for k in keys for m in fms if (x := cell.get(k + (m,))) and x['sd'] != '')
    ci_mismatch = [x for x in out if str(x['check']).startswith('ci_recomputed')]
    missing_cells = [f"{m}:{k[1]}" for k in keys for m in fms
                     if not ((x := cell.get(k + (m,))) and x['value'] != '')]
    excluded_cells = [item for item in missing_cells
                      if tuple(item.split(':', 1)) in EXCLUDED_CELLS]
    required_missing = [item for item in missing_cells if item not in excluded_cells]
    filled_required = sum(1 for k in keys for m in fms
                          if (m, k[1]) not in EXCLUDED_CELLS
                          and (x := cell.get(k + (m,))) and x['value'] != '')
    summary = dict(models=fms, task_cells=len(keys), expected_cells=expected, filled_cells=filled,
                   excluded_cells=excluded_cells, required_cells=expected - len(excluded_cells),
                   filled_required_cells=filled_required,
                   cells_with_sd=with_sd, errors=[{k: p[k] for k in ('model', 'dataset', 'metric', 'check')} for p in problems],
                   ci_mismatch=[{k: p[k] for k in ('model', 'dataset', 'metric', 'check')} for p in ci_mismatch],
                   missing=required_missing,
                   paper_results_snapshot=snapshot, bootstrap_replicates=REPS, random_seed=SEED)
    (OUTDIR / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps({k: (v if not isinstance(v, list) or len(v) < 12 else f'{len(v)} items')
                      for k, v in summary.items() if k != 'models'}, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
