#!/usr/bin/env python3
"""Rank the two E4880 endpoints and the existing FM references for each Fig. 3 metric."""
import csv
import json
import math
from collections import defaultdict
from statistics import mean

from build_7b_collab_unified_20261125 import (
    BASELINE_L, FM, ID94, ID98, OUT, PRIMARY, REGRESSION, REPORT, SUBSETS, read_csv,
)

CAMPAIGN = 'seed0_1112_1120'
FIVE_SEED_LOGS = 'ld094_five_seed_from_logs'
OFFICIAL_7B = 'dinov3_official_7b_fp8off_ck0'
KEY_FIELDS = ('task', 'dataset', 'metric', 'budget')
RAND_TASKS = {
    'clustering', 'segmentation', 'detection_proxy', 'instance_segmentation',
    'cell_tracking', 'nuclei_detection_segmentation', 'box_detection',
}
TASK_LABELS = {
    'classification': '分类', 'regression': '回归', 'retrieval': '检索',
    'clustering': '聚类', 'segmentation': '语义分割 E20', 'detection_proxy': '检测代理',
}
METRIC_LABELS = {
    'balanced_accuracy': 'Balanced accuracy', 'macro_auc': 'Macro AUROC', 'r2': 'R²',
    'mae': 'MAE ↓', 'recall_at_1': 'Recall@1', 'nmi': 'NMI', 'mDice': 'mDice',
    'test_patch_f1': 'Patch F1', 'dsb_mean_precision': 'DSB mean precision',
    'TRA': 'TRA', 'detection_f1_iou50': 'F1@IoU50',
    'matched_mask_dice_pooled': '匹配掩膜 Dice', 'bbox_ap_50_95': 'AP50:95',
    'centroid_f1': '质心 F1', 'rsna_mean_precision': 'RSNA mean precision',
}
MODELS = {
    ID94: 'ld094 E4880', ID98: 'ld098 E4880', BASELINE_L: '20TB L lw5',
    'dinov2': 'DINOv2', 'mae': 'MAE', 'siglip2': 'SigLIP2', 'bioclip': 'BioCLIP',
    'cytoself': 'CytoSelf', 'jump_cp': 'JUMP-CP', 'cytoimagenet': 'CytoImageNet',
    'pe': 'PE', 'uni': 'UNI', 'conch': 'CONCH', 'phikon2': 'Phikon-v2',
    'virchow2': 'Virchow2', 'gigapath': 'GigaPath', 'hoptimus0': 'H-optimus-0',
    'distillpath': 'DistillPath', 'morphem': 'MorphEm', 'genbio_pathfm': 'GenBio PathFM',
    'openpath': 'OpenPath', OFFICIAL_7B: 'DINOv3-7B',
}
SUPPLEMENTS = (
    ('instance_segmentation', 'bbbc038-official', 'dsb_mean_precision', '50'),
    ('nuclei_detection_segmentation', 'nucls_qc', 'bbox_ap_50_95', ''),
    ('nuclei_detection_segmentation', 'nucls_qc', 'detection_f1_iou50', ''),
    ('nuclei_detection_segmentation', 'nucls_qc', 'matched_mask_dice_pooled', ''),
    ('box_detection', 'bccd', 'bbox_ap_50_95', ''),
    ('cell_tracking', 'ctc', 'TRA', ''),
    ('centroid_detection_3d', 'spheroid_lsfm', 'centroid_f1', ''),
)
DOMAIN_TASKS = {
    ('box_detection', 'bbbc041', 'bbox_ap_50_95', ''): 'BBBC041 疟疾细胞',
    ('bone_age_regression', 'xray_bone', 'mae', ''): 'RSNA 骨龄官方验证集',
    ('box_detection', 'xray_chest', 'rsna_mean_precision', ''): 'RSNA 肺炎',
    ('classification', 'film_age', 'balanced_accuracy', ''): 'FILM 年龄',
}
FM18_MAIN_PANEL = ('hoptimus0', 'genbio_pathfm', 'morphem', 'openpath', 'distillpath', 'gigapath')
PANEL_MODELS = (ID94, OFFICIAL_7B, *FM18_MAIN_PANEL)
PANEL_DATASETS = {
    'classification': SUBSETS['classification'][0],
    'regression': REGRESSION,
    'retrieval': SUBSETS['retrieval'][0],
    'clustering': SUBSETS['clustering'][1],
    'segmentation': SUBSETS['segmentation'][1],
    'detection_proxy': SUBSETS['detection_proxy'][0],
}
OFFICIAL_CELLS = REPORT / 'hplus_fork_experiments_20261112/cells_long.csv'


def key(row):
    return tuple(row[k] for k in KEY_FIELDS)


def scale(metric):
    return 1 if metric in ('mae', 'test_patch_f1') else 100


def seed_mode(task):
    if task in RAND_TASKS:
        return 'seed0'
    if task == 'centroid_detection_3d':
        return 'reported_five_seed'
    return 'deterministic'


def get_data(fms):
    refs, collab, domain = defaultdict(dict), defaultdict(dict), defaultdict(dict)
    for row in read_csv(OUT / 'fig3_reference_cells.csv'):
        axis = (row['fm_reference'], key(row))
        assert row['model'] not in refs[axis]
        refs[axis][row['model']] = float(row['value']) * scale(row['metric'])
    for row in read_csv(OUT / 'fig3_cells.csv'):
        if row['point'] not in (ID94, ID98) or row['campaign'] not in (CAMPAIGN, FIVE_SEED_LOGS):
            continue
        axis = (row['campaign'], row['fm_reference'], key(row))
        assert row['point'] not in collab[axis]
        collab[axis][row['point']] = float(row['score'])
    for row in read_csv(REPORT / 'paper_results.csv'):
        k = key(row)
        m = row['model']
        if k not in DOMAIN_TASKS or row['domain'] != 'OOD' or m == 'uni':
            continue
        if m not in fms + [BASELINE_L] or row['metric_status'] != 'complete' or not row['value']:
            continue
        assert m not in domain[k], (k, m)
        domain[k][m] = float(row['value']) * scale(row['metric'])
    assert set(domain) == set(DOMAIN_TASKS)
    return refs, collab, domain


def rank_scores(scores, metric):
    reverse = metric != 'mae'
    ordered = sorted(scores.items(), key=lambda item: (-item[1] if reverse else item[1], MODELS[item[0]].lower()))
    ranked = []
    for i, (model, value) in enumerate(ordered, 1):
        rank = ranked[-1][2] if ranked and math.isclose(value, ranked[-1][1], abs_tol=1e-10, rel_tol=0) else i
        ranked.append((model, value, rank))
    return ranked


def rankings(fms, refs, collab, domain):
    groups = defaultdict(list)
    for mode, k in refs:
        task, _, metric, budget = k
        if mode != 'mean' or task not in TASK_LABELS:
            continue
        if metric not in ({PRIMARY[task], 'macro_auc'} if task == 'classification' else {PRIMARY[task]}):
            continue
        if budget != ('20' if task == 'segmentation' else ''):
            continue
        groups[task].append(k)
    assert [len(groups[t]) for t in TASK_LABELS] == [25, 5, 7, 7, 7, 3]
    output = []
    for t, label in TASK_LABELS.items():
        output.extend((label, k, seed_mode(t), CAMPAIGN) for k in sorted(groups[t]))
    output.extend(('扩展 ID', k, seed_mode(k[0]), CAMPAIGN) for k in SUPPLEMENTS)
    output.extend(('跨域补测基线', k, 'deterministic' if k[2] == 'mae' else 'five_seed_mean', '')
                  for k in DOMAIN_TASKS)
    output.extend(('回归 MAE 原单位', (t, d, m, b), 'deterministic', CAMPAIGN)
                  for mode, (t, d, m, b) in sorted(refs) if mode == 'mean' and t == 'regression' and m == 'mae')
    output.extend(('聚类五 seed 对照', k, 'five_seed_mean', FIVE_SEED_LOGS) for k in sorted(groups['clustering']))
    by_section = defaultdict(list)
    long = []
    for section, k, cohort, campaign in output:
        t, d, metric, budget = k
        fm_mode = 'seed0' if cohort == 'seed0' else 'mean'
        comparison = domain[k] if k in domain else refs[fm_mode, k]
        target = {} if not campaign else collab[campaign, fm_mode, k]
        combined = {**comparison, **target}
        assert all(math.isfinite(score) for score in combined.values())
        ranked = rank_scores(combined, metric)
        ordered_fms = rank_scores({m: v for m, v in comparison.items() if m in fms}, metric)
        if k not in domain and t not in {'nuclei_detection_segmentation', 'centroid_detection_3d'}:
            assert len(ordered_fms) == 18, (section, k, len(ordered_fms))
        ranks = {m: (v, r) for m, v, r in ranked}
        by_section[section].append((k, cohort, ranks, ordered_fms))
        fm_ranks = {m: r for m, _, r in ordered_fms}
        for m, value, rank in ranked:
            long.append(dict(section=section, task=t, dataset=d, metric=metric, budget=budget,
                             comparison_seed=cohort, model=m, display_name=MODELS[m], value=value,
                             rank=rank, ranked_models=len(ranked), fm_rank=fm_ranks.get(m, ''),
                             external_fms=len(ordered_fms), fig3_main_panel=m in (*FM18_MAIN_PANEL, ID94),
                             note='OpenPath pretraining overlaps PCam' if (m, d) == ('openpath', 'pcam') else ''))
    return by_section, long


def format_value(value, metric):
    if metric != 'mae':
        return f'{value:.2f}'
    return f'{value:.4f}'.rstrip('0').rstrip('.')


def render_rank(rank_data, model, metric):
    if model not in rank_data:
        return '—'
    score, rank = rank_data[model]
    return f'{format_value(score, metric)} · {rank}/{len(rank_data)}'


def write_csv(name, rows):
    with (OUT / name).open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main_panel(sections):
    official_scores = {}
    for row in read_csv(OFFICIAL_CELLS):
        if row['model'] != OFFICIAL_7B:
            continue
        if row['task'] == 'detection':
            row['task'] = 'detection_proxy'
        k = key(row)
        task, dataset, metric, budget = k
        if dataset not in PANEL_DATASETS.get(task, ()) or metric != PRIMARY[task]:
            continue
        if budget == ('20' if task == 'segmentation' else ''):
            assert k not in official_scores, k
            official_scores[k] = float(row['value_percent'])

    results = []
    for task, datasets in PANEL_DATASETS.items():
        items = {k[1]: (k, cohort, ranks, fms) for k, cohort, ranks, fms in sections[TASK_LABELS[task]]}
        for dataset in datasets:
            k, cohort, ranks, fms = items[dataset]
            fm_best, fm_best_score, _ = fms[0]
            scores = {model: ranks[model][0] for model in PANEL_MODELS if model != OFFICIAL_7B}
            scores[OFFICIAL_7B] = official_scores[k]
            results.append(dict(task=task, dataset=dataset, metric=k[2], budget=k[3], comparison_seed=cohort,
                                **{model: scores[model] for model in PANEL_MODELS},
                                delta_vs_official_7b=scores[ID94] - scores[OFFICIAL_7B],
                                fm18_best=fm_best, fm18_best_score=fm_best_score,
                                delta_vs_best_fm18=scores[ID94] - fm_best_score,
                                note='OpenPath pretraining overlaps PCam' if dataset == 'pcam' else ''))
    return results


def render_panel(rows, sections, fms):
    table = '| 任务 | 数据集 | 指标 | ' + ' | '.join(MODELS[m] for m in PANEL_MODELS) + ' |'
    lines = [
        '# Fig. 3 主图候选成绩',
        '',
        '主图使用 **BioDINO 7B ld094 E4880 ck26383**，对应一个 BioDINO 点和七个外部模型。'
        'ld094 的 R²、独立 E20 和 NuCLS 分项都有实测。ld098 在当前收录数据中缺独立 E20 与实测 R²。',
        '',
        '- 三位教师为官方 DINOv3-7B、H-optimus-0、GenBio PathFM。官方 7B 取关闭 FP8 的有效重测。'
        ' [教师清单](../collab_7b_e4880_ld094_20261124/as_received/reports/E4880_LD094_REPORT.md)'
        ' · [官方重测成绩](../hplus_fork_experiments_20261112/cells_long.csv)',
        '- 另外四位为近期显微模型 MorphEm、公开数据病理模型 OpenPath、轻量蒸馏病理模型 '
        'DistillPath-KS16-Virchow2、以及 Nature 发表的 Prov-GigaPath。'
        ' [MorphEm（ICLR 2026）](https://proceedings.iclr.cc/paper_files/paper/2026/hash/83eb339ed42297658fa24b5cec939285-Abstract-Conference.html)'
        ' · [OpenPath 权重与模型卡](https://huggingface.co/taejoon89/openpath)'
        ' · [DistillPath（ECCV 2026 MedFM-Bench Workshop）](https://arxiv.org/abs/2608.17872)'
        ' · [Prov-GigaPath（Nature 2024）](https://www.nature.com/articles/s41586-024-07441-w)',
        '',
        '## 20 项主图候选成绩',
        '',
        '数据集根据现有结果事后选择，属于探索性子集。分数统一用百分制，粗体为各行展示模型最高值。'
        '聚类、分割和检测代理用 seed0，语义分割只取 E20。'
        'PCam 保留，OpenPath 在 PCam 上的成绩存在已知预训练数据重叠。',
        '',
        '[主图逐项 CSV](fig3_main_panel_scores.csv) · [全部有效 FM18 逐项排名](fig3_dataset_rankings.csv)',
        '',
        table,
        '|---|---|---|' + '|'.join(['---:'] * len(PANEL_MODELS)) + '|',
    ]
    for row in rows:
        metric = row['metric']
        best = max(row[m] for m in PANEL_MODELS)
        scores = [f'**{row[m]:.2f}**' if row[m] == best else f'{row[m]:.2f}' for m in PANEL_MODELS]
        if row['dataset'] == 'pcam':
            scores[PANEL_MODELS.index('openpath')] += '†'
        lines.append('| ' + ' | '.join((
            TASK_LABELS[row['task']], row['dataset'], METRIC_LABELS[metric], *scores,
        )) + ' |')

    lines += [
        '',
        '† OpenPath 的 PCam 成绩为预训练重叠诊断值。',
        '',
        '## 六类子集均分',
        '',
        '每类按表内数据集等权平均。最强 FM18 以该类的同一组数据集和指标重新计算，从 FM18 中选均分最高的一个模型。',
        '',
        '| 任务 | 项数 | ld094 | DINOv3-7B | 差值（pp） | 最强 FM18 | 差值（pp） |',
        '|---|---:|---:|---:|---:|---|---:|',
    ]
    for task, datasets in PANEL_DATASETS.items():
        panel_rows = [row for row in rows if row['task'] == task]
        score = mean(row[ID94] for row in panel_rows)
        official = mean(row[OFFICIAL_7B] for row in panel_rows)
        ranks = [rank for k, _, rank, _ in sections[TASK_LABELS[task]] if k[1] in datasets]
        scores = {m: mean(rank[m][0] for rank in ranks) for m in fms}
        best = max(scores.values())
        best_names = ' / '.join(sorted(MODELS[m] for m, value in scores.items() if value == best))
        label = TASK_LABELS[task]
        lines.append(f'| {label} | {len(datasets)} | {score:.2f} | {official:.2f} | '
                     f'{score - official:+.2f} | {best_names} {best:.2f} | {score - best:+.2f} |')

    ranks = [rank for k, _, rank, _ in sections['聚类五 seed 对照'] if k[1] in PANEL_DATASETS['clustering']]
    scores = {m: mean(rank[m][0] for rank in ranks) for m in (ID94, *fms)}
    best = max(fms, key=scores.get)
    lines.extend(('', f'三项聚类换用双方五 seed 均值，ld094 为 {scores[ID94]:.2f}，'
                  f'最强 FM18 为 {MODELS[best]} {scores[best]:.2f}，'
                  f'差值 {scores[ID94] - scores[best]:+.2f} pp。', ''))
    return '\n'.join(lines)


def render(sections):
    lines = [
        '# Fig. 3 逐数据集排名和补测计划',
        '',
        '完整排名保留 ld094 E4880 ck26383、ld098 E4880 ck26383、20TB L lw5 ck79543 和 FM18 的有效结果。'
        'CSV 同时提供 FM18 内部名次和主图模型标记。官方 7B 的逐项结果使用下方独立来源。',
        '',
        '[主图八模型逐项成绩](FIG3_MAIN_PANEL.md) · [完整逐模型排名 CSV](fig3_dataset_rankings.csv) · [合作方统一成绩](README.md)',
        '',
        '## 主图模型',
        '',
        '- **主图只展示 ld094 E4880 ck26383 一个 BioDINO 点**，因为已有实测 E20、R² 和 NuCLS 分项。'
        'ld098、L lw5 和 DINOv2 保留在完整成绩中。',
        '- **三位蒸馏教师全留**，即官方 DINOv3-7B、H-optimus-0、GenBio PathFM。'
        '官方 7B 使用关闭 FP8 的重测 `dinov3_official_7b_fp8off_ck0`。'
        ' [官方 7B 逐项成绩](../hplus_fork_experiments_20261112/cells_long.csv) ·'
        ' [E4880 教师配方](../collab_7b_e4880_ld094_20261124/as_received/reports/E4880_LD094_REPORT.md)',
        '- **再留三位已测的 2026 模型**。MorphEm 是显微模型，OpenPath 是公开数据病理模型，'
        'DistillPath-KS16-Virchow2 是轻量蒸馏病理模型。第七个外部名额用 Nature 发表的 Prov-GigaPath。'
        ' [本地 2026 模型评测记录](../FM2026_V4_MULTISEED_20261016.md) ·'
        ' [Prov-GigaPath（Nature 2024）](https://www.nature.com/articles/s41586-024-07441-w)',
        '- 主图模型按训练角色、领域覆盖和发布时间选择。'
        '完整名次及领先幅度继续使用有效 FM18，PCam 保留并披露 OpenPath 的预训练重叠。',
        '',
        '## 还需要什么结果',
        '',
        '| 优先级 | 数据集与指标 | 当前状态及下一步 | ld094 新评分作业 |',
        '|---|---|---|---:|',
        '| 先收回原件 | ld098 E20、回归 R²、聚类多 seed | 索取 E20 七数据集的 9 个结果（含 PanNuke 三轮换）、'
        '5 项回归结果 JSON、7 个聚类数据集的逐 seed 结果，以及 NuCLS 四折的 F1 和匹配掩膜 Dice。先查已有文件 | 0 |',
        '| 新跑优先 | BBBC041、RSNA Bone Age | BBBC041 用冻结主干 AP50:95，seed0–4。骨龄用官方 validation Ridge MAE（月），跑一次 | **6** |',
        '| 新跑优先 | NuCLS、BBBC038 官方实例分割 | NuCLS fold2–5 × seed1–4，直接收 AP/F1/Dice。BBBC038 seed1–4，每个作业出两阶段成绩 | **20** |',
        '| 小面板补种子 | Cellpose、TissueNet、BBBC038 检测代理 | 语义分割固定 E20，三个评分项各补 seed1–4 | **12** |',
        '| 全量六类补种子 | 全部 7 个 E20 分割数据集、全部 3 个检测代理 | 9 个分割作业和 3 个检测作业各补 4 seed，包含上一行 | **48** |',
        '| 次优先 | CTC、BCCD | CTC 五折 × seed1–4；BCCD 补 seed1–4 | **24** |',
        '| 跨域可选 | RSNA 肺炎、FILM 年龄 | 若放跨域面板，分别做固定患者划分或固定生物分组的 seed0–4 | 各 **5** |',
        '',
        '小面板合计 **38** 个新评分作业。若要六类全量五 seed 对照并保留前两批补测，合计 **74** 个，'
        '包含小面板作业。计数以合作方已有的 seed0 能复用为前提。'
        '分类、检索、五项回归对 ld094 已有结果；七项聚类和 Spheroid 的五 seed 已从日志收齐。'
        '分割特征缓存准备和输入校验单独计，按合作方留存状态决定。',
        '',
        '## 排名口径',
        '',
        '- 随机下游任务的即时头对头表统一取 **seed0**，包括语义分割 E20、检测代理、BBBC038、BCCD、NuCLS 和 CTC。'
        '聚类另列 ld094 与 FM 的五 seed 对照。Spheroid 用报告均值，ld094 有五 seed 原始日志，ld098 只有汇总。'
        '跨域补测沿用 FM 的有效均值，骨龄是确定性 MAE。',
        '- 分数 · 名次/可用模型数。MAE 越低越好，其他值越高越好；分数乘 100，MAE 使用原单位，Patch F1 已为百分制。'
        '同分并列，名次按未舍入值计算。破折号表示当前口径缺值。',
        '- NuCLS、Spheroid、BBBC041、骨龄、肺炎与 FILM 排除受旧加载错误影响的 UNI。'
        'NuCLS 取 fold2–5，CTC 取五折，BBBC038 取两个 stage，PanNuke 用三轮换的均值。',
        '',
    ]
    for section, items in sections.items():
        lines += [
            f'## {section}', '',
            '| 数据集 | 指标 | ld094 分数 · 名次 | ld098 分数 · 名次 | L lw5 分数 · 名次 | 外部 FM 前三 |',
            '|---|---|---:|---:|---:|---|',
        ]
        for k, _, ranks, fms in items:
            _, dataset, metric, _ = k
            label = DOMAIN_TASKS.get(k, dataset)
            fm_scores = ' / '.join(f'{MODELS[m]} {format_value(v, metric)}' for m, v, _ in fms[:3])
            primary_scores = ' | '.join(render_rank(ranks, m, metric) for m in (ID94, ID98, BASELINE_L))
            lines.append(f'| {label} | {METRIC_LABELS[metric]} | {primary_scores} | {fm_scores} |')
        lines.append('')
    return '\n'.join(lines)


def main():
    fms = json.loads((FM / 'summary.json').read_text())['models']
    sections, rows = rankings(fms, *get_data(fms))
    summary = render(sections)
    panel = main_panel(sections)
    panel_summary = render_panel(panel, sections, fms)
    write_csv('fig3_dataset_rankings.csv', rows)
    write_csv('fig3_main_panel_scores.csv', panel)
    (OUT / 'FIG3_RANKINGS.md').write_text(summary, encoding='utf-8')
    (OUT / 'FIG3_MAIN_PANEL.md').write_text(panel_summary, encoding='utf-8')
    print(json.dumps({'datasets_or_metric_rows': sum(map(len, sections.values())), 'model_ranks': len(rows),
                      'main_panel_external_models': len(FM18_MAIN_PANEL) + 1}, ensure_ascii=False))


if __name__ == '__main__':
    main()
