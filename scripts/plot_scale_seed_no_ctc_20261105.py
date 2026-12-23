#!/usr/bin/env python3
"""Compare the selected models on the complete handoff ID scope excluding CTC."""
import collections
import csv
import datetime
import json
import math
import statistics
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / 'outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924/scale_seed_fmid_single_20261104'
FAMILIES = ('classification', 'regression', 'retrieval', 'clustering', 'segmentation', 'detection')
BUDGETS = ('20', '50')
ACCEPTED = {'RECORDED_IDENTITY_MATCH', 'RESIDENT_INPUTS_VERIFIED'}
INVALID_TRAINING = {
    'h100_1tb_seed1_ck15374', 'h100_1tb_seed2_ck15374',
    'h100_5tb_seed1_ck15999', 'h100_5tb_seed2_ck15999',
}


def load(name):
    with (REPORT / name).open(encoding='utf-8-sig', newline='') as file:
        return list(csv.DictReader(file))


def save(name, rows):
    with (REPORT / name).open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def scalar(row):
    task = row['task']
    keys = {
        'classification': ('balanced_accuracy', 'classification'),
        'regression': ('r2', 'regression'),
        'retrieval': ('recall_at_1', 'retrieval'),
        'clustering': ('nmi', 'clustering'),
        'segmentation': ('mDice', 'segmentation'),
        'instance_segmentation': ('Dice', 'segmentation'),
        'box_detection': ('bbox_ap_50_95', 'detection'),
        'detection_proxy': ('test_patch_f1', 'detection'),
    }
    key, family = keys[task]
    if row['dataset'] == 'chestmnist':
        key = 'macro_auc'
    value = json.loads(row['metrics']).get(key)
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        return family, key, None
    return family, key, float(value) * (1 if key == 'test_patch_f1' else 100)


def calculate():
    rows = load('selected_datasets.csv')
    selected = load('selected_checkpoints.csv')
    by_model = collections.defaultdict(list)
    for row in rows:
        if row['task'] != 'cell_tracking':
            by_model[row['model']].append(row)
    points, family_rows = [], []
    for spec in selected:
        all_rows = by_model[spec['model']]
        assert len(all_rows) == 68, (spec['model'], len(all_rows))
        for budget in BUDGETS:
            items = [row for row in all_rows if row['task'] != 'segmentation' or row['budget'] == budget]
            assert len(items) == 59, (spec['model'], budget, len(items))
            datasets = collections.defaultdict(list)
            missing = []
            for row in items:
                family, key, value = scalar(row)
                if row['status'] != 'RESULT_FOUND' or value is None:
                    missing.append((row['task'], row['dataset'], row['fold'], key))
                else:
                    datasets[family, row['dataset']].append(value)
            family_datasets = collections.defaultdict(list)
            for (family, dataset), values in datasets.items():
                family_datasets[family].append(statistics.mean(values))
            complete = not missing and set(family_datasets) == set(FAMILIES)
            certified = complete and all(row['protocol_check'] in ACCEPTED for row in items)
            score = statistics.mean(statistics.mean(family_datasets[family]) for family in FAMILIES) if complete else None
            points.append(dict(model=spec['model'], scale=spec['scale'], architecture=spec['architecture'],
                               train_seed=spec['train_seed'], checkpoint=spec['checkpoint'], segmentation_budget=budget,
                               training_status='INVALID_BF16_DDP' if spec['model'] in INVALID_TRAINING else 'VALID_FOR_THIS_COMPARISON',
                               task_units=68, panel_units=59, complete_task_set=complete,
                               score='' if score is None else score, missing_cells=len(missing),
                               protocol_certification='INPUTS_AND_RECORDED_PROTOCOL_MATCH' if certified else 'DRAFT_REVIEW_PENDING',
                               source_table='selected_datasets.csv'))
            for family in FAMILIES:
                required = [row for row in items if scalar(row)[0] == family]
                accepted = all(row['status'] == 'RESULT_FOUND' and scalar(row)[2] is not None for row in required)
                family_rows.append(dict(model=spec['model'], segmentation_budget=budget, family=family,
                                        datasets=len(family_datasets[family]), required_cells=len(required),
                                        complete=accepted, score=statistics.mean(family_datasets[family]) if accepted else ''))
    assert len(points) == 32 and len(family_rows) == 192
    save('plot_points_no_ctc.csv', points)
    save('family_scores_no_ctc.csv', family_rows)
    summaries = []
    for budget in BUDGETS:
        for scale in ('1tb', '5tb', '20tb', '100tb', '1pb'):
            group = [row for row in points if row['segmentation_budget'] == budget and row['architecture'] == 'L' and row['scale'] == scale]
            values = [row['score'] for row in group if row['complete_task_set'] and row['training_status'] == 'VALID_FOR_THIS_COMPARISON']
            summaries.append(dict(scale=scale, architecture='L', segmentation_budget=budget, complete_runs=len(values),
                                  expected_runs=len(group), mean=statistics.mean(values) if len(values) == len(group) else '',
                                  sample_sd=statistics.stdev(values) if len(values) == len(group) and len(group) > 1 else '',
                                  source_training_seeds=','.join(row['train_seed'] for row in group)))
    save('scale_seed_summary_no_ctc.csv', summaries)
    policy = dict(created_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  scope='BioDINO_7B handoff ID, excluding its OOD, NuCLS, spheroid and all CTC; 68 task/budget/fold units per model',
                  panel_units=59, budgets=list(BUDGETS), families=list(FAMILIES),
                  aggregation='Within each E20/E50 panel: average folds/stages within dataset, datasets within each family, then six families equally. No missing-value imputation.',
                  metrics=dict(classification='balanced_accuracy; chestmnist macro_auc', regression='r2',
                               retrieval='recall_at_1', clustering='nmi', segmentation='semantic mDice and BBBC038 official Dice',
                               detection='native bbox_ap_50_95 and proxy test_patch_f1'),
                  scale='Multiply unit-interval and R2 metrics by 100; proxy patch F1 is already percent. Do not clip negative R2.',
                  training_seeds='Four H100 1TB/5TB BF16-DDP training runs are invalid and excluded from figures and seed summaries; their raw task results remain in audit tables. No pooled error bars.',
                  architecture_note='The L point is the historical lw5 model; use S+/B/H+ to assess the size trend among the new 20TB runs.',
                  checkpoint_selection='Preselected by user anchors, step and coverage; never by test score.',
                  relation_to_historical_five='Different task set and aggregation from the old five seven-family scores; do not equate absolute values.')
    (REPORT / 'plot_policy_no_ctc.json').write_text(json.dumps(policy, ensure_ascii=False, indent=2) + '\n')
    return points


def draw(points):
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                         'svg.fonttype': 'none'})
    kinds = [
        ('five_scales_L_no_ctc', 'scale', ['1tb', '5tb', '20tb', '100tb', '1pb'], ['1 TB', '5 TB', '20 TB', '100 TB', '1 PB'], 'L models across data scales'),
        ('20tb_model_sizes_no_ctc', 'architecture', ['S+', 'B', 'L', 'H+'], ['S+', 'B', 'L', 'H+'], 'Model sizes at 20 TB'),
    ]
    for name, axis_key, labels, tick_labels, title in kinds:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
        included = [row for row in points if row['architecture'] == 'L' and row['training_status'] == 'VALID_FOR_THIS_COMPARISON'] if axis_key == 'scale' else [row for row in points if row['scale'] == '20tb']
        certified = all(row['protocol_certification'] == 'INPUTS_AND_RECORDED_PROTOCOL_MATCH' for row in included)
        for ax, budget in zip(axes, BUDGETS):
            panel = [row for row in included if row['segmentation_budget'] == budget]
            for position, label in enumerate(labels):
                group = sorted((row for row in panel if row[axis_key] == label), key=lambda row: int(row['train_seed']))
                complete = [row for row in group if row['complete_task_set']]
                for index, row in enumerate(complete):
                    x = position + (index - (len(group) - 1) / 2) * .20
                    ax.scatter(x, row['score'], s=52, facecolor='white', edgecolor='#2563a6', linewidth=1.5, zorder=3)
                    ax.annotate('s' + row['train_seed'], (x, row['score']), xytext=(0, 6),
                                textcoords='offset points', ha='center', fontsize=8)
                if len(complete) < len(group):
                    ax.text(position, .02, str(len(group) - len(complete)) + ' pending',
                            transform=ax.get_xaxis_transform(), ha='center', fontsize=8, color='#a35b19')
            ax.set_xticks(range(len(labels)), tick_labels)
            ax.set_xlim(-.5, len(labels) - .5)
            ax.set_title('Semantic segmentation E' + budget)
            ax.grid(axis='y', alpha=.2)
        axes[0].set_ylabel('Equal-weight mean of six ID task families (%)')
        fig.suptitle(title + ' | ID without CTC' + ('' if certified else ' | DRAFT'), fontweight='bold')
        footer = 'One downstream run per task; circles: valid training runs. Invalid BF16-DDP 1/5TB runs excluded.'
        if axis_key == 'architecture':
            footer += ' L is the historical lw5 reference.'
        fig.text(.5, .015, footer,
                 ha='center', fontsize=9)
        fig.tight_layout(rect=[0, .06, 1, .94])
        for ext in ('png', 'pdf', 'svg'):
            fig.savefig(REPORT / (name + '.' + ext), dpi=180)
        plt.close(fig)
    return all(row['protocol_certification'] == 'INPUTS_AND_RECORDED_PROTOCOL_MATCH' for row in points)


def report(points, certified):
    by = {(row['model'], row['segmentation_budget']): row for row in points}
    specs = load('selected_checkpoints.csv')
    lines = ['# FM ID 单次评测：不含 CTC 的完整比较', '',
             '更新时间：' + datetime.datetime.now(datetime.timezone.utc).isoformat(), '',
             '16 个预选模型在同一套 68 项 ID 任务/预算/fold 单元上均有结果；其中四组 H100 1TB/5TB BF16-DDP 训练已判无效，从正式比较和 seed 统计排除。CTC 五折整体排除。',
             '分类、回归、检索、聚类、分割和检测六类等权；分割 E20 与 E50 分开。数值是本报告的描述性汇总，不是旧五个七类等权历史分数。',
             '所有纳入结果的样本/协议记录已核对。' if certified else '部分样本/协议身份仍待核对，分数和图暂标草稿。', '',
             '| 模型 | 训练 seed | checkpoint | E20 六类均分 | E50 六类均分 | 训练有效性 |',
             '|---|---:|---:|---:|---:|---|']
    for spec in specs:
        model = spec['model']
        p20, p50 = by[model, '20'], by[model, '50']
        fmt = lambda p: f"{p['score']:.4f}" if p['complete_task_set'] else '未完成'
        validity = '无效：BF16-DDP，仅审计' if model in INVALID_TRAINING else '有效'
        lines.append(f"| {spec['scale']} {spec['architecture']} | {spec['train_seed']} | {spec['checkpoint']} | {fmt(p20)} | {fmt(p50)} | {validity} |")
    lines += ['', '## 图与明细', '',
              '- [五尺度 L 图](five_scales_L_no_ctc.png)；[PDF](five_scales_L_no_ctc.pdf)',
              '- [20TB S+/B/L/H+ 图](20tb_model_sizes_no_ctc.png)；[PDF](20tb_model_sizes_no_ctc.pdf)',
              '- [逐模型、训练 seed 与预算分数](plot_points_no_ctc.csv)',
              '- [五尺度 L 的描述性均值与标准差（不可解释为纯 seed 波动）](scale_seed_summary_no_ctc.csv)',
              '- [六类分数](family_scores_no_ctc.csv)',
              '- [1TB/5TB 训练来源与差距核查](TRAINING_PROTOCOL_AUDIT.md)',
              '- [计算规则](plot_policy_no_ctc.json)',
              '- [原始 68 项逐条结果、来源 SHA 与协议核验](selected_datasets.csv)', '',
              '新增 1TB/5TB 四组的 student、EMA teacher 与 AdamW 状态被 DDP 路径保存为 BF16，后期 EMA 几乎冻结；这些分数仅保留作审计，图和 seed 汇总不纳入。100TB 的第三组训练 seed 在原始记录中编号为 3。',
              '20TB L 为历史 lw5 参考点；新训练的尺寸趋势应看 S+、B、H+ 三点。',
              '历史五个 67.5845、67.2658、69.6985、62.6488、64.5849 使用另一套七类任务和汇总规则，仅作历史参考。']
    (REPORT / 'NO_CTC_RESULTS.md').write_text('\n'.join(lines) + '\n')
    (REPORT / 'no_ctc_status.json').write_text(json.dumps(dict(updated_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        models=len(specs), scoped_task_units_per_model=68, all_models_complete=all(row['complete_task_set'] for row in points),
        all_model_protocols_accepted=certified, invalid_training_models=sorted(INVALID_TRAINING),
        valid_training_models=len(specs) - len(INVALID_TRAINING),
        figures=['five_scales_L_no_ctc.png', '20tb_model_sizes_no_ctc.png']), indent=2) + '\n')


if __name__ == '__main__':
    plotted = calculate()
    is_certified = draw(plotted)
    report(plotted, is_certified)
    print('Wrote complete non-CTC figures for 16 selected models; all_protocols_accepted=' + str(is_certified))
