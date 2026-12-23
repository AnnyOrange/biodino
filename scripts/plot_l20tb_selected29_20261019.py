#!/usr/bin/env python3
"""Refresh selected-29 curves and actual training progress without imputation."""
import csv
import datetime as dt
import json
from pathlib import Path
import statistics
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.backends.backend_pdf import PdfPages

from selected29_metrics_20261019 import FAMILIES, collect

ROOT = Path('/mnt/huawei_deepcad/dinov3')
CONTROL = ROOT / 'outputs/00_reports/20tb_l_methods_202610/l20tb_domain_7b_baseline_20261018'
CAMPAIGN = ROOT / 'outputs/02_eval_runs/l20tb_selected29_20261019'
OUT = CONTROL / 'selected29_curves_20261019'
STYLE = {
    '1tb_original_retest': ('1TB 原始主线复测', '#a95037', 'v'),
    '5tb_global_cls_w3': ('5TB 强参考复测', '#64748b', 's'),
    '20tb_nogram_late': ('20TB no-GRAM / 74663', '#31815e', 'P'),
    '20tb_distill_lw5': ('已有20TB：lw5', '#e17b30', 'o'),
    'l20tb_domain': ('新：领域路由', '#9a5dba', '^'),
    'l20tb_complement_bio5tb': ('新：互补生物残差', '#008d80', 'D'),
}
LABELS = dict(overall='五任务族平均', classification='分类 · Macro-F1 · 16项',
              regression='回归 · Spearman · 2项', retrieval='检索 · mAP@5 · 4项',
              clustering='聚类 · NMI · 2项', segmentation='分割 · mDice · 5项')


def setup():
    fallback = Path('/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf')
    if fallback.exists():
        font_manager.fontManager.addfont(str(fallback))
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in ('Noto Sans CJK SC', 'WenQuanYi Micro Hei', 'WenQuanYi Zen Hei', 'Droid Sans Fallback'):
        if name in available:
            plt.rcParams['font.family'] = [name, 'DejaVu Sans']
            break
    plt.rcParams.update({'axes.unicode_minus': False, 'font.size': 11,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.edgecolor': '#c7cdd6', 'figure.facecolor': 'white',
                         'savefig.facecolor': 'white', 'axes.titleweight': 'bold'})


def csv_rows(path):
    return list(csv.DictReader(path.open()))


def save_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluation_figure(rows, stamp):
    five = csv_rows(ROOT / 'plot/fig2/hs6_l5_5tb_selected29_gram_nogram_20260924/v2_update_20261008/selected29_curve.csv')
    twenty = csv_rows(ROOT / 'outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924/route2_20tb_v4_20261008/family_curve.csv')
    plan = json.loads((CAMPAIGN / 'admission_plan.json').read_text())
    fig, axes = plt.subplots(2, 3, figsize=(15.6, 9.5))
    complete = sum(r['complete'] for r in rows)
    fig.suptitle('20TB L：固定29任务的效果曲线', x=.065, y=.975, ha='left', fontsize=22, weight='bold')
    fig.text(.065, .93, f'{stamp}  ·  新口径复测完成 {complete}/{len(rows)} 个已就绪检查点  ·  总分只使用完整结果', color='#526174')
    for ax, family in zip(axes.flat, ('overall', *FAMILIES)):
        ax.grid(alpha=.17)
        old = sorted((int(r['checkpoint']), float(r['value']) * 100) for r in twenty
                     if r['family'] == family and r['complete'] == 'True' and r['value'])
        ax.plot([x for x, y in old], [y for x, y in old], color='#a3abb7', lw=1.5,
                ls='--', label='历史20TB no-GRAM（同29项）')
        ref = next(r for r in five if r['model'] == 'global_cls_w3' and r['checkpoint'] == '32695' and r['family'] == family)
        baseline = float(ref['value']) * 100
        ax.axhline(baseline, color='#627086', lw=1.2, ls=':', label='历史强5TB（待同版复测）')
        if family == 'overall':
            ax.axhline(baseline + 5, color='#d85c59', lw=1.2, ls='-.', label='+5分目标（随复测基线更新）')
        for arm, (label, color, marker) in STYLE.items():
            candidates = sorted([p for p in plan['points'] if p['arm'] == arm], key=lambda p: int(p['checkpoint_id']))
            by_step = {r['checkpoint']: r for r in rows if r['arm'] == arm}
            xs = [int(p['checkpoint_id']) for p in candidates]
            ys = [100 * by_step[x][family] if x in by_step and by_step[x][family] is not None else float('nan') for x in xs]
            ax.plot(xs, ys, color=color, lw=1.8, label=label)
            for x, y in zip(xs, ys):
                if y == y:
                    ax.scatter(x, y, marker=marker, s=45, edgecolor=color,
                               facecolor=color if by_step[x]['complete'] else 'white', zorder=5)
        ax.set_title(LABELS[family], loc='left', pad=11)
        ax.set_xlabel('优化步数（各分支的绝对步号）')
        ax.set_ylabel('分数 × 100')
        ax.set_xlim(0, 82000)
        ax.ticklabel_format(axis='x', style='sci', scilimits=(4, 4))
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.52, .902), ncol=3, frameon=False, fontsize=10)
    pending = '；'.join(f"{STYLE.get(r['arm'], (r['arm'],))[0]} {r['checkpoint']}: {r['done_cells']}/29评测单元" for r in rows)
    fig.text(.065, .062, pending or '等待首个已就绪检查点登记。', fontsize=9, color='#526174', wrap=True)
    fig.text(.065, .037, '空心点：该任务族已齐，整点未齐。历史虚线仅作背景；新方案的结论以同版本复测为准。', fontsize=10)
    fig.text(.065, .012, '总分先对每族内数据集取均值，再对5族等权平均。分割E20×3种子；PanNuke含3个轮转。检索包含HPA、RxRx1。', fontsize=9, color='#526174')
    fig.subplots_adjust(left=.065, right=.98, bottom=.15, top=.78, hspace=.43, wspace=.27)
    return fig


def metrics(path):
    rows = {}
    for line in path.read_text().splitlines():
        try:
            row = json.loads(line)
            rows[row['optimizer_update']] = row
        except (json.JSONDecodeError, KeyError):
            continue
    return [rows[k] for k in sorted(rows)]


def smooth(values, width=100):
    return [statistics.mean(values[max(0, i-width+1):i+1]) for i in range(len(values))]


def training_figure(stamp):
    status = json.loads((CONTROL / 'live_status.json').read_text())
    fig, axes = plt.subplots(1, 2, figsize=(15.6, 5.8))
    fig.suptitle('20TB L：创新训练实际进度', x=.065, y=.975, ha='left', fontsize=22, weight='bold')
    fig.text(.065, .89, f'{stamp}  ·  两条方法均从47823继续，目标67343  ·  损失曲线不能替代下游评测', color='#526174')
    paths = {
        'l20tb_domain': ('L', 'l20tb_domain_recoverability_from47823_len19520_20261018'),
        'l20tb_complement_bio5tb': ('L_QI', 'l20tb_complement_bio5tb_from47823_len19520_qi_20261018'),
    }
    progress = []
    for arm, (key, folder) in paths.items():
        data = metrics(ROOT / 'outputs/01_training_runs' / folder / 'raw_loss_metrics.jsonl')
        label, color, marker = STYLE[arm]
        added = [r['optimizer_update'] - 47823 for r in data]
        axes[0].plot(added, smooth([r['dino_local_crops_loss'] for r in data]), color=color, label=label, lw=2)
        last = status[key]['latest']
        n = last['optimizer_update'] - 47823
        progress.append(dict(arm=arm, checkpoint=last['optimizer_update'], added_steps=n,
                             planned_steps=19520, fraction=n / 19520, host='deepcad' if key == 'L' else '3090-qi'))
    axes[0].set_title('共同自监督项：DINO局部视图损失', loc='left')
    axes[0].set_xlabel('新增优化步数')
    axes[0].set_ylabel('最近100步均值')
    axes[0].grid(alpha=.17)
    axes[0].legend(frameon=False)
    for i, row in enumerate(progress):
        label, color, _ = STYLE[row['arm']]
        axes[1].barh(i, 19520, color='#eef1f5', height=.36)
        axes[1].barh(i, row['added_steps'], color=color, height=.36)
        axes[1].text(row['added_steps'] + 260, i, f"{row['added_steps']:,} / 19,520  ({row['fraction']:.1%})", va='center', fontsize=11)
    axes[1].set_yticks([0, 1], ['领域路由 · deepcad', '互补生物残差 · 3090-qi'])
    axes[1].set_xlim(0, 22000)
    axes[1].set_ylim(-.6, 1.6)
    axes[1].set_xlabel('本阶段新增优化步数')
    axes[1].set_title('实际完成的训练量', loc='left')
    seven = status.get('7B', {})
    active = seven.get('active_attempt_latest') or {}
    durable = seven.get('checkpoints', [])
    text = f"7B朴素20TB HS6 no-GRAM：{seven.get('phase', '未知')}；本次最新步 {active.get('optimizer_update', '待恢复')}，已提交完整断点 {','.join(durable) or '待保存'}。"
    fig.text(.065, .065, text, fontsize=10)
    fig.text(.065, .025, '两条L方法的蒸馏目标不同，故不直接比较总loss高低；最终按固定29任务的下游结果选择迁移到7B的方案。', fontsize=10, color='#526174')
    fig.subplots_adjust(left=.065, right=.97, bottom=.22, top=.77, wspace=.45)
    return fig, progress


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, datasets = collect(CAMPAIGN)
    setup()
    stamp = dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).strftime('%m月%d日 %H:%M 北京时间')
    evaluation = evaluation_figure(rows, stamp)
    training, progress = training_figure(stamp)
    with PdfPages(OUT / '20tb_progress.pdf') as pdf:
        for fig, name in ((evaluation, 'selected29_curves'), (training, 'training_progress')):
            fig.savefig(OUT / (name + '.png'), dpi=175)
            fig.savefig(OUT / (name + '.svg'))
            pdf.savefig(fig)
            plt.close(fig)
    save_csv(OUT / 'curve_points.csv', rows)
    save_csv(OUT / 'dataset_scores.csv', datasets)
    save_csv(OUT / 'training_progress.csv', progress)
    summary = dict(updated_unix=time.time(), protocol='SELECTED29_LOCKED_E20_3SEEDS_20261019',
                   complete_points=sum(r['complete'] for r in rows), points=rows, training=progress)
    tmp = OUT / 'summary.json.tmp'
    tmp.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(OUT / 'summary.json')
    print(json.dumps(dict(complete=summary['complete_points'], ready=len(rows), output=str(OUT))))


if __name__ == '__main__':
    main()
