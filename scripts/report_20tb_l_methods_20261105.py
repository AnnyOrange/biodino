"""Descriptive method inventory; keep historical screening and FM-ID separate."""
from __future__ import annotations

import csv
import hashlib
import json
import statistics
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HIST = ROOT / 'outputs/02_eval_runs/screening45_8k_20261024'
CAMP = ROOT / 'outputs/02_eval_runs/joint_teacher_corrca_fmid_seed0_20261104_r6'
OUT = ROOT / 'outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924/20tb_l_methods_20261105'


def read(path):
    return json.loads(Path(path).read_text())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader((HIST / 'corrected_scores.csv').open()))
    groups = defaultdict(dict)
    for row in rows:
        groups[row['arm'], int(row['checkpoint'])][row['family'], row['dataset']] = row
    curve = list(csv.DictReader((HIST / 'corrected_curve.csv').open()))
    selected = [('nogram_main', 47823), ('nogram_main', 74663),
                ('20tb_from47823_lw5', 52703), ('20tb_distill_lw2', 76615),
                ('20tb_distill_lw2', 79543), ('20tb_distill_lw5', 79543)]
    full = [r for r in curve if (r['arm'], int(r['checkpoint'])) in selected]
    origins = {'20tb_from47823_lw5': 47823, '20tb_distill_lw2': 74663,
               '20tb_distill_lw5': 74663, 'l20tb_domain': 47823,
               'l20tb_complement_bio5tb': 47823}
    matched = []
    for arm, step in [*selected[2:], ('l20tb_domain', 57095), ('l20tb_complement_bio5tb', 53679)]:
        own, base = groups[arm, step], groups['nogram_main', origins[arm]]
        common = own.keys() & base.keys()
        families = []
        for family in sorted({k[0] for k in common}):
            keys = sorted(k for k in common if k[0] == family)
            a = statistics.mean(float(own[k]['value']) * 100 for k in keys)
            b = statistics.mean(float(base[k]['value']) * 100 for k in keys)
            families.append(dict(family=family, n=len(keys), method=a, baseline=b, delta_pp=a-b))
        matched.append(dict(arm=arm, checkpoint=step, baseline_checkpoint=origins[arm],
                            common_cells=len(common), missing=sorted(base.keys()-own.keys()),
                            families=families, descriptive_macro_delta_pp=statistics.mean(f['delta_pp'] for f in families)))

    tasks = read(CAMP / 'queue.json')['tasks']
    models = ['joint_corrca_phase_ck79543', 'joint_corrca_baseline_lw5_79543',
              'joint_corrca_reference_nogram74663']
    results = defaultdict(dict)
    for task in tasks:
        if task['model'] not in models or task['task'] == 'segmentation_cache_recovery':
            continue
        path = Path(task['result'])
        if not path.exists():
            continue
        value = read(path)
        assert value['model'] == task['model'] and value['dataset'] == task['dataset']
        if task['task'] == 'retrieval_clustering':
            paths = [value['retrieval_result'], *value['clustering_results']]
        else:
            paths = [path]
        for result in paths:
            v = read(result)
            family = v.get('task', task['task'])
            prediction = v.get('prediction_path')
            if not prediction or not Path(prediction).exists():
                continue
            manifest = v.get('canonical_manifest', v.get('sample_manifest', v.get('manifest')))
            if not manifest or not Path(manifest).exists():
                continue
            if family == 'classification':
                score = v['macro_auc' if task['dataset'] == 'chestmnist' else 'balanced_accuracy']
            elif family == 'regression':
                score = v['r2']
            elif family in ('retrieval', 'clustering'):
                if family == 'clustering' and v.get('seed') != 0:
                    continue
                score = v['metrics']['recall_at_1' if family == 'retrieval' else 'nmi']
            else:
                continue  # Dense family comparison awaits both complete fold/budget sets.
            split_hash = v.get('split_sha256', v.get('manifest_sha256'))
            assert split_hash, result
            results[task['model']][family, task['dataset']] = dict(
                value=100*score, path=str(result), protocol=v['protocol'], split=v['split'],
                split_hash=split_hash, image_size=v.get('image_size'), resize_size=v.get('resize_size'))
    pairs = []
    for baseline in models[1:]:
        a, b = results[models[0]], results[baseline]
        for key in sorted(a.keys() & b.keys()):
            for field in ('protocol', 'split', 'split_hash', 'image_size', 'resize_size'):
                assert a[key][field] == b[key][field], (key, field)
            pairs.append(dict(baseline=baseline, family=key[0], dataset=key[1], corrca=a[key]['value'],
                              control=b[key]['value'], delta_pp=a[key]['value']-b[key]['value'],
                              corrca_result=a[key]['path'], control_result=b[key]['path'], split_hash=a[key]['split_hash']))
    summaries = []
    for baseline in models[1:]:
        for family in ('classification', 'regression', 'retrieval', 'clustering'):
            subset = [r for r in pairs if r['baseline'] == baseline and r['family'] == family]
            if subset:
                summaries.append(dict(baseline=baseline, family=family, n=len(subset),
                    corrca=statistics.mean(r['corrca'] for r in subset),
                    control=statistics.mean(r['control'] for r in subset),
                    delta_pp=statistics.mean(r['delta_pp'] for r in subset)))
    with (OUT / 'corrca_paired_cells.csv').open('w') as stream:
        if pairs:
            writer = csv.DictWriter(stream, fieldnames=list(pairs[0])); writer.writeheader(); writer.writerows(pairs)
    report = dict(updated=datetime.now(timezone.utc).isoformat(), historical_full45=full,
                  historical_matched=matched, corrca_matched=summaries,
                  coverage=read(CAMP/'fmid_status.json'),
                  sources={str(p):hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in [HIST/'corrected_scores.csv', HIST/'corrected_curve.csv', CAMP/'config.json']})
    (OUT / 'evidence.json').write_text(json.dumps(report, indent=2, ensure_ascii=False)+'\n')
    lines = ['# 20TB L 方法汇总', '', f"更新：{report['updated']}", '',
      '**2026-11-05纠正：以下历史45项仅作历史记录，不是新版FM ID方法排名。统一目录已有no-GRAM、早期lw5/50,263、lw2/76,615及lw5/79,543的新FM ID结果；不能用CorrCA独立目录的缺项数声称这些模型尚未测。当前同口径比较请优先阅读 [FMID_SAME_SCOPE.md](FMID_SAME_SCOPE.md)。旧统一目录与CorrCA的CoNIC类别权重不同，五族总分暂不跨目录比较。**', '',
      '目前证据支持普通蒸馏分支有效；CorrCA 在已匹配的 FM ID 子集上略低于 lw5，完整对照和中间点仍在补测。不能称 CorrCA 整体无效，也没有证据称它优于 lw5。', '',
      '历史表为修正版 screening45：LC25000 来源分组划分、Multimodal author-public52，E50/seed0，五任务族等权。与当前 CorrCA 的 FM ID 协议不同，禁止跨表相减。', '',
      '| 方法 | checkpoint | 完整历史45项总分 | 相对自身 no-GRAM 分叉点 |',
      '|---|---:|---:|---:|']
    for r in full:
        arm, step = r['arm'], int(r['checkpoint'])
        delta = next((v['descriptive_macro_delta_pp'] for v in matched if v['arm']==arm and v['checkpoint']==step), None)
        lines.append(f"| {arm} | {step:,} | {float(r['overall']):.4f} | {f'{delta:+.4f}' if delta is not None else '参照点'} |")
    lines += ['', '晚期 lw2 的76,615是已观察到的中间点，不能用 test 上的峰值作为无偏方法结论。表中分叉点比较还包含额外训练步数/cooldown的影响，不等同于纯蒸馏因果收益。', '',
      '| 方法 | 已有结果点 | 共同子集 | 相对47,823分叉点 | 当前限制 |', '|---|---:|---:|---:|---|']
    for r in matched:
        if r['arm'].startswith('l20tb_'):
            lines.append(f"| {r['arm']} | {r['checkpoint']:,} | {r['common_cells']}/45 | {r['descriptive_macro_delta_pp']:+.4f} | 缺LiveCell；不是完整45项总分 |")
    lines += ['', '领域路由与路由＋生物残差训练分别保留60,511和57,095，已按用户要求停止；这里列出的可比结果点更早，不能冒充最终点成绩。额外生物残差尚无优于路由的充分证据，两者步数也不同。', '',
      'CorrCA 从 no-GRAM74,663 分叉，四位冻结教师联合统计生成目标，训练4,880步到79,543；评测覆盖10个导出点及3个对照，共702个评分作业和117个缓存作业。最终点54个评分作业已齐。', '',
      '| CorrCA79,543 对照 | 任务族 | 已匹配数据集数 | CorrCA | 对照 | 差值/百分点 |',
      '|---|---|---:|---:|---:|---:|']
    for r in summaries:
        lines.append(f"| {r['baseline']} | {r['family']} | {r['n']} | {r['corrca']:.4f} | {r['control']:.4f} | {r['delta_pp']:+.4f} |")
    lines += ['', '分类使用balanced accuracy（ChestMNIST用macro AUC）、回归R²、检索Recall@1、聚类NMI。仅同协议、同划分哈希、同输入尺寸的已完成单元配对。不能把部分覆盖均值称为完整任务族或方法总分。PCam涉及OpenPath预训练来源重叠，只作描述，不能作为独立泛化证据。', '',
      '下一步：优先补齐lw5、no-GRAM对照和CorrCA十点曲线，再看退化是贯穿训练还是后段出现；检查各领域与全局/局部表征的变化。当前不追加CorrCA训练。若完整对照仍弱于lw5，应将本版作为负结果，再决定是否值得做教师组合/目标维度消融，不能通过挑test任务或checkpoint制造提升。', '',
      '调度：qi GPU0–7每卡5个等待槽，实际并发受共享GPU/RAM峰值准入限制；分钟级保活。物理可用内存与预留预算分开报告，已释放尚未加载模型的CTC空等预留。', '',
      f"实时评测状态：{CAMP/'status_3090-qi.json'}", f"逐项来源：{OUT/'corrca_paired_cells.csv'}", '']
    (OUT / 'REPORT.md').write_text('\n'.join(lines))
    print(json.dumps(dict(report=str(OUT/'REPORT.md'), corrca_matched=summaries),ensure_ascii=False))


if __name__ == '__main__':
    main()
