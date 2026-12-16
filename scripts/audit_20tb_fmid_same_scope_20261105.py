"""Compare existing 20TB results on the CorrCA FM-ID seed0 task set."""
import csv
import hashlib
import json
import statistics
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UNIFIED = ROOT / 'outputs/02_eval_runs/unified_paper'
CAMP = ROOT / 'outputs/02_eval_runs/joint_teacher_corrca_fmid_seed0_20261104_r6'
OUT = ROOT / 'outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924/20tb_l_methods_20261105'
SOURCE_MODEL = 'joint_corrca_phase_ck79543'
MODELS = [
    ('biodino_20tb_nogram_best', 'no-GRAM', 47823),
    ('biodino_20tb_l', 'no-GRAM', 74663),
    ('biodino_20tb_early_lw5_best', '早期 lw5', 50263),
    ('biodino_20tb_lw2_best', '晚期 lw2', 76615),
    ('biodino_20tb_lw5_best', '晚期 lw5', 79543),
    ('biodino_20tb_domain_best', '领域路由', 52703),
    ('biodino_20tb_cooldown_best', '仅 cooldown', 77103),
    ('biodino_20tb_selfread_best', 'selfread', 77591),
    ('biodino_20tb_scv_best', 'SCV', 77103),
    ('biodino_20tb_fixed_cls_best', '固定 CLS', 40015),
    ('biodino_20tb_resampling_best', '重采样', 40015),
    ('biodino_20tb_slow_cls_best', '慢速 CLS', 69295),
    ('biodino_20tb_rebalanced_best', 'lw2＋重平衡', 79543),
    ('biodino_20tb_residual_best', '路由＋生物残差', 50263),
    (SOURCE_MODEL, 'CorrCA', 79543),
]
FAMILIES = ['classification', 'regression', 'retrieval', 'clustering', 'segmentation']


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def checked(path, model, reference, task):
    value = read(path)
    assert value['model'] == model and value['dataset'] == task['dataset']
    assert Path(value['prediction_path']).is_file()
    manifest = value.get('canonical_manifest', value.get('sample_manifest', value.get('manifest')))
    assert manifest and Path(manifest).is_file()
    expected = value.get('sample_manifest_sha256', value.get('manifest_sha256'))
    if expected:
        assert sha(manifest) == expected
    for field in ['protocol', 'split', 'split_sha256', 'manifest_sha256', 'image_size',
                  'resize_size', 'feature_readout', 'solver_seed', 'probe', 'solver']:
        assert value.get(field) == reference.get(field), (field, value.get(field), reference.get(field))
    family = value.get('task', task['task'])
    if family == 'segmentation':
        assert value['seed'] == 0 and value['budget'] == task['budget']
        assert value['sample_manifest_status'] == 'verified'
        a, b = value['_meta'], reference['_meta']
        for k in ['full_train_samples', 'used_train_samples', 'train_fraction', 'seed',
                  'probe_rng_seeded', 'probe_batch_size', 'probe_epochs', 'probe_eval_every',
                  'selection_metric', 'selection_tie_break', 'optimizer', 'scheduler',
                  'scheduler_t_max', 'learning_rate', 'weight_decay', 'dropout',
                  'class_weight_mode', 'class_weight_beta', 'class_weights', 'class_counts', 'test_evaluations']:
            assert a.get(k) == b.get(k), (k, a.get(k), b.get(k))
        assert a['test_evaluations'] == 1 and a['selection_metric'] == 'val_mIoU'
        def identities(manifest_path):
            return [{k:v for k,v in row.items() if k not in ('image_path', 'label_path')}
                    for row in read(manifest_path)['samples']]
        assert identities(manifest) == identities(reference['sample_manifest']), 'test sample/label identities differ'
        score = value['test']['mDice']
    elif family == 'classification':
        score = value['macro_auc' if task['dataset'] == 'chestmnist' else 'balanced_accuracy']
    elif family == 'regression':
        score = value['r2']
    else:
        if family == 'clustering':
            assert value['seed'] == 0
        score = value['metrics']['recall_at_1' if family == 'retrieval' else 'nmi']
    return dict(family=family, dataset=task['dataset'], split=value.get('split'),
                budget=task.get('budget'), score=100*score, result=str(path), result_sha256=sha(path))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = [t for t in read(CAMP/'queue.json')['tasks']
             if t['model'] == SOURCE_MODEL and t['task'] != 'segmentation_cache_recovery']
    sources = {s['model']:s for s in read(UNIFIED/'config.json')['models']}
    sources.update({s['model']:s for s in read(CAMP/'config.json')['models']})
    rows, evidence, errors = [], [], []
    for model, label, step in MODELS:
        spec = sources[model]
        assert spec['step'] == step
        base = (CAMP if model == SOURCE_MODEL else UNIFIED)/'results'/model
        own = []
        for task in tasks:
            original = Path(task['result'])
            target = base / original.relative_to(CAMP/'results'/SOURCE_MODEL)
            if not target.exists() and task['task'] == 'segmentation':
                relative = target.relative_to(base)
                if relative.parts[0] == 'segmentation':
                    corrected = base/'segmentation_refit'/Path(*relative.parts[1:])
                    if corrected.exists():
                        target = corrected
            try:
                reference = read(original)
                if task['task'] == 'retrieval_clustering':
                    bundle = read(target)
                    paths = [bundle['retrieval_result'], next(p for p in bundle['clustering_results'] if read(p)['seed'] == 0)]
                    refs = [reference['retrieval_result'], reference['clustering_results'][0]]
                    for path, ref in zip(paths, refs):
                        own.append(checked(path, model, read(ref), task))
                else:
                    own.append(checked(target, model, reference, task))
            except (OSError, AssertionError, KeyError, ValueError, StopIteration) as exc:
                errors.append(dict(model=model, task=task['key'], path=str(target), error=str(exc)))
        evidence.extend(dict(model=model, **r) for r in own)
        for budget in (20, 50):
            grouped = defaultdict(list)
            for r in own:
                if r['family'] != 'segmentation' or r['budget'] == budget:
                    grouped[r['family'], r['dataset']].append(r['score'])
            # PanNuke folds aggregate to one dataset before the seven-dataset family mean.
            grouped = {k:v for k,v in grouped.items()
                       if len(v) == (3 if k == ('segmentation', 'pannuke') else 1)}
            family_scores = {}
            counts = {}
            for f, required in zip(FAMILIES, (25,4,7,7,7)):
                values = [statistics.mean(v) for (fam,d),v in grouped.items() if fam == f]
                counts[f] = len(values)
                family_scores[f] = statistics.mean(values) if len(values) == required else None
            total = statistics.mean(family_scores.values()) if all(v is not None for v in family_scores.values()) else None
            rows.append(dict(model=model,label=label,step=step,segmentation_budget=budget,counts=counts,
                             **family_scores,overall=total,checkpoint=spec['checkpoint'],
                             checkpoint_sha256_recorded=spec.get('checkpoint_sha256')))
    payload = dict(updated=datetime.now(timezone.utc).isoformat(), downstream_seed=0,
                   scope='25 classification +4 regression +7 retrieval +7 clustering +7 segmentation; PanNuke three folds averaged; E20/E50 separate; no detection/CTC/OOD',
                   selection='Existing representative checkpoints; historical best selection is exploratory. Early lw5 50263 and lw2 76615 are not final endpoints.',
                   validation='Compared input/split identifiers, test sample+label records, probe settings, seed0 and budgets to CorrCA results; source manifest hashes checked. Model weights and large prediction arrays not freshly rehashed.',
                   rows=rows, errors=errors,evidence=evidence)
    (OUT/'fmid_same_scope.json').write_text(json.dumps(payload,indent=2,ensure_ascii=False)+'\n')
    lines=['# 20TB L：同一 FM ID 范围比较','',payload['updated'],'',
           '纠正此前汇总：统一目录已有 no-GRAM 和旧方法的新 FM ID 结果。CorrCA独立目录未完成不能解释为这些模型从未评测。历史45项提升不用于下表比较。','',
           '统一下游seed0；25分类、4回归、7检索、7聚类、7分割，共50个任务–数据集。PanNuke三个fold先平均。分割E20/E50分开，五族等权；不含检测、CTC、OOD。', '',
           '已对齐的四个完整任务族如下。分类为balanced accuracy（ChestMNIST为macro AUC）、回归R²、检索Recall@1、聚类NMI；各列是族内数据集等权平均×100。', '',
           '| 方法 | checkpoint | 分类25 | 回归4 | 检索7 | 聚类7 |', '|---|---:|---:|---:|---:|---:|']
    for model,label,step in MODELS:
        row=next(r for r in rows if r['model']==model and r['segmentation_budget']==20)
        lines.append(f'| {label} | {step:,} | '+ ' | '.join(f'{row[f]:.4f}' if row[f] is not None else '缺项' for f in FAMILIES[:4])+' |')
    lines += ['', '旧统一目录的CoNIC使用sqrt_inverse类别权重，CorrCA独立目录使用none；因此不合并两套分割成绩为方法总排名。下表仅给严格全部通过匹配的模型单点总分，不能拿空缺当0。', '',
              '| 方法 | checkpoint | E20五族总分 | E50五族总分 |', '|---|---:|---:|---:|']
    for model,label,step in MODELS:
        vals=[r['overall'] for r in rows if r['model']==model]
        lines.append(f'| {label} | {step:,} | '+ ' | '.join(f'{v:.4f}' if v is not None else '协议差异/缺项，暂不汇总' for v in vals)+' |')
    lines += ['', '以上是固定代表点的描述性比较；不同方法步数和起点不同，不能把所有差值解释成纯方法因果收益。CorrCA仍只有一次训练和下游seed0，不能由单点差异宣称显著优势/劣势。PCam来源重叠限制仍保留。', '',
              f'逐项结果、身份核对及排除原因：{OUT/"fmid_same_scope.json"}', '']
    (OUT/'FMID_SAME_SCOPE.md').write_text('\n'.join(lines))
    print(json.dumps(dict(rows=[{k:r[k] for k in ['model','step','segmentation_budget',*FAMILIES,'overall','counts']} for r in rows], errors=errors),ensure_ascii=False))


if __name__=='__main__':
    main()
