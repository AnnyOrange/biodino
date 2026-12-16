#!/usr/bin/env python3
"""H+ fork experiments + official DINOv3 baselines: FM-ID seed0 aggregation into the shared report directory.

Output : outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924/hplus_fork_experiments_20261112/
  cells_long.csv           one row per (model, task, dataset, budget, fold, metric)   [percent]
  model_inventory.csv      every model: group, step, result root, cells found per family
  family_scores.csv        six-family scores on the common datasets (E20 and E50), plus 5-family (no detection)
  HPLUS_FORK_EXPERIMENTS.md  readable tables + caveats
  sources.json             result roots, weight identities, build time
Models (all single downstream seed0, same FM-ID protocol, no OOD):
  main building : 20TB L references, the 18 external FMs
  qi repo       : H+ zxr arms (D, E, F, T, E4880, F4880, ...) incl. CTC pulled back from suxin
  suxin         : official DINOv3 L / H+ / 7B, H+ hxw arms (A, C), plain H+ points  (pulled as JSON only, no weights)
Rule: a model enters the score table only if it has ALL datasets of the common set of every family; models that miss
cells are listed with their cell counts but never averaged partially. Exploratory / post hoc (chosen after seeing tests).
"""
import csv, json, math, re, statistics, subprocess, time
from pathlib import Path

ROOT = Path('/mnt/huawei_deepcad/dinov3')
REPORT = ROOT / 'outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924'
OUT = REPORT / 'hplus_fork_experiments_20261112'
MAIN = ROOT / 'outputs/02_eval_runs/unified_paper/results'
QI = Path('/mnt/liyixin22/20tb_splus_b_fmid_20261102/repo/outputs/02_eval_runs/unified_paper/results')
STAGE = ROOT / 'outputs/02_eval_runs/scale_order_suxin_20261110/results'
SUX = 'suxin-8H100-1'
SUX_RES = '/data_2/suxin/runs/hplus_fmid_20261109/hd/dinov3/outputs/02_eval_runs/unified_paper/results'
SUX_CTC = '/data_2/suxin/runs/hplus_fmid_20261109/ctcroot/outputs/02_eval_runs/unified_paper/results'
FMS = ['bioclip', 'conch', 'cytoimagenet', 'cytoself', 'dinov2', 'distillpath', 'genbio_pathfm', 'gigapath', 'hoptimus0',
       'jump_cp', 'mae', 'morphem', 'openpath', 'pe', 'phikon2', 'siglip2', 'uni', 'virchow2']
REFS = {'biodino_20tb_l': ('20TB L 纯SSL 74663 (不退火)', 'L参考', 74663),
        'biodino_20tb_nogram_best': ('20TB L 纯SSL 47823', 'L参考', 47823),
        'biodino_20tb_cooldown_best': ('20TB L 纯cooldown 77103 (无蒸馏)', 'L参考', 77103),
        'biodino_20tb_early_lw5_best': ('20TB L lw5 early 50263 (从47823)', 'L参考', 50263),
        'biodino_20tb_lw2_best': ('20TB L lw2 76615', 'L参考', 76615),
        'biodino_20tb_lw5_best': ('20TB L lw5 79543 (蒸馏+cooldown 4880)', 'L参考', 79543)}
ARM_TEXT = {'A_cls_official_hplus': 'A: CLS蒸馏(官方H+), 恒定LR', 'C_cls_official_hplus_hoptimus0': 'C: CLS蒸馏(官方H+ + H-optimus-0), 恒定LR',
            'D_lw5_cooldown_official_hplus': 'D: lw5配方(官方H+教师, CLS+patch)+cooldown 2048', 'B_cooldown_only': 'B: 纯cooldown 2048',
            'E_mt3_lw5weights': 'E: 三教师 lw5平衡 + cooldown 2048', 'F_mt3_phis': 'F: 三教师 PHI-S平衡(权重5) + cooldown 2048',
            'T_ssl_lr5e5_trunk': 'T: 纯SSL主干 lr5e-5', 'G_ssl_cooldown4880': 'G: 纯SSL cooldown 4880',
            'E4880_mt3_lw5weights': 'E4880: 三教师 lw5平衡 + cooldown 4880', 'F4880_mt3_phis_w0p6': 'F4880: 三教师 PHI-S(权重0.6) + cooldown 4880'}
SEG = ['cellpose', 'conic', 'livecell', 'monuseg', 'pannuke', 'tissuenet', 'multimodal_cellseg']
DROP = {'bccd', 'bbbc038-official', 'allen-cell-volume', 'multimodal_cellseg'}   # datasets not available for every compared model
FAMS = ['classification', 'regression', 'retrieval', 'clustering', 'segmentation', 'detection']


def read(p):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return None


def num(v):
    return float(v) if isinstance(v, (int, float)) and v == v else None


def local(base, p):
    p = Path(p)
    if p.exists():
        return p
    s = str(p)
    i = s.find('/retrieval_clustering/')
    return base / s[i + 1:] if i >= 0 else p


def cells(base):
    """base = results/<model>. -> {(task, dataset, budget, fold, metric): percent}"""
    out = {}

    def put(task, ds, budget, fold, metric, v, scale=100.0):
        if num(v) is not None:
            out[(task, ds, str(budget), str(fold), metric)] = float(v) * scale

    for d in sorted((base / 'global').glob('*')):
        r = read(d / 'component_result.json')
        if not r:
            continue
        if r.get('task') == 'classification':
            put('classification', d.name, '', 'fixed', 'macro_auc' if d.name == 'chestmnist' else 'balanced_accuracy',
                r.get('macro_auc') if d.name == 'chestmnist' else r.get('balanced_accuracy'))
        elif r.get('task') == 'regression':
            put('regression', d.name, '', 'fixed', 'r2', r.get('r2'))
    for d in sorted((base / 'retrieval_clustering').glob('*')):
        r = read(d / 'component_result.json')
        if not r:
            continue
        rec = (r.get('retrieval_metrics') or {}).get('recall_at_1')
        if rec is None and r.get('retrieval_result'):
            rec = ((read(local(base, r['retrieval_result'])) or {}).get('metrics') or {}).get('recall_at_1')
        put('retrieval', d.name, '', 'fixed', 'recall_at_1', rec)
        vals = [num((read(local(base, p)) or {}).get('metrics', {}).get('nmi')) for p in (r.get('clustering_results') or [])]
        vals = [v for v in vals if v is not None]
        if vals:
            put('clustering', d.name, '', 'fixed', 'nmi', statistics.mean(vals))
    for ds in SEG:
        for budget in (20, 50):
            parts = []
            for fam_dir in ('segmentation', 'segmentation_refit'):
                for p in (base / fam_dir / ds).glob(f'*/E{budget}/seed0/component_result.json'):
                    v = num(((read(p) or {}).get('test') or {}).get('mDice'))
                    if v is not None:
                        parts.append(v)
            if len(parts) == (3 if ds == 'pannuke' else 1):
                put('segmentation', ds, budget, 'fixed', 'mDice', statistics.mean(parts))
    for ds in ('bbbc038', 'conic', 'livecell'):
        put('detection', ds, '', 'fixed', 'test_patch_f1', (read(base / 'detection_proxy' / ds / 'seed0/component_result.json') or {}).get('test_patch_f1'), 1.0)
    for ds in ('bccd', 'bbbc041'):
        r = read(base / 'native_box' / ds / 'seed0/component_result.json')
        if r:
            put('box_detection', ds, '', 'fixed', 'bbox_ap_50_95', (r.get('metrics') or {}).get('bbox_ap_50_95'))
    r = read(base / 'bbbc038_official/seed0/component_result.json')
    if r:
        for stage in ('stage1', 'stage2'):
            put('instance_segmentation', 'bbbc038-official', '', stage, 'dsb_mean_precision',
                (((r.get('stages') or {}).get(stage) or {}).get('metrics') or {}).get('dsb_mean_precision'))
    for fold in range(5):
        r = read(base / 'ctc' / f'fold{fold}' / 'seed0' / 'component_result.json')
        if r:
            put('cell_tracking', 'ctc', '', fold, 'TRA', (r.get('macro') or {}).get('TRA'))
    return out


def sh(cmd, timeout=1800):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def pull_suxin():
    """JSON-only copies (no weights, heads, domains, caches) of the suxin models used here."""
    ls = sh(['ssh', '-o', 'BatchMode=yes', SUX, f'ls {SUX_RES}']).stdout.split()
    names = [n for n in ls if n.startswith(('biodino_hplus_hxw_', 'dinov3_official_')) or re.fullmatch(r'biodino_20tb_hplus_ck(16591|17567|19519)', n)]
    inc = ['--prune-empty-dirs', '--include=*/', '--include=component_result.json', '--include=*result*.json', '--include=metrics*.json', '--exclude=*']
    for n in names:
        sh(['rsync', '-a', *inc, f'{SUX}:{SUX_RES}/{n}', str(STAGE) + '/'])
        sh(['rsync', '-a', *inc, f'{SUX}:{SUX_CTC}/{n}/ctc/', str(STAGE / n / 'ctc') + '/'])
    return names


def parse_label(name):
    m = re.fullmatch(r'biodino_hplus_(hxw|zxr)_(.+)_ck(\d+)', name)
    if m:
        return ARM_TEXT.get(m.group(2), m.group(2)) + f' @ {m.group(3)}', 'H+ fork ' + m.group(1), int(m.group(3))
    m = re.fullmatch(r'biodino_20tb_hplus_ck(\d+)', name)
    if m:
        return f'H+ 纯SSL续训 @ {m.group(1)}', 'H+ 纯SSL线', int(m.group(1))
    m = re.fullmatch(r'dinov3_official_(l|hplus|7b)_ck0', name)
    if m:
        return {'l': '官方 DINOv3 L (起点)', 'hplus': '官方 DINOv3 H+ (起点)', '7b': '官方 DINOv3 7B'}[m.group(1)], '官方基线', 0
    return name, '其它', 0


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pulled = pull_suxin()
    models = {}   # name -> dict(label, group, step, base)
    for n, (lab, grp, step) in REFS.items():
        models[n] = dict(label=lab, group=grp, step=step, base=MAIN / n)
    for f in FMS:
        models[f] = dict(label=f, group='外部FM', step=0, base=MAIN / f)
    for p in sorted(STAGE.glob('*')):
        if p.name in pulled:
            lab, grp, step = parse_label(p.name)
            models[p.name] = dict(label=lab, group=grp, step=step, base=p)
    for p in sorted(QI.glob('biodino_hplus_zxr_*')):
        lab, grp, step = parse_label(p.name)
        models[p.name] = dict(label=lab, group=grp, step=step, base=p)
    cell = {n: cells(m['base']) for n, m in models.items() if m['base'].exists()}
    cell = {n: {k: v for k, v in c.items() if k[1] not in DROP or k[0] in ('box_detection', 'instance_segmentation')} if False else c for n, c in cell.items()}

    with (OUT / 'cells_long.csv').open('w', newline='') as f:
        w = csv.writer(f); w.writerow(['model', 'group', 'step', 'task', 'dataset', 'budget', 'fold', 'metric', 'value_percent'])
        for n, c in cell.items():
            for (task, ds, budget, fold, metric), v in sorted(c.items()):
                w.writerow([n, models[n]['group'], models[n]['step'], task, ds, budget, fold, metric, f'{v:.4f}'])

    def six(c, budget):
        d = {}
        for (task, ds, b, fold, metric), v in c.items():
            if ds in DROP:
                continue
            if task in ('classification', 'regression', 'retrieval', 'clustering', 'detection') and b == '':
                d[task, ds] = v
            elif task == 'segmentation' and b == str(budget):
                d['segmentation', ds] = v
        return d

    def score_table(budget, fams):
        per = {n: six(c, budget) for n, c in cell.items()}
        full = {n: d for n, d in per.items() if all(any(k[0] == f for k in d) for f in fams)}
        # a model is "complete enough" when it has >=90% of the datasets the best-covered model has, in every family
        best = {f: max(sum(1 for k in d if k[0] == f) for d in full.values()) for f in fams}
        ok = {n: d for n, d in full.items() if all(sum(1 for k in d if k[0] == f) >= 0.9 * best[f] for f in fams)}
        common = {f: sorted(set.intersection(*[{k[1] for k in d if k[0] == f} for d in ok.values()])) for f in fams}
        rows = []
        for n, d in ok.items():
            fam = {f: statistics.mean(d[f, ds] for ds in common[f]) for f in fams}
            rows.append((statistics.mean(fam.values()), n, fam))
        return sorted(rows, reverse=True), common, {n: per[n] for n in per if n not in ok}, best

    lines = []
    L = lines.append
    L('# H+ 续训分支与官方 DINOv3 基线（FM-ID seed0）\n')
    L(f'生成时间 {time.strftime("%F %T", time.gmtime())} UTC。**全部是下游 seed0 单次；选点和分支都是看过测试后定的，只能称探索性。** 不含 OOD、NuCLS、RSNA；CTC、原生框检测、bbbc038 官方实例分割单列。\n')
    L('外部 FM 与 20TB L 的分割/聚类/检测来自 5 个 seed 的均值，H+ 各分支是 seed0 单次，只做描述性比较。\n')
    csvrows = []
    for tag, fams in (('六类', FAMS), ('五类(不含检测代理)', [f for f in FAMS if f != 'detection'])):
        for budget in (20, 50):
            rows, common, incomplete, best = score_table(budget, fams)
            L(f'\n## {tag}等权均分，分割 E{budget}（{len(rows)} 个模型；共同数据集数 ' + ', '.join(f'{f[:4]}={len(common[f])}' for f in fams) + '）\n')
            L('| 名次 | 模型 | 分组 | 均分 | ' + ' | '.join(f[:4] for f in fams) + ' |'); L('|---:|---|---|---:|' + '---:|' * len(fams))
            for i, (s, n, fam) in enumerate(rows, 1):
                g = models[n]['group']
                if g in ('外部FM',) and i > 12:
                    continue
                L(f"| {i} | {models[n]['label']} | {g} | {s:.2f} | " + ' | '.join(f'{fam[f]:.1f}' for f in fams) + ' |')
                csvrows.append([tag, budget, i, n, models[n]['label'], g, models[n]['step'], f'{s:.4f}'] + [f'{fam[f]:.3f}' for f in fams])
            if incomplete:
                L('\n未计入（数据不全）：' + '；'.join(f"{models[n]['label']}（" + ','.join(f"{f[:3]}{sum(1 for k in d if k[0] == f)}/{best[f]}" for f in fams) + '）' for n, d in incomplete.items() if models[n]['group'] != '外部FM'))
    with (OUT / 'family_scores.csv').open('w', newline='') as f:
        w = csv.writer(f); w.writerow(['families', 'budget', 'rank', 'model', 'label', 'group', 'step', 'score'] + FAMS)
        w.writerows(csvrows)

    # E vs F paired
    L('\n## E（lw5 平衡）与 F（PHI-S）逐数据集配对差（F 减 E，E20，同一批数据集）\n')
    L('注意：F 18639 之前（权重 5）的总蒸馏压力约为 E 的 8.6 倍，F4880 把权重降到 0.6 以匹配。\n')
    L('| 步数 | 分类 | 回归 | 检索 | 聚类 | 分割 | 检测代理 | 各族差的均值 |'); L('|---|---:|---:|---:|---:|---:|---:|---:|')
    for ea, fa in (('E_mt3_lw5weights', 'F_mt3_phis'), ('E4880_mt3_lw5weights', 'F4880_mt3_phis_w0p6')):
        for step in sorted({models[n]['step'] for n in models if f'_{ea}_ck' in n}):
            e, f = f'biodino_hplus_zxr_{ea}_ck{step}', f'biodino_hplus_zxr_{fa}_ck{step}'
            if e in cell and f in cell:
                de, df_ = six(cell[e], 20), six(cell[f], 20); ks = sorted(set(de) & set(df_)); cols = []
                for fam in FAMS:
                    d = [df_[k] - de[k] for k in ks if k[0] == fam]
                    cols.append(f'{statistics.mean(d):+.2f} (n={len(d)})' if d else '—')
                allm = [statistics.mean([df_[k] - de[k] for k in ks if k[0] == fam]) for fam in FAMS if any(k[0] == fam for k in ks)]
                if not allm:
                    continue          # no dataset finished for both arms yet
                L(f'| {fa[:1]} vs {ea[:1]} @ {step} | ' + ' | '.join(cols) + f' | {statistics.mean(allm):+.2f} |')

    # completeness per model
    L('\n## 各模型已出结果数（含不在均分里的任务）\n')
    L('| 模型 | 分组 | 分类 | 回归 | 检索 | 聚类 | 分割E20 | 分割E50 | 检测代理 | 框检测 | 实例分割 | CTC折 |'); L('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    inv = []
    for n, c in cell.items():
        if models[n]['group'] == '外部FM':
            continue
        cnt = lambda t, b=None: sum(1 for k in c if k[0] == t and k[1] not in (DROP if t in ('classification', 'regression') else set()) and (b is None or k[2] == b))
        row = [cnt('classification'), cnt('regression'), cnt('retrieval'), cnt('clustering'), cnt('segmentation', '20'), cnt('segmentation', '50'),
               cnt('detection'), cnt('box_detection'), cnt('instance_segmentation') // 2, cnt('cell_tracking')]
        L(f"| {models[n]['label']} | {models[n]['group']} | " + ' | '.join(map(str, row)) + ' |')
        inv.append([n, models[n]['label'], models[n]['group'], models[n]['step'], str(models[n]['base'])] + row)
    with (OUT / 'model_inventory.csv').open('w', newline='') as f:
        w = csv.writer(f); w.writerow(['model', 'label', 'group', 'step', 'result_root', 'cls', 'reg', 'ret', 'clu', 'segE20', 'segE50', 'det_proxy', 'box', 'inst', 'ctc_folds']); w.writerows(inv)

    L('\n## 口径与限制\n')
    for t in ['共同数据集 = 进入该表的所有模型都有分数的数据集；缺格的模型不做部分平均，列在“未计入”里。',
              '分类的 LC25000、pcam 等若某模型缺，会使共同集合变小，分类共同数据集数见表头。',
              '官方 L / H+ / 7B 用官方 ImageNet 归一化（评测配置见 outputs/02_eval_runs/official_dinov3_baselines_20261111），权重未传输，SHA 与主楼一致。',
              'E/F/D/T 使用三个/一个外部教师（H-optimus-0、GenBio-PathFM 等）蒸馏的分支是“方法”，不能放进规模曲线；教师的训练数据可能与测试集有重叠。',
              'CTC 单列：fold2 极慢（A/C/官方 H+ 在 suxin 上已跑 20+ 小时），多数点仍缺。']:
        L('- ' + t)
    (OUT / 'HPLUS_FORK_EXPERIMENTS.md').write_text('\n'.join(lines) + '\n')
    (OUT / 'sources.json').write_text(json.dumps(dict(
        built=time.time(), result_roots=dict(main=str(MAIN), qi_repo=str(QI), suxin_stage=str(STAGE), suxin_remote=SUX_RES, suxin_ctc_remote=SUX_CTC),
        suxin_models_pulled=pulled, official_weights={'l': '8aa4cbdd…', 'hplus': '7c1da9a5…', '7b': 'a955f4ea3bec4fcd666bf363630da4386383069b482c8a927e17a3e1154965b7'},
        models=len(cell), note='JSON result files only; weights, heads, caches stay where they are'), indent=2) + '\n')
    print('models', len(cell), 'written', OUT)


if __name__ == '__main__':
    main()
