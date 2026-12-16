#!/usr/bin/env python3
"""Pre-specified modality subsets (independent of scores) + MAE regression view, main-figure models.
Modality labels describe the imaging technique of each dataset; they are fixed before looking at subset results."""
import runpy, json, csv, math, statistics, collections
from pathlib import Path
g = runpy.run_path('/mnt/huawei_deepcad/dinov3/scripts/build_fm18_nature6_dinov3_20261126.py', run_name='lib')
cells, NAME, TABLE = g['cells'], g['NAME'], g['table']
M = Path('/mnt/huawei_deepcad/dinov3/outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924')
OUT = M / 'fm18_idtongji/fm18_nature6_dinov3_20261126'
MOD = {  # dataset -> modality
 'micro': ['bbbc048-cellcycle', 'bloodmnist', 'chammi-allen-task1', 'chammi-allen-task2', 'chammi-cp-task1', 'chammi-cp-task2', 'chammi-cp-task3',
           'chammi-hpa-task1', 'chammi-hpa-task2', 'cyclops-protein-loc', 'tissuemnist', 'bbbc005', 'bbbc013', 'livecell-cell-count', 'allen-cell-volume',
           'hpa-subcellular', 'rxrx1-cross', 'rxrx3-core', 'cellpose', 'livecell', 'multimodal_cellseg', 'tissuenet', 'bbbc038', 'bbbc038-official', 'bccd'],
 'he': ['midog25-atypical', 'nct-crc-he', 'pathmnist', 'pcam', 'lc25000', 'conic-cell-count', 'crc-val-he-7k', 'nct-crc-he-100', 'nct-crc-he-1k', 'conic', 'monuseg', 'pannuke'],
 'radiology': ['breastmnist', 'chestmnist', 'dermamnist', 'octmnist', 'organamnist', 'organcmnist', 'organsmnist', 'pneumoniamnist', 'retinamnist']}
LABEL = {'micro': '细胞显微（荧光 / 相差 / 明场 / 血涂片）', 'he': 'H&E 病理', 'radiology': '非显微医学影像（X 光 / CT / OCT / 超声 / 眼底 / 皮肤镜）'}
mod_of = {d: k for k, v in MOD.items() for d in v}
MAIN = [x['model'] for x in json.load(open(OUT / 'main_figure_models.json'))['main_figure']]
BIO = ['e4880ld094_26383', 'E4880_26383']; ids = BIO + MAIN
F = ['分类', '回归', '检索', '聚类', '语义分割 均值', '检测代理', '实例分割', '框检测']
seg_mean = {}
for m in set(cells['语义分割 E20']) | set(cells['语义分割 均值']):
    d = {}
    for k in set(cells['语义分割 E20'].get(m, {})) & set(cells['语义分割 E50'].get(m, {})):
        d[k] = (cells['语义分割 E20'][m][k] + cells['语义分割 E50'][m][k]) / 2
    d.update(cells['语义分割 均值'].get(m, {})); seg_mean[m] = d
def fam_cells(f):
    return seg_mean if f == '语义分割 均值' else cells[f]
unmapped = sorted({k[0] for f in F for m in fam_cells(f) for k in fam_cells(f)[m]} - set(mod_of))
assert not [u for u in unmapped if u not in ('ctc', 'stage_mean', 'fold_mean')], unmapped
def table_for(sub):
    rows = {}
    for f in F:
        C = fam_cells(f); keys = sorted({k for m in ids for k in C.get(m, {}) if mod_of.get(k[0]) in sub})
        if f == '实例分割' and 'micro' in sub: keys = sorted(set(keys) | {('bbbc038-official', 'stage1'), ('bbbc038-official', 'stage2')})
        if not keys: continue
        sc = {}
        for m in ids:
            d = C.get(m, {})
            if f == '实例分割' and m in BIO:
                if m in TABLE['实例分割'][1] and 'micro' in sub: sc[m] = TABLE['实例分割'][1][m]
                continue
            if all(k in d for k in keys): sc[m] = statistics.mean(d[k] for k in keys)
        rows[f] = (len(keys), sc)
    return rows
def render(title, rows):
    md = [f'### {title}', '', '| 模型 | ' + ' | '.join(f'{f} ({n})' for f, (n, _) in rows.items()) + ' |', '|---|' + '---|' * len(rows)]
    for m in ids:
        cs = []
        for f, (n, s) in rows.items():
            cs.append(f'{s[m]:.1f} ({1 + sum(v > s[m] for v in s.values())})' if m in s else '—')
        md.append(f'| {NAME.get(m, m)} | ' + ' | '.join(cs) + ' |')
    return md
# ---- MAE regression view (lower is better) ----
mae = collections.defaultdict(dict)
for r in csv.DictReader(open(M / 'fm18_idtongji/fm18_id_mean_std_long.csv')):
    if r['metric'] == 'mae' and r['value']: mae[r['model']][r['dataset']] = float(r['value'])
for r in csv.DictReader(open(M / 'fm18_idtongji/nature6_20261126/nature6_id_long.csv')):
    if r['metric'] == 'mae': mae[r['model']][r['dataset']] = float(r['value'])
for r in csv.DictReader(open(M / '7b_collab_unified_20261125/collaborator_results_long.csv')):
    if r['point'] in BIO and r['task'] == 'regression' and r['metric'] == 'mae' and r['aggregation'] == 'reported_result': mae[r['point']][r['dataset']] = float(r['value'])
RES = Path('/mnt/huawei_deepcad/dinov3/outputs/02_eval_runs/unified_paper/results')
for m in list(mae):
    f = RES / m / 'global/allen-cell-volume/component_result.json'
    if 'allen-cell-volume' not in mae[m] and f.exists(): mae[m]['allen-cell-volume'] = json.loads(f.read_text())['mae']  # FM18 long table omits this MAE
for line in open(OUT / 'dinov3_7b_fp8off_regression_mae.txt'):
    d, v, _ = line.split(); mae['dinov3_official_7b_fp8off_ck0'][d] = float(v)
REG = ['bbbc005', 'bbbc013', 'conic-cell-count', 'livecell-cell-count', 'allen-cell-volume']
fm26 = json.load(open(OUT / 'fm26_models.json'))['models']
med = {d: statistics.median(mae[m][d] for m in fm26 if d in mae[m]) for d in REG}
md = ['# 按成像模态分组（预先按数据集成像方式划分，与分数无关）', '',
      '- 模态划分只依据数据集的成像方式：' + '；'.join(f'**{LABEL[k]}**：{", ".join(v)}' for k, v in MOD.items()) + '。',
      '- BioDINO 是生物显微模型；H&E 是病理 FM 与 E 方法两个教师（H-optimus-0、GenBio）的训练模态，并有教师重叠风险；非显微医学影像对所有模型都是模态外。三组都报告，主图建议用“细胞显微”，H&E 与全量放正文/补充。',
      '- 分数为族内数据集等权 ×100，括号为在本表 13 个模型中的名次；BioDINO-7B 为合作方 seed0，其余（含 DINOv3-7B）为 5 seed 均值。实例分割（BBBC038）属于显微组。', '']
for title, sub in [('全部数据集（对照，同主图表）', {'micro', 'he', 'radiology'}), ('细胞显微（建议主图）', {'micro'}), ('细胞显微 + H&E 病理（去掉非显微医学影像）', {'micro', 'he'}),
                   ('H&E 病理', {'he'}), ('非显微医学影像', {'radiology'})]:
    md += render(title, table_for(sub)) + ['']
md += ['## 回归用 MAE（越低越好；ld098 只有 MAE）', '',
       '- 各数据集单位不同，汇总用“MAE / FM26 该数据集中位数 MAE”的几何平均（<1 表示好于 FM26 中位数）；同时给逐数据集名次（在本表 13 个模型中）。', '',
       '| 模型 | ' + ' | '.join(REG) + ' | 相对 FM26 中位数（几何平均） | 平均名次 |', '|---|' + '---|' * (len(REG) + 2)]
have = [m for m in ids if all(d in mae[m] for d in REG)]
for m in have:
    ranks = [1 + sum(mae[o][d] < mae[m][d] for o in have) for d in REG]
    gm = math.exp(statistics.mean(math.log(mae[m][d] / med[d]) for d in REG))
    md.append(f'| {NAME.get(m, m)} | ' + ' | '.join(f'{mae[m][d]:.4g} ({r})' for d, r in zip(REG, ranks)) + f' | {gm:.3f} | {statistics.mean(ranks):.1f} |')
(OUT / 'MODALITY_SUBSETS_AND_MAE.md').write_text('\n'.join(md) + '\n')
print('\n'.join(md[5:]))
