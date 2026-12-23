#!/usr/bin/env python3
"""Main-figure model selection (user rules 2026-11-26) and its score table (no CTC).
Rules: (1) publication in Nature / Nature Medicine / Nature Methods (Nat Commun excluded);
(2) where a published successor/higher-tier counterpart exists keep only that one (Virchow not Virchow2, MUSK not CONCH);
(3) DINOv3 is represented by DINOv3-7B (no DINOv2); (4) the three teachers of the E distillation are always kept."""
import json, csv
from pathlib import Path
D = Path('/mnt/huawei_deepcad/dinov3/outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924/fm18_idtongji/fm18_nature6_dinov3_20261126')
t = json.load(open(D / 'family_scores.json'))
MAIN = [  # model id, display, venue, reason
    ('gigapath', 'Prov-GigaPath', 'Nature 2024', 'Nature 正刊'),
    ('chief', 'CHIEF (CTransPath)', 'Nature 2024', 'Nature 正刊'),
    ('musk', 'MUSK', 'Nature 2025', 'Nature 正刊；病理图文模型，取代 CONCH'),
    ('uni', 'UNI', 'Nature Medicine 2024', 'Nature Medicine'),
    ('virchow', 'Virchow', 'Nature Medicine 2024', 'Nature Medicine；Virchow2 未发表，用已发表的 v1'),
    ('cytoself', 'Cytoself', 'Nature Methods 2022', 'Nature Methods'),
    ('gpfm', 'GPFM', 'Nature Biomedical Engineering 2025（第 10 卷 2026）', 'Nature Biomedical Engineering（用户 2026-11-26 纳入）'),
    ('deepcellmorpho', 'DeepCellMorpho (DINOv2 ViT-B/16)', 'Nature Methods 2026', 'Nature Methods；用作者主表的标准版'),
    ('dinov3_official_7b_fp8off_ck0', 'DINOv3-7B（官方）', 'Meta 2025 (arXiv)', 'DINOv3 benchmark 代表；E 方法教师'),
    ('hoptimus0', 'H-optimus-0', 'Bioptimus 2024（模型发布）', 'E 方法教师'),
    ('genbio_pathfm', 'GenBio-PathFM', 'bioRxiv 2026', 'E 方法教师'),
]
EXCLUDED = [  # model, year, venue, reason
    ('conch', '2024', 'Nature Medicine', '同为病理图文模型，已有更新、发表级别更高的 MUSK（Nature 2025）'),
    ('mstar', '2025', 'Nature Communications', 'Nat Commun 不纳入主图'),
    ('virchow2', '2024', 'arXiv 预印本', '未正式发表；同系列已发表的 Virchow（Nat Med 2024）进主图'),
    ('dinov2', '2024', 'TMLR（2023 预印本）', '通用视觉自监督由 DINOv3-7B 代表'),
    ('dinov3_official_l_ck0 / dinov3_official_hplus_ck0', '2025', 'Meta arXiv', 'DINOv3 只取 7B 作 benchmark，L/H+ 不进 FM26'),
    ('deepcellmorpho_xb', '2026', 'Nature Methods', '同一篇论文里的消融版本（cross-batch），只取作者主表的标准 DINOv2 ViT-B/16'),
    ('phikon2', '2024', 'arXiv 预印本', '未正式发表'),
    ('distillpath', '2026', 'ECCV MedFM-Bench Workshop（arXiv 预印本）', '研讨会论文，非 Nature 系'),
    ('openpath', '2026', 'Hugging Face 模型发布（论文准备中）', '无论文'),
    ('morphem', '2026', 'ICLR（出自 CHAMMI-75 论文）', '会议论文，非 Nature 系'),
    ('mae', '2022', 'CVPR', '会议论文；通用视觉由 DINOv3-7B 代表'),
    ('bioclip', '2024', 'CVPR', '会议论文，非 Nature 系'),
    ('siglip2', '2025', 'arXiv 预印本', '未正式发表；通用视觉由 DINOv3-7B 代表'),
    ('pe', '2024', 'Recursion 模型发布（方法论文 CVPR 2024）', '模型发布 + 会议论文，非 Nature 系'),
    ('jump_cp', '2024', 'ICLR（ChannelViT）', '会议论文，非 Nature 系'),
    ('cytoimagenet', '2021', 'NeurIPS Workshop（LMRL）', '研讨会论文，非 Nature 系'),
]
BIO = [('e4880ld094_26383', 'BioDINO-7B ld094 E4880'), ('E4880_26383', 'BioDINO-7B ld098 E4880')]
F = ['分类', '回归', '检索', '聚类', '语义分割 E20', '语义分割 E50', '语义分割 均值', '检测代理', '实例分割', '框检测']
ids = [m for m, *_ in MAIN] + [b for b, _ in BIO]
name = {m: n for m, n, *_ in MAIN} | dict(BIO)
md = ['# 主图模型筛选与成绩（不含 CTC）', '',
      '**规则（用户 2026-11-26）**：① 发表在 Nature 正刊 / Nature Medicine / Nature Methods / Nature Biomedical Engineering（Nature Communications 不纳入）；② 同类模型有更高一级或已发表的版本时只取该版本（用 Virchow 不用 Virchow2，用 MUSK 不用 CONCH）；③ DINOv3 用 7B 作 benchmark 代表，不放 DINOv2；④ E 方法蒸馏的三个教师必须保留（7B E4880 的教师为官方 DINOv3-7B、H-optimus-0、GenBio-PathFM）。入选与否不看分数。', '',
      '## 主图 11 个对照模型', '', '| 模型 | 发表 | 入选理由 |', '|---|---|---|'] + [f'| {n} | {v} | {r} |' for _, n, v, r in MAIN]
md += ['', '## 未进主图（FM26 内的仍全部保留在补充材料总表）', '', '| 模型 | 年份 | 期刊 / 会议 | 不选的原因 |', '|---|---|---|---|'] + [f'| {m} | {y} | {v} | {r} |' for m, y, v, r in EXCLUDED]
md += ['', '## 主图成绩（族内数据集等权 ×100；括号 = 在主图 13 个模型中的名次）', '',
       '| 模型 | ' + ' | '.join(F) + ' |', '|---|' + '---|' * len(F)]
rows = []
for m in ids:
    cells = []
    for f in F:
        s = {k: v for k, v in t[f]['scores'].items() if k in ids}
        cells.append(f'{s[m]:.1f} ({1 + sum(v > s[m] for v in s.values())}/{len(s)})' if m in s else '—')
    md.append(f'| {name[m]} | ' + ' | '.join(cells) + ' |'); rows.append([name[m]] + cells)
md += ['', '- 分类为全部模型共有的 24 个数据集（不含 LC25000）；回归取 R²，ld098 无 R² 故为空；ld098 只有 E20/E50 均值。',
       '- 下游 seed：11 个对照模型（含 DINOv3-7B）均为 5 seed 均值；两个 BioDINO-7B 为合作方 seed0。',
       '- MUSK 按原生 384 输入复测，各族变化均在 ±0.6 以内（补充材料），保留 224 流程的正式结果。',
       '- E4880 的教师包含 H-optimus-0 与 GenBio-PathFM，H&E 数据集上存在与教师重叠的风险（合作方说明），主图注释里应写明“学生 vs 教师”。']
(D / 'MAIN_FIGURE_SELECTION.md').write_text('\n'.join(md) + '\n')
json.dump({'rules': md[2], 'main_figure': [{'model': m, 'display': n, 'venue': v, 'reason': r} for m, n, v, r in MAIN],
           'biodino': [b for b, _ in BIO], 'excluded': [{'model': m, 'year': y, 'venue': v, 'reason': r} for m, y, v, r in EXCLUDED]},
          open(D / 'main_figure_models.json', 'w'), indent=1, ensure_ascii=False)
print('\n'.join(md[-17:]))
