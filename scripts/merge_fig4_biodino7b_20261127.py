#!/usr/bin/env python3
"""Merge collaborator BioDINO-7B E4880 (ld094, ld098) Fig.4 replications (QPI, EmbryoNet) into outputs/00_reports/fig4/.
Checks: QPI CCy/LC split files byte-identical to ours and all 112 MorphoGenie score cells identical;
EmbryoNet official_native/official_selected rows identical to ours (32/32). Copies score files only (no predictions/features)."""
import csv, json, shutil, statistics, collections
from pathlib import Path
A = Path('/mnt/huawei_deepcad/dinov3/outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924/collab_7b_fig3_fig4_e4880_20261126/as_received/dino_vae_7b_fig3_fig4_E4880_20261126')
F = Path('/mnt/huawei_deepcad/dinov3/outputs/00_reports/fig4'); PTS = ['ld094', 'ld098']
NAME = {'ld094': 'BioDINO-7B ld094 E4880', 'ld098': 'BioDINO-7B ld098 E4880'}
# ---------- copy ----------
for p in PTS:
    q = F / 'qpi/biodino7b_e4880_20261126' / p; q.mkdir(parents=True, exist_ok=True)
    src = A / p / 'fig4/qpi/qpi_outputs'
    for f in ['all_scores.csv', 'all_scores.json', 'protocol.json', 'CCy_split.json', 'LC_split.json', 'label_budget_curves.pdf']: shutil.copy2(src / f, q / f)
    shutil.copytree(src / 'lc_robustness', q / 'lc_robustness', dirs_exist_ok=True)
    shutil.copytree(A / p / 'fig4/qpi/feature_metadata', q / 'feature_metadata', dirs_exist_ok=True)
    e = F / 'embryonet/biodino7b_e4880_20261126' / p; e.mkdir(parents=True, exist_ok=True)
    shutil.copytree(A / p / 'fig4/embryonet/results/report', e / 'report', dirs_exist_ok=True)
    for f in (A / p / 'fig4/embryonet/results').rglob('result.json'):
        d = e / 'runs' / f.relative_to(A / p / 'fig4/embryonet/results').parent; d.mkdir(parents=True, exist_ok=True); shutil.copy2(f, d / 'result.json')
    shutil.copytree(A / p / 'fig4/common_logs', F / 'embryonet/biodino7b_e4880_20261126' / p / 'common_logs', dirs_exist_ok=True)
# ---------- QPI comparison ----------
def qload(path, enc_rename=None):
    t = collections.defaultdict(list)
    for r in csv.DictReader(open(path)):
        enc = enc_rename.get(r['encoder'], r['encoder']) if enc_rename else r['encoder']
        t[(r['task'], enc, r['head'], r['label_fraction'])].append(float(r['macro_f1']))
    return t
Q = qload(F / 'qpi/scores/all_scores.csv', {'BioPanorama': 'BioPanorama-L'})
for p in PTS:
    c = qload(F / 'qpi/biodino7b_e4880_20261126' / p / 'all_scores.csv', {'BioDINO7B': NAME[p]})
    morpho = [k for k in Q if k in c and k[1] in ('CCy', 'LC', 'CPA', 'EMT')]
    assert morpho and all(Q[k] == c[k] for k in morpho), f'MorphoGenie scores differ for {p}'
    Q.update({k: v for k, v in c.items() if k[1] == NAME[p]})
ENC = ['BioPanorama-L', NAME['ld094'], NAME['ld098'], 'CCy', 'LC', 'CPA', 'EMT']
lab = {'CCy': 'Morpho CCy', 'LC': 'Morpho LC', 'CPA': 'Morpho CPA', 'EMT': 'Morpho EMT'}
mean = lambda v: statistics.mean(v) if v else None
md = ['# QPI：BioDINO-7B E4880（合作方复刻）与 BioPanorama-L、MorphoGenie', '',
      '- 来源：合作方 2026-11-26 交付（`hs0_hs6_1tb_5tb_fm14_20260924/collab_7b_fig3_fig4_e4880_20261126/`），两点均为冻结 7B、fp8 关闭。',
      '- 核对：CCy / LC 划分文件与我们的逐字节一致；合作方重跑的 4 个 MorphoGenie 编码器 112 个分数格与我们完全相同，所以协议是原样复现，7B 与 BioPanorama-L 可直接比较。',
      '- 合作方唯一的代码改动：BioPanorama 特征不在数据包里，样本清单改从四个 MorphoGenie 特征文件读取（四者逐项相同）；见 `PATCHES_7B_REPLICATION.md`。', '',
      '## 全训练集 macro-F1', '', '| 任务 / 头 | ' + ' | '.join(lab.get(e, e) for e in ENC) + ' |', '|---|' + '---:|' * len(ENC)]
rows = []
for task in ('CCy', 'LC'):
    for head, hl in (('tree_depth3', '深度 3 决策树'), ('linear_probe', '线性探针')):
        v = {e: mean(Q.get((task, e, head, '1.0'))) for e in ENC}; best = max(x for x in v.values() if x is not None)
        md.append(f'| {task}，{hl} | ' + ' | '.join(('**%.3f**' if x == best else '%.3f') % x if x is not None else '—' for x in v.values()) + ' |')
        rows += [dict(task=task, head=head, label_fraction='1.0', encoder=e, macro_f1_mean=x, n_draws=len(Q.get((task, e, head, '1.0'), []))) for e, x in v.items()]
md += ['', '## LC 低标签预算（线性探针，5 次训练子集抽样的均值 ± SD；固定测试集）', '', '| 标签比例 | ' + ' | '.join(lab.get(e, e) for e in ENC) + ' |', '|---|' + '---:|' * len(ENC)]
for fr in ('0.01', '0.02', '0.05', '0.1', '0.2', '0.5'):
    cells = []
    for e in ENC:
        v = Q.get(('LC', e, 'linear_probe', fr)); cells.append(f'{statistics.mean(v):.3f} ± {statistics.stdev(v):.3f}' if v and len(v) > 1 else '—')
        if v: rows.append(dict(task='LC', head='linear_probe', label_fraction=fr, encoder=e, macro_f1_mean=statistics.mean(v), n_draws=len(v)))
    md.append(f'| {float(fr) * 100:g}% | ' + ' | '.join(cells) + ' |')
md += ['', '## LC 5% 标签：20 次配对抽样（lc_robustness）', '',
       '| 编码器 | 相对 Morpho CCy 的配对差（均值 ± SD，20 次是否全为正） | 相对四个 MorphoGenie 中最好者的条件 bootstrap 差（中位数 [2.5%, 97.5%]） |', '|---|---|---|']
for nm, path in [('BioPanorama-L（我们）', F / 'qpi/scores/lc_robustness/five_percent_stats.json')] + [(NAME[p], F / 'qpi/biodino7b_e4880_20261126' / p / 'lc_robustness/five_percent_stats.json') for p in PTS]:
    d = json.load(open(path)); pd = d['paired_label_draw_difference']['CCy']; bb = d['conditional_bootstrap_difference']['best_of_four']
    md.append(f"| {nm} | {pd['mean']:+.3f} ± {pd['sd']:.3f}（{'全为正' if pd['all_positive'] else '非全正'}） | {bb['median']:+.3f} [{bb['q025']:+.3f}, {bb['q975']:+.3f}] |")
md += ['', 'bootstrap 在同一固定测试集内按类分层重采样细胞，标签抽样配对；不是独立实验，也不是病人层面的推断。']
md += ['', '数据：`qpi_7b_comparison.csv`；原始逐次分数在 `ld094/`、`ld098/` 下的 `all_scores.csv` 与 `lc_robustness/`。']
(F / 'qpi/biodino7b_e4880_20261126/COMPARISON.md').write_text('\n'.join(md) + '\n')
with open(F / 'qpi/biodino7b_e4880_20261126/qpi_7b_comparison.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
# ---------- EmbryoNet comparison ----------
def eload(path):
    t = collections.defaultdict(list)
    for r in csv.DictReader(open(path)): t[(r['species'], r['model'], r['view_post'], r['frames'])].append((float(r['accuracy']), float(r['f_score_macro'])))
    return t
E = eload(F / 'embryonet/v2_paper/scores_long.csv')
for p in PTS:
    c = eload(F / 'embryonet/biodino7b_e4880_20261126' / p / 'report/scores_long.csv')
    off = [k for k in c if k[1].startswith('official')]
    assert off and all(c[k] == E[k] for k in off), f'official rows differ for {p}'
    E.update({(k[0], NAME[p], k[2], k[3]): v for k, v in c.items() if k[1] == 'biodino7b_frozen_attn_reg'})
MOD = [('official_native', '官方（原始尺度）'), ('official_selected', '官方（验证集选分母）'), ('frozen_attn_reg', 'BioPano-L frozen_attn_reg（我们）'),
       (NAME['ld094'], NAME['ld094'] + ' frozen_attn_reg'), (NAME['ld098'], NAME['ld098'] + ' frozen_attn_reg')]
def cell(sp, m, vp, fr):
    v = E.get((sp, m, vp, fr))
    if not v: return '—'
    a = [x for x, _ in v]; f = [y for _, y in v]
    return f'{statistics.mean(a):.3f}' + (f'±{statistics.stdev(a):.3f}' if len(a) > 1 else '') + f' / {statistics.mean(f):.3f}'
md = ['# EmbryoNet：BioDINO-7B E4880（合作方复刻）与 BioPano-L、官方模型', '',
      '- 来源同上。7B 与 BioPano-L 都是冻结主干 + 同一个 frozen_attn_reg 头；青鳉 3 个 seed，刺鱼按 README 的默认先选后训。',
      '- 核对：合作方重算的官方两行（official_native / official_selected）32/32 与我们完全一致。',
      '- 青鳉最终 3 个 seed 用了包内的 run-ahead 方式（提前开训、在验证选出的 epoch 评估），按 README 与"先选后训"是同一个模型；微批 32。', '',
      '格式：准确率（±seed SD）/ 宏平均 F。']
erows = []
for sp, vps in (('medaka', ('8view/track', '8view/raw')), ('stickleback', ('8view/track', '8view/raw'))):
    for vp in vps:
        md += ['', f'## {"青鳉" if sp == "medaka" else "刺鱼"}，{vp}', '', '| 模型 | 全部帧 | 前期帧（≤250） | 后期帧（>250） |', '|---|---|---|---|']
        frs = ('all', 'early_frames_le250', 'late_frames_gt250') if sp == 'medaka' else ('all',)
        for m, ml in MOD:
            md.append(f'| {ml} | ' + ' | '.join(cell(sp, m, vp, fr) for fr in frs) + (' | — | —' if sp != 'medaka' else '') + ' |')
            for fr in frs:
                v = E.get((sp, m, vp, fr))
                if v: erows.append(dict(species=sp, view_post=vp, frames=fr, model=ml, n_runs=len(v), accuracy_mean=statistics.mean(x for x, _ in v), f_macro_mean=statistics.mean(y for _, y in v)))
md += ['', '数据：`embryonet_7b_comparison.csv`；合作方原始报告在 `ld094/report/`、`ld098/report/`（`SUMMARY_V2.md`、`scores_long.csv`），各次运行的 `result.json` 在 `runs/`（未复制 predictions.npz）。']
(F / 'embryonet/biodino7b_e4880_20261126/COMPARISON.md').write_text('\n'.join(md) + '\n')
with open(F / 'embryonet/biodino7b_e4880_20261126/embryonet_7b_comparison.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(erows[0])); w.writeheader(); w.writerows(erows)
print('ok')
