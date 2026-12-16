#!/usr/bin/env python3
"""Merge the collaborator's 2026-11-20 7B delivery (E4880 from SSL ld094 21503 -> 26383; SSL ld094 21503/31743; E4880 from 21503).

Inputs : collab_7b_e4880_ld094_20261124/as_received/ (copied verbatim from outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924/collab_7b_e4880_ld094_20261124/dino_vae_7b_e4880ld094_26383.tar.zst)
Outputs: collab_15pts_long.csv           per-dataset primary metric for all 15 points (transcribed from e4880_ld094_scores_15pts.md)
         e4880ld094_regression_from_logs.csv  MAE + R2 of the new point, read from its own job logs (only point with logs)
         MERGE_CHECK.md                  consistency checks: 11 old columns vs 11-12 delivery, table vs logs
"""
import ast, csv, json, re
from pathlib import Path

REP = Path('/mnt/huawei_deepcad/dinov3/outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924')
D = REP / 'collab_7b_e4880_ld094_20261124'
A = D / 'as_received'
OLD = REP / 'collab_7b_21503_cls_distill_20261112' / 'per_dataset_table_as_received.md'


def parse_table(path, min_cols):
    hdr, rows = None, []
    for line in path.read_text().splitlines():
        if not line.startswith('| '):
            continue
        c = [x.strip() for x in line.strip().strip('|').split('|')]
        if c[0] == 'family' and c[1] == 'dataset':
            hdr = c
            continue
        if hdr and len(c) == len(hdr) and len(c) >= min_cols and not line.startswith('|---'):
            rows.append(dict(zip(hdr, c)))
    return hdr, rows


hdr, rows = parse_table(A / 'reports' / 'e4880_ld094_scores_15pts.md', 18)
POINTS = hdr[3:]
assert len(POINTS) == 15, POINTS
long = []
for r in rows:
    for p in POINTS:
        long.append({'family': r['family'], 'dataset': r['dataset'].replace(' *', '').strip(), 'metric': r['metric'], 'point': p,
                     'value': float(r[p]), 'in_49_only': '*' in r['dataset']})
with (D / 'collab_15pts_long.csv').open('w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(long[0])); w.writeheader(); w.writerows(long)

# --- check 1: the 11 shared columns against the 11-12 delivery
ohdr, orows = parse_table(OLD, 14)
oldv = {(r['family'], r['dataset'].replace(' *', '').strip(), p): float(r[p]) for r in orows for p in ohdr[3:]}
newv = {(x['family'], x['dataset'], x['point']): x['value'] for x in long}
shared = [k for k in oldv if k in newv]
diff = [(k, oldv[k], newv[k]) for k in shared if abs(oldv[k] - newv[k]) > 1e-9 * max(1, abs(oldv[k]))]
missing_old = sorted({k[:2] for k in oldv if k not in newv})

# --- check 2: new point's table values vs its own logs
logs = A / 'eval' / 'acceptance' / 'logs'


def complete(p):
    last = None
    for line in p.read_text(errors='replace').splitlines():
        if line.startswith('COMPLETE '):
            s = line[len('COMPLETE '):]
            s = s[s.index('{'):] if '{' in s else s     # lc25000 runner prints "<model> <dataset> {...}"
            try:
                last = json.loads(s)
            except ValueError:
                last = ast.literal_eval(s)
    return last


RD = ['bbbc005', 'bbbc013', 'conic-cell-count', 'livecell-cell-count', 'allen-cell-volume']
reg = []
for d in RD:
    j = complete(logs / f'biodino_7b__global__{d}.log')
    reg.append({'dataset': d, 'mae': j['mae'], 'r2': j['r2'], 'spearman': j.get('spearman'), 'n_test': j.get('n_test')})
with (D / 'e4880ld094_regression_from_logs.csv').open('w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(reg[0])); w.writeheader(); w.writerows(reg)

tab_new = {(x['family'], x['dataset']): x['value'] for x in long if x['point'] == 'e4880ld094_26383'}
logchk = []
for x in sorted(logs.glob('biodino_7b__global__*.log')):
    ds = x.stem.split('__global__')[1]
    j = complete(x)
    if not j:
        logchk.append((ds, 'no COMPLETE line', None, None)); continue
    key = 'mae' if j.get('task') == 'regression' else ('macro_auc' if 'macro_auc' in j and 'balanced_accuracy' not in j else 'balanced_accuracy')
    t = next((v for (fam, dd), v in tab_new.items() if dd == ds and fam in ('分类', '回归')), None)
    logchk.append((ds, key, j.get(key), t))
bad = [c for c in logchk if c[2] is None or c[3] is None or abs(c[2] - c[3]) > 5e-4 * max(1, abs(c[3]))]

L = ['# 合并核对（2026-11-24）\n',
     f'- 来源包：`outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924/collab_7b_e4880_ld094_20261124/dino_vae_7b_e4880ld094_26383.tar.zst`（SHA256 见 `SOURCE_TARBALL.sha256`），原样解包在 `as_received/`。',
     f'- 15 个点 × {len(rows)} 个数据集，转录为 `collab_15pts_long.csv`。',
     f'- **与 11-12 交付的 11 个旧点逐格对比**：共同格子 {len(shared)} 个，数值不同 {len(diff)} 个；11-12 有而本次没有的数据集：{missing_old or "无"}。']
for k, a, b in diff[:30]:
    L.append(f'  - {k}: 11-12 {a} → 本次 {b}')
L.append(f'- **新点（e4880ld094_26383）表格 vs 自己的作业日志**（分类、回归的全局作业，共 {len(logchk)} 个）：不一致 {len(bad)} 个。')
for c in bad:
    L.append(f'  - {c}')
L.append('- 回归 R²：只有新点有日志，所以只有它有 R²（`e4880ld094_regression_from_logs.csv`）。其它 3 个新点（E4880_26383、ssl_ld094_21503、ssl_ld094_31743）只有 MAE。')
(D / 'MERGE_CHECK.md').write_text('\n'.join(L) + '\n')
print('\n'.join(L))
