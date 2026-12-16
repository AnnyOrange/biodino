#!/usr/bin/env python3
"""TCGA slide-level labels for the SFT auxiliary loss (user 2026-11-13: "先用 TCGA 开始建标签").

Source: the training shards themselves (15TB_from_20TB r9*, where every TCGA H&E tile sits; inventory 2026-11-13).  Each tile's
meta.json carries `project` (pathology_public__tcga__TCGA-<X>__...) and `slide` (TCGA barcode); patient = first 12 characters.

Outputs (OUT):
  tcga_tiles.csv.gz        one row per TCGA tile: shard, key, project, slide, patient, x, y, mpp, label4, label3, split
  tcga_patient_split.json  patient -> split ('train' | 'val' | 'excluded'), classes, seed, exclusion reasons
  TCGA_LABELS.md           counts per class / split, rules
Rules: the 10 MoNuSeg patients present in our TCGA slides are excluded from every label (their tiles stay in SSL as before);
patients (not tiles, not slides) are split 90/10 per project with seed 0; label4 = COAD/READ/LUAD/LUSC, label3 merges COAD+READ
(colorectal; READ vs COAD is not reliably separable on H&E).  Read-only: only .meta.json members are read; nice 19, 8 processes.
"""
import csv, gzip, json, os, random, sys, tarfile, time
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

SHARDS = sorted(Path('/mnt/huawei_blm/DATA/15TB_from_20TB').glob('filtered_projection_20TB_nested-r9*.tar'))
OUT = Path('/mnt/huawei_deepcad/dinov3/outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924/sft_tcga_labels_20261113')
MONUSEG_PATIENTS = ['TCGA-18-5592', 'TCGA-21-5784', 'TCGA-21-5786', 'TCGA-38-6178', 'TCGA-44-2665', 'TCGA-49-4488',
                    'TCGA-50-5931', 'TCGA-69-7764', 'TCGA-AY-A8YK', 'TCGA-NH-A8F7']
L4 = {'TCGA-COAD': 0, 'TCGA-READ': 1, 'TCGA-LUAD': 2, 'TCGA-LUSC': 3}
L3 = {'TCGA-COAD': 0, 'TCGA-READ': 0, 'TCGA-LUAD': 1, 'TCGA-LUSC': 2}


def scan(shard):
    rows, other = [], 0
    with tarfile.open(shard, 'r') as tf:
        for m in tf:
            if not m.name.endswith('.meta.json'):
                continue
            d = json.loads(tf.extractfile(m).read())
            proj = str(d.get('project', ''))
            if not proj.startswith('pathology_public__tcga__'):
                other += 1
                continue
            p = proj.split('__')[2]
            slide = d['slide']
            x, y = (d.get('crop_coordinates') or [None, None])[:2]
            rows.append([shard.name, m.name[:-len('.meta.json')], p, slide, slide[:12], x, y, d.get('mpp')])
    return rows, other


def main():
    os.nice(19)
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cache = OUT / 'scan_cache.pkl'
    if cache.exists():
        import pickle; rows, other = pickle.load(open(cache, 'rb'))
    else:
      rows, other = [], 0
      with Pool(8) as pool:
        for i, (r, o) in enumerate(pool.imap_unordered(scan, SHARDS), 1):
            rows += r; other += o
            if i % 20 == 0:
                print(f'{i}/{len(SHARDS)} shards, {len(rows)} TCGA tiles, {time.time() - t0:.0f}s', flush=True)
      import pickle; pickle.dump((rows, other), open(cache, 'wb'))
    unknown = sorted({r[2] for r in rows} - set(L4))
    assert not unknown, unknown
    patients = defaultdict(set)
    for r in rows:
        patients[r[2]].add(r[4])
    multi = [p for p in set(r[4] for r in rows) if sum(p in s for s in patients.values()) > 1]
    rng = random.Random(0)
    split = {p: 'excluded' for p in MONUSEG_PATIENTS}
    for proj in sorted(patients):
        ps = sorted(p for p in patients[proj] if p not in split)
        rng.shuffle(ps)
        n_val = max(1, round(0.1 * len(ps)))
        for i, p in enumerate(ps):
            split.setdefault(p, 'val' if i < n_val else 'train')
    with gzip.open(OUT / 'tcga_tiles.csv.gz', 'wt', newline='') as f:
        w = csv.writer(f)
        w.writerow(['shard', 'key', 'project', 'slide', 'patient', 'x', 'y', 'mpp', 'label4', 'label3', 'split'])
        for r in sorted(rows, key=lambda r: (r[0], r[1])):
            w.writerow(r + [L4[r[2]], L3[r[2]], split[r[4]]])
    (OUT / 'tcga_patient_split.json').write_text(json.dumps(dict(
        seed=0, val_fraction_per_project=0.1, classes4=L4, classes3=L3, excluded_monuseg_patients=MONUSEG_PATIENTS,
        patients_in_several_projects=sorted(multi), split=dict(sorted(split.items()))), indent=1) + '\n')
    tiles = Counter((r[2], split[r[4]]) for r in rows)
    slides = Counter((pj, split[pt]) for pj, _, pt in {(r[2], r[3], r[4]) for r in rows})
    pats = Counter((proj, split[p]) for proj, s in patients.items() for p in s)
    L = ['# TCGA 切片级标签（SFT 第一步，2026-11-13）\n',
         f'来源：训练分片 15TB_from_20TB r9*（{len(SHARDS)} 个分片，全量读取 meta），TCGA tile {len(rows):,} 个，非 TCGA {other:,} 个。',
         '患者 = slide 条码前 12 位。按患者每个 project 内 90/10 划分（seed 0）；MoNuSeg 的 10 名患者全部排除（只是不给标签，SSL 照旧）。',
         'label4 = COAD/READ/LUAD/LUSC；label3 把 COAD 与 READ 合并为结直肠（两者在 H&E 上难以可靠区分）。',
         '注意：LUAD/LUSC/结直肠与 LC25000 的类别、与 NCT-CRC/pathmnist 的器官维度是同一类标签，用了这个 SFT 后 LC25000 不再是独立证据。\n',
         '| project | 划分 | 患者 | 切片 | tile |', '|---|---|---:|---:|---:|']
    for proj in sorted(L4):
        for sp in ('train', 'val', 'excluded'):
            if tiles[(proj, sp)]:
                L.append(f'| {proj} | {sp} | {pats[(proj, sp)]} | {slides[(proj, sp)]} | {tiles[(proj, sp)]:,} |')
    L.append(f'\n跨 project 的患者：{len(multi)} 个{("（" + ", ".join(sorted(multi)[:10]) + "）") if multi else ""}。')
    L.append(f'扫描耗时 {time.time() - t0:.0f} 秒。文件：`tcga_tiles.csv.gz`、`tcga_patient_split.json`。')
    (OUT / 'TCGA_LABELS.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
