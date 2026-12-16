"""Read-only: TIFF header shapes of original source images for sampled 15TB_r0 records, stratified by study.
Only reads TIFF headers (tifffile series shape), never pixel data."""
import json, glob, random, collections, os, csv, re
from concurrent.futures import ThreadPoolExecutor
import tifffile
BASE = "/mnt/huawei_deepcad/dinov3/outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924/sft_curation_inventory_20261113"
PER_STUDY = 12
def study_of(p):
    m = re.search(r"000-LM-dataset-preprocessed/(0-large-model-dataset/[^/]+|[^/]+)", p or "")
    return m.group(1) if m else "OTHER"
recs = []
for f in sorted(glob.glob(BASE + "/raw_meta/15TB_r0/*.jsonl")):
    for l in open(f):
        d = json.loads(l); recs.append((d.get("original_source_path") or d.get("source_path"), d.get("source_dataset"), d.get("tile_row"), d.get("tile_col"), d.get("source_crop_h")))
rng = random.Random(0); rng.shuffle(recs)
by = collections.defaultdict(list); seen = set()
for r in recs:
    if r[0] in seen: continue
    if len(by[r[1]]) < PER_STUDY: by[r[1]].append(r); seen.add(r[0])
todo = [r for v in by.values() for r in v]
def shape(r):
    p = r[0]
    for q in (p, p.replace("/mnt/deepcad_nfs_rw/", "/mnt/deepcad_nfs/", 1)):
        if os.path.exists(q):
            try:
                with tifffile.TiffFile(q) as t:
                    s = t.series[0]; return q, list(s.shape), s.axes, str(s.dtype)
            except Exception as e:
                return q, None, "ERR:" + type(e).__name__, None
    return p, None, "MISSING", None
with ThreadPoolExecutor(6) as ex:
    res = list(ex.map(shape, todo))
rows = []
for r, (q, sh, ax, dt) in zip(todo, res):
    hw = None
    if sh and ax and "Y" in ax and "X" in ax:
        hw = (sh[ax.index("Y")], sh[ax.index("X")])
    rows.append({"source_dataset": r[1], "path": q, "shape": sh, "axes": ax, "dtype": dt,
                 "H": hw[0] if hw else "", "W": hw[1] if hw else "", "short_side": min(hw) if hw else "",
                 "tile_row": r[2], "tile_col": r[3], "source_crop_h": r[4]})
with open(BASE + "/source_shapes_15TB_r0.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(len(rows))
