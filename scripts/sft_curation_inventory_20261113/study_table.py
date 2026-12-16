"""Read-only: per-study table across pools: est. samples, mix share, modality, native-res (>=1024) evidence."""
import json, glob, re, collections, csv
import numpy as np, pandas as pd
BASE = "/mnt/huawei_deepcad/dinov3/outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924/sft_curation_inventory_20261113"
summ = json.load(open(BASE + "/pool_summary.json"))
def study_of(p):
    m = re.search(r"000-LM-dataset-preprocessed/(0-large-model-dataset/[^/]+|[^/]+)", p or "")
    if m: return m.group(1)
    if "/tcga/" in (p or ""): return "TCGA/" + p.split("/tcga/")[1].split("/")[0]
    return "OTHER"
def short(s):
    dims = [x for x in s if x > 8]
    return min(dims[-2:]) if len(dims) >= 2 else (dims[0] if dims else 0)
rows = collections.defaultdict(lambda: collections.defaultdict(float))
mods = collections.defaultdict(collections.Counter)
ge = collections.defaultdict(list)
srcmap = {}
for pool in ("4TB", "15TB_r0", "15TB_r9"):
    n = summ[pool]["n_samples_sampled"]; est = summ[pool]["est_pool_samples"]
    mix = {"4TB": .21, "15TB_r0": .5581, "15TB_r9": .1419}[pool]
    for f in glob.glob(f"{BASE}/raw_meta/{pool}/*.jsonl"):
        for l in open(f):
            d = json.loads(l)
            p = d.get("original_source_path") or d.get("original_path") or d.get("source_path") or ""
            st = ("TCGA/" + d["project"].split("__")[2]) if d.get("project") else study_of(p)
            if d.get("source_dataset") and not d.get("project"): srcmap[d["source_dataset"]] = st
            rows[st][pool + "_n"] += 1
            rows[st][pool + "_est"] += est / n
            rows[st]["mix_share"] += mix / n
            m = d.get("method_label") or d.get("imaging_modality")
            if m: mods[st][m] += 1
            if pool == "4TB" and d.get("original_shape"): ge[st].append(short(d["original_shape"]) >= 1024)
            if pool == "15TB_r9" and d.get("original_shape"): ge[st].append(True)
sh = pd.read_csv(BASE + "/source_shapes_15TB_r0.csv")
sh["ss"] = pd.to_numeric(sh.short_side, errors="coerce")
ge15 = {srcmap.get(k, k): (float((g.ss >= 1024).mean()), int(g.ss.count()), float(g.ss.median())) for k, g in sh.groupby("source_dataset")}
out = []
for st, r in rows.items():
    g4 = ge.get(st)
    out.append({"study": st, "mix_share": round(r["mix_share"], 5),
                "est_4TB": int(r["4TB_est"]), "est_15TB_r0": int(r["15TB_r0_est"]), "est_15TB_r9": int(r["15TB_r9_est"]),
                "est_total_4TB_15TB": int(r["4TB_est"] + r["15TB_r0_est"] + r["15TB_r9_est"]),
                "modality_top": "; ".join(f"{k}" for k, v in mods[st].most_common(2)),
                "frac_ge1024_4TB_meta": round(float(np.mean(g4)), 3) if g4 else "",
                "frac_ge1024_15TB_tiffheader": round(ge15[st][0], 3) if st in ge15 else "",
                "n_tiff_headers": ge15[st][1] if st in ge15 else "", "median_short_side_15TB": ge15[st][2] if st in ge15 else ""})
out.sort(key=lambda x: -x["mix_share"])
pd.DataFrame(out).to_csv(BASE + "/study_table.csv", index=False)
df = pd.DataFrame(out)
# sample-weighted native >=1024 estimate per pool
for pool, col, ecol in (("4TB", "frac_ge1024_4TB_meta", "est_4TB"), ("15TB_r0", "frac_ge1024_15TB_tiffheader", "est_15TB_r0")):
    d = df[df[ecol] > 0].copy(); d[col] = pd.to_numeric(d[col], errors="coerce")
    cov = d[ecol][d[col].notna()].sum() / d[ecol].sum()
    w = (d[col] * d[ecol]).sum() / d[ecol][d[col].notna()].sum()
    print(pool, "frac samples with study-level shape evidence", round(cov, 4), "weighted frac >=1024", round(w, 4), "est samples from >=1024 originals", int(w * d[ecol][d[col].notna()].sum()))
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60)
print(df.head(45).to_string())
