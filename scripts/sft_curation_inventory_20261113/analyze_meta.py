"""Read-only analysis of sampled meta jsonl (from extract_meta.py). Writes CSV/JSON summaries."""
import json, os, glob, random, re, collections, csv, sys
import numpy as np
BASE = "/mnt/huawei_deepcad/dinov3/outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924/sft_curation_inventory_20261113"
RAW = BASE + "/raw_meta"
MIX = {"1TB": .09, "4TB": .21, "15TB_r0": .5581, "15TB_r9": .1419}
def study_of(path):
    if not path: return ""
    m = re.search(r"000-LM-dataset-preprocessed/(0-large-model-dataset/[^/]+|[^/]+)", path)
    if m: return m.group(1)
    m = re.search(r"IDR_Preprocessed_high_quality/([^/]+)", path)
    if m: return "IDRHQ/" + m.group(1)
    if "/tcga/" in path: return "TCGA/" + path.split("/tcga/")[1].split("/")[0]
    return "OTHER:" + "/".join(path.split("/")[:4])
def filled(v):
    return v is not None and v != "" and v != [] and v != {}
def nch(d):
    for k in ("available_channels", "source_channel_indices", "channel_indices"):
        if isinstance(d.get(k), list): return len(d[k])
    return d.get("channel_count")
def path_of(d):
    for k in ("original_source_path", "original_path", "source_path", "path"):
        if d.get(k): return d[k]
    return ""
out = {}
rows_field, rows_ds, rows_mod = [], [], []
rng = random.Random(0)
pathchecks = []
for pool in MIX:
    sel = json.load(open(f"{RAW}/{pool}_selection.json"))
    recs = []; per_shard = []
    for f in sorted(glob.glob(f"{RAW}/{pool}/*.jsonl")):
        r = [json.loads(l) for l in open(f)]; per_shard.append(len(r)); recs += r
    n = len(recs); S = sel["n_shards"]
    st = {"pool": pool, "n_shards_total": S, "n_shards_sampled": len(per_shard), "n_samples_sampled": n,
          "samples_per_shard_mean": float(np.mean(per_shard)), "samples_per_shard_min": int(min(per_shard)), "samples_per_shard_max": int(max(per_shard)),
          "est_pool_samples": int(round(np.mean(per_shard) * S))}
    fc = collections.Counter()
    for d in recs:
        for k, v in d.items():
            if not k.startswith("_") and filled(v): fc[k] += 1
    keys = sorted({k for d in recs for k in d if not k.startswith("_")})
    for k in keys: rows_field.append({"pool": pool, "field": k, "fill_rate": round(fc[k] / n, 4)})
    # dataset / study
    dsk = "dataset_name" if pool in ("1TB", "4TB") else "source_dataset"
    ds = collections.Counter((d.get(dsk) or d.get("dataset_name") or "") for d in recs)
    stc = collections.Counter(study_of(path_of(d)) for d in recs)
    if pool == "15TB_r9": stc = collections.Counter((("TCGA/" + d["project"].split("__")[2]) if d.get("project") else study_of(path_of(d))) for d in recs)
    for k, v in stc.most_common():
        rows_ds.append({"pool": pool, "study_or_source": k, "n_sampled": v, "frac": round(v / n, 5),
                        "est_pool_samples": int(round(v / n * st["est_pool_samples"])), "train_mix_share": round(v / n * MIX[pool], 5)})
    st["dataset_field_top"] = ds.most_common(15)
    mod = collections.Counter((d.get("method_label") or d.get("imaging_modality") or "") for d in recs)
    for k, v in mod.most_common(): rows_mod.append({"pool": pool, "modality": k, "n_sampled": v, "frac": round(v / n, 5), "train_mix_share": round(v / n * MIX[pool], 5)})
    st["channels"] = dict(collections.Counter(nch(d) for d in recs).most_common())
    # shapes
    if pool == "4TB" or pool == "15TB_r9":
        sh = [d.get("original_shape") for d in recs]
        def _short(s):
            dims = [x for x in s if x > 8]
            return min(dims[-2:]) if len(dims) >= 2 else (dims[0] if dims else 0)
        short = np.array([_short(s) for s in sh if s])
        st["orig_shape_known_frac"] = round(len(short) / n, 4)
        st["orig_short_side_quantiles"] = {q: float(np.quantile(short, q)) for q in (0.05, .25, .5, .75, .95)} if len(short) else None
        st["frac_orig_short_ge_1024"] = round(float((short >= 1024).mean()), 4) if len(short) else None
        st["frac_orig_short_ge_2048"] = round(float((short >= 2048).mean()), 4) if len(short) else None
        st["orig_shape_top"] = collections.Counter(str(s) for s in sh).most_common(10)
    if pool == "1TB":
        offs = []
        for d in recs:
            m = re.search(r"_p(\d+)_(\d+)", d.get("source_sample_id", ""))
            offs.append((int(m.group(1)), int(m.group(2))) if m else None)
        has = [o for o in offs if o]
        st["frac_from_patched_originals(_pX_Y in id)"] = round(len(has) / n, 4)
        st["frac_offset_ge_512_either_axis"] = round(sum(1 for o in has if max(o) >= 512) / n, 4)
        st["tile_shape_top"] = collections.Counter(str(d.get("source_image_shape")) for d in recs).most_common(8)
    if pool == "15TB_r0":
        st["source_crop_h_top"] = collections.Counter(d.get("source_crop_h") for d in recs).most_common(8)
        st["max_tile_index_top"] = collections.Counter(max(d.get("tile_row") or 0, d.get("tile_col") or 0) for d in recs).most_common(10)
        st["selection_stratum_top"] = collections.Counter(d.get("selection_stratum") for d in recs).most_common(15)
        for k in ("final_score", "cosine_similarity"):
            v = np.array([d[k] for d in recs if isinstance(d.get(k), (int, float))])
            st[k + "_quantiles"] = {q: round(float(np.quantile(v, q)), 4) for q in (0, .01, .05, .25, .5, .75, .95, .99, 1)}
    if pool == "15TB_r9":
        st["mpp_top"] = collections.Counter(d.get("mpp") for d in recs).most_common(5)
        st["n_slides_sampled"] = len({d.get("slide") for d in recs if d.get("slide")})
        st["tcga_project_samples"] = collections.Counter(d["project"].split("__")[2] for d in recs if d.get("project")).most_common()
        st["tcga_project_slides"] = {k: len({d["slide"] for d in recs if d.get("project", "").split("__")[2:3] == [k]}) for k in ("TCGA-COAD", "TCGA-READ", "TCGA-LUAD", "TCGA-LUSC")}
        st["tissue_frac_quantiles"] = {q: round(float(np.quantile([d.get("tissue_frac", 0) for d in recs], q)), 3) for q in (.05, .5, .95)}
    if pool in ("1TB", "4TB"):
        v = np.array([d["variance_value"] for d in recs if isinstance(d.get("variance_value"), (int, float))])
        st["variance_value_quantiles"] = {q: float(np.quantile(v, q)) for q in (0, .01, .05, .25, .5, .75, .95, .99, 1)}
    # path existence sample (200)
    idx = rng.sample(range(n), min(200, n))
    ex = 0; checked = []
    for i in idx:
        p = path_of(recs[i]); e = os.path.exists(p) if p else False
        alt = None
        if not e and p.startswith("/mnt/deepcad_nfs_rw/"):
            alt = p.replace("/mnt/deepcad_nfs_rw/", "/mnt/deepcad_nfs/", 1); e = os.path.exists(alt)
        if not e and "/pathology_public/tcga/" in p:
            alt = "/mnt/huawei_deepcad/xuzijing/pathology/pathology_public/tcga/" + p.split("/pathology_public/tcga/")[1]; e = os.path.exists(alt)
        ex += e; checked.append((p, e))
        pathchecks.append({"pool": pool, "path": p, "exists": e})
    st["path_exists_frac_200"] = round(ex / len(idx), 4)
    out[pool] = st
json.dump(out, open(BASE + "/pool_summary.json", "w"), indent=1, ensure_ascii=False, default=str)
for name, rows in (("pool_field_fill.csv", rows_field), ("pool_study_counts.csv", rows_ds), ("pool_modality_counts.csv", rows_mod), ("path_exists_check.csv", pathchecks)):
    with open(BASE + "/" + name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(json.dumps(out, indent=1, ensure_ascii=False, default=str)[:20000])
