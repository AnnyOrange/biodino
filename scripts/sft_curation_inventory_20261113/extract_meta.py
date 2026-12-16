"""Read-only: sample shards (seed 0) per pool, stream only .meta.json members, write per-sample jsonl."""
import json, os, random, sys, tarfile, glob
from multiprocessing import Pool
OUT = "/mnt/huawei_deepcad/dinov3/outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924/sft_curation_inventory_20261113/raw_meta"
POOLS = {
 "1TB": sorted(glob.glob("/mnt/huawei_blm/DATA/webds_micro_100k_by_channel_patched_shuffle/filtered_mixed_train_w*.tar")),
 "4TB": sorted(glob.glob("/mnt/huawei_blm/DATA/4TB/wds_patched_shuffle/filtered_mixed_train*.tar")),
 "15TB_r0": sorted(glob.glob("/mnt/huawei_blm/DATA/15TB_from_20TB/filtered_projection_20TB_nested-r0*.tar")),
 "15TB_r9": sorted(glob.glob("/mnt/huawei_blm/DATA/15TB_from_20TB/filtered_projection_20TB_nested-r9*.tar")),
}
N = {"1TB": 60, "4TB": 60, "15TB_r0": 60, "15TB_r9": 40}
def work(arg):
    pool, path = arg
    out = os.path.join(OUT, pool, os.path.basename(path) + ".jsonl")
    if os.path.exists(out): return out
    recs = []; nmem = 0
    with tarfile.open(path, "r:") as tf:
        for m in tf:
            nmem += 1
            if m.name.endswith(".meta.json"):
                d = json.load(tf.extractfile(m)); d["_shard"] = os.path.basename(path); d["_key"] = m.name[:-10]
                recs.append(d)
    tmp = out + ".tmp"
    with open(tmp, "w") as f:
        for d in recs: f.write(json.dumps(d, ensure_ascii=False) + "\n")
    os.rename(tmp, out); return out
if __name__ == "__main__":
    tasks = []
    for pool, files in POOLS.items():
        os.makedirs(os.path.join(OUT, pool), exist_ok=True)
        rng = random.Random(0); sel = sorted(rng.sample(files, min(N[pool], len(files))))
        json.dump({"n_shards": len(files), "sampled": [os.path.basename(s) for s in sel]}, open(os.path.join(OUT, pool + "_selection.json"), "w"), indent=1)
        tasks += [(pool, s) for s in sel]
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 8) as p:
        for i, r in enumerate(p.imap_unordered(work, tasks)): print(i, r, flush=True)
