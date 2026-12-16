"""Read-only: parse candidate join keys (plate/well/case) from sampled source paths and report parse rate + cardinality."""
import json, glob, re, collections, csv
BASE = "/mnt/huawei_deepcad/dinov3/outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924/sft_curation_inventory_20261113"
RULES = {  # study substring -> (regex on path, group names)
 "58-cpg0016": r"58-cpg0016/(?P<source>source_\d+)/(?P<batch>[^/]+)/images/(?P<plate>[^/_]+)__[^/]*/Images/r(?P<row>\d\d)c(?P<col>\d\d)f(?P<field>\d\d)",
 "57-CPJUMP1": r"57-CPJUMP1/source_4/images/(?P<batch>[^/]+)/images/(?P<plate>[^/_]+)__[^/]*/Images/r(?P<row>\d\d)c(?P<col>\d\d)f(?P<field>\d\d)",
 "idr0043": r"idr0043-uhlen-humanproteinatlas/(?P<batch>[^/]+)/(?P<plate>\d+)/norm_(?P<image>\d+)_(?P<row>[A-Z])_(?P<col>\d+)_(?P<field>\d+)",
 "idr0015": r"idr0015-colin-taraoceans/[^/]+/RAW_DATA/(?P<plate>TARA_[^/]+?)--[^/]*/slide--(?P<row>S\d+)/chamber--(?P<col>[^/]+)/field--(?P<field>[^/]+)/",
 "idr0090": r"idr0090-ashdown-malaria/norm_[^#]+#(?P<batch>[^#]+)#NDExp_Well(?P<row>[A-Z])(?P<col>\d+)_Point(?P<field>\d+)",
 "idr0116": r"idr0116-deboer-npod/[^/]+/norm_(?P<plate>\d+)",
 "idr0006": r"idr0006-fong-nuclearbodies/.*/plate (?P<plate>\d+)[^/]*/TimePoint_1/[^/]*_(?P<row>[A-P])(?P<col>\d\d)_s(?P<field>\d+)",
 "idr0061": r"idr0061-wolf-spindlepositioning/.*/(?P<plate>BSF\d+)[^/]*/.*normalized_(?P<row>[A-P]) - (?P<col>\d+)\(fld (?P<field>\d+)",
 "idr0017": r"idr0017-breinig-drugscreen/.*/source/(?P<plate>[^/]+)/normalized_(?P<row>[A-P]) - (?P<col>\d+)\(fld (?P<field>\d+)",
 "idr0003": r"idr0003-breker-plasticity/.*/(?P<batch>SD\d+)/(?P<plate>p\d+)/(?P<row>[A-P])(?P<col>\d+)--W(?P<field>\d+)",
 "idr0011": r"idr0011-ledesmafernandez-dad4/[^/]+/(?P<batch>[^/]+)/(?P<plate>Plate\d+)/.*_(?P<row>[A-P])(?P<col>\d+)_",
 "idr0109": r"idr0109-zaritsky-melanoma/.*/png/(?P<batch>high|low)/(?P<plate>m\d+)/",
 "idr0107": r"idr0107-morgan-hei10/[^/]+/(?P<batch>[^/]+)/(?P<plate>[^/]+)/",
 "idr0033": r"idr0033-rohban-pathways/.*/(?P<plate>\d{5})/[^/]*_(?P<row>[a-p])(?P<col>\d\d)_s(?P<field>\d)",
 "idr0035": r"idr0035-caie-drugresponse/.*/(?P<plate>Week\d+_\d+)/[^/]*_(?P<row>[A-H])(?P<col>\d\d)_s(?P<field>\d)",
 "idr0071": r"idr0071-feldman-crisprko/.*?_(?P<row>[A-H])(?P<col>\d)_Tile-(?P<field>\d+)",
 "idr0026": r"idr0026-weigelin-immunotherapy/.*/(?P<plate>mouse \d+)/",
 "idr0110": r"idr0110-rodermund-xistrna/[^/]+/norm_(?P<batch>\d{8})_(?P<plate>[^/]+?)_\d+_FUS",
 "idr0128": r"idr0128-georgi-influenza/.*/(?P<plate>BSF\d+|[^/]+_Plate_\d+)/normalized_",
}
recs = collections.defaultdict(list)
for pool in ("4TB", "15TB_r0", "15TB_r9"):
    for f in glob.glob(f"{BASE}/raw_meta/{pool}/*.jsonl"):
        for l in open(f):
            d = json.loads(l); p = d.get("original_source_path") or d.get("original_path") or d.get("source_path") or ""
            for k in RULES:
                if k in p: recs[k].append(p); break
out = []
for k, rx in RULES.items():
    ps = recs.get(k, []); ms = [re.search(rx, p) for p in ps]; ok = [m for m in ms if m]
    row = {"study": k, "n_sampled": len(ps), "parse_rate": round(len(ok) / len(ps), 4) if ps else "",
           "fields": ",".join(re.findall(r"\?P<(\w+)>", rx)), "example": ps[0][-160:] if ps else ""}
    for g in ("source", "batch", "plate", "row", "col", "field", "image"):
        if f"?P<{g}>" in rx: row["n_distinct_" + g] = len({m.group(g) for m in ok})
    if ok and "?P<plate>" in rx:
        row["n_distinct_plate_well"] = len({(m.groupdict().get("plate"), m.groupdict().get("row"), m.groupdict().get("col")) for m in ok})
        row["top_batch_or_plate"] = collections.Counter(m.groupdict().get("batch") or m.group("plate") for m in ok).most_common(4)
    out.append(row)
keys = sorted({k for r in out for k in r}, key=lambda x: (x not in ("study", "n_sampled", "parse_rate", "fields"), x))
with open(BASE + "/join_key_parse.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(out)
for r in out: print({k: v for k, v in r.items() if k != "example"})
