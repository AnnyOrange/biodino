#!/usr/bin/env python3
"""TrypTag Fig.4 v2 manifest: all generated, annotated constructs (no 8-class filter).

Label-blind: images/cells are selected by stable hashes; splits by gene hash.
Original primary-test gene rule (sha256(SPLIT_SEED+gene) < .2) is kept, so every
gene of the v1 test stays in test; v1-pool genes are split Fit/Dev/Cal 70/15/15.
"""
from __future__ import annotations
import argparse, collections, csv, hashlib, json, zipfile
from pathlib import Path

SPLIT_SEED = "BioPano-TrypTag-gene-split-v1-20261117"          # v1 rule (kept)
SUB_SEED = "BioPano-TrypTag-v2-fit-dev-cal-20261118"
MAX_FIELDS = 8
MAX_CELLS = 256


def stable(key):
    return hashlib.sha256(key.encode()).hexdigest()


def frac(seed, gene):
    return int(stable(seed + gene)[:8], 16) / 0xffffffff


def split_of(gene):
    if frac(SPLIT_SEED, gene) < .2:
        return "test"
    h = frac(SUB_SEED, gene)
    return "fit" if h < .70 else ("dev" if h < .85 else "cal")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    meta = a.root / "metadata"
    rows = list(csv.DictReader((meta / "localisations.tsv").open(encoding="utf-8-sig", newline=""), delimiter="\t"))
    a.out.mkdir(parents=True, exist_ok=True)
    by_plate = collections.defaultdict(list)
    excluded = collections.Counter()
    for row in rows:
        gene = row["Gene ID"]
        for tag in ("C", "N"):
            if row.get(f"{tag} status") != "cell line generated":
                continue
            loc = (row.get(f"{tag} localisation") or "").strip()
            pw = (row.get(f"{tag} plate and well") or "").strip()
            if not pw:
                excluded["no_plate_well"] += 1; continue
            if not loc:
                excluded["no_localisation_text"] += 1; continue
            plate, well = pw.split(" ", 1)
            by_plate[plate].append(dict(gene=gene, tag=tag, plate=plate, well=well,
                                        official_localisation=loc,
                                        fainter_than_parental=row.get(f"{tag} fainter than parental", ""),
                                        classified_as_faint=row.get(f"{tag} classified as faint", ""),
                                        split=split_of(gene)))
    records, other_stems = [], collections.Counter()
    for plate, prs in sorted(by_plate.items()):
        archive = a.root / "archives" / f"{plate}_processed.zip"
        if not archive.exists() or not Path(str(archive) + ".verified.json").exists():
            excluded["missing_archive"] += len(prs); continue
        with zipfile.ZipFile(archive) as z:
            names = set(z.namelist())
        idx = collections.defaultdict(list)
        for n in names:
            parts = n.split("/")
            if len(parts) != 3 or parts[1] != "microscopeImagesAutoprocessed":
                continue
            if not n.endswith(".tif") or n.endswith("_thr.tif") or n[:-4] + "_roisCells.txt" not in names:
                continue
            stem = parts[2][:-4].rsplit("_", 1)[0]
            idx[stem].append(n)
        used = set()
        for r in prs:
            stem = f"{r['gene']}_4_{r['tag']}"
            cands = idx.get(stem, [])
            used.add(stem)
            if not cands:
                excluded["no_image_fields"] += 1; continue
            fields = sorted(cands, key=lambda n: stable(r["gene"] + r["tag"] + n))[:MAX_FIELDS]
            records.append({**r, "archive": str(archive), "fields": fields, "n_fields_available": len(cands)})
        for s in idx:
            if s not in used and not s.startswith("Tb"):
                other_stems[s] += len(idx[s])
    records.sort(key=lambda r: (r["plate"], r["gene"], r["tag"]))
    with (a.out / "manifest_v2.jsonl").open("w") as f:
        for r in records:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    rep = dict(split_seed=SPLIT_SEED, sub_seed=SUB_SEED, max_fields=MAX_FIELDS, max_cells=MAX_CELLS,
               constructs=collections.Counter(r["split"] for r in records),
               genes={s: len({r["gene"] for r in records if r["split"] == s}) for s in ("fit", "dev", "cal", "test")},
               excluded=excluded, non_gene_stems_example=dict(list(other_stems.items())[:50]),
               localisations_sha256=hashlib.sha256((meta / "localisations.tsv").read_bytes()).hexdigest(),
               ontology_sha256=hashlib.sha256((meta / "localisation_ontology.json").read_bytes()).hexdigest())
    (a.out / "manifest_v2_report.json").write_text(json.dumps(rep, indent=2, default=dict) + "\n")
    print(json.dumps(rep, indent=1, default=dict))


if __name__ == "__main__":
    main()
