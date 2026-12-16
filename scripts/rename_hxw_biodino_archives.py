#!/usr/bin/env python3
"""Rename HXW BioDINO archive roots and repair their recorded references."""

import csv
import json
import os
from pathlib import Path


OLD_RESULTS = Path("/data/xzj/hs6_results_merged_20261030")
NEW_RESULTS = Path("/data/xzj/biodino_hs6_evaluation_results")
OLD_WEIGHTS = Path("/data/xzj_checkpoint_offload/hs6_legacy_20261030")
NEW_WEIGHTS = Path("/data/xzj_checkpoint_offload/biodino_hs6_weights")


def rewritten(value):
    for old, new in ((str(OLD_RESULTS), str(NEW_RESULTS)),
                     (str(OLD_WEIGHTS), str(NEW_WEIGHTS))):
        if value == old or value.startswith(old + "/"):
            return str(new) + value[len(old):]
    return value


def rewrite_csv(path):
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        rows = list(reader)
    changed = False
    for row in rows:
        for key, value in row.items():
            new_value = rewritten(value)
            changed |= new_value != value
            row[key] = new_value
    if changed:
        temp = path.with_name(path.name + ".renaming")
        with temp.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fields)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temp, path)
    return rows


def rename_root(old, new):
    if old.is_dir() and not new.exists():
        old.rename(new)
    elif not new.is_dir() or old.exists():
        raise ValueError(f"Unexpected archive root state: {old}, {new}")


def main():
    result_root = OLD_RESULTS if OLD_RESULTS.is_dir() else NEW_RESULTS
    weight_root = OLD_WEIGHTS if OLD_WEIGHTS.is_dir() else NEW_WEIGHTS
    if not result_root.is_dir() or not weight_root.is_dir() or (
            OLD_RESULTS.exists() and NEW_RESULTS.exists()) or (
            OLD_WEIGHTS.exists() and NEW_WEIGHTS.exists()):
        raise ValueError("Missing or conflicting archive roots")
    with (result_root / "home_xzj/weight_relocation.csv").open(newline="") as stream:
        home_rows = list(csv.DictReader(stream))
    if len(home_rows) != 112:
        raise ValueError(f"Unexpected home weight count: {len(home_rows)}")
    inode_before = {}
    for row in home_rows:
        source = Path(row["source"])
        target = Path(row["destination"])
        if not source.is_symlink() or os.readlink(source) not in (
                str(target), rewritten(str(target))):
            raise ValueError(f"Source link changed: {source}")
        actual = target if target.exists() else Path(rewritten(str(target)))
        stat = actual.stat()
        inode_before[str(source)] = (stat.st_dev, stat.st_ino, stat.st_size)
    aliases = list(weight_root.rglob("*.pth"))
    aliases = [path for path in aliases if path.is_symlink()]
    alias_state = {str(path.relative_to(weight_root)):
                   (os.readlink(path), path.exists()) for path in aliases}

    rename_root(OLD_RESULTS, NEW_RESULTS)
    rename_root(OLD_WEIGHTS, NEW_WEIGHTS)
    for row in home_rows:
        source = Path(row["source"])
        target = rewritten(row["destination"])
        if os.readlink(source) != target:
            temp = source.with_name(source.name + ".renaming")
            if temp.exists() or temp.is_symlink():
                raise ValueError(f"Temporary link exists: {temp}")
            temp.symlink_to(target)
            os.replace(temp, source)
        stat = Path(target).stat()
        if (stat.st_dev, stat.st_ino, stat.st_size) != inode_before[str(source)]:
            raise ValueError(f"Weight identity changed: {source}")

    for relative, (original, existed) in alias_state.items():
        path = NEW_WEIGHTS / relative
        target = rewritten(original)
        if not path.is_symlink():
            raise ValueError(f"Alias changed: {path}")
        if os.readlink(path) != target:
            temp = path.with_name(path.name + ".renaming")
            if temp.exists() or temp.is_symlink():
                raise ValueError(f"Temporary alias exists: {temp}")
            temp.symlink_to(target)
            os.replace(temp, path)
        if target == original and path.exists() != existed:
            raise ValueError(f"Alias target missing: {path}")
    for relative in ("weight_relocation.csv", "weight_aliases.csv",
                     "home_xzj/weight_relocation.csv"):
        rewrite_csv(NEW_RESULTS / relative)
    summary = NEW_RESULTS / "protocol_index/summary.json"
    obj = json.loads(summary.read_text())
    obj["archive"] = str(NEW_RESULTS)
    summary.write_text(json.dumps(obj, indent=2) + "\n")
    (NEW_WEIGHTS / "home_xzj_weight_relocation.csv").write_bytes(
        (NEW_RESULTS / "home_xzj/weight_relocation.csv").read_bytes())
    print(json.dumps(dict(results=str(NEW_RESULTS), weights=str(NEW_WEIGHTS),
                          repaired_home_links=len(home_rows),
                          checked_archive_aliases=len(alias_state))))


if __name__ == "__main__":
    main()
