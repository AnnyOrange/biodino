#!/usr/bin/env python3
"""Group HXW home BioDINO history without touching other projects."""

import argparse
import csv
import json
import os
from pathlib import Path


HOME = Path("/home/xzj")
ARCHIVE = HOME / "biodino_archive"
RESULTS = Path("/data/xzj/biodino_hs6_evaluation_results")
WEIGHTS = Path("/data/xzj_checkpoint_offload/biodino_hs6_weights")
RELOCATIONS = {
    "biodino_7b_20261015": "code_snapshots/methods/7b",
    "biodino_backup_pre_ecr_20260831": "code_snapshots/backups/pre_ecr",
    "biodino_cooldown_20261013": "code_snapshots/methods/cooldown",
    "biodino_distill_20261013": "code_snapshots/methods/distill",
    "biodino_ema_20260829": "code_snapshots/methods/ema",
    "biodino_eval_git_20260917": "code_snapshots/evaluation_repos/base",
    "biodino_eval_git_20260917_1d2330a": "code_snapshots/evaluation_repos/revision_1d2330a",
    "biodino_eval_git_20260917_aa06247": "code_snapshots/evaluation_repos/revision_aa06247",
    "biodino_fairprobe_20260915": "code_snapshots/evaluation_repos/fairprobe",
    "biodino_hxw_sync_20261019": "code_snapshots/sync_snapshot",
    "biodino_l20tb_domain_snapshot_20261018": "code_snapshots/methods/20TB/L/domain_routing",
    "biodino_pre_pull_backup_20260820": "code_snapshots/backups/pre_pull",
    "biodino_release_5bb587d": "code_snapshots/releases/5bb587d",
    "biodino_retest_20260918": "code_snapshots/evaluation_repos/retest",
    "biodino_scratch_eval_20260828": "code_snapshots/evaluation_repos/scratch",
    "biodino_unprotocolized_eval_163ea3167844": "code_snapshots/legacy_evaluation/163ea3167844",
    "biodino_unprotocolized_eval_3a0567c562a0": "code_snapshots/legacy_evaluation/3a0567c562a0",
    "biodino_unprotocolized_eval_73a44b28696d": "code_snapshots/legacy_evaluation/73a44b28696d",
    "biodino_unprotocolized_eval_a902adca8a90": "code_snapshots/legacy_evaluation/a902adca8a90",
    "biodino_unprotocolized_eval_c89258f7078a": "code_snapshots/legacy_evaluation/c89258f7078a",
    "biodino_unprotocolized_eval_cc92b62982b9": "code_snapshots/legacy_evaluation/cc92b62982b9",
    "biodino_v2_20260930": "training/5TB/L/adaptive_v2/workspace",
    "hs6_mature_readout_20260831": "evaluation/microscopy100K/L/mature_readout",
    "route2_20tb_20261006": "training/20TB/L/route2/workspace",
    "screening45_8k_20261024": "evaluation/screening45_8k/workspace",
    "v2_fork29279_source_checkpoint.pth": "training/5TB/L/adaptive_v2/source_checkpoint.pth",
    "v2_fork29279_source_checkpoint.sha256": "training/5TB/L/adaptive_v2/source_checkpoint.sha256",
}


def mapped(path):
    value = str(path)
    for name, relative in RELOCATIONS.items():
        old = str(HOME / name)
        if value == old or value.startswith(old + "/"):
            return str(ARCHIVE / relative) + value[len(old):]
    return value


def replace_link(path, target):
    if os.readlink(path) == target:
        return
    temp = path.with_name(path.name + ".organizing")
    if temp.exists() or temp.is_symlink():
        raise ValueError(f"Temporary link exists: {temp}")
    temp.symlink_to(target)
    os.replace(temp, path)


def rewrite_csv(path, keys):
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        fields, rows = reader.fieldnames, list(reader)
    for row in rows:
        for key in keys:
            row[key] = mapped(row[key])
    temp = path.with_name(path.name + ".organizing")
    with temp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp, path)
    return rows


def plan():
    if ARCHIVE.exists():
        raise ValueError(f"Archive already exists: {ARCHIVE}")
    unclassified = {path.name for path in HOME.glob("biodino_*")
                    if path.name != "biodino_biordt_20260829"} - RELOCATIONS.keys()
    if unclassified:
        raise ValueError(f"Unclassified BioDINO roots: {sorted(unclassified)}")
    roots = []
    links = []
    for name, relative in RELOCATIONS.items():
        source, dest = HOME / name, ARCHIVE / relative
        if not source.exists() and not source.is_symlink():
            raise ValueError(f"Missing source: {source}")
        if dest.exists() or dest.is_symlink():
            raise ValueError(f"Occupied destination: {dest}")
        stat = source.lstat()
        roots.append(dict(source=str(source), destination=str(dest),
                          device=stat.st_dev, inode=stat.st_ino,
                          kind="symlink" if source.is_symlink() else
                               "directory" if source.is_dir() else "file"))
        if source.is_dir():
            links.extend(path for path in source.rglob("*") if path.is_symlink())
        elif source.is_symlink():
            links.append(source)
    alias_links = [path for path in WEIGHTS.rglob("*.pth") if path.is_symlink()]
    screening_map = {row["source"]: row["destination"] for row in
                     csv.DictReader((RESULTS / "weight_relocation.csv").open())}
    broken_screening = [path for path in links if
                        str(path).startswith(str(HOME / "screening45_8k_20261024") + "/")
                        and not path.exists() and os.readlink(path) in screening_map]
    print(json.dumps(dict(roots=len(roots), inner_links=len(links),
                          archive_aliases=len(alias_links),
                          repairable_screening_links=len(broken_screening),
                          destinations=[row["destination"] for row in roots]), indent=2))
    return roots, links, alias_links, screening_map


def apply():
    roots, links, alias_links, screening_map = plan()
    link_targets = {}
    for path in links:
        raw = os.readlink(path)
        absolute = raw if os.path.isabs(raw) else os.path.abspath(path.parent / raw)
        target = screening_map.get(absolute, mapped(absolute))
        new_path = Path(mapped(path))
        if os.path.isabs(raw):
            new_raw = target
        else:
            unchanged_absolute = os.path.abspath(new_path.parent / raw)
            new_raw = raw if unchanged_absolute == target else target
        link_targets[str(new_path)] = (new_raw, path.exists())
    alias_targets = {str(path): (mapped(os.readlink(path)), path.exists())
                     for path in alias_links}
    ARCHIVE.mkdir()
    for row in roots:
        source, dest = Path(row["source"]), Path(row["destination"])
        dest.parent.mkdir(parents=True, exist_ok=True)
        source.rename(dest)
        stat = dest.lstat()
        if (stat.st_dev, stat.st_ino) != (row["device"], row["inode"]):
            raise ValueError(f"Move changed inode: {dest}")
    for path, (target, _) in link_targets.items():
        replace_link(Path(path), target)
    for path, (target, existed) in alias_targets.items():
        link = Path(path)
        replace_link(link, target)
        if link.exists() != existed:
            raise ValueError(f"Archive alias availability changed: {link}")
    for path, (target, existed) in link_targets.items():
        link = Path(path)
        if os.readlink(link) != target or (link.exists() != existed and
                                          not ("screening45_8k" in path and link.exists())):
            raise ValueError(f"Moved link changed: {link}")

    home_rows = rewrite_csv(RESULTS / "home_xzj/weight_relocation.csv", ("source",))
    rewrite_csv(RESULTS / "weight_aliases.csv", ("relocated_target",))
    (WEIGHTS / "home_xzj_weight_relocation.csv").write_bytes(
        (RESULTS / "home_xzj/weight_relocation.csv").read_bytes())
    for row in home_rows:
        source, dest = Path(row["source"]), Path(row["destination"])
        if not source.is_symlink() or source.resolve() != dest or not dest.is_file():
            raise ValueError(f"Weight path failed after workspace move: {source}")
    checksum = ARCHIVE / "training/5TB/L/adaptive_v2/source_checkpoint.sha256"
    text = checksum.read_text()
    old_source = str(HOME / "v2_fork29279_source_checkpoint.pth")
    new_source = str(ARCHIVE / "training/5TB/L/adaptive_v2/source_checkpoint.pth")
    if text.count(old_source) != 1:
        raise ValueError("Unexpected source checkpoint checksum file")
    checksum.write_text(text.replace(old_source, new_source))
    manifest = RESULTS / "home_directory_relocation.csv"
    with manifest.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, ("source", "destination", "kind", "device", "inode"))
        writer.writeheader()
        writer.writerows(roots)
    print(json.dumps(dict(moved_roots=len(roots), verified_weight_links=len(home_rows),
                          updated_inner_links=len(link_targets),
                          updated_archive_aliases=len(alias_targets))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "apply"))
    {"plan": plan, "apply": apply}[parser.parse_args().action]()
