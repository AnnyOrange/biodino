#!/usr/bin/env python3
"""Relocate HXW HS6 weights on the same filesystem, preserving identity."""

import argparse
import csv
import json
import os
from collections import Counter
from pathlib import Path


DATA = Path("/data")
DEST = DATA / "xzj_checkpoint_offload/biodino_hs6_weights"
ARCHIVE = DATA / "xzj/biodino_hs6_evaluation_results"
PLAN = ARCHIVE / "weight_relocation.csv"
ALIAS_PLAN = ARCHIVE / "weight_aliases.csv"
FIELDS = ("source", "destination", "trainset", "model", "method", "role",
          "bytes", "device", "inode")
ALIAS_FIELDS = ("source", "destination", "original_target", "relocated_target",
                "target_in_relocation", "external_target_exists")


def identity(root, relative):
    name = root.name
    if name == "hs6_hplus_5tb_eval_20260921":
        if relative.parts[:2] == ("source", "step0"):
            return "pretrained_LVD1689M", "Hplus", "input_pretrain"
        return "5TB", "Hplus", "baseline"
    if name == "hs6_l_5tb_nogram_eval_20260921":
        return "5TB", "L", "noGRAM"
    if name == "hs6_l5_v2_recovery_eval_20260930":
        arm = relative.parts[0] if relative.parts else "unknown_arm"
        return "5TB", "L", "adaptive_v2_" + arm
    if name == "hs6_l_scratch_eval_20260828":
        return "microscopy100K", "L", "scratch"
    if name == "hs6_shared_tail_20260918":
        return "microscopy100K", "Splus", "shared_tail"
    if name == "hs6_dscale_nct_eval":
        return "unverified_random10", "Splus", "dscale"
    if name == "hs6_l_relay_20260919":
        return "unverified", "L", "relay"
    return "unverified", "unverified", name


def role(path):
    if path.name.endswith(".incoming"):
        return "incomplete_transfer"
    if path.name == "teacher_checkpoint.pth":
        return "training_EMA"
    if path.name == "checkpoint.pth":
        return ("eval_input_checkpoint" if "eval_inputs" in path.parts
                else "full_training_checkpoint")
    if path.name == "best_head.pth":
        return "evaluation_probe_head"
    return "pretrained_or_other"


def rows():
    result = []
    for root in sorted(DATA.glob("hs6_*")):
        if not root.is_dir():
            continue
        for source in root.rglob("*.pth"):
            if not source.is_file() or source.is_symlink():
                continue
            relative = source.relative_to(root)
            trainset, model, method = identity(root, relative)
            kind = role(source)
            destination = DEST / trainset / model / method / kind / root.name / relative
            stat = source.stat()
            if stat.st_dev != DEST.parent.stat().st_dev:
                raise ValueError(f"Cross-filesystem move prohibited: {source}")
            result.append(dict(source=str(source), destination=str(destination),
                               trainset=trainset, model=model, method=method,
                               role=kind, bytes=stat.st_size, device=stat.st_dev,
                               inode=stat.st_ino))
        for source in root.rglob("*.pth.incoming"):
            if not source.is_file() or source.is_symlink():
                continue
            relative = source.relative_to(root)
            trainset, model, method = identity(root, relative)
            kind = role(source)
            destination = DEST / trainset / model / method / kind / root.name / relative
            stat = source.stat()
            result.append(dict(source=str(source), destination=str(destination),
                               trainset=trainset, model=model, method=method,
                               role=kind, bytes=stat.st_size, device=stat.st_dev,
                               inode=stat.st_ino))
    return result


def read_plan():
    with PLAN.open(newline="") as stream:
        return list(csv.DictReader(stream))


def aliases(items):
    relocated = {row["source"]: row["destination"] for row in items}
    result = []
    for root in sorted(DATA.glob("hs6_*")):
        if not root.is_dir():
            continue
        for source in root.rglob("*.pth"):
            if not source.is_symlink():
                continue
            relative = source.relative_to(root)
            trainset, model, method = identity(root, relative)
            destination = DEST / trainset / model / method / "aliases" / root.name / relative
            original = os.readlink(source)
            absolute = str((source.parent / original).resolve())
            result.append(dict(source=str(source), destination=str(destination),
                               original_target=original,
                               relocated_target=relocated.get(absolute, absolute),
                               target_in_relocation=absolute in relocated,
                               external_target_exists=Path(absolute).exists()))
    return result


def read_aliases():
    with ALIAS_PLAN.open(newline="") as stream:
        return list(csv.DictReader(stream))


def same(path, row):
    stat = path.stat()
    return (stat.st_dev, stat.st_ino, stat.st_size) == (
        int(row["device"]), int(row["inode"]), int(row["bytes"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "aliases", "apply", "verify"))
    action = parser.parse_args().action
    if action == "plan":
        if PLAN.exists():
            raise SystemExit(f"Existing plan must be completed first: {PLAN}")
        items = rows()
        targets = [r["destination"] for r in items]
        if len(targets) != len(set(targets)):
            raise ValueError("Destination collision")
        if any(Path(target).exists() for target in targets):
            raise ValueError("Destination already exists")
        ARCHIVE.mkdir(parents=True, exist_ok=True)
        with PLAN.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(items)
    elif action == "aliases":
        items = read_plan()
        alias_items = aliases(items)
        if ALIAS_PLAN.exists():
            raise SystemExit(f"Alias plan already exists: {ALIAS_PLAN}")
        with ALIAS_PLAN.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=ALIAS_FIELDS)
            writer.writeheader()
            writer.writerows(alias_items)
    else:
        items = read_plan()
        alias_items = read_aliases()
        for row in items:
            source, destination = Path(row["source"]), Path(row["destination"])
            if action == "apply" and source.exists():
                if destination.exists() or not same(source, row):
                    raise ValueError(f"Source changed or destination occupied: {source}")
                destination.parent.mkdir(parents=True, exist_ok=True)
                source.rename(destination)
            if source.exists() or not destination.is_file() or not same(destination, row):
                raise ValueError(f"Relocation verification failed: {source}")
        for row in alias_items:
            destination = Path(row["destination"])
            if action == "apply" and not destination.is_symlink():
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.symlink_to(row["relocated_target"])
            if not destination.is_symlink() or os.readlink(destination) != row["relocated_target"]:
                raise ValueError(f"Alias verification failed: {destination}")
            if row["target_in_relocation"] == "True" and not destination.exists():
                raise ValueError(f"Relocated alias target missing: {destination}")
    by_group = Counter((r["trainset"], r["model"], r["method"], r["role"])
                       for r in items)
    summary = dict(action=action, files=len(items), bytes=sum(int(r["bytes"]) for r in items),
                   aliases=len(alias_items) if action != "plan" else 0,
                   groups=[dict(trainset=a, model=b, method=c, role=d, files=n)
                           for (a, b, c, d), n in sorted(by_group.items())])
    (ARCHIVE / "weight_relocation_status.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(dict(action=action, files=summary["files"],
                          gib=round(summary["bytes"] / 2**30, 2),
                          groups=len(by_group), aliases=summary["aliases"]), indent=2))


if __name__ == "__main__":
    main()
