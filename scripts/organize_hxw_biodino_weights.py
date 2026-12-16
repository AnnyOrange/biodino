#!/usr/bin/env python3
"""Inventory and relocate HXW home BioDINO weights into the HS6 archive."""

import argparse
import csv
import hashlib
import json
import os
import shutil
from collections import defaultdict
from pathlib import Path


HOME = Path("/home/xzj")
DEST = Path("/data/xzj_checkpoint_offload/biodino_hs6_weights")
INDEX = Path("/data/xzj/biodino_hs6_evaluation_results/home_xzj")
PLAN = INDEX / "weight_relocation.csv"
FIELDS = ("source", "destination", "trainset", "model", "method", "role",
          "bytes", "source_dev", "source_ino", "duplicate_of", "sha256")
ROOTS = ("biodino/outputs", "biodino_v2_20260930/outputs",
         "hs6_mature_readout_20260831", "route2_20tb_20261006")
SUFFIXES = (".pth", ".pt", ".ckpt", ".safetensors")


def sha256(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            value.update(chunk)
    return value.hexdigest()


def prefix(path):
    with path.open("rb") as stream:
        return hashlib.sha256(stream.read(1 << 20)).digest()


def category(path):
    parts = path.relative_to(HOME).parts
    name = parts[0]
    role = ("training_EMA" if path.name == "teacher_checkpoint.pth" else
            "evaluation_probe_head" if path.name == "best_head.pth" else
            "input_pretrain" if "pretrain" in path.name else
            "full_training_checkpoint")
    if name == "biodino_v2_20260930":
        arm = parts[4] if len(parts) > 4 else "unknown_arm"
        return "5TB", "L", "adaptive_v2_" + arm, role
    if name == "route2_20tb_20261006":
        if role == "input_pretrain":
            return "pretrained_LVD1689M", "L", "route2_input", role
        return "20TB", "L", "route2", role
    if name == "hs6_mature_readout_20260831":
        return "unverified", "unverified", "mature_readout", role
    campaign = parts[3] if len(parts) > 3 else "unknown_campaign"
    return "unverified", "unverified", campaign, role


def sources():
    paths = []
    for root in ROOTS:
        paths.extend(p for p in (HOME / root).rglob("*")
                     if p.suffix in SUFFIXES and p.is_file() and not p.is_symlink())
    standalone = HOME / "v2_fork29279_source_checkpoint.pth"
    if standalone.is_file() and not standalone.is_symlink():
        paths.append(standalone)
    return sorted(paths)


def make_plan():
    existing = defaultdict(list)
    for path in DEST.rglob("*"):
        if path.suffix in SUFFIXES and path.is_file() and not path.is_symlink():
            existing[path.stat().st_size].append(path)
    seen = {}
    rows = []
    for source in sources():
        stat = source.stat()
        if source.name == "v2_fork29279_source_checkpoint.pth":
            trainset, model, method, role = ("5TB", "L", "adaptive_v2_fork", "source_checkpoint")
        else:
            trainset, model, method, role = category(source)
        destination = DEST / trainset / model / method / role / "home_xzj" / source.relative_to(HOME)
        if destination.exists() or destination.is_symlink():
            raise ValueError(f"Destination already exists: {destination}")
        inode = (stat.st_dev, stat.st_ino)
        duplicate = seen.get(inode, "")
        if not duplicate:
            candidates = existing.get(stat.st_size, ())
            source_prefix = prefix(source) if candidates else None
            for candidate in candidates:
                if prefix(candidate) == source_prefix and sha256(candidate) == sha256(source):
                    duplicate = str(candidate)
                    break
        rows.append(dict(source=str(source), destination=str(destination),
                         trainset=trainset, model=model, method=method, role=role,
                         bytes=stat.st_size, source_dev=stat.st_dev, source_ino=stat.st_ino,
                         duplicate_of=duplicate, sha256=""))
        seen.setdefault(inode, str(destination))
    INDEX.mkdir(parents=True, exist_ok=True)
    with PLAN.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    unique_bytes = sum(int(row["bytes"]) for row in rows if not row["duplicate_of"])
    free_bytes = shutil.disk_usage(DEST).free
    print(f"planned {len(rows)} paths; new bytes={unique_bytes}; free bytes={free_bytes}; margin={free_bytes-unique_bytes}")


def apply_plan():
    with PLAN.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    needed = sum(int(row["bytes"]) for row in rows
                 if not row["duplicate_of"] and not Path(row["destination"]).exists())
    if needed + (10 << 30) > shutil.disk_usage(DEST).free:
        raise ValueError(f"Insufficient /data space: need {needed} plus 10 GiB margin")
    for row in rows:
        source = Path(row["source"])
        dest = Path(row["destination"])
        anchor = Path(row["duplicate_of"]) if row["duplicate_of"] else None
        if source.is_symlink():
            if source.resolve() != dest.resolve() or not dest.is_file():
                raise ValueError(f"Unexpected source symlink: {source}")
            continue
        stat = source.stat()
        if (stat.st_dev, stat.st_ino, stat.st_size) != (int(row["source_dev"]), int(row["source_ino"]), int(row["bytes"])):
            raise ValueError(f"Source changed: {source}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        if anchor:
            if not anchor.is_file() or anchor.stat().st_size != stat.st_size or sha256(anchor) != sha256(source):
                raise ValueError(f"Duplicate changed: {source} -> {anchor}")
            if not dest.exists():
                os.link(anchor, dest)
        elif not dest.exists():
            temp = dest.with_name(dest.name + ".copying")
            if temp.exists():
                temp.unlink()
            source_hash = hashlib.sha256()
            with source.open("rb") as input_stream, temp.open("wb") as output_stream:
                for chunk in iter(lambda: input_stream.read(8 << 20), b""):
                    source_hash.update(chunk)
                    output_stream.write(chunk)
                output_stream.flush()
                os.fsync(output_stream.fileno())
            shutil.copystat(source, temp)
            if sha256(temp) != source_hash.hexdigest():
                temp.unlink()
                raise ValueError(f"Copy checksum mismatch: {source}")
            os.replace(temp, dest)
        elif sha256(dest) != sha256(source):
            raise ValueError(f"Destination checksum mismatch: {source}")
        source.unlink()
        source.symlink_to(dest)
        print(f"verified {source} -> {dest}", flush=True)


def verify():
    with PLAN.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    errors = []
    hashes = {}
    for row in rows:
        source, dest = Path(row["source"]), Path(row["destination"])
        if not source.is_symlink() or source.resolve() != dest or not dest.is_file() or dest.stat().st_size != int(row["bytes"]):
            errors.append(str(source))
            continue
        stat = dest.stat()
        inode = (stat.st_dev, stat.st_ino)
        if inode not in hashes:
            hashes[inode] = sha256(dest)
        row["sha256"] = hashes[inode]
    print(f"verified={len(rows)-len(errors)}/{len(rows)} errors={errors[:10]}")
    if errors:
        raise SystemExit(1)
    temp = PLAN.with_suffix(".csv.verifying")
    with temp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp, PLAN)
    (INDEX / "weight_verification_summary.json").write_text(json.dumps({
        "paths": len(rows), "unique_weight_files": len(hashes),
        "unique_bytes": sum(Path(row["destination"]).stat().st_size
                            for row in rows if not row["duplicate_of"]),
        "all_source_paths_resolve": True, "all_sha256_recorded": True,
    }, indent=2) + "\n")


def reclassify_mature_readout():
    with PLAN.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    matched = [row for row in rows if row["source"].startswith(
        "/home/xzj/hs6_mature_readout_20260831/")]
    if len(matched) != 1:
        raise ValueError(f"Expected one mature readout checkpoint, found {len(matched)}")
    row = matched[0]
    source, old = Path(row["source"]), Path(row["destination"])
    new = DEST / "microscopy100K/L/mature_readout/eval_input_checkpoint/home_xzj" / source.relative_to(HOME)
    if not source.is_symlink() or source.resolve() != old or not old.is_file() or new.exists():
        raise ValueError("Mature readout source or destination changed")
    new.parent.mkdir(parents=True, exist_ok=True)
    old.rename(new)
    source.unlink()
    source.symlink_to(new)
    row.update(destination=str(new), trainset="microscopy100K", model="L",
               method="mature_readout", role="eval_input_checkpoint")
    temp = PLAN.with_suffix(".csv.reclassifying")
    with temp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp, PLAN)
    print(f"reclassified {source} -> {new}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "apply", "verify", "reclassify_mature"))
    action = parser.parse_args().action
    {"plan": make_plan, "apply": apply_plan, "verify": verify,
     "reclassify_mature": reclassify_mature_readout}[action]()
