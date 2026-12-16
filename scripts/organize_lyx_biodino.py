#!/usr/bin/env python3
"""Move legacy lyx training outputs into a provenance-preserving layout."""

import argparse
import json
from pathlib import Path
import re
import shutil


def classify(name):
    lower = name.lower()
    if "20tb" in lower:
        size = "20tb"
    elif "5tb" in lower or "random100" in lower:
        size = "5tb"
    elif "random20" in lower:
        size = "1tb"
    else:
        size = None

    if "splus" in lower:
        model = "s+"
    elif "hplus" in lower:
        model = "h+"
    elif re.search(r"(^|_)b(_|$)", lower):
        model = "b"
    elif re.search(r"(^|_)l(_|$)", lower) or "vitl" in lower:
        model = "l"
    else:
        model = None

    for token, method in (
        ("nogram", "no_gram"), ("no_fsdp", "no_fsdp"),
        ("cscale", "cscale"), ("datafp", "datafp"),
        ("fixedcompute", "fixed_compute"), ("ema_scaled", "ema_scaled"),
        ("scratch", "scratch"), ("mix1m03", "bio_mix"),
        ("robust", "robust"), ("nci", "nci"),
    ):
        if token in lower:
            return size, model, method
    return size, model, "baseline"


def unique_run(parent):
    parent.mkdir(parents=True, exist_ok=True)
    index = 1
    while (parent / f"run_{index:03d}").exists():
        index += 1
    return parent / f"run_{index:03d}"


def move(source, parent, dry_run):
    target = parent / "run_next" if dry_run else unique_run(parent)
    print(f"{source} -> {target}", flush=True)
    if dry_run:
        return
    shutil.move(str(source), str(target))
    (target / "source.json").write_text(json.dumps({
        "original_path": str(source),
        "classification": str(parent),
        "protocol": "training output; evaluation protocol not inferred",
    }, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("/data/xuzijing"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    root = args.root
    sources = [root / "biodino/outputs/01_training_runs"]
    for source_root in sources:
        if not source_root.is_dir():
            continue
        for source in sorted(source_root.iterdir()):
            if not source.is_dir():
                continue
            size, model, method = classify(source.name)
            if size and model:
                parent = root / "checkpoints" / size / model / method
            else:
                parent = root / "archive/unclassified/training"
            move(source, parent, args.dry_run)

    v2 = root / "biodino_v2_20260930/outputs/01_training_runs/hs6_l5_v2_recovery_fork29279_20260930"
    if v2.is_dir():
        for source in sorted(v2.iterdir()):
            if source.is_dir():
                move(source, root / "checkpoints/5tb/l/v2_recovery", args.dry_run)


if __name__ == "__main__":
    main()
