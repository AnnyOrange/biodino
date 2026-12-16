#!/usr/bin/env python3
"""Run the local HS6 5TB teacher through the H100 seed-repeat frozen probes."""

import argparse
import hashlib
import json
from pathlib import Path

from run_l_seed_repeats_h100_20261028 import ROOT, module, write

STEP = 16103
RUN = ROOT / "cross_eval_local_hs6_5tb_16103"
SOURCE = ROOT / "5tb_seed1" / "eval/union_v4/manifest.json"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--one", help="Run only the named task ID")
    args = parser.parse_args()
    evaluator = module(RUN, "biosafe256")
    evaluator.MODEL_TAG = "hs6_l_local_5tb_seed0"
    evaluator.CHECKPOINTS = (STEP,)
    root = evaluator.ROOT
    checkpoint = root / f"checkpoints/{STEP}/checkpoint.pth"
    config = checkpoint.parent / "config.yaml"
    if not checkpoint.is_file() or not config.is_file():
        raise FileNotFoundError("Transferred checkpoint and config are required")
    identity = dict(iteration=STEP, bytes=checkpoint.stat().st_size,
                    sha256=digest(checkpoint), config_sha256=digest(config),
                    source="local HS6 L 5TB seed0 teacher export")
    identity_path = checkpoint.parent / "identity.json"
    if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
        raise ValueError("Checkpoint identity changed")
    write(identity_path, identity)
    manifest_path = root / "manifest.json"
    if not manifest_path.exists():
        manifest = json.loads(SOURCE.read_text())
        manifest.update(checkpoints=[STEP], full_checkpoints=[STEP],
                        backbone_training_seed=0,
                        evaluation_scope="local_hs6_5tb_cross_eval_classification_regression",
                        cross_eval_checkpoint_sha256=identity["sha256"],
                        cross_eval_config_sha256=identity["config_sha256"])
        write(manifest_path, manifest)
    manifest = json.loads(manifest_path.read_text())
    if (manifest["protocol_sha256"] != digest(evaluator.PROTOCOL)
            or manifest["cross_eval_checkpoint_sha256"] != identity["sha256"]
            or manifest["cross_eval_config_sha256"] != identity["config_sha256"]):
        raise ValueError("Evaluation protocol or model identity changed")
    tasks = [task for task in manifest["tasks"]
             if task["family"] in ("classification", "regression")]
    if args.one:
        tasks = [task for task in tasks if task["id"] == args.one]
        if not tasks:
            raise ValueError(f"Unknown classification/regression task: {args.one}")
    for task in tasks:
        state = root / f"states/ck{STEP}/{task['id']}.json"
        if state.is_file() and json.loads(state.read_text()).get("status") == "VALID_COMPLETE":
            continue
        evaluator.evaluate_task(0, task, STEP, manifest, checkpoint, state)
    evaluator.refresh_curves(manifest)


if __name__ == "__main__":
    main()
