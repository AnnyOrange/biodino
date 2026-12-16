#!/usr/bin/env python3
"""Durable, checked full-checkpoint continuation for the joint-teacher campaign.

The supervisor calls this wrapper, not a fixed-start torchrun command.  Each
attempt verifies the immutable preflight target and latest complete checkpoint,
records its source and uncommitted raw-metric rows, then inserts an explicit
expected start into the pinned production command.  It never deletes metrics,
changes a training budget, copies weights, or falls back to scratch training.
"""
from __future__ import annotations

import argparse
import fcntl
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Mapping
import uuid

import numpy as np
from numpy._core.multiarray import scalar as numpy_scalar
import torch
import yaml

ORIGIN_ITERATION = 74663
FINAL_ITERATION = 79543
FINAL_UPDATES = 79544
ORIGIN_SHA256 = "f67ed7fcb6484837e8a57f68a91fc9246a6ebe10964507bd9791ef31a29e5068"
CORE_SHAPES = {
    "backbone.cls_token": (1, 1, 1024),
    "backbone.patch_embed.proj.weight": (1024, 3, 16, 16),
    "backbone.blocks.0.attn.qkv.weight": (3072, 1024),
    "backbone.blocks.23.attn.qkv.weight": (3072, 1024),
    "backbone.norm.weight": (1024,),
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def read_json(path: Path) -> dict:
    value = json.loads(path.read_text())
    require(isinstance(value, dict), f"expected JSON object: {path}")
    return value


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def inside(path: Path, directory: Path) -> bool:
    return path.resolve().is_relative_to(directory.resolve())


def owned_output(campaign: Path, name: str) -> Path:
    path = campaign / name
    require(inside(path, campaign), f"campaign output escapes its directory: {path}")
    require(not path.is_symlink(), f"campaign output must not be a symlink: {path}")
    return path


def append_event(path: Path, event: dict) -> None:
    # The launch lock serializes writers, and fsync commits lineage before launch.
    with path.open("a") as stream:
        stream.write(json.dumps(dict(event, recorded_at=time.time()), allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    with temporary.open("w") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    directory_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def validate_gate(campaign: Path) -> dict:
    require(campaign.is_dir(), f"campaign does not exist: {campaign}")
    marker = owned_output(campaign, "PREFLIGHT_PASSED.json")
    passed = read_json(marker)
    require(passed.get("status") == "PASS" and passed.get("schema") == "joint_teacher_full_resume_preflight_v1",
            "a completed real full-resume preflight is required")
    require(Path(passed.get("campaign", "")).resolve() == campaign.resolve(), "preflight belongs to another campaign")
    require(passed.get("origin_sha256") == ORIGIN_SHA256, "preflight origin is not no-GRAM/74663")
    require(passed.get("global_batch") == 1024 and passed.get("world_size") == 8, "preflight batch/world size differs")
    artifact = owned_output(campaign, "calibration/joint_target.pth")
    certified = passed.get("artifact", {})
    require(Path(certified.get("path", "")).resolve() == artifact.resolve(), "preflight certifies another target artifact")
    artifact_sha = sha256_file(artifact)
    require(certified.get("sha256") == artifact_sha, "frozen target artifact changed after preflight")
    require(certified.get("input_dim") == 17408 and certified.get("target_dim") == 2048,
            "preflight target is not the fixed four-teacher 17408 -> 2048 representation")
    fit_report = read_json(campaign / "calibration/diagnostics.json")
    require(fit_report.get("artifact_sha256") == artifact_sha, "target differs from its calibration report")
    config_path = owned_output(campaign, "config.yaml")
    config_sha = sha256_file(config_path)
    require(fit_report.get("provenance", {}).get("config_sha256") == config_sha,
            "production config changed after target calibration/preflight")
    manifest_path = owned_output(campaign, "teacher_manifest.json")
    require(fit_report.get("provenance", {}).get("manifest_sha256") == sha256_file(manifest_path),
            "teacher manifest changed after calibration/preflight")
    config = yaml.safe_load(config_path.read_text())
    require(config["train"].get("start_iteration_override") is None, "logical-step/fresh-optimizer override is forbidden")
    require(config["train"].get("max_updates") == FINAL_UPDATES, "absolute training budget changed")
    require(config["train"].get("batch_size_per_gpu") == 16 and config["optim"].get("gradient_accumulation_steps") == 8,
            "production must preserve global batch 16 x 8 x 8")
    require(Path(config["train"]["output_dir"]).resolve() == (campaign / "train").resolve(), "config output is outside this run")
    require(config["joint_teacher"].get("enabled") is True, "joint-teacher objective is disabled")
    require(Path(config["joint_teacher"]["target_artifact"]).resolve() == artifact.resolve(), "config references another target")
    provenance = read_json(campaign / "provenance.json")
    require(provenance.get("origin_sha256") == ORIGIN_SHA256, "campaign origin identity is not pinned")
    origin = Path(provenance["origin_checkpoint"])
    require(origin.parent.name == str(ORIGIN_ITERATION), "campaign origin iteration is not 74663")
    require(Path(passed["origin_checkpoint"]).resolve() == origin.resolve(), "preflight and campaign origin paths disagree")
    return {"artifact_sha256": artifact_sha, "preflight_sha256": sha256_file(marker),
            "config_sha256": config_sha, "origin_checkpoint": str(origin), "origin_sha256": ORIGIN_SHA256}


def latest_checkpoint(campaign: Path) -> tuple[Path, int, list[str]]:
    directory = campaign / "train/ckpt"
    require(directory.is_dir() and inside(directory, campaign), "no checkpoint directory; scratch fallback is forbidden")
    candidates, incomplete = [], []
    for entry in directory.iterdir():
        if not entry.name.isdecimal():
            continue  # Atomic-save temporary directories are not committed checkpoints.
        iteration = int(entry.name)
        require(str(iteration) == entry.name, f"ambiguous checkpoint directory name: {entry.name}")
        require(ORIGIN_ITERATION <= iteration <= FINAL_ITERATION, f"out-of-budget checkpoint directory: {entry}")
        require(entry.is_dir() and inside(entry, campaign), f"checkpoint directory escapes the campaign: {entry}")
        path = entry / "checkpoint.pth"
        if path.is_file():
            if iteration != ORIGIN_ITERATION:
                require(not path.is_symlink() and inside(path, campaign), f"resumed checkpoint is not local to this run: {path}")
            candidates.append((iteration, path))
        else:
            incomplete.append(str(entry))
    require(bool(candidates), "no complete checkpoint exists; fallback to iteration zero is forbidden")
    iteration, path = max(candidates)
    return path, iteration, sorted(incomplete)


def scalar(value: Any, name: str) -> float:
    if isinstance(value, torch.Tensor):
        require(value.numel() == 1, f"{name} must be scalar")
        value = value.item()
    require(isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value), f"invalid {name}")
    return float(value)


def load_full_checkpoint(path: Path) -> Mapping[str, Any]:
    # AdamW scheduler values in these pinned checkpoints include np.float64.
    # Keep restricted unpickling; do not allow arbitrary NumPy arrays/classes.
    allowed = [numpy_scalar, np.dtype, type(np.dtype(np.float64))]
    with torch.serialization.safe_globals(allowed):
        return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def inspect_checkpoint(path: Path, iteration: int, gate: Mapping[str, Any]) -> dict:
    before = path.stat()
    if iteration == ORIGIN_ITERATION:
        require(path.resolve() == Path(gate["origin_checkpoint"]).resolve(), "initial checkpoint is not the pinned origin file")
        require(sha256_file(path) == ORIGIN_SHA256, "initial full no-GRAM checkpoint SHA256 mismatch")
    raw = load_full_checkpoint(path)
    require(isinstance(raw, Mapping) and scalar(raw.get("iteration"), "checkpoint iteration") == iteration,
            "checkpoint directory and internal iteration disagree")
    model, optimizer = raw.get("model"), raw.get("optimizer")
    require(isinstance(model, Mapping) and isinstance(optimizer, Mapping), "checkpoint lacks full model/optimizer state")
    require(not any("joint_teacher." in str(key) for key in model), "frozen joint-teacher weights leaked into checkpoint")
    for branch in ("student", "teacher"):
        for key, shape in CORE_SHAPES.items():
            tensor = model.get(branch + "." + key)
            require(isinstance(tensor, torch.Tensor) and tuple(tensor.shape) == shape, f"missing/incompatible {branch}.{key}")
            require(bool(torch.isfinite(tensor).all()), f"non-finite checkpoint tensor {branch}.{key}")
    state = optimizer.get("state")
    require(isinstance(state, Mapping) and bool(state) and bool(optimizer.get("param_groups")), "empty optimizer state/groups")
    steps = [scalar(value["step"], "optimizer step") for value in state.values()
             if isinstance(value, Mapping) and "step" in value]
    require(bool(steps) and max(steps) >= iteration + 1, "optimizer step history is inconsistent with full continuation")
    require(not any("joint_teacher." in str(key) for key in state), "frozen teacher appeared in optimizer state")
    after = path.stat()
    require((before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) ==
            (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns), "checkpoint changed while being audited")
    result = {"path": str(path), "resolved_path": str(path.resolve()), "iteration": iteration,
              "bytes": after.st_size, "mtime_ns": after.st_mtime_ns, "inode": after.st_ino,
              "optimizer_step_min": min(steps), "optimizer_step_max": max(steps),
              "origin_sha256": ORIGIN_SHA256 if iteration == ORIGIN_ITERATION else None,
              "model_keys": len(model), "optimizer_states": len(state)}
    del raw, model, optimizer, state
    gc.collect()
    return result


def step_ranges(steps: list[int]) -> list[list[int]]:
    result = []
    for value in sorted(set(steps)):
        if result and value == result[-1][1] + 1:
            result[-1][1] = value
        else:
            result.append([value, value])
    return result


def raw_metrics_state(path: Path, checkpoint_iteration: int) -> dict:
    if not path.exists():
        return {"rows": 0, "last_row": None, "uncommitted_step_ranges": [], "uncommitted_rows": 0,
                "duplicate_step_ranges": [], "truncated_tail": False}
    counts: dict[int, int] = {}
    pending = []
    rows = 0
    last = None
    with path.open() as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"raw metrics have an incomplete/invalid row at line {number}; preserve and audit it before retry") from error
            require(isinstance(row, dict), "raw metrics contain a non-object row")
            iteration = row.get("optimizer_update")
            require(isinstance(iteration, int) and ORIGIN_ITERATION < iteration <= FINAL_ITERATION,
                    "raw metric iteration is outside this production budget")
            require(row.get("optimizer_updates_completed") == iteration + 1, "raw metric update counters disagree")
            counts[iteration] = counts.get(iteration, 0) + 1
            if iteration > checkpoint_iteration:
                pending.append(iteration)
            rows += 1
            last = row
    return {"rows": rows, "last_row": last, "uncommitted_step_ranges": step_ranges(pending),
            "uncommitted_rows": len(pending), "duplicate_step_ranges": step_ranges([s for s, count in counts.items() if count > 1]),
            "truncated_tail": False}


def check_lineage(path: Path, campaign: Path, gate: Mapping[str, Any], latest: int) -> None:
    if latest == ORIGIN_ITERATION:
        return
    require(path.is_file(), "non-origin checkpoint has no production launch ledger; its run lineage is unverified")
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        event = json.loads(line)
        if event.get("event") != "launch":
            continue
        if (event.get("campaign") == str(campaign) and event.get("origin_sha256") == ORIGIN_SHA256
                and event.get("artifact_sha256") == gate["artifact_sha256"]
                and event.get("config_sha256") == gate["config_sha256"]
                and ORIGIN_ITERATION < event.get("expected_start_iteration", 0) <= latest):
            return
    raise ValueError("latest checkpoint has no matching immutable campaign launch lineage")


def option_value(argv: list[str], flag: str) -> str:
    values = []
    for index, value in enumerate(argv):
        if value == flag:
            require(index + 1 < len(argv), f"missing {flag} value")
            values.append(argv[index + 1])
        elif value.startswith(flag + "="):
            values.append(value.split("=", 1)[1])
    require(len(values) == 1, f"production command requires exactly one {flag}")
    return values[0]


def build_command(plan: Mapping[str, Any], campaign: Path, expected_start: int) -> tuple[list[str], Path]:
    argv = plan.get("production_torchrun_argv")
    require(isinstance(argv, list) and bool(argv) and all(isinstance(value, str) and value for value in argv),
            "plan.production_torchrun_argv must be a nonempty string list")
    require(not any(value == "--no-resume" or value.startswith("--expected-start-iteration") for value in argv),
            "base command must preserve resume and leave expected start to this wrapper")
    require(option_value(argv, "--nproc_per_node") == "8", "production torchrun must use eight processes")
    require(option_value(argv, "--nnodes") == "1", "production torchrun must remain single-node")
    require(Path(option_value(argv, "--config-file")).resolve() == (campaign / "config.yaml").resolve(),
            "production argv references another config")
    require(Path(option_value(argv, "--output-dir")).resolve() == (campaign / "train").resolve(),
            "production argv references another output directory")
    entries = [index for index, value in enumerate(argv) if value.endswith("/dinov3/train/train.py")]
    require(len(entries) == 1, "production command must contain one pinned train.py entry")
    entry = entries[0]
    code_root = Path(plan["code_root"]).resolve()
    require(code_root.is_dir() and inside(code_root, campaign), "production code root must be this campaign's snapshot")
    require(Path(argv[entry]).resolve() == code_root / "dinov3/train/train.py", "training entry is not from the pinned snapshot")
    # Forbid remainder overrides: the config hashed by preflight is authoritative.
    tail = argv[entry + 1:]
    cursor = 0
    while cursor < len(tail):
        value = tail[cursor]
        if value in ("--config-file", "--output-dir", "--seed"):
            require(cursor + 1 < len(tail), f"missing {value} argument")
            cursor += 2
        elif any(value.startswith(flag + "=") for flag in ("--config-file", "--output-dir", "--seed")):
            cursor += 1
        else:
            raise ValueError(f"production argv has an unreviewed option/config override: {value}")
    require(ORIGIN_ITERATION < expected_start <= FINAL_ITERATION, "invalid continuation start; completed runs must exit idempotently")
    command = argv[:entry + 1] + ["--expected-start-iteration", str(expected_start)] + argv[entry + 1:]
    return command, code_root


def completion_report(campaign: Path, gate: dict, checkpoint: dict, metrics: dict) -> dict:
    require(checkpoint["iteration"] == FINAL_ITERATION, "training did not save the final full checkpoint")
    last = metrics.get("last_row")
    require(isinstance(last, Mapping) and last.get("optimizer_update") == FINAL_ITERATION
            and last.get("optimizer_updates_completed") == FINAL_UPDATES, "raw metrics do not certify the final optimizer update")
    require(last.get("effective_global_batch_size") == 1024, "final global batch differs from the pinned protocol")
    for key in ("total_loss", "joint_loss", "joint_cosine", "joint_student_norm", "joint_target_norm"):
        scalar(last.get(key), "final " + key)
    require(last["joint_student_norm"] > 0 and abs(last["joint_target_norm"] - 1) < 1e-3, "final readout is invalid")
    return {"status": "COMPLETE", "schema": "joint_teacher_production_completion_v1", "campaign": str(campaign),
            "completed_at": time.time(), **gate, "checkpoint": checkpoint,
            "optimizer_updates_completed": FINAL_UPDATES, "global_batch": 1024,
            "raw_metrics": {key: value for key, value in metrics.items() if key != "last_row"},
            "final_metrics": {key: last[key] for key in ("optimizer_update", "optimizer_updates_completed",
                              "total_loss", "joint_loss", "joint_cosine", "joint_student_norm", "joint_target_norm")}}


def run(campaign: Path) -> int:
    gate = validate_gate(campaign)  # Fail an empty/unapproved campaign before creating files.
    ledger = owned_output(campaign, "production_launches.jsonl")
    completion_path = owned_output(campaign, "PRODUCTION_COMPLETE.json")
    lock_path = owned_output(campaign, "production_launch.lock")
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("Waiting for the existing production launcher/surviving torchrun lock", flush=True)
            # Do not consume supervisor retry attempts while a prior child lives.
            # Once it exits, inspect its saved state and possibly complete idempotently.
            fcntl.flock(lock, fcntl.LOCK_EX)
        gate = validate_gate(campaign)
        plan = read_json(campaign / "plan.json")
        path, iteration, incomplete = latest_checkpoint(campaign)
        source = inspect_checkpoint(path, iteration, gate)
        check_lineage(ledger, campaign, gate, iteration)
        metrics_path = owned_output(campaign, "train/raw_loss_metrics.jsonl")
        metrics = raw_metrics_state(metrics_path, iteration)
        if iteration == FINAL_ITERATION:
            completed = completion_report(campaign, gate, source, metrics)
            atomic_json(completion_path, completed)
            print(json.dumps({"status": "COMPLETE", "idempotent": True, "checkpoint": str(path)}))
            return 0
        command, code_root = build_command(plan, campaign, iteration + 1)
        completion_path.unlink(missing_ok=True)
        attempt = str(uuid.uuid4())
        event = {"event": "launch", "attempt_id": attempt, "campaign": str(campaign), **gate,
                 "pid": os.getpid(), "source_checkpoint": source, "expected_start_iteration": iteration + 1,
                 "final_optimizer_updates": FINAL_UPDATES, "incomplete_checkpoint_directories": incomplete,
                 "raw_metrics_before_attempt": {key: value for key, value in metrics.items() if key != "last_row"},
                 "argv": command, "cwd": str(code_root), "uncommitted_rows_policy": "preserved; checkpoint is authoritative; recomputation remains visible"}
        append_event(ledger, event)
        print(json.dumps({"status": "LAUNCHING", "attempt_id": attempt, "expected_start_iteration": iteration + 1,
                          "uncommitted_step_ranges": metrics["uncommitted_step_ranges"]}), flush=True)
        # The inherited lock survives wrapper death while torchrun remains alive.
        environment = os.environ.copy()
        environment.update(plan.get("environment", {}))
        result = subprocess.run(command, cwd=code_root, env=environment,
                                pass_fds=(lock.fileno(),), check=False)
        append_event(ledger, {"event": "process_exit", "attempt_id": attempt, "returncode": result.returncode})
        if result.returncode != 0:
            return result.returncode if result.returncode > 0 else 128 - result.returncode
        final_gate = validate_gate(campaign)
        require(final_gate == gate, "immutable campaign inputs changed while production was running")
        final_path, final_iteration, _ = latest_checkpoint(campaign)
        final_state = inspect_checkpoint(final_path, final_iteration, gate)
        final_metrics = raw_metrics_state(metrics_path, final_iteration)
        completed = completion_report(campaign, gate, final_state, final_metrics)
        atomic_json(completion_path, completed)
        append_event(ledger, {"event": "complete", "attempt_id": attempt, "optimizer_updates_completed": FINAL_UPDATES,
                              "checkpoint": str(final_path)})
        print(json.dumps({"status": "COMPLETE", "marker": str(completion_path)}), flush=True)
        return 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    require(args.threads > 0, "threads must be positive")
    torch.set_num_threads(args.threads)
    campaign = args.campaign.resolve()
    try:
        returncode = run(campaign)
    except Exception as error:
        marker = campaign / "PRODUCTION_COMPLETE.json"
        if inside(marker, campaign) and not marker.is_symlink():
            marker.unlink(missing_ok=True)
        print(json.dumps({"status": "FAILED", "campaign": str(campaign), "error": str(error)}), file=sys.stderr)
        raise SystemExit(1) from error
    raise SystemExit(returncode)


if __name__ == "__main__":
    main()
