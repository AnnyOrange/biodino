#!/usr/bin/env python3
"""Read-only audit of the no-GRAM/74663 joint-teacher eight-GPU smoke/resume.

Only a fully successful audit writes CAMPAIGN/PREFLIGHT_PASSED.json.  A previous
PASS is invalidated on audit failure.  No training, evaluation, model creation,
GPU allocation, checkpoint copying, or effect-based target selection occurs.
Large consolidated checkpoints are mmap-loaded sequentially on CPU; only a
small set of backbone tensors and optimizer step scalars are actually read.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Mapping

import numpy as np
from numpy._core.multiarray import scalar as numpy_scalar
import torch
import yaml

ORIGIN_ITERATION = 74663
REQUIRED_UPDATES = (74664, 74665, 74666)
TEACHER_NAMES = ("dinov3l", "hoptimus0", "genbio_pathfm", "openpath")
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


def finite(value: Any, name: str) -> float:
    require(isinstance(value, (int, float)) and not isinstance(value, bool), f"{name}: missing/non-numeric metric")
    require(math.isfinite(float(value)), f"{name}: non-finite metric")
    return float(value)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def json_file(path: Path) -> dict:
    result = json.loads(path.read_text())
    require(isinstance(result, dict), f"{path}: expected JSON object")
    return result


def audit_raw_metrics(path: Path, config: Mapping[str, Any]) -> dict:
    rows = []
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"{path}:{number}: incomplete/invalid metrics row") from error
        require(isinstance(row, dict), f"{path}:{number}: invalid metrics schema")
        rows.append(row)
    require(rows, "smoke metrics are empty")
    seen: set[int] = set()
    records = []
    for row in rows:
        iteration = int(row.get("optimizer_update", -1))
        require(iteration >= REQUIRED_UPDATES[0], "smoke contains pre-origin/fresh-training updates")
        require(iteration not in seen, f"duplicate optimizer update {iteration}; ambiguous smoke/retry history")
        require(not seen or iteration > max(seen), "optimizer update records are not chronological")
        seen.add(iteration)
        require(row.get("optimizer_updates_completed") == iteration + 1, "completed-update counter is inconsistent")
        require(row.get("effective_global_batch_size") == 1024, "effective global batch must be 1024")
        require(row.get("real_global_batch_size") == 128 and row.get("accum_steps") == 8,
                "smoke must retain 8 GPUs x microbatch 16 x accumulation 8")
        require(row.get("optimizer_state_initialization") == "checkpoint_or_scratch",
                "logical iteration override/fresh optimizer is not full checkpoint recovery")
        require(row.get("logical_start_iteration", 0) == 0, "logical start override is forbidden")
        for key in ("joint_loss", "joint_cosine", "joint_mse", "joint_student_norm", "joint_target_norm",
                    "joint_weight", "total_loss", "lr", "wd", "mom"):
            finite(row.get(key), f"update {iteration}/{key}")
        require(-1e-5 <= row["joint_loss"] <= 2 + 1e-5, "cosine loss outside its numerical range")
        require(-1 - 1e-5 <= row["joint_cosine"] <= 1 + 1e-5, "joint cosine outside [-1,1]")
        require(row["joint_student_norm"] > 0, "student readout collapsed to zero")
        require(abs(row["joint_target_norm"] - 1) < 1e-3, "frozen target is not unit-normalized")
        require(math.isclose(row["joint_loss"], 1 - row["joint_cosine"], abs_tol=2e-5),
                "logged joint loss/cosine disagree")
        require(math.isclose(row["joint_mse"], 2 * row["joint_loss"] / 2048, abs_tol=2e-6),
                "logged MSE is not the direct normalized 2048-dimensional readout loss")
        opts = config["joint_teacher"]
        expected_weight = float(opts["loss_weight"]) * min(
            1.0, max(0, iteration - int(opts["start_update"]) + 1) / max(1, int(opts["ramp_updates"])))
        require(expected_weight > 0 and math.isclose(row["joint_weight"], expected_weight, rel_tol=1e-5, abs_tol=1e-8),
                "joint loss is inactive or its fixed ramp differs from configuration")
        require(row.get("joint_global_views") == 2, "both global views must receive direct targets")
        for key, value in row.items():
            if key.endswith("_grad_norm"):
                finite(value, f"update {iteration}/{key}")
        records.append({key: row[key] for key in (
            "optimizer_update", "optimizer_updates_completed", "effective_global_batch_size",
            "joint_loss", "joint_cosine", "joint_mse", "joint_student_norm", "joint_target_norm", "joint_weight")})
    require(set(REQUIRED_UPDATES).issubset(seen), "missing initial two smoke updates or third resumed update")
    require(max(row["optimizer_updates_completed"] for row in rows) >= 74667,
            "resume did not finish the third optimizer update")
    return {"path": str(path), "sha256": sha256_file(path), "updates": records,
            "note": "model_initialization_checkpoint in raw metrics describes constructor initialization; full resume is verified separately"}


def audit_resume_text(text: str, source_iteration: int, start_iteration: int) -> dict:
    text = re.sub(r"\x1b\[[0-9;]*m", "", text)
    loading = re.compile(r"Loading consolidated checkpoint file:\s*(\S+)")
    for match in loading.finditer(text):
        path = match.group(1).rstrip("'\"")
        if not path.endswith(f"/ckpt/{source_iteration}/checkpoint.pth"):
            continue
        tail = text[match.end():]
        start = re.search(r"Starting training from iteration\s+(\d+)", tail)
        if start is None or int(start.group(1)) != start_iteration:
            continue
        restored_segment = tail[:start.start()]
        require("Restored optimizer state from consolidated checkpoint" in restored_segment,
                f"resume {source_iteration}: no successful optimizer restoration before training")
        require("Loaded consolidated model checkpoint with 0 missing keys and 0 unexpected keys" in restored_segment,
                f"resume {source_iteration}: no zero-missing/zero-unexpected model restore before training")
        model_loads = re.findall(
            r"Loaded consolidated model checkpoint with (\d+) missing keys and (\d+) unexpected keys",
            restored_segment,
        )
        require(all(missing == unexpected == "0" for missing, unexpected in model_loads),
                f"resume {source_iteration}: nonzero missing/unexpected keys were reported during restore")
        return {"loaded_checkpoint": path, "start_iteration": start_iteration, "optimizer_restored": True,
                "model_missing_keys": 0, "model_unexpected_keys": 0}
    raise ValueError(f"no full resume evidence {source_iteration} -> {start_iteration}")


def audit_resume_logs(campaign: Path, initial_log: Path | None, resume_log: Path | None) -> dict:
    candidates: set[Path] = set()
    for directory in (campaign / "logs", campaign / "smoke_train"):
        if directory.exists():
            for pattern in ("*.log", "*.txt", "*.out"):
                candidates.update(directory.rglob(pattern))
    for pattern in ("*.log", "*.txt", "*.out"):
        candidates.update(campaign.glob(pattern))
    candidates.update(path for path in (initial_log, resume_log) if path is not None)
    result = {}
    for name, source, start, explicit in (("initial", 74663, 74664, initial_log), ("resume", 74665, 74666, resume_log)):
        errors = []
        for path in ([explicit] if explicit is not None else sorted(candidates)):
            require(path.is_file(), f"missing smoke log {path}")
            require(path.stat().st_size < 256 * 2**20, f"unexpectedly large smoke log {path}")
            try:
                evidence = audit_resume_text(path.read_text(errors="replace"), source, start)
            except ValueError as error:
                errors.append(str(error))
                continue
            loaded = Path(evidence["loaded_checkpoint"])
            require(loaded.parent.parent.parent.resolve() == (campaign / "smoke_train").resolve(),
                    f"resume evidence is from another output directory: {loaded}")
            result[name] = dict(evidence, log=str(path), log_sha256=sha256_file(path))
            break
        require(name in result, f"missing {name} full-resume log evidence: {errors[:2]}")
    return result


def scalar_step(value: Any) -> float:
    if isinstance(value, torch.Tensor):
        require(value.numel() == 1, "optimizer step must be scalar")
        value = value.item()
    return finite(value, "optimizer step")


def load_full_checkpoint(path: Path) -> Mapping[str, Any]:
    # AdamW scheduler values in these pinned checkpoints include np.float64.
    # Keep restricted unpickling; do not allow arbitrary NumPy arrays/classes.
    allowed = [numpy_scalar, np.dtype, type(np.dtype(np.float64))]
    with torch.serialization.safe_globals(allowed):
        return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def audit_checkpoint(path: Path, iteration: int, *, keep_teacher_core: bool = False) -> tuple[dict, dict]:
    require(path.is_file() and not path.is_symlink(), f"missing or symlinked newly saved checkpoint {path}")
    raw = load_full_checkpoint(path)
    require(isinstance(raw, Mapping), "checkpoint must be a state mapping")
    require(scalar_step(raw.get("iteration")) == iteration, f"checkpoint directory/iteration mismatch: {path}")
    model, optimizer = raw.get("model"), raw.get("optimizer")
    require(isinstance(model, Mapping) and isinstance(optimizer, Mapping), "full model+optimizer state is required")
    leaked = [key for key in model if "joint_teacher." in key]
    require(not leaked, f"frozen teacher pool/target leaked into checkpoint: {leaked[:3]}")
    snapshots = {}
    for branch in ("student", "teacher"):
        for key, shape in CORE_SHAPES.items():
            name = branch + "." + key
            value = model.get(name)
            require(isinstance(value, torch.Tensor) and tuple(value.shape) == shape,
                    f"missing or incompatible core backbone tensor {name}")
            require(bool(torch.isfinite(value).all()), f"non-finite saved backbone tensor {name}")
            if branch == "teacher" and keep_teacher_core:
                snapshots[key] = value.detach().clone()
    states = optimizer.get("state")
    require(isinstance(states, Mapping) and bool(states), "optimizer state is empty")
    require(bool(optimizer.get("param_groups")), "optimizer parameter groups are missing")
    steps = [scalar_step(state["step"]) for state in states.values() if isinstance(state, Mapping) and "step" in state]
    require(bool(steps) and max(steps) >= iteration + 1,
            "optimizer step history suggests a fresh/reset optimizer instead of full recovery")
    require(all("joint_teacher." not in str(key) for key in states), "frozen teachers entered optimizer state")
    result = {"path": str(path), "bytes": path.stat().st_size, "iteration": iteration,
              "model_keys": len(model), "optimizer_states": len(states),
              "optimizer_step_min": min(steps), "optimizer_step_max": max(steps),
              "frozen_joint_weights_saved": False, "core_shapes": {key: list(shape) for key, shape in CORE_SHAPES.items()}}
    del raw, model, optimizer, states
    gc.collect()
    return result, snapshots


def audit_export(path: Path, teacher_core: Mapping[str, torch.Tensor]) -> dict:
    raw = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    state = raw.get("teacher") if isinstance(raw, Mapping) else None
    require(isinstance(state, Mapping), "teacher export schema must contain teacher state")
    require(not any("joint_teacher." in key for key in state), "frozen external teachers leaked into EMA export")
    for key, shape in CORE_SHAPES.items():
        value = state.get(key)
        require(isinstance(value, torch.Tensor) and tuple(value.shape) == shape, f"teacher export incompatible: {key}")
        torch.testing.assert_close(value, teacher_core[key], atol=0, rtol=0)
    result = {"path": str(path), "bytes": path.stat().st_size, "teacher_keys": len(state),
              "core_matches_latest_full_checkpoint_exactly": True}
    del raw, state
    gc.collect()
    return result


def audit_artifact(path: Path, manifest: Mapping[str, Any], campaign: Path) -> dict:
    artifact = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    require(artifact.get("format_version") == 1 and artifact.get("method") == "joint_teacher_two_view_corrca",
            "unsupported target artifact")
    require(artifact.get("readout_protocol") == "final_cls_patch_mean_concat_l2", "unexpected student target readout")
    require(artifact.get("input_dim") == 17408 and artifact.get("target_dim") == 2048, "target must be 17408 -> 2048")
    require(artifact.get("alignment_fitted") is True, "orthogonal alignment was not frozen")
    for key, shape in (("mean", (17408,)), ("projection", (17408, 2048)), ("alignment", (2048, 2048))):
        value = artifact.get(key)
        require(isinstance(value, torch.Tensor) and tuple(value.shape) == shape, f"invalid artifact {key} shape")
        require(bool(torch.isfinite(value).all()), f"non-finite artifact {key}")
    rotation = artifact["alignment"].double()
    require(torch.allclose(rotation.T @ rotation, torch.eye(2048, dtype=torch.float64), atol=1e-5, rtol=1e-5),
            "alignment is not orthogonal")
    signatures = artifact.get("teacher_signatures", [])
    require(tuple(signature["name"] for signature in signatures) == TEACHER_NAMES, "teacher bank must contain the four external FMs only")
    require(sum(signature["output_dim"] for signature in signatures) == 17408, "teacher feature dimensions disagree")
    for signature, spec in zip(signatures, manifest["teachers"]):
        for key in ("name", "kind", "weights_sha256", "config_sha256", "output_dim", "img_size"):
            require(signature.get(key) == spec.get(key), f"artifact teacher identity mismatch: {spec['name']}/{key}")
    provenance = artifact.get("provenance", {})
    require(provenance.get("manifest_sha256") == sha256_file(campaign / "teacher_manifest.json"), "artifact manifest hash mismatch")
    require(provenance.get("config_sha256") == sha256_file(campaign / "config.yaml"), "artifact training config hash mismatch")
    alignment_reference = provenance.get("alignment_reference_signature", {})
    require(alignment_reference.get("weights_sha256") == ORIGIN_SHA256, "alignment reference is not pinned no-GRAM/74663")
    require(alignment_reference.get("checkpoint_branch") == "student", "alignment must use the initial student, not EMA")
    require(alignment_reference.get("name") == "initial_student_coordinate_alignment_only", "alignment reference role is ambiguous")
    require(alignment_reference.get("output_dim") == 2048 and alignment_reference.get("img_size") == 256,
            "initial student alignment readout/protocol is incompatible")
    diagnostics = artifact.get("diagnostics", {})
    require(diagnostics.get("max_whiten_rank") == 4096 and diagnostics.get("whitening_rank", 0) >= 2048,
            "joint PCA rank cap or feasible target rank differs from the fixed protocol")
    require(diagnostics.get("variance_rtol") == 1e-5 and diagnostics.get("min_correlation") == 0.0,
            "spectral thresholds differ from the locked protocol")
    selected = diagnostics.get("selected_correlations", [])
    require(len(selected) == 2048 and all(math.isfinite(v) and 0 < v <= 1 + 1e-5 for v in selected),
            "invalid selected CorrCA spectrum")
    require(diagnostics.get("heldout_used_for_parameter_selection") is False, "heldout parameter-selection status not certified")
    for split, count in (("train", 16384), ("heldout", 2048)):
        score = diagnostics.get(split, {})
        require(score.get("paired_images") == count, f"{split}: incorrect calibration pair count")
        for key in ("pair_target_cosine", "coordinate_correlation_mean", "coordinate_correlation_min", "coordinate_correlation_median"):
            finite(score.get(key), f"{split}/{key}")
        correlations = score.get("coordinate_correlations", [])
        require(len(correlations) == 2048 and all(math.isfinite(v) for v in correlations), f"{split}: incomplete/non-finite correlation diagnostics")
    gap = diagnostics.get("generalization_gap", {})
    for key in ("pair_target_cosine", "coordinate_correlation_mean"):
        actual = finite(gap.get(key), f"gap/{key}")
        expected = diagnostics["train"][key] - diagnostics["heldout"][key]
        require(math.isclose(actual, expected, abs_tol=1e-8), f"{key}: reported train/heldout difference is inconsistent")
    persisted = json_file(campaign / "calibration" / "diagnostics.json")
    require(persisted.get("diagnostics") == diagnostics, "diagnostics JSON differs from frozen artifact")
    artifact_sha = sha256_file(path)
    require(persisted.get("artifact_sha256") == artifact_sha, "artifact SHA256 differs from fit report")
    fit_status = json_file(campaign / "calibration" / "fit.status.json")
    require(fit_status.get("status") == "COMPLETE", "calibration fit has not completed")
    result = {"path": str(path), "sha256": artifact_sha, "input_dim": 17408, "target_dim": 2048,
              "teacher_names": list(TEACHER_NAMES), "alignment_reference": alignment_reference,
              "selected_correlation_min": min(selected), "selected_correlation_max": max(selected),
              "train_pair_target_cosine": diagnostics["train"]["pair_target_cosine"],
              "heldout_pair_target_cosine": diagnostics["heldout"]["pair_target_cosine"],
              "train_coordinate_correlation_mean": diagnostics["train"]["coordinate_correlation_mean"],
              "heldout_coordinate_correlation_mean": diagnostics["heldout"]["coordinate_correlation_mean"],
              "generalization_gap": gap, "effect_threshold_applied": False}
    del artifact, rotation
    gc.collect()
    return result


def audit(campaign: Path, initial_log: Path | None = None, resume_log: Path | None = None) -> dict:
    require(campaign.is_dir(), f"campaign does not exist: {campaign}")
    config = yaml.safe_load((campaign / "config.yaml").read_text())
    smoke = yaml.safe_load((campaign / "smoke.yaml").read_text())
    provenance = json_file(campaign / "provenance.json")
    manifest = json_file(campaign / "teacher_manifest.json")
    require(config["train"].get("start_iteration_override") is None, "fresh optimizer/logical step override is forbidden")
    require(smoke["train"].get("start_iteration_override") is None, "smoke uses a fresh optimizer/logical step override")
    require(config["train"]["batch_size_per_gpu"] == smoke["train"]["batch_size_per_gpu"] == 16, "microbatch changed")
    require(config["optim"]["gradient_accumulation_steps"] == smoke["optim"]["gradient_accumulation_steps"] == 8, "accumulation changed")
    require(config["joint_teacher"]["enabled"] and smoke["joint_teacher"]["enabled"], "joint objective is disabled")
    require(not config.get("external_distill", {}).get("enabled", False), "legacy recovery objective is still enabled")
    require(tuple(spec["name"] for spec in manifest["teachers"]) == TEACHER_NAMES, "manifest contains an unexpected teacher")
    origin = Path(provenance["origin_checkpoint"])
    require(origin.parent.name == str(ORIGIN_ITERATION) and provenance.get("origin_sha256") == ORIGIN_SHA256,
            "origin is not the pinned no-GRAM/74663 full checkpoint")
    require(manifest["alignment_reference"].get("weights_sha256") == ORIGIN_SHA256,
            "alignment reference checkpoint differs from full-resume origin")
    require(sha256_file(origin) == ORIGIN_SHA256, "origin checkpoint content changed")
    metrics = audit_raw_metrics(campaign / "smoke_train" / "raw_loss_metrics.jsonl", config)
    resumes = audit_resume_logs(campaign, initial_log, resume_log)
    artifact = audit_artifact(campaign / "calibration" / "joint_target.pth", manifest, campaign)
    checkpoint_results = []
    teacher_core = {}
    for iteration in (74665, 74666):
        result, core = audit_checkpoint(campaign / "smoke_train" / "ckpt" / str(iteration) / "checkpoint.pth",
                                        iteration, keep_teacher_core=iteration == 74666)
        checkpoint_results.append(result)
        if core:
            teacher_core = core
    export = audit_export(campaign / "smoke_train" / "eval" / "training_74666" / "teacher_checkpoint.pth", teacher_core)
    return {"status": "PASS", "schema": "joint_teacher_full_resume_preflight_v1", "verified_at": time.time(),
            "campaign": str(campaign), "origin_checkpoint": str(origin), "origin_sha256": ORIGIN_SHA256,
            "world_size": 8, "global_batch": 1024, "resume_evidence": resumes, "metrics": metrics,
            "artifact": artifact, "checkpoints": checkpoint_results, "teacher_export": export,
            "effect_threshold_applied": False, "note": "Engineering smoke/resume passed; no downstream improvement claim."}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--initial-log", type=Path)
    parser.add_argument("--resume-log", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    require(args.threads > 0, "threads must be positive")
    torch.set_num_threads(args.threads)
    campaign = args.campaign.resolve()
    marker = campaign / "PREFLIGHT_PASSED.json"
    try:
        result = audit(campaign, args.initial_log, args.resume_log)
    except Exception as error:
        # A stale PASS must never survive a failed re-audit and release training.
        marker.unlink(missing_ok=True)
        print(json.dumps({"status": "FAIL", "campaign": str(campaign), "error": str(error)}), file=sys.stderr)
        raise SystemExit(1) from error
    temporary = marker.with_name(marker.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, marker)
    print(json.dumps({"status": "PASS", "marker": str(marker)}))


if __name__ == "__main__":
    main()
