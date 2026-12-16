#!/usr/bin/env python3
"""Maintain the scoped FM author-task-v2 queue and worker on deepcad GPU5."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/02_eval_runs/unified_paper"
QUEUE = OUT / "fm_author_ood_gpu5_queue.json"
STATE = OUT / "author_task_v2/fm_gpu5_campaign/status.json"
LOG = OUT / "author_task_v2/fm_gpu5_campaign/worker_launches.jsonl"
PYTHON = "/mnt/huawei_deepcad/eval_envs/retest_20260918_v2/bin/python"
SLOTS = ("deepcad_author_ood_fm5", "deepcad_author_ood_fm5_1")
LOW_PEAK_MODELS = {"dinov2", "mae"}
TASKS = (
    "rsna_bone_age_test",
    "rsna_pneumonia_detection",
    "cryo_structure",
    "cryo_pose_clustering",
    "pxct_synapse",
    "bbbc041_detection",
    "film_spend_reconstruction",
)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2) + "\n")
    temp.replace(path)


def model_specs() -> list[dict]:
    return [row for row in json.loads((OUT / "config.json").read_text())["models"]
            if row.get("kind") == "fm"]


def make_task(model: dict, name: str, entrypoint: str, args: list[str], result: Path,
              seed: int | None = None, requires: list[Path] | None = None) -> dict:
    key = f"{model['model']}__{name}" + (f"__seed{seed}" if seed is not None else "")
    return {
        "key": key,
        "model": model["model"],
        "model_kind": "fm",
        "queue_scope": "ood_author_task_v2",
        "dataset": "ood_author_task_v2",
        "task": name,
        "seed": seed,
        "entrypoint": entrypoint,
        "args": args,
        "min_free_mib": 12288,
        "expected_peak_mib": 6144 if model["model"] in LOW_PEAK_MODELS else 14336,
        "host_peak_mib": 32768,
        "result": str(result),
        "requires": [str(p) for p in (requires or [])],
        "allowed_hosts": ["deepcad"],
        "log": str(OUT / "author_task_v2/logs" / f"{key}.log"),
    }


def build_queue() -> dict:
    base = OUT / "author_task_v2/results"
    inputs = ROOT / "outputs/02_eval_inputs/ood_author_v2"
    native = json.loads((OUT / "native_detection_config.json").read_text())
    bbbc_manifest = Path(native["manifests"]["bbbc041"]["path"])
    models = model_specs()
    if not models:
        raise RuntimeError("No FM models are registered")
    tasks = []
    for model in models:
        name = model["model"]
        probe = "run_ood_author_probe.py"
        tasks.extend([
            make_task(model, "rsna_bone_age_test", probe,
                ["--model", name, "--task", "rsna_bone_age_test"],
                base / name / "rsna_bone_age_test/component_result.json",
                requires=[inputs / "rsna_bone_age.json"]),
            make_task(model, "cryo_structure", probe,
                ["--model", name, "--task", "cryo_structure"],
                base / name / "cryo_genuine/component_result.json",
                requires=[inputs / "cryo_genuine.json"]),
            make_task(model, "cryo_pose_clustering", probe,
                ["--model", name, "--task", "cryo_pose_clustering"],
                base / name / "cryo_pose/component_result.json",
                requires=[inputs / "cryo_pose.json"]),
            make_task(model, "pxct_synapse", probe,
                ["--model", name, "--task", "pxct_synapse"],
                base / name / "pxct_synapse/component_result.json",
                requires=[inputs / "pxct_synapse.json"]),
            make_task(model, "film_spend_reconstruction", "run_unified_paper_film_spend.py",
                ["--model", name],
                base / name / "film_spend_reconstruction/component_result.json",
                requires=[inputs / "film_spend.json"]),
        ])
        for seed in range(5):
            tasks.append(make_task(model, "rsna_pneumonia_detection", "run_unified_paper_rsna.py",
                ["--model", name, "--seed", str(seed)],
                base / name / "rsna_pneumonia" / f"seed{seed}/component_result.json", seed,
                [inputs / "rsna_pneumonia.json"]))
            tasks.append(make_task(model, "bbbc041_detection", "run_unified_paper_native_detection.py",
                ["--model", name, "--dataset", "bbbc041", "--seed", str(seed), "--author-task-v1"],
                base / name / "native_box/bbbc041" / f"seed{seed}/component_result.json", seed,
                [bbbc_manifest]))
    return {
        "protocol": "ood-author-task-frozen-fm-v2",
        "stage": "queued",
        "execution": {"host": "deepcad", "gpu": 5, "slots": list(SLOTS)},
        "models": [row["model"] for row in models],
        "tasks": tasks,
    }


def reconcile_queue(payload: dict) -> None:
    if not QUEUE.exists():
        write_json(QUEUE, payload)
        return
    current = json.loads(QUEUE.read_text())
    if current == payload:
        return
    # Routing metadata may be refreshed; task identity and scoring commands may not.
    immutable = ("key", "model", "task", "entrypoint", "args", "result", "seed")
    old = {row["key"]: row for row in current.get("tasks", [])}
    new = {row["key"]: row for row in payload["tasks"]}
    if set(old) != set(new) or any(
        any(old[key].get(field) != new[key].get(field) for field in immutable)
        for key in old
    ):
        raise RuntimeError("Existing FM OOD queue has changed task identity; refusing replacement")
    payload["stage"] = current.get("stage", "queued")
    write_json(QUEUE, payload)


def completion(tasks: list[dict]) -> tuple[int, int]:
    return sum(Path(row["result"]).is_file() for row in tasks), len(tasks)


def start_worker(slot: str) -> dict:
    command = [PYTHON, str(ROOT / "scripts/launch_unified_priority_worker.py"),
               "--host-label", "deepcad", "--gpu", "5", "--queue", QUEUE.name,
               "--slot", slot]
    result = subprocess.run(command, cwd=ROOT, check=True, text=True, capture_output=True)
    value = json.loads(result.stdout.strip().splitlines()[-1])
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a") as stream:
        stream.write(json.dumps({"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **value}) + "\n")
    return value


def main() -> None:
    while True:
        payload = build_queue()
        reconcile_queue(payload)
        done, total = completion(payload["tasks"])
        workers = [start_worker(slot) for slot in SLOTS]
        state = {
            "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "protocol": payload["protocol"],
            "host": "deepcad",
            "gpu": 5,
            "queue": str(QUEUE),
            "models": len(payload["models"]),
            "completed_tasks": done,
            "total_tasks": total,
            "pending_tasks": total - done,
            "cryo_pose_manifest_ready": (ROOT / "outputs/02_eval_inputs/ood_author_v2/cryo_pose.json").is_file(),
            "worker_launches": workers,
        }
        write_json(STATE, state)
        if done == total:
            payload["stage"] = "complete"
            write_json(QUEUE, payload)
            return
        time.sleep(60)


if __name__ == "__main__":
    main()
