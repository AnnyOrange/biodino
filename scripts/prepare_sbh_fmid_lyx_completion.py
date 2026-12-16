#!/usr/bin/env python3
"""Stage verified FM-ID inputs and enqueue the missing single-seed SBH cells on lyx."""

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import fcntl


SELECTED = {
    "splus": (975, 1951, 2927, 3415),
    "b": (975, 1951, 2927, 3415),
    "hplus": (975, 1951, 2927, 3903, 4879, 5855),
}
OLD_MODEL = "biodino_20tb_rebalanced_best"
MAIN_ROOT = "/mnt/huawei_deepcad/dinov3"


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def link(source, destination):
    assert source.exists(), source
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_symlink():
        assert destination.resolve() == source.resolve(), destination
    elif destination.exists():
        assert digest(destination) == digest(source), destination
    else:
        destination.symlink_to(source, target_is_directory=source.is_dir())


def stage(root, reference):
    out = root / "outputs/02_eval_runs/unified_paper"
    old = reference / "outputs/02_eval_runs/unified_paper"
    for name in ("conic", "livecell"):
        manifest = f"outputs/02_eval_inputs/formal_v4/{name}_center_probe_manifest.json"
        assert digest(root / manifest) == digest(reference / manifest)
        link(old / "prepared_inputs/center_probes" / name,
             out / "prepared_inputs/center_probes" / name)
    link(old / "validation/ai_bbbc038_resident.json",
         out / "validation/ai_bbbc038_resident.json")
    for name in ("fm18_ood_group_selection_v3.json",):
        link(reference / "outputs/02_eval_inputs/formal_v4" / name,
             root / "outputs/02_eval_inputs/formal_v4" / name)
    link(reference / "outputs/02_eval_runtime", root / "outputs/02_eval_runtime")

    # Reuse the certified 355 GiB CTC source without copying it. The relocated
    # manifest and proofs retain the exact canonical members and file identities.
    canonical_path = old / "validation/ctc_canonical_manifest.json"
    canonical = read(canonical_path)
    proof = read(old / "validation/ai_ctc_inputs_complete.json")
    assert proof["status"] == "PASS" and proof["domains"] == 20
    assert digest(canonical_path) == proof["canonical_manifest_sha256"]
    ctc = root / "outputs/02_eval_inputs/formal_v3/ctc_native_full"
    ctc.mkdir(parents=True, exist_ok=True)
    old_ctc = reference / "outputs/02_eval_inputs/formal_v3/ctc_native_full"
    for domain in canonical["domains"]:
        link(old_ctc / domain, ctc / domain)
    old_prefix = str(reference)

    def relocate(value):
        if isinstance(value, str):
            return value.replace(MAIN_ROOT + "/", str(root) + "/", 1) if value.startswith(MAIN_ROOT + "/") else value
        if isinstance(value, list):
            return [relocate(item) for item in value]
        if isinstance(value, dict):
            return {key: relocate(item) for key, item in value.items()}
        return value

    write(out / "validation/ctc_canonical_manifest.json", canonical)
    write(ctc / "data_manifest.json", relocate(canonical))
    link(reference / "outputs/02_eval_inputs/formal_v3/ctc/split_manifest.jsonl",
         root / "outputs/02_eval_inputs/formal_v3/ctc/split_manifest.jsonl")
    proofs = []
    for source in proof["domain_proofs"]:
        data = read(Path(source))
        for field in ("source_stats", "source_fingerprints"):
            data[field] = {key.replace(old_prefix + "/", str(root) + "/", 1): value
                           for key, value in data[field].items()}
        dest = out / "validation" / Path(source).name
        write(dest, data)
        proofs.append(str(dest))
    proof["domain_proofs"] = proofs
    proof["resident_manifest_sha256"] = digest(ctc / "data_manifest.json")
    write(out / "validation/ai_ctc_inputs_complete.json", proof)
    print(json.dumps({"staged": True, "ctc_domains": len(proofs),
                      "ctc_files": proof["files"], "reference": str(reference)}))


def build(root, reference, base):
    out = root / "outputs/02_eval_runs/unified_paper"
    old = reference / "outputs/02_eval_runs/unified_paper"
    source = read(base / "inputs/hxw_formal_config.json")
    source_models = {row["model"]: row for row in source["models"]}
    config = read(out / "config.json")
    models = {row["model"]: row for row in config["models"]}
    selected = [(arm, step) for arm, steps in SELECTED.items() for step in steps]
    selected += [("hplus", row["step"]) for row in config["models"]
                 if row["model"] in config.get("selected_models", [])
                 and row.get("arm") == "20tb_hplus" and row["step"] > 5855]
    selected = list(dict.fromkeys(selected))
    missing = []
    for arm, step in selected:
        name = f"biodino_20tb_{arm}_ck{step}"
        weight = (base / "weights" / arm / f"training_{step}/teacher_checkpoint.pth"
                  if step <= 5855 else base / f"weights/training_{step}/teacher_checkpoint.pth")
        original = source_models.get(name)
        if not weight.is_file():
            missing.append(name)
            continue
        cfg = (base / "weights/configs" / f"{arm}.yaml" if step <= 5855
               else Path(models[name]["train_config"]))
        assert cfg.is_file(), cfg
        expected = original["checkpoint_sha256"] if original else models[name]["checkpoint_sha256"]
        assert digest(weight) == expected, weight
        expected_cfg = original["train_config_sha256"] if original else models[name]["train_config_sha256"]
        assert digest(cfg) == expected_cfg, cfg
        row = copy.deepcopy(original or models[name])
        row.update(checkpoint=str(weight), train_config=str(cfg), execution_host="5090-lyx-xr")
        models[name] = row
    with (out / "registration.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        latest = read(out / "config.json")
        latest_models = {row["model"]: row for row in latest["models"]}
        latest_models.update(models)
        latest["models"] = list(latest_models.values())
        write(out / "config.json", latest)

    templates = {}
    for queue in ("detection_queue", "ctc_queue"):
        tasks = read(old / f"{queue}.json")["tasks"]
        templates[queue] = [task for task in tasks
                            if task["model"] == OLD_MODEL and task.get("seed", 0) == 0]
    assert [len(templates[name]) for name in templates] == [3, 5]
    sizes = {"splus": (7000, 10000), "b": (10000, 14000), "hplus": (19000, 22000)}
    counts = {}
    for queue, source_tasks in templates.items():
        path = out / f"{queue}.json"
        current = read(path) if path.is_file() else {"scope": "SBH V4 FM-ID seed0, fixed inputs", "tasks": []}
        existing = {task["key"] for task in current["tasks"]}
        added = 0
        for arm, step in selected:
            name = f"biodino_20tb_{arm}_ck{step}"
            if name not in models or not Path(models[name]["checkpoint"]).is_file():
                continue
            for template in source_tasks:
                task = copy.deepcopy(template)
                task["key"] = template["key"].replace(OLD_MODEL, name)
                if task["key"] in existing:
                    continue
                task["model"] = name
                task["args"] = [arg.replace(OLD_MODEL, name) for arg in task["args"]]
                task["result"] = str(out / "results" / name / Path(template["result"]).relative_to(
                    old / "results" / OLD_MODEL))
                task["log"] = str(out / "logs" / f"{task['key']}.log")
                if queue == "ood_repair_queue":
                    args = task["args"]
                    args[args.index("--checkpoint") + 1] = models[name]["checkpoint"]
                    args[args.index("--train-config") + 1] = models[name]["train_config"]
                    task["claim_key"] = name + "__resident_ood"
                    task["requires"] = [str(old / "prepared_inputs/ood_fixed_id/manifest.json"),
                                        str(old / "validation/ood_input_fingerprints" /
                                            f"{task['dataset']}.json")]
                else:
                    task["claim_key"] = task["key"]
                    task["requires"] = [str(out / "validation" /
                        ("ai_ctc_inputs_complete.json" if queue == "ctc_queue"
                         else "ai_bbbc038_resident.json"))] if queue == "ctc_queue" or task["dataset"] == "bbbc038" else []
                peak, free = sizes[arm]
                task["expected_peak_mib"] = peak
                task["min_free_mib"] = free
                task["host_peak_mib"] = 32768 if arm == "hplus" else 16384
                current["tasks"].append(task)
                existing.add(task["key"])
                added += 1
        write(path, current)
        counts[queue] = {"added": added, "total": len(current["tasks"])}
    for queue in ("lc25000_rebuild_queue", "lc25000_grouped_queue"):
        path = out / f"{queue}.json"
        current = read(path) if path.is_file() else {
            "scope": "LC25000 published original-tile-group correction; seed0 fixed split",
            "tasks": [],
        }
        existing = {task["key"] for task in current["tasks"]}
        added = 0
        for arm, step in selected:
            name = f"biodino_20tb_{arm}_ck{step}"
            if name not in models or not Path(models[name]["checkpoint"]).is_file():
                continue
            source = out / "results" / name / "retrieval_clustering/lc25000"
            key = f"{name}__lc25000__" + ("rebuild" if queue == "lc25000_rebuild_queue" else "grouped")
            if key in existing:
                for task in current["tasks"]:
                    if task["key"] == key:
                        task["host_peak_mib"] = ((12288 if arm == "hplus" else 8192)
                                                 if queue == "lc25000_rebuild_queue" else 8192)
                        break
                continue
            rebuild = queue == "lc25000_rebuild_queue"
            task = {
                "key": key, "model": name, "dataset": "lc25000",
                "task": "feature_recovery" if rebuild else "classification",
                "entrypoint": ("run_sbh_formal_retrieval_seed0.py" if rebuild
                               else "run_unified_paper_lc25000_grouped.py"),
                "args": (["--model", name, "--dataset", "lc25000", "--rebuild-features"]
                         if rebuild else ["--model", name]),
                "claim_key": key,
                "min_free_mib": 12000 if arm == "hplus" else 6000,
                "expected_peak_mib": 11000 if arm == "hplus" else 5000,
                "host_peak_mib": (12288 if arm == "hplus" else 8192)
                                 if rebuild else 8192,
                "requires": ([str(root / "outputs/02_eval_inputs/formal_v4/lc25000_retrieval_manifest.json")]
                             if rebuild else [str(source / "features.npz"),
                                              str(source / "component_result.json")]),
                "result": str(source / "feature_rebuild_verified.json" if rebuild else
                              out / "results" / name / "global/lc25000/component_result.json"),
                "log": str(out / "logs" / f"{key}.log"),
            }
            current["tasks"].append(task)
            added += 1
        write(path, current)
        counts[queue] = {"added": added, "total": len(current["tasks"])}
    write(out / "sbh_fmid_completion_status.json",
          {"selected": [f"{arm}/{step}" for arm, step in selected],
           "missing_weights": missing, "queues": counts,
           "lc25000_classification": "published-original-tile-group correction; separate from legacy V4 random split"})
    print(json.dumps({"missing_weights": missing, "queues": counts}))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--stage", action="store_true")
    parser.add_argument("--build", action="store_true")
    args = parser.parse_args()
    root = args.base / "repo"
    if args.stage:
        stage(root, args.reference)
    if args.build:
        build(root, args.reference, args.base)


if __name__ == "__main__":
    main()
