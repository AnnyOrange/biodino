#!/usr/bin/env python3
"""Verify and index HXW HS6 results without mixing protocols."""

import csv
import argparse
import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path


CURRENT_CELLSEG = "neurips22-author-public52-v2"
def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            value.update(block)
    return value.hexdigest()


def save_csv(path, rows, fields):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    archive = args.archive.resolve()
    if not archive.is_dir():
        raise SystemExit(f"Archive missing: {archive}")
    index = archive / "protocol_index"
    index.mkdir(exist_ok=True)
    rows = []
    for report in sorted(archive.glob("hs6_*/**/validation_report.json")):
        try:
            validation = json.loads(report.read_text())
            manifest_path = report.with_name("command_manifest.json")
            manifest = json.loads(manifest_path.read_text())
            recorded = validation.get("result_sha256", {})
            if not isinstance(recorded, dict):
                raise ValueError("result_sha256 is not a map")
            manifest_ok = digest(manifest_path) == validation.get("command_manifest_sha256")
            result_ok = all(
                (report.parent / relative).is_file()
                and digest(report.parent / relative) == sha
                for relative, sha in recorded.items()
                if not Path(relative).is_absolute() and ".." not in Path(relative).parts
            ) and all(
                not Path(relative).is_absolute() and ".." not in Path(relative).parts
                for relative in recorded
            )
            split = manifest.get("split", {})
            dataset = split.get("dataset", "")
            split_id = split.get("split", "")
            stale_cellseg = dataset == "multimodal_cellseg" and split_id != CURRENT_CELLSEG
            valid = (validation.get("status") == "VALID_COMPLETE"
                     and manifest_ok and result_ok and bool(recorded)
                     and split.get("status") == "PASS" and not stale_cellseg)
            rows.append(dict(
                source=str(report.relative_to(archive)),
                model=manifest.get("campaign", ""), step=manifest.get("point", ""),
                task=split.get("task", ""), dataset=dataset, split=split_id,
                split_identity_sha256=split.get("split_identity_sha256", ""),
                protocol_sha256=manifest.get("protocol_sha256", ""),
                scope=validation.get("scope", ""),
                report_status=validation.get("status", ""),
                result_files=len(recorded), manifest_sha256_ok=manifest_ok,
                result_sha256_ok=result_ok, current_split=not stale_cellseg,
                admitted=valid, full_v4_aggregate_allowed=(
                    valid and validation.get("full_v4_aggregate_allowed") is True),
                error="",
            ))
        except (OSError, ValueError, TypeError, KeyError) as exc:
            rows.append(dict(source=str(report.relative_to(archive)), error=repr(exc)))

    fields = ("source", "model", "step", "task", "dataset", "split",
              "split_identity_sha256", "protocol_sha256", "scope", "report_status",
              "result_files", "manifest_sha256_ok", "result_sha256_ok",
              "current_split", "admitted", "full_v4_aggregate_allowed", "error")
    save_csv(index / "validation_evidence.csv", rows, fields)
    groups = defaultdict(list)
    for row in rows:
        if row.get("admitted"):
            key = (row["model"], row["task"], row["dataset"], row["split"],
                   row["split_identity_sha256"], row["protocol_sha256"], row["scope"])
            groups[key].append(row)
    group_rows = [dict(zip(
        ("model", "task", "dataset", "split", "split_identity_sha256",
         "protocol_sha256", "scope"), key),
        validated_components=len(items), steps=";".join(str(r["step"]) for r in items),
        full_v4_aggregate_allowed=all(r["full_v4_aggregate_allowed"] for r in items))
        for key, items in sorted(groups.items())]
    save_csv(index / "protocol_groups.csv", group_rows,
             ("model", "task", "dataset", "split", "split_identity_sha256",
              "protocol_sha256", "scope", "validated_components", "steps",
              "full_v4_aggregate_allowed"))
    cells = []
    for row in rows:
        if not row.get("admitted"):
            continue
        report = archive / row["source"]
        recorded = json.loads(report.read_text())["result_sha256"]
        by_budget = defaultdict(dict)
        for relative in recorded:
            result = json.loads((report.parent / relative).read_text())
            meta = result.get("_meta", {})
            budget, seed = meta.get("probe_epochs"), meta.get("seed")
            value = result.get("test", {}).get("mDice")
            if (budget in (20, 50) and seed in (0, 1, 2)
                    and meta.get("probe_batch_size") == 32
                    and isinstance(value, (int, float)) and math.isfinite(value)):
                if seed in by_budget[budget]:
                    raise ValueError(f"Duplicate seed in {report}: {budget}/{seed}")
                by_budget[budget][seed] = value
        for budget in (20, 50):
            seeds = by_budget[budget]
            complete = set(seeds) == {0, 1, 2}
            cells.append(dict(model=row["model"], step=row["step"],
                              dataset=row["dataset"], split=row["split"],
                              split_identity_sha256=row["split_identity_sha256"],
                              protocol_sha256=row["protocol_sha256"], scope=row["scope"],
                              budget=budget, metric="mDice", seeds=len(seeds),
                              value=statistics.mean(seeds.values()) if complete else "",
                              source=row["source"]))
    save_csv(index / "validated_segmentation_cells.csv", cells,
             ("model", "step", "dataset", "split", "split_identity_sha256",
              "protocol_sha256", "scope", "budget", "metric", "seeds", "value", "source"))
    raw = []
    raw_paths = list(archive.glob("hs6_*/**/last_result.json"))
    raw_paths.extend((archive / "home_xzj").glob("**/last_result.json"))
    for path in sorted(raw_paths):
        obj = json.loads(path.read_text())
        if not isinstance(obj, dict):
            continue
        relative = path.relative_to(archive)
        parts = relative.parts
        if parts[0] == "home_xzj" and "02_eval_runs" in parts:
            run_index = parts.index("02_eval_runs")
            campaign = parts[run_index + 1]
            arm = parts[run_index + 2] if len(parts) > run_index + 2 else ""
        else:
            campaign = parts[0]
            arm = parts[1] if campaign == "hs6_l5_v2_recovery_eval_20260930" else ""
        family = next((p for p in parts if p.startswith((
            "classification", "regression", "retrieval", "clustering", "segmentation"))), "")
        for item in obj.get("rows") or [obj]:
            if not isinstance(item, dict):
                continue
            values = {key: value for key, value in item.items()
                      if isinstance(value, (int, float)) and not isinstance(value, bool)
                      and math.isfinite(value)}
            raw.append(dict(source=str(relative), campaign=campaign, arm=arm,
                            family=family, task=item.get("task", obj.get("task", "")),
                            dataset=item.get("dataset", obj.get("dataset", "")),
                            split=item.get("split", obj.get("split", "")),
                            protocol=item.get("protocol", obj.get("protocol", "")),
                            aggregation=item.get("aggregation", ""),
                            seed=item.get("seed", obj.get("seed", "")),
                            metric_values=json.dumps(values, sort_keys=True),
                            admission="RAW_UNVALIDATED"))
    save_csv(index / "raw_nonseg_results.csv", raw,
             ("source", "campaign", "arm", "family", "task", "dataset", "split",
              "protocol", "aggregation", "seed", "metric_values", "admission"))
    raw_groups = defaultdict(list)
    for row in raw:
        key = tuple(row[column] for column in (
            "campaign", "arm", "family", "task", "dataset", "split", "protocol", "aggregation"))
        raw_groups[key].append(row)
    save_csv(index / "raw_protocol_groups.csv", [
        dict(zip(("campaign", "arm", "family", "task", "dataset", "split",
                  "protocol", "aggregation"), key), records=len(items),
             source_files=len({item["source"] for item in items}),
             admission="RAW_UNVALIDATED")
        for key, items in sorted(raw_groups.items())],
        ("campaign", "arm", "family", "task", "dataset", "split", "protocol",
         "aggregation", "records", "source_files", "admission"))
    home_segmentation = []
    for path in sorted((archive / "home_xzj").glob("**/results.json")):
        obj = json.loads(path.read_text())
        if not isinstance(obj, dict) or not isinstance(obj.get("test", {}).get("mDice"), (int, float)):
            continue
        parts = path.relative_to(archive).parts
        if "02_eval_runs" not in parts:
            continue
        run_index = parts.index("02_eval_runs")
        meta = obj.get("_meta", {})
        test = obj.get("test", {})
        dataset = parts[-3]
        arm = (parts[parts.index("cells") + 1] if "cells" in parts
               else parts[run_index + 2])
        home_segmentation.append(dict(
            source=str(path.relative_to(archive)),
            campaign=parts[run_index + 1], arm=arm,
            protocol=parts[-4], dataset=dataset,
            step=parts[-2], seed=meta.get("seed", ""),
            probe_epochs=meta.get("probe_epochs", ""),
            probe_batch_size=meta.get("probe_batch_size", ""),
            test_mDice=test.get("mDice", ""), sha256=digest(path),
            admission=("STALE_CELLSEG_SPLIT_UNVERIFIED" if dataset == "multimodal_cellseg"
                       else "RAW_UNVALIDATED")))
    save_csv(index / "raw_home_segmentation.csv", home_segmentation,
             ("source", "campaign", "arm", "protocol", "dataset", "step",
              "seed", "probe_epochs", "probe_batch_size", "test_mDice",
              "sha256", "admission"))
    other_home_results = []
    result_paths = list((archive / "home_xzj").glob("**/results.json"))
    result_paths.extend((archive / "home_xzj").glob("**/results_bio_detection.json"))
    for path in sorted(result_paths):
        if path in {archive / row["source"] for row in home_segmentation}:
            continue
        obj = json.loads(path.read_text())
        if not isinstance(obj, dict):
            continue
        parts = path.relative_to(archive).parts
        campaign = (parts[parts.index("02_eval_runs") + 1]
                    if "02_eval_runs" in parts else parts[1])
        values = {}
        for section in ("test", "tests"):
            data = obj.get(section, {})
            if not isinstance(data, dict):
                continue
            for name, value in data.items():
                if isinstance(value, dict):
                    values.update({f"{name}.{key}": item for key, item in value.items()
                                   if isinstance(item, (int, float)) and math.isfinite(item)})
                elif isinstance(value, (int, float)) and math.isfinite(value):
                    values[name] = value
        other_home_results.append(dict(
            source=str(path.relative_to(archive)), campaign=campaign,
            status=obj.get("status", ""), protocol=obj.get("protocol", obj.get("readout", "")),
            datasets=";".join(obj.get("datasets", [])) if isinstance(obj.get("datasets"), list) else "",
            metric_values=json.dumps(values, sort_keys=True), sha256=digest(path),
            admission="RAW_UNVALIDATED"))
    save_csv(index / "raw_home_other_results.csv", other_home_results,
             ("source", "campaign", "status", "protocol", "datasets",
              "metric_values", "sha256", "admission"))
    home_files = []
    for path in sorted((archive / "home_xzj").rglob("*")):
        if path.is_file() and not path.is_symlink():
            home_files.append(dict(source=str(path.relative_to(archive)),
                                   bytes=path.stat().st_size, sha256=digest(path)))
    save_csv(index / "home_file_manifest.csv", home_files,
             ("source", "bytes", "sha256"))
    counts = Counter("admitted" if r.get("admitted") else "excluded" for r in rows)
    summary = dict(archive=str(archive), reports=len(rows), counts=dict(counts),
                   protocol_groups=len(groups),
                   complete_segmentation_cells=sum(bool(c["value"] != "") for c in cells),
                   raw_nonseg_result_records=len(raw),
                   raw_protocol_groups=len(raw_groups),
                   raw_home_segmentation_files=len(home_segmentation),
                   raw_home_other_result_files=len(other_home_results),
                   home_archived_files=len(home_files),
                   full_v4_aggregate_components=sum(
                       r.get("full_v4_aggregate_allowed", False) for r in rows),
                   note="Protocol groups are component evidence, not a complete V4 score. "
                        "Legacy unvalidated results remain under source-named archive directories.")
    (index / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
