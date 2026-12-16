#!/usr/bin/env python3
"""Archive calibration identities before cache deletion; release only our qi hold.

Run each mode on the campaign host after its preceding phase has exited:
  --campaign RUN --mode calibration-cleanup
  --campaign RUN --mode release-evaluation

Only the eight fixed rank feature shards are disposable.  This script never
removes targets, teacher weights, smoke checkpoints, or completed test results.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import gc
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
import time


OWNERSHIP = Path(
    "/mnt/huawei_deepcad/dinov3/outputs/02_eval_runs/unified_paper/incidents/"
    "qi_joint_teacher_priority_20261102/policy_ownership.json"
)
RANKS = tuple(range(8))
TARGET_UPDATES = 79544


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read_json(path):
    value = json.loads(Path(path).read_text())
    require(isinstance(value, dict), f"expected JSON object: {path}")
    return value


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sync_directory(path):
    fd = os.open(str(path), os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    with temporary.open("w") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    sync_directory(path.parent)


@contextmanager
def locked(path):
    with Path(path).open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def pin(path):
    path = Path(path)
    require(path.is_file() and not path.is_symlink(), f"expected regular non-symlink file: {path}")
    before = path.stat()
    digest = sha256(path)
    after = path.stat()
    require((before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) ==
            (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns),
            f"file changed while hashing: {path}")
    return {"path": str(path), "bytes": after.st_size, "sha256": digest,
            "mtime_ns": after.st_mtime_ns, "device": after.st_dev, "inode": after.st_ino}


def verify_pin(record):
    current = pin(record["path"])
    require(current["bytes"] == record["bytes"] and current["sha256"] == record["sha256"],
            f"retained identity changed: {record['path']}")


def inside(path, parent):
    try:
        Path(path).resolve().relative_to(parent)
        return True
    except (ValueError, OSError):
        return False


def live_calibrators(campaign, proc_root=Path("/proc")):
    """Check real local argv, including stopped tasks which still own mmaps."""
    found = []
    for proc in proc_root.glob("[0-9]*"):
        try:
            if int(proc.name) == os.getpid():
                continue
            values = (proc / "stat").read_text().rsplit(")", 1)[1].split()
            if values[0] in ("Z", "X"):
                continue
            argv = [os.fsdecode(x) for x in (proc / "cmdline").read_bytes().split(b"\0") if x]
            scripts = [n for n, arg in enumerate(argv)
                       if Path(arg).name == "calibrate_joint_teacher_20261102.py"]
            if not any(n + 1 < len(argv) and argv[n + 1] in ("extract", "fit") for n in scripts):
                continue
            cwd = (proc / "cwd").resolve()
            if any(inside(Path(arg) if Path(arg).is_absolute() else cwd / arg, campaign)
                   for arg in argv if arg and not arg.startswith("-")):
                found.append({"pid": int(proc.name), "start_ticks": values[19],
                              "state": values[0], "argv": argv})
        except (FileNotFoundError, ProcessLookupError):
            continue
        except PermissionError:
            # Other accounts need not expose argv.  An unreadable process of
            # this account makes a proof of no consumers impossible.
            if proc.exists() and proc.stat().st_uid == os.getuid():
                raise
    return found


def no_calibrators(campaign, proc_root):
    live = live_calibrators(campaign, proc_root)
    require(not live, "live calibration consumers prevent cache deletion: " + json.dumps(live))


def archive_shard(path, rank, identities, stream, seen):
    import torch  # The release mode does not import torch or initialize CUDA.

    record = pin(path)
    payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    for key, expected in (("format_version", 2), ("rank", rank), ("world_size", 8),
                          ("config_sha256", identities["config"]["sha256"]),
                          ("manifest_sha256", identities["manifest"]["sha256"])):
        require(payload.get(key) == expected, f"{path}: unexpected {key}")
    counts = {}
    for block_name, split, count_key in (("train", "train", "samples"),
                                          ("holdout_data", "holdout", "holdout")):
        block = payload[block_name]
        records = block["records"]
        require(len(records) == payload[count_key] and len(records) > 0,
                f"{path}: incomplete {split} records")
        for feature in ("first", "second", "student_first", "student_second"):
            require(block[feature].shape[0] == len(records), f"{path}: {split} row count mismatch")
        for index, sample in enumerate(records):
            require(isinstance(sample, dict), f"{path}: non-object sample provenance")
            require(all(key in sample for key in ("sample_id", "url", "key", "augmentation_seed", "geometry")),
                    f"{path}: incomplete sample identity/augmentation provenance")
            require(sample["url"] and sample["key"] and isinstance(sample["augmentation_seed"], int),
                    f"{path}: invalid sample url/key/augmentation seed")
            identity = hashlib.sha256((sample["url"] + "\0" + sample["key"]).encode()).hexdigest()
            require(identity == sample["sample_id"] and identity not in seen,
                    f"{path}: duplicate or invalid sample identity")
            seen.add(identity)
            extra = {"split": split, "rank": rank, "record_index": index,
                     "shard": path.name, "extraction_seed": payload["seed"],
                     "stream_seed": payload["stream_seed"]}
            require(not set(extra).intersection(sample), f"{path}: reserved provenance fields collide")
            stream.write(json.dumps({**sample, **extra}, sort_keys=True, allow_nan=False) + "\n")
        counts[split] = len(records)
    # Preserve non-feature shard metadata, including augmentation and teacher identities.
    record.update(rank=rank, counts=counts, metadata={key: value for key, value in payload.items()
                                                    if key not in ("train", "holdout_data")})
    return record


def calibration_cleanup(campaign, proc_root=Path("/proc")):
    campaign = Path(campaign).resolve()
    calibration = campaign / "calibration"
    audit_path = calibration / "cache_cleanup.json"
    with locked(campaign / ".calibration_cleanup.lock"):
        preflight = read_json(campaign / "PREFLIGHT_PASSED.json")
        fit = read_json(calibration / "fit.status.json")
        require(preflight.get("status") == "PASS", "preflight must be PASS")
        require(fit.get("status") == "COMPLETE", "calibration fit must be COMPLETE")
        require(preflight.get("campaign", str(campaign)) == str(campaign), "preflight campaign differs")
        no_calibrators(campaign, proc_root)
        paths = [calibration / f"rank_{rank:03d}.pth" for rank in RANKS]
        unexpected = set(calibration.glob("rank_*.pth")) - set(paths)
        require(not unexpected, f"unexpected feature shards: {sorted(map(str, unexpected))}")
        if audit_path.exists():
            audit = read_json(audit_path)
            require(audit.get("schema") == "joint_teacher_calibration_cache_cleanup_v1" and
                    audit.get("campaign") == str(campaign) and audit.get("status") in ("PREPARED", "COMPLETE"),
                    "incompatible prior cache-cleanup audit")
            require([r["path"] for r in audit["shards"]] == list(map(str, paths)), "cleanup shard list changed")
            for identity in audit["retained_identities"].values():
                verify_pin(identity)
            verify_pin(audit["sample_provenance"])
            if audit["status"] == "COMPLETE":
                require(not any(p.exists() or p.is_symlink() for p in paths),
                        "shards reappeared after COMPLETE; refuse to delete new files")
                return audit
        else:
            require(all(p.is_file() and not p.is_symlink() for p in paths),
                    "all eight original rank shards must exist before preparing cleanup")
            identities = {name: pin(path) for name, path in {
                "preflight": campaign / "PREFLIGHT_PASSED.json", "fit_status": calibration / "fit.status.json",
                "config": campaign / "config.yaml", "manifest": campaign / "teacher_manifest.json",
                "target": calibration / "joint_target.pth", "diagnostics": calibration / "diagnostics.json",
            }.items()}
            diagnostics = read_json(calibration / "diagnostics.json")
            require(diagnostics.get("artifact_sha256") == identities["target"]["sha256"] ==
                    preflight.get("artifact", {}).get("sha256"), "frozen target hash differs from verified calibration")
            provenance = calibration / "sample_provenance.jsonl"
            temporary = provenance.with_name(provenance.name + f".{os.getpid()}.tmp")
            shards, seen = [], set()
            try:
                with temporary.open("w") as stream:
                    for rank, path in enumerate(paths):
                        shards.append(archive_shard(path, rank, identities, stream, seen))
                        gc.collect()
                    stream.flush()
                    os.fsync(stream.fileno())
                if provenance.exists():
                    require(sha256(provenance) == sha256(temporary), "existing sample provenance differs")
                os.replace(temporary, provenance)
                sync_directory(calibration)
            finally:
                temporary.unlink(missing_ok=True)
            no_calibrators(campaign, proc_root)
            audit = {"schema": "joint_teacher_calibration_cache_cleanup_v1", "status": "PREPARED",
                     "campaign": str(campaign), "prepared_at": time.time(), "host": socket.gethostname(),
                     "pid": os.getpid(), "retained_identities": identities, "shards": shards,
                     "sample_provenance": pin(provenance), "sample_records": len(seen),
                     "calibration_artifact_sha256": identities["target"]["sha256"], "removed": [],
                     "note": "Only mmap feature shards are disposable; target, metadata and smoke checkpoints retained."}
            atomic_json(audit_path, audit)
        # PREPARED and complete provenance are durable before the first unlink.
        for record in audit["shards"]:
            path = Path(record["path"])
            no_calibrators(campaign, proc_root)
            if path.exists() or path.is_symlink():
                verify_pin(record)
                path.unlink()
                sync_directory(calibration)
            if str(path) not in audit["removed"]:
                audit["removed"].append(str(path))
                audit["updated_at"] = time.time()
                atomic_json(audit_path, audit)
        audit.update(status="COMPLETE", completed_at=time.time(),
                     removed_bytes=sum(record["bytes"] for record in audit["shards"]))
        atomic_json(audit_path, audit)
        return audit


def release_evaluation(campaign, ownership_path=OWNERSHIP):
    campaign = Path(campaign).resolve()
    audit_path = campaign / "EVALUATION_RELEASE.json"
    with locked(campaign / ".evaluation_release.lock"):
        production_path = campaign / "PRODUCTION_COMPLETE.json"
        production = read_json(production_path)
        require(production.get("status") == "COMPLETE" and
                production.get("optimizer_updates_completed") == TARGET_UPDATES,
                "production must be COMPLETE with optimizer_updates_completed=79544")
        require(production.get("campaign", str(campaign)) == str(campaign), "production campaign differs")
        previous = read_json(audit_path) if audit_path.exists() else None
        if previous and previous.get("status") == "COMPLETE":
            require(previous.get("campaign") == str(campaign), "release audit campaign differs")
            # Never remove a new hold added after our successful release.
            return previous
        ownership = read_json(ownership_path)
        owned = ownership["owned_entry"]
        token = ownership["owner_token"]
        require(ownership.get("json_path") == ["hosts", "3090-qi"], "unexpected policy ownership scope")
        require(token and owned.get("owner_token") == token and owned.get("campaign") == str(campaign),
                "policy owner/campaign differs")
        require(canonical_sha(owned) == ownership["owned_entry_canonical_sha256"], "owned-entry hash mismatch")
        restore = ownership["previous_host_entry"]
        require(restore is None or isinstance(restore, dict), "invalid previous host entry")
        policy_path = Path(ownership["policy"])
        audit = {"schema": "joint_teacher_evaluation_release_v1", "campaign": str(campaign),
                 "owner_token": token, "ownership": pin(ownership_path), "production": pin(production_path),
                 "policy": str(policy_path), "owned_entry": owned, "restored_host_entry": restore,
                 "checked_at": time.time(), "host": socket.gethostname(), "pid": os.getpid()}
        with locked(policy_path.with_name(policy_path.name + ".lock")):
            raw = policy_path.read_bytes()
            policy = json.loads(raw)
            current = policy.get("hosts", {}).get("3090-qi")
            if (previous and previous.get("status") == "RELEASE_PREPARED" and
                    previous.get("owner_token") == token and previous.get("owned_entry") == owned and
                    current == restore):
                audit.update(status="COMPLETE", completed_at=time.time(),
                             action="restoration_already_visible_after_prepared_audit")
                atomic_json(audit_path, audit)
                return audit
            if current != owned or current.get("owner_token") != token:
                audit.update(status="RELEASE_REQUIRES_REVIEW", current_host_entry=current,
                             reason="Host policy changed or our ownership is absent; no policy fields modified.")
                atomic_json(audit_path, audit)
                return audit
            audit.update(status="RELEASE_PREPARED", policy_before_sha256=hashlib.sha256(raw).hexdigest())
            atomic_json(audit_path, audit)
            if restore is None:
                policy["hosts"].pop("3090-qi")
            else:
                policy["hosts"]["3090-qi"] = restore
            # Cooperating writers use this lock. Detect an intervening atomic
            # write by legacy writers before replacing their entire document.
            if policy_path.read_bytes() != raw:
                audit.update(status="RELEASE_REQUIRES_REVIEW",
                             reason="Policy changed during release; no policy fields modified.")
                atomic_json(audit_path, audit)
                return audit
            atomic_json(policy_path, policy)
            audit.update(status="COMPLETE", completed_at=time.time(),
                         policy_after_sha256=sha256(policy_path),
                         action="removed_own_host_entry" if restore is None else "restored_previous_host_entry")
            atomic_json(audit_path, audit)
            return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", required=True, type=Path)
    parser.add_argument("--mode", required=True, choices=("calibration-cleanup", "release-evaluation"))
    args = parser.parse_args()
    try:
        require(args.campaign.is_dir(), "campaign directory does not exist")
        result = (calibration_cleanup(args.campaign) if args.mode == "calibration-cleanup"
                  else release_evaluation(args.campaign))
        print(json.dumps({"mode": args.mode, "status": result["status"], "campaign": result["campaign"]}))
        return 0 if result["status"] == "COMPLETE" else 2
    except Exception as error:
        print(json.dumps({"mode": args.mode, "status": "FAIL", "error": str(error)}), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
