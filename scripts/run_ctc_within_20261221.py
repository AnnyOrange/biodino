"""Exploratory within-dataset CTC, separate from the formal held-out folds.

One process per (arm, test domain). C trains one shared head in the first
job. Subsequent C jobs require the first result and load that exact head.
"""
import argparse
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
MODEL = "biodino_7b_ld094_e4880_ck24575"
OUT = ROOT / "outputs/02_eval_runs/ctc_within_20261221" / MODEL
FIRST = "Fluo-C2DL-Huh7"


def validate_split(data):
    assert len(data["domains"]) == 20
    for name, d in data["domains"].items():
        assert d["train_samples"] and d["test_frames"] and d["test_segmentation"]
        for item in d["train_samples"]:
            assert Path(item["image"]).parts[-3:-1] == (name, "01")
            assert Path(item["mask"]).parts[-4:-1] == (name, "01_GT", "SEG")
        for item in d["test_frames"]:
            assert Path(item["image"]).parts[-3:-1] == (name, "02")
        assert Path(d["test_gt_dir"]).parts[-2:] == (name, "02_GT")


def split(data, arm, target):
    names = sorted(data["domains"])
    assert target in names and arm in ("B", "C")
    group = names.index(target) if arm == "B" else 0
    domains = [target] if arm == "B" else names
    return dict(fold=group, train_domains=domains, test_domains=domains)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=["B", "C"])
    parser.add_argument("domain")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    arm, target = args.arm, args.domain
    os.environ["DINOV3_CODE_ROOT"] = str(ROOT)
    os.nice(15)
    sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), "/mnt/huawei_deepcad/benchmark_model"]
    import torch
    import run_ctc_native_full_hs6 as native
    import unified_paper_ctc_runner as runner
    from omegaconf import OmegaConf

    torch.set_num_threads(2)
    runner.verify_resident_inputs()
    native.base.ctcmetrics_commit = runner.ctcmetrics_commit
    native = runner.native_ctc_modules()
    data = native.load_cache_manifest(runner.CTC)
    assert data["source_split_manifest_sha256"] == "7a0f5bc2579f6ae22a2b8f2b16103530cd678466a4b2bbd1f617692b8e3cac27"
    validate_split(data)
    group = split(data, arm, target)
    fold = group["fold"]
    data = dict(data, folds=[group])
    proto = "ctc-exploratory-01to02-" + ("per-dataset" if arm == "B" else "pooled") + "-v1"
    native.PROTOCOL_ID = native.base.PROTOCOL_ID = proto
    native.CTCMETRICS_THREADS = 2
    ref = ROOT / "outputs/02_eval_runs/unified_paper/results" / MODEL / "ctc/fold0/seed0/invocation_manifest.json"
    original = json.loads(ref.read_text())
    ck = original["checkpoint"]
    assert ck["model_id"] == MODEL and "evalfp32" in ck["config_path"]
    assert OmegaConf.load(ck["config_path"]).student.arch == "vit_7b"
    weight = Path(ck["path"])
    assert native.sha256(weight) == ck["weight_file_hashes"][str(weight)]
    folder = OUT / arm / (target if arm == "B" else "pooled")
    manifest = folder / "protocol.json"
    records = native.training_records(data, fold)
    assert {r["domain"] for r in records} == set(group["train_domains"])
    contract = dict(protocol_id=proto, admission="EXPLORATORY_ONLY", model=MODEL,
                    checkpoint=ck, config_sha256=native.sha256(Path(ck["config_path"])),
                    split=group, train_sequence="01", test_sequence="02", seed=0,
                    train_counts={n: len(data["domains"][n]["train_samples"]) for n in group["train_domains"]},
                    epochs=50, batch_size=8, sampling="one crop per SEG annotation per epoch",
                    diameter="median over training instances only", frozen_block=39,
                    precision="fp32 weights, bf16 autocast", evaluator=runner.ctcmetrics_commit(),
                    hashes={str(f): native.sha256(f) for f in
                            (runner.CTC, Path(__file__), Path(native.__file__),
                             Path(native.base.__file__), Path(runner.__file__),
                             ROOT / "dinov3/eval/bio_segmentation/instance_seg/decoder.py",
                             ROOT / "dinov3/eval/bio_segmentation/model_utils.py")})
    print(proto, target, "training samples", len(records), flush=True)
    if args.check:
        return
    folder.mkdir(parents=True, exist_ok=True)
    if not manifest.exists():
        assert arm == "B" or target == FIRST
        native.atomic_json(manifest, contract)
    assert json.loads(manifest.read_text()) == contract
    digest = native.sha256(manifest)
    native.base.set_determinism()
    device = torch.device("cuda:0")
    model = native.build_dino_hovernet(checkpoint=ck["path"], train_config=ck["config_path"],
                                      layers=[39], num_types=0, freeze_backbone=True,
                                      feature_size=32, embed_proj=384, device=device)
    assert not any(p.requires_grad for p in model.backbone.parameters())
    assert next(model.backbone.parameters()).dtype == torch.float32
    assert native.base.EPOCHS == 50 and native.base.TRAIN_BATCH_SIZE == 8 and native.base.SEED == 0
    initial = {k: v.detach().cpu().clone() for k, v in model.decoder.state_dict().items()}
    candidate = dict(model=MODEL, checkpoint=ck)
    if arm == "C" and target != FIRST:
        head = native.base._valid_head(folder / "head_epoch50.pth", folder / "head_metadata.json",
                                      digest, candidate, fold)
        if not head:
            raise RuntimeError("Shared C head missing or changed")
        weights = torch.load(folder / "head_epoch50.pth", map_location="cpu", weights_only=True)
        model.decoder.load_state_dict(weights["decoder"], strict=True)
    else:
        head = native.base.train_or_load_head(model, initial, data, candidate, fold, folder,
                                              digest, device, {})
    assert head["samples"] == len(records) and math.isfinite(head["final_loss"])
    diam_file = folder / "training_diameter.json"
    if arm == "C" and target != FIRST:
        stats = json.loads(diam_file.read_text())
        assert stats["manifest"] == digest
        diameter, count = stats["diameter"], stats["count"]
    else:
        diameter, count = native.training_diameter(records, {})
        native.atomic_json(diam_file, dict(diameter=diameter, count=count, manifest=digest))
    assert count > 0 and diameter > 0
    row = native.evaluate_domain(model, data, target, fold, folder, diameter, count,
                                 digest, head["head_sha256"], device)
    scores = {k: float(row["ctc_metrics"][k]) for k in ("TRA", "SEG", "DET")}
    assert all(0 <= v <= 1 for v in scores.values()) and row["ctc_metrics"]["Valid"] == 1
    assert row["domain"] == target and row["test_frames"] == len(data["domains"][target]["test_frames"])
    row["admission"] = "EXPLORATORY_ONLY"
    native.atomic_json(folder / "domains" / target / "result.json", row)
    result = dict(admission="EXPLORATORY_ONLY", protocol_id=proto, model=MODEL, arm=arm,
                  domain=target, train_domains=group["train_domains"], seed=0,
                  head=head, manifest_sha256=digest, scores=scores, frames=row["test_frames"],
                  OP_CTB=(scores["TRA"] + scores["SEG"]) / 2)
    native.atomic_json(OUT / arm / (target + ".json"), result)
    print("COMPLETE", arm, target, scores, flush=True)


if __name__ == "__main__":
    main()
