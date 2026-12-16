#!/usr/bin/env python3
"""Fit a shared frozen-backbone HoVerNet probe and score official LIVECell masks."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
os.environ["DINOV3_CODE_ROOT"] = str(ROOT)
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), "/mnt/huawei_deepcad/benchmark_model"]

import numpy as np
import torch
from pycocotools import mask as coco_mask

from dinov3.eval.bio_segmentation.datasets.livecell import get_livecell_paths
from dinov3.eval.bio_segmentation.instance_seg import train as trainer
from dinov3.eval.bio_segmentation.instance_seg.model import DINOHoVerNet
from run_biodino_official_instance_metrics import coco_eval_metrics, softmax_foreground

ANNOTATION_SHA256 = {
    "train": "6788902479bc0ffd2838fb7160a778078f464ea6034ed76bb5a0e40263cb9e78",
    "val": "eb72a68f5065d9ade1805b496eecdcd14ca275e5f1bc6aae7e07279bddadfdc7",
    "test": "9eb5805ca031cebcd70bab4a4aa0c89d98646c206d333803a8d5b10ea7fe9960",
}
ARCH_LAST = {"vit_small": 11, "vit_base": 11, "vit_large": 23, "vit_huge2": 31, "vit_7b": 39}


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as handle:
        json.dump(obj, handle)
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data", default="/mnt/huawei_deepcad/benchmark/segmentation/LIVECell")
    parser.add_argument("--output", type=Path, required=True)
    params = parser.parse_args()
    out = params.output / params.model / f"seed{params.seed}"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "component_result.json").is_file():
        return
    torch.set_num_threads(2)
    if not torch.cuda.is_available():
        raise RuntimeError("LIVECell instance probe requires CUDA")

    spec = next(m for m in json.loads(params.models.read_text()) if m["model"] == params.model)
    for split, expected in ANNOTATION_SHA256.items():
        path, _ = get_livecell_paths(params.data, split)
        with open(path, "rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != expected:
                raise ValueError(f"LIVECell {split} annotations do not match the official release")
    test_json = Path(get_livecell_paths(params.data, "test")[0])

    original_builder = trainer.build_dino_hovernet
    def build(**kwargs):
        if spec["kind"] == "biodino":
            from omegaconf import OmegaConf
            kwargs["layers"] = [ARCH_LAST[OmegaConf.load(spec["train_config"]).student.arch]]
            model = original_builder(**kwargs)
        else:
            from run_fm_companion_rules import FMSpatialBackbone
            from run_new_fm_v4_detection_20261016 import NewSpatialBackbone, MODELS
            from run_unified_paper_ctc import new_spatial_backbone_class

            cls = new_spatial_backbone_class(NewSpatialBackbone) if params.model in MODELS else FMSpatialBackbone
            backbone = cls(params.model)
            model = DINOHoVerNet(backbone, layers=[0], freeze_backbone=True, num_types=0,
                                 feature_size=32, embed_proj=384).cuda()
            model._extract = lambda images: [backbone.get_intermediate_layers(images, n=1, reshape=True)[0].clone()]
        if any(p.requires_grad for p in model.backbone.parameters()):
            raise RuntimeError("Expected frozen backbone")
        return model

    full_metrics = {}

    @torch.inference_mode()
    def evaluate(model, dataset, device, num_types, crop_size, stride, patch_size,
                 max_images=None, tta=False, fg_thresh=0.5, energy_thresh=0.4):
        if max_images is not None or len(dataset) != 1564:
            raise RuntimeError("Expected the complete official LIVECell test split")
        model.eval()
        predictions = []
        for idx, image_id in enumerate(dataset._img_ids):
            image, _, _ = dataset[idx]
            logits = trainer.sliding_window_predict(
                model, image.to(device), crop_size=crop_size, stride=stride,
                patch_size=patch_size, num_types=num_types, tta=tta,
            )
            instances, _ = trainer.postprocess(
                logits["np"], logits["hv"], logits["tp"],
                fg_thresh=fg_thresh, energy_thresh=energy_thresh,
            )
            confidence = softmax_foreground(logits["np"])
            for instance_id in np.unique(instances):
                if instance_id == 0:
                    continue
                mask = instances == instance_id
                rle = coco_mask.encode(np.asfortranarray(mask, dtype=np.uint8))
                rle["counts"] = rle["counts"].decode("ascii")
                predictions.append(dict(image_id=int(image_id), category_id=1, segmentation=rle,
                                        score=float(confidence[mask].mean())))
            if (idx + 1) % 100 == 0:
                print(f"Official test {idx + 1}/{len(dataset)}", flush=True)
        pred_path = out / "coco_predictions.json"
        write_json(pred_path, predictions)
        full_metrics.update(coco_eval_metrics(test_json, pred_path, out / "cocoeval", None))
        return {key: value for key, value in full_metrics.items() if isinstance(value, float)}

    trainer.build_dino_hovernet = build
    trainer.evaluate = evaluate
    args = trainer.parse_args([
        "--dataset", "livecell", "--data-root", params.data, "--checkpoint", spec["checkpoint"],
        "--train-config", spec.get("train_config", "not_applicable"), "--output-dir", str(out),
        "--layers", "0", "--freeze-backbone", "--epochs", "20", "--batch-size", "8",
        "--seed", str(params.seed), "--num-workers", "2", "--selection-mode", "final_epoch",
        "--amp-dtype", "bf16",
    ])
    invocation = dict(model=spec, protocol="livecell-official-coco-frozen-hovernet-e20-v1",
                      recipe=vars(args), seed=params.seed, annotation_sha256=ANNOTATION_SHA256)
    write_json(out / "invocation.json", invocation)
    result = trainer.run(args)
    if "test" not in result:
        raise RuntimeError("Official test did not produce metrics; inspect the job log")
    write_json(out / "component_result.json", {**invocation, "test": full_metrics})


if __name__ == "__main__":
    main()
