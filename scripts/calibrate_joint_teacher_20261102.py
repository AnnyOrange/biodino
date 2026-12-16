#!/usr/bin/env python3
"""Extract independent paired-view shards, then fit the frozen joint SSL target.

Examples (each extractor has its own CUDA_VISIBLE_DEVICES; no DDP):
  python scripts/calibrate_joint_teacher_20261102.py extract --config CFG \
      --manifest TEACHERS --output RUN/calibration --rank 0 --world-size 8
  python scripts/calibrate_joint_teacher_20261102.py fit --config CFG \
      --manifest TEACHERS --output RUN/calibration --world-size 8 --threads 32

The fixed protocol uses 2048 training + 256 held-out images per rank, one
17408-dimensional concatenation, a global top-4096 covariance eigenspace,
variance_rtol=1e-5, and 2048 CorrCA outputs.  The truncation is finite-sample
regularization, not lossless preservation of the original teacher bank.
Held-out scores are reported, never used to silently change these parameters.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import logging
import os
from pathlib import Path
import random
import sys
import threading
import time
import traceback
from typing import Any

import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from dinov3.train.joint_teacher_distill import (  # noqa: E402 - standalone script bootstrap
    FrozenJointTarget,
    JointTeacherStats,
    OrthogonalAlignmentStats,
)

LOGGER = logging.getLogger("joint_calibration")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def atomic_save(path: Path, value: Any) -> None:
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


class Progress:
    """A real heartbeat continues during a long blocking LAPACK eigensolve."""

    def __init__(self, path: Path, details: dict[str, Any]):
        self.path = path
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.value = dict(details, pid=os.getpid(), status="RUNNING", stage="starting", started_at=time.time())
        self.thread = threading.Thread(target=self._run, daemon=True)

    def __enter__(self):
        self.update()
        self.thread.start()
        return self

    def update(self, stage: str | None = None, **values: Any) -> None:
        with self.lock:
            if stage is not None:
                self.value["stage"] = stage
                self.value["stage_started_at"] = time.time()
                LOGGER.info("stage=%s %s", stage, values)
            self.value.update(values)
            self.value["heartbeat_at"] = time.time()
            atomic_json(self.path, self.value)

    def _run(self):
        while not self.stop.wait(30):
            self.update()

    def __exit__(self, exc_type, exc, tb):
        self.stop.set()
        self.thread.join(timeout=2)
        self.update(status="COMPLETE" if exc is None else "FAILED", finished_at=time.time(),
                    error=None if exc is None else "".join(traceback.format_exception(exc_type, exc, tb)))


@contextmanager
def isolated_cpu_rng(seed: int):
    python_state = random.getstate()
    try:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            random.seed(seed)
            yield
    finally:
        random.setstate(python_state)


class CalibrationViews:
    """One geometry/flip, two independent intensity interventions; no labels."""

    def __init__(self, cfg: Any, seed: int):
        from dinov3.data.augmentations import BioSafeIntensityJitter
        self.seed, self.index = int(seed), 0
        self.mean = torch.tensor(list(cfg.crops.rgb_mean), dtype=torch.float32)[:, None, None]
        self.std = torch.tensor(list(cfg.crops.rgb_std), dtype=torch.float32)[:, None, None]
        self.scale = tuple(float(v) for v in cfg.crops.global_crops_scale)
        self.ratio = (0.75, 4 / 3)
        self.jitter = BioSafeIntensityJitter(brightness=0.20, contrast=0.25, gamma=(0.85, 1.20),
                                             offset=0.03, p=0.8)

    def __call__(self, image: torch.Tensor) -> dict[str, Any]:
        from torchvision.transforms import InterpolationMode, RandomResizedCrop
        from torchvision.transforms import functional as tf
        if not isinstance(image, torch.Tensor):
            image = tf.to_tensor(image)
        if image.ndim != 3 or image.shape[0] != 3:
            raise ValueError("joint-teacher calibration requires the configured three-channel training input")
        if not image.is_floating_point():
            image = image.float() / 255
        else:
            image = image.float()
        seed = self.seed + self.index
        self.index += 1
        with isolated_cpu_rng(seed):
            top, left, height, width = RandomResizedCrop.get_params(image, self.scale, self.ratio)
            crop = tf.resized_crop(image, top, left, height, width, [256, 256],
                                   interpolation=InterpolationMode.BICUBIC, antialias=True).clamp(0, 1)
            flip = bool(torch.rand(()) < 0.5)
            if flip:
                crop = tf.hflip(crop)
            first = (self.jitter(crop.clone()) - self.mean) / self.std
            second = (self.jitter(crop.clone()) - self.mean) / self.std
        return {"first": first, "second": second, "augmentation_seed": seed,
                "geometry": [top, left, height, width, int(flip)]}


def identity_partition(url: str, key: str, *, seed: int, world_size: int,
                       holdout_fraction: float) -> tuple[str, int, str]:
    if not url or not key:
        raise ValueError("dataset must expose __url__ and __key__ for split/duplicate auditing")
    identity = hashlib.sha256((url + "\0" + key).encode()).hexdigest()
    partition = hashlib.sha256((str(seed) + ":" + identity).encode()).digest()
    owner = int.from_bytes(partition[:8], "big") % world_size
    uniform = int.from_bytes(partition[8:16], "big") / 2**64
    return identity, owner, "holdout" if uniform < holdout_fraction else "train"


def configuration(args):
    from omegaconf import OmegaConf
    from dinov3.configs import get_default_config
    return OmegaConf.merge(get_default_config(), OmegaConf.load(args.config))


def extract(args) -> None:
    from dinov3.data import make_dataset
    from dinov3.train.joint_teacher_models import FrozenJointTeacher, JointTeacherPool
    cfg = configuration(args)
    output = Path(args.output)
    destination = output / f"rank_{args.rank:03d}.pth"
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite completed extraction: {destination}")
    if not 0 <= args.rank < args.world_size:
        raise ValueError("rank must be in [0, world_size)")
    if not torch.cuda.is_available():
        raise RuntimeError("extract requires its explicitly assigned CUDA device")
    stream_seed = args.seed + 100003 * args.rank
    torch.manual_seed(stream_seed)
    random.seed(stream_seed)
    dataset = make_dataset(
        dataset_str=str(cfg.train.dataset_path), transform=CalibrationViews(cfg, stream_seed + 10000000),
        target_transform=lambda _: (), target_channels=int(cfg.student.in_chans),
        wds_shuffle_buffer=int(cfg.train.get("wds_shuffle_buffer", 1000)),
        wds_resample_seed=stream_seed, wds_deterministic_resampling=True,
    )
    base = {"rank": args.rank, "world_size": args.world_size, "seed": args.seed,
            "stream_seed": stream_seed, "config_sha256": sha256_file(Path(args.config)),
            "manifest_sha256": sha256_file(Path(args.manifest)),
            "dataset_path": str(cfg.train.dataset_path), "samples": args.samples, "holdout": args.holdout}
    with Progress(output / f"extract_rank_{args.rank:03d}.status.json", base) as progress:
        progress.update("loading_frozen_teachers")
        pool = JointTeacherPool.from_manifest(args.manifest, cfg=cfg, device="cuda",
                                             student_mean=cfg.crops.rgb_mean, student_std=cfg.crops.rgb_std,
                                             chunk_size=args.batch_size)
        manifest = json.loads(Path(args.manifest).read_text())
        reference_spec = manifest.get("alignment_reference")
        if reference_spec is None:
            raise ValueError("manifest must pin alignment_reference separately from the teacher bank")
        if any("historical" in name or "lw5" in name for name in pool.names):
            raise ValueError("lw5 is initialization/baseline, not a teacher in the joint covariance")
        initial_student = FrozenJointTeacher(
            reference_spec, student_mean=cfg.crops.rgb_mean, student_std=cfg.crops.rgb_std, device="cuda")
        reference_signature = initial_student.signature
        if reference_signature["name"] != "initial_student_coordinate_alignment_only" or initial_student.output_dim != 2048 or reference_signature["img_size"] != 256:
            raise ValueError("alignment reference must be initial student, native 256 crop, CLS+patch mean=2048")
        for key, configured in (("mean", cfg.crops.rgb_mean), ("std", cfg.crops.rgb_std)):
            if not torch.allclose(torch.tensor(reference_signature[key]), torch.tensor(list(configured)), atol=1e-7, rtol=0):
                raise ValueError("alignment reference preprocessing differs from actual initial student")
        blocks = {name: {"first": torch.empty(n, pool.output_dim),
                         "second": torch.empty(n, pool.output_dim),
                         "student_first": torch.empty(n, initial_student.output_dim),
                         "student_second": torch.empty(n, initial_student.output_dim), "records": []}
                  for name, n in (("train", args.samples), ("holdout", args.holdout))}
        limits = {"train": args.samples, "holdout": args.holdout}
        counts = {"train": 0, "holdout": 0}
        seen: set[str] = set()
        pending: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
        pending_counts = {"train": 0, "holdout": 0}
        total_candidates = 0

        def flush():
            if not pending:
                return
            images1 = torch.stack([entry[1]["first"] for entry in pending]).cuda()
            images2 = torch.stack([entry[1]["second"] for entry in pending]).cuda()
            f1, f2 = pool.forward_pair(images1, images2)
            f1, f2 = f1.detach().float().cpu(), f2.detach().float().cpu()
            student1 = initial_student(images1).detach().float().cpu()
            student2 = initial_student(images2).detach().float().cpu()
            if f1.shape != (len(pending), pool.output_dim) or f2.shape != f1.shape:
                raise ValueError("teacher feature bank has inconsistent shape")
            if not torch.isfinite(f1).all() or not torch.isfinite(f2).all():
                raise ValueError("non-finite extracted features")
            if not torch.isfinite(student1).all() or not torch.isfinite(student2).all():
                raise ValueError("non-finite initial-student alignment readout")
            for index, (split, _, record) in enumerate(pending):
                position = counts[split]
                blocks[split]["first"][position].copy_(f1[index])
                blocks[split]["second"][position].copy_(f2[index])
                blocks[split]["student_first"][position].copy_(student1[index])
                blocks[split]["student_second"][position].copy_(student2[index])
                blocks[split]["records"].append(record)
                counts[split] += 1
            pending.clear()
            pending_counts.update(train=0, holdout=0)
            progress.update("extracting", counts=dict(counts), candidates=total_candidates)

        progress.update("extracting", output_dim=pool.output_dim, counts=dict(counts))
        max_candidates = args.max_candidates or (args.samples + args.holdout) * args.world_size * 50
        for item in dataset:
            total_candidates += 1
            if total_candidates > max_candidates:
                raise RuntimeError(f"identity-partition stream exhausted candidate budget; counts={counts}")
            sample = item[0] if isinstance(item, (tuple, list)) else item
            url, key = str(sample.get("__url__", "")), str(sample.get("__key__", ""))
            identity, owner, split = identity_partition(
                url, key, seed=args.seed, world_size=args.world_size,
                holdout_fraction=args.holdout / (args.samples + args.holdout))
            if owner != args.rank or identity in seen or counts[split] + pending_counts[split] >= limits[split]:
                continue
            seen.add(identity)
            record = {"sample_id": identity, "key": key, "url": url,
                      "augmentation_seed": int(sample["augmentation_seed"]), "geometry": sample["geometry"],
                      "mixture_domain_name": str(sample.get("mixture_domain_name", ""))}
            pending.append((split, sample, record))
            pending_counts[split] += 1
            if len(pending) >= args.batch_size or all(counts[k] + pending_counts[k] == limits[k] for k in limits):
                flush()
            if counts == limits:
                break
        if counts != limits:
            raise RuntimeError(f"incomplete extraction: {counts} != {limits}")
        payload = dict(base, format_version=2, input_dim=pool.output_dim, output_dims=pool.output_dims,
                       teacher_signatures=pool.signatures, train=blocks["train"], holdout_data=blocks["holdout"],
                       alignment_reference_signature=reference_signature,
                       alignment_reference_role="initial student coordinates only; excluded from teacher concatenation/V/C",
                       partition="sha256(seed,sample_id):rank+train_holdout; identity only, no domain routing",
                       augmentation={"size": 256, "shared_geometry": True, "shared_flip": True,
                                     "independent_bio_safe_intensity": True,
                                     "global_crops_scale": list(cfg.crops.global_crops_scale),
                                     "mean": list(cfg.crops.rgb_mean), "std": list(cfg.crops.rgb_std)})
        progress.update("saving_shard", counts=dict(counts))
        atomic_save(destination, payload)
        progress.update("saved", shard=str(destination), shard_bytes=destination.stat().st_size)


def fit_subset(stats: JointTeacherStats, *, target_dim: int, max_whiten_rank: int,
               teacher_signatures: list, variance_rtol: float, min_correlation: float,
               provenance: dict, progress: Progress | None = None) -> dict:
    """Exact top-k global covariance eigenvectors, then the existing CorrCA fit.

    scipy's subset solver changes computation, not the top-k PCA objective.
    No per-teacher covariance is factored separately.  Unreturned eigenvalues
    are not available: reported covariance rank is explicitly a lower bound.
    """
    import numpy as np
    import scipy.linalg
    if not target_dim <= max_whiten_rank <= stats.feature_dim:
        raise ValueError("require target_dim <= max_whiten_rank <= joint input dimension")
    if progress:
        progress.update("forming_joint_covariances", paired_images=stats.count)
    mean, within, cross = stats.covariances()
    if progress:
        progress.update("joint_covariance_top_eigh", matrix_dim=stats.feature_dim, eigenvectors=max_whiten_rank)
    # Fortran ownership permits overwrite without mutating the statistics.
    matrix = np.array(within.numpy(), dtype=np.float64, order="F", copy=True)
    del within
    values, vectors = scipy.linalg.eigh(
        matrix, subset_by_index=[stats.feature_dim - max_whiten_rank, stats.feature_dim - 1],
        driver="evr", overwrite_a=True, check_finite=True,
    )
    del matrix
    values = torch.from_numpy(values.copy())
    vectors = torch.from_numpy(vectors.copy())
    cutoff = max(1e-12, float(values[-1]) * variance_rtol)
    keep = values > cutoff
    rank = int(keep.sum())
    if rank < target_dim:
        raise ValueError(f"insufficient covariance rank after locked truncation: {rank} < {target_dim}")
    whitening = vectors[:, keep] / values[keep].sqrt().unsqueeze(0)
    del vectors
    if progress:
        progress.update("forming_whitened_cross_covariance", retained_rank=rank, cutoff=cutoff)
    reduced = whitening.T @ cross @ whitening
    del cross
    reduced = (reduced + reduced.T) / 2
    # Reuse the tested solver on V=I, C=the exact reduced cross covariance.
    compressed = JointTeacherStats(rank)
    compressed.count = stats.count
    compressed.within_scatter = torch.eye(rank, dtype=torch.float64) * (2 * stats.count)
    compressed.cross_scatter = reduced * (2 * stats.count)
    del reduced
    if progress:
        progress.update("reduced_corrca_eigh", matrix_dim=rank, target_dim=target_dim)
    artifact = compressed.fit(target_dim, teacher_signatures, variance_rtol=0,
                              min_correlation=min_correlation, provenance=provenance)
    projection = whitening @ artifact["projection"]
    del whitening, compressed
    pivots = projection.abs().argmax(0)
    projection *= torch.sign(projection[pivots, torch.arange(target_dim)]).unsqueeze(0)
    artifact.update(input_dim=stats.feature_dim, mean=mean, projection=projection.contiguous())
    diagnostics = artifact["diagnostics"]
    diagnostics["reduced_whitening_max_error"] = diagnostics.pop("whitening_max_error")
    diagnostics.update({
        "covariance_rank": rank, "covariance_rank_is_lower_bound": bool(keep[0]) and max_whiten_rank < stats.feature_dim,
        "whitening_rank": rank, "max_whiten_rank": max_whiten_rank,
        "variance_cutoff": cutoff, "variance_rtol": variance_rtol,
        "retained_variance_min": float(values[keep].min()), "retained_variance_max": float(values.max()),
        "top_joint_covariance_eigenvalues": values.flip(0).tolist(),
        "covariance_solver": "scipy.linalg.eigh evr subset_by_index; exact top global eigenspace",
        "regularization": "one joint covariance PCA truncation; preserves cross-teacher covariance blocks",
    })
    return artifact


def feature_batches(shards: list[dict], split: str, batch_size: int):
    key = "train" if split == "train" else "holdout_data"
    for shard in shards:
        block = shard[key]
        for begin in range(0, len(block["first"]), batch_size):
            yield block["first"][begin:begin + batch_size], block["second"][begin:begin + batch_size]


@torch.no_grad()
def target_diagnostics(shards: list[dict], split: str, target: FrozenJointTarget, batch_size: int) -> dict:
    n = 0
    dim = target.target_dim
    sums = [torch.zeros(dim, dtype=torch.float64) for _ in range(5)]
    cosine_sum = 0.0
    # Correlation uses raw projected coordinates, before per-image L2 normalization.
    for first, second in feature_batches(shards, split, batch_size):
        raw1 = (first.float() - target.mean) @ target.projection
        raw2 = (second.float() - target.mean) @ target.projection
        if not torch.isfinite(raw1).all() or not torch.isfinite(raw2).all():
            raise ValueError("non-finite projected diagnostics")
        if (raw1.norm(dim=-1) <= 1e-12).any() or (raw2.norm(dim=-1) <= 1e-12).any():
            raise ValueError("zero projected diagnostic target")
        cosine_sum += float((F.normalize(raw1, dim=-1) * F.normalize(raw2, dim=-1)).sum())
        a, b = raw1.double(), raw2.double()
        for total, contribution in zip(sums, (a.sum(0), b.sum(0), a.square().sum(0),
                                             b.square().sum(0), (a * b).sum(0))):
            total += contribution
        n += len(a)
    if n < 2:
        raise ValueError("at least two diagnostic pairs are required")
    ma, mb, aa, bb, ab = [value / n for value in sums]
    va, vb = (aa - ma.square()).clamp_min(0), (bb - mb.square()).clamp_min(0)
    denominator = (va * vb).sqrt()
    valid = denominator > 1e-12
    correlation = torch.zeros(dim, dtype=torch.float64)
    correlation[valid] = (ab - ma * mb)[valid] / denominator[valid]
    if not valid.all():
        raise ValueError(f"{split}: projected coordinate variance collapsed in {int((~valid).sum())} dimensions")
    return {"paired_images": n, "pair_target_cosine": cosine_sum / n,
            "coordinate_correlation_mean": float(correlation.mean()),
            "coordinate_correlation_min": float(correlation.min()),
            "coordinate_correlation_median": float(correlation.median()),
            "coordinate_correlations": correlation.tolist()}


def fit(args) -> None:
    from threadpoolctl import threadpool_limits
    output = Path(args.output)
    artifact_path = output / "joint_target.pth"
    if artifact_path.exists():
        raise FileExistsError(f"refusing to overwrite frozen artifact: {artifact_path}")
    expected_config = sha256_file(Path(args.config))
    expected_manifest = sha256_file(Path(args.manifest))
    provenance = {"config_sha256": expected_config, "manifest_sha256": expected_manifest,
                  "calibration_seed": args.seed, "calibration_source": "training stream only; no downstream labels",
                  "locked_parameters": {"target_dim": args.target_dim, "max_whiten_rank": args.max_whiten_rank,
                                        "variance_rtol": args.variance_rtol, "min_correlation": args.min_correlation}}
    with Progress(output / "fit.status.json", provenance) as progress, threadpool_limits(limits=args.threads):
        progress.update("validating_shards")
        shards, all_ids, reference = [], set(), None
        for rank in range(args.world_size):
            path = output / f"rank_{rank:03d}.pth"
            shard = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            for key, expected in (("format_version", 2), ("rank", rank), ("world_size", args.world_size), ("seed", args.seed),
                                  ("config_sha256", expected_config), ("manifest_sha256", expected_manifest),
                                  ("samples", args.samples), ("holdout", args.holdout)):
                if shard.get(key) != expected:
                    raise ValueError(f"{path}: {key} differs from locked extraction/fit configuration")
            if reference is None:
                reference = shard
            for key in ("teacher_signatures", "output_dims", "input_dim", "dataset_path", "augmentation",
                        "alignment_reference_signature", "alignment_reference_role"):
                if shard[key] != reference[key]:
                    raise ValueError(f"{path}: {key} differs across extraction shards")
            for split, expected_rows in (("train", args.samples), ("holdout_data", args.holdout)):
                block = shard[split]
                if len(block["records"]) != expected_rows:
                    raise ValueError(f"{path}: incomplete {split} identity list")
                for view in ("first", "second"):
                    feature = block[view]
                    if feature.shape != (expected_rows, shard["input_dim"]) or feature.dtype != torch.float32:
                        raise ValueError(f"{path}: invalid {split}/{view} feature schema")
                    if not torch.isfinite(feature).all():
                        raise ValueError(f"{path}: non-finite {split}/{view}")
                    student_feature = block["student_" + view]
                    if student_feature.shape != (expected_rows, args.target_dim) or student_feature.dtype != torch.float32:
                        raise ValueError(f"{path}: invalid initial-student {split}/{view} alignment readout")
                    if not torch.isfinite(student_feature).all():
                        raise ValueError(f"{path}: non-finite initial-student {split}/{view}")
                for record in block["records"]:
                    identity, owner, assigned = identity_partition(
                        record["url"], record["key"], seed=args.seed, world_size=args.world_size,
                        holdout_fraction=args.holdout / (args.samples + args.holdout))
                    if identity != record["sample_id"] or owner != rank or assigned != ("train" if split == "train" else "holdout"):
                        raise ValueError("sample identity/split provenance mismatch")
                    if identity in all_ids:
                        raise ValueError("duplicate identity across calibration train/holdout/rank blocks")
                    all_ids.add(identity)
            shards.append(shard)
        if reference is None or reference["alignment_reference_signature"]["output_dim"] != args.target_dim:
            raise ValueError("initial-student alignment readout must have exactly target_dim coordinates")
        if any("historical" in sig["name"] or "lw5" in sig["name"] for sig in reference["teacher_signatures"]):
            raise ValueError("lw5 baseline cannot enter joint covariance or teacher signatures")
        provenance.update(train_images=args.samples * args.world_size, holdout_images=args.holdout * args.world_size,
                          extraction_shards=[str(output / f"rank_{rank:03d}.pth") for rank in range(args.world_size)],
                          input_dim=reference["input_dim"], augmentation=reference["augmentation"],
                          identity_overlap=0, physical_duplicate_content_audit=False,
                          alignment_reference_signature=reference["alignment_reference_signature"],
                          alignment_reference_role=reference["alignment_reference_role"])
        stats = JointTeacherStats(reference["input_dim"])
        progress.update("accumulating_joint_statistics", input_dim=stats.feature_dim,
                        ram_note="dense float64 joint covariance; plan 40-80GiB free RAM plus LAPACK workspace")
        for first, second in feature_batches(shards, "train", args.fit_batch_size):
            stats.update(first, second)
            progress.update(paired_images=stats.count)
        artifact = fit_subset(stats, target_dim=args.target_dim, max_whiten_rank=args.max_whiten_rank,
                              teacher_signatures=reference["teacher_signatures"], variance_rtol=args.variance_rtol,
                              min_correlation=args.min_correlation, provenance=provenance, progress=progress)
        del stats
        progress.update("fitting_once_only_orthogonal_alignment")
        before = FrozenJointTarget(artifact)
        alignment = OrthogonalAlignmentStats(args.target_dim)
        for shard in shards:
            block = shard["train"]
            for begin in range(0, len(block["first"]), args.fit_batch_size):
                selected = slice(begin, begin + args.fit_batch_size)
                alignment.update(before(block["first"][selected]), block["student_first"][selected])
                alignment.update(before(block["second"][selected]), block["student_second"][selected])
        artifact = alignment.fit(artifact)
        after = FrozenJointTarget(artifact, expected_teacher_signatures=reference["teacher_signatures"],
                                  require_alignment=True)
        progress.update("measuring_train_and_heldout_targets")
        # Pre-rotation axes retain the meaning/order of selected CorrCA eigenmodes.
        train_scores = target_diagnostics(shards, "train", before, args.fit_batch_size)
        heldout_scores = target_diagnostics(shards, "holdout", before, args.fit_batch_size)
        artifact["diagnostics"]["train"] = train_scores
        artifact["diagnostics"]["heldout"] = heldout_scores
        artifact["diagnostics"]["generalization_gap"] = {
            key: train_scores[key] - heldout_scores[key]
            for key in ("pair_target_cosine", "coordinate_correlation_mean")}
        artifact["diagnostics"]["heldout_used_for_parameter_selection"] = False
        artifact["diagnostics"]["correlation_axes"] = "pre-orthogonal-alignment CorrCA coordinates"
        # Aligned target must be finite on heldout rows too; rotation preserves cosine.
        first_holdout = shards[0]["holdout_data"]["first"][:args.fit_batch_size]
        torch.testing.assert_close(after(first_holdout).norm(dim=-1), torch.ones(len(first_holdout)), atol=1e-5, rtol=1e-5)
        progress.update("saving_frozen_target", train_pair_cosine=train_scores["pair_target_cosine"],
                        heldout_pair_cosine=heldout_scores["pair_target_cosine"],
                        generalization_gap=artifact["diagnostics"]["generalization_gap"])
        atomic_save(artifact_path, artifact)
        atomic_json(output / "diagnostics.json", dict(provenance=provenance, diagnostics=artifact["diagnostics"],
                                                       artifact=str(artifact_path), artifact_sha256=sha256_file(artifact_path)))
        progress.update("saved", artifact=str(artifact_path))


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    result.add_argument("mode", choices=("extract", "fit"))
    result.add_argument("--config", type=Path, required=True)
    result.add_argument("--manifest", type=Path, required=True)
    result.add_argument("--output", type=Path, required=True)
    result.add_argument("--rank", type=int, default=0)
    result.add_argument("--world-size", type=int, default=8)
    result.add_argument("--samples", type=int, default=2048)
    result.add_argument("--holdout", type=int, default=256)
    result.add_argument("--batch-size", type=int, default=2)
    result.add_argument("--fit-batch-size", type=int, default=1024)
    result.add_argument("--seed", type=int, default=20261102)
    result.add_argument("--threads", type=int, default=32)
    result.add_argument("--max-candidates", type=int, default=0)
    result.add_argument("--target-dim", type=int, default=2048)
    result.add_argument("--max-whiten-rank", type=int, default=4096)
    result.add_argument("--variance-rtol", type=float, default=1e-5)
    result.add_argument("--min-correlation", type=float, default=0.0)
    return result


def main() -> None:
    args = parser().parse_args()
    if min(args.world_size, args.samples, args.holdout, args.batch_size, args.fit_batch_size, args.threads) < 1:
        raise ValueError("sample/batch/world/thread counts must be positive")
    if not 0 <= args.variance_rtol < 1 or not 0 <= args.min_correlation < 1:
        raise ValueError("invalid spectral thresholds")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(
                            args.output / (f"extract_rank_{args.rank:03d}.log" if args.mode == "extract" else "fit.log"))])
    if args.mode == "extract":
        extract(args)
    else:
        fit(args)


if __name__ == "__main__":
    main()
