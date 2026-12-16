"""Frozen joint-teacher CorrCA targets for the *actual* student readout.

The offline fit uses paired augmentations of the same training images, in the
same teacher/feature order.  With a common pooled mean, V is the mean within-view
covariance and C the symmetrized cross-view covariance.  We truncate V before
whitening and solve the symmetric reduced eigenproblem.  A teacher-private
direction can survive if it is reproducible across augmentations; teachers are
not required to agree with one another.  Reproducibility is not semantic utility.

There is no fitted decoder at training time.  An optional, once-fitted square
orthogonal rotation aligns target coordinates with the initial student without
changing target distances.  The loss acts directly on normalized
concat(final CLS, mean(final patch tokens)).  The output dimension must match;
insufficient covariance/correlation rank is an error, never zero padding.

All calibration statistics are CPU float64 and can be merged across shards.
The dense statistics cost O(D**2) memory, but whitening is rectangular and no
full covariance inverse is formed.  Calibration and its image provenance must
be kept separate from downstream validation/test data by the caller.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn


ARTIFACT_VERSION = 1
READOUT_PROTOCOL = "final_cls_patch_mean_concat_l2"


def _matrix(value: Tensor, dim: int, name: str) -> Tensor:
    if value.ndim != 2 or value.shape[1] != dim:
        raise ValueError(f"{name} must be [N,{dim}], got {tuple(value.shape)}")
    value = value.detach().to(device="cpu", dtype=torch.float64)
    if not torch.isfinite(value).all():
        raise ValueError(f"{name} contains non-finite values")
    return value


def _signatures(value: Sequence[Any]) -> list[Any]:
    # JSON primitives make the artifact safe for torch.load(weights_only=True)
    # and preserve ordered teacher identity/preprocessing provenance.
    result = json.loads(json.dumps(list(value), allow_nan=False))
    if not result:
        raise ValueError("teacher_signatures must identify the ordered teachers")
    return result


class JointTeacherStats:
    """Mergeable centered sufficient statistics for two paired views.

    ``within_scatter`` and ``cross_scatter`` store sums for both view orders,
    centered around each view's running mean.  Chan's merge formula avoids the
    cancellation of raw second moments when features have a large offset.
    ``covariances`` then uses one common mean for the final CorrCA coordinates.
    """

    def __init__(self, feature_dim: int):
        if int(feature_dim) != feature_dim or feature_dim < 1:
            raise ValueError("feature_dim must be a positive integer")
        self.feature_dim = int(feature_dim)
        self.count = 0
        self.mean1 = torch.zeros(self.feature_dim, dtype=torch.float64)
        self.mean2 = torch.zeros_like(self.mean1)
        self.within_scatter = torch.zeros(self.feature_dim, self.feature_dim, dtype=torch.float64)
        self.cross_scatter = torch.zeros_like(self.within_scatter)

    @torch.no_grad()
    def update(self, view1: Tensor, view2: Tensor) -> None:
        x = _matrix(view1, self.feature_dim, "view1")
        y = _matrix(view2, self.feature_dim, "view2")
        if x.shape != y.shape:
            raise ValueError("paired views must have identical shapes and sample order")
        if not len(x):
            return
        n = len(x)
        mx, my = x.mean(0), y.mean(0)
        x, y = x - mx, y - my
        within = x.T @ x + y.T @ y
        xy = x.T @ y
        self._merge(n, mx, my, within, xy + xy.T)

    def _merge(self, n: int, mx: Tensor, my: Tensor, within: Tensor, cross: Tensor) -> None:
        if not n:
            return
        total = self.count + n
        dx, dy = mx - self.mean1, my - self.mean2
        correction = self.count * n / total
        self.within_scatter.add_(within)
        self.cross_scatter.add_(cross)
        if correction:
            self.within_scatter.add_(torch.outer(dx, dx) + torch.outer(dy, dy), alpha=correction)
            self.cross_scatter.add_(torch.outer(dx, dy) + torch.outer(dy, dx), alpha=correction)
        self.mean1.add_(dx, alpha=n / total)
        self.mean2.add_(dy, alpha=n / total)
        self.count = total

    @torch.no_grad()
    def merge(self, other: JointTeacherStats) -> None:
        if other is self or other.feature_dim != self.feature_dim:
            raise ValueError("merge requires a distinct object with the same feature dimension")
        self._merge(other.count, other.mean1, other.mean2, other.within_scatter, other.cross_scatter)

    def covariances(self) -> tuple[Tensor, Tensor, Tensor]:
        if self.count < 2:
            raise ValueError("at least two paired calibration images are required")
        mean = (self.mean1 + self.mean2) * 0.5
        shift = torch.outer(self.mean1 - self.mean2, self.mean1 - self.mean2) * 0.25
        within = self.within_scatter / (2 * self.count) + shift
        cross = self.cross_scatter / (2 * self.count) - shift
        return mean, (within + within.T) * 0.5, (cross + cross.T) * 0.5

    def state_dict(self) -> dict[str, Any]:
        return {
            "format_version": ARTIFACT_VERSION,
            "feature_dim": self.feature_dim,
            "count": self.count,
            "mean1": self.mean1.clone(),
            "mean2": self.mean2.clone(),
            "within_scatter": self.within_scatter.clone(),
            "cross_scatter": self.cross_scatter.clone(),
        }

    @classmethod
    def from_state_dict(cls, state: Mapping[str, Any]) -> JointTeacherStats:
        if state.get("format_version") != ARTIFACT_VERSION:
            raise ValueError("unsupported joint-teacher statistics version")
        result = cls(int(state["feature_dim"]))
        result.count = int(state["count"])
        if result.count < 0:
            raise ValueError("negative calibration count")
        for name in ("mean1", "mean2", "within_scatter", "cross_scatter"):
            value = state[name].detach().to(device="cpu", dtype=torch.float64)
            if value.shape != getattr(result, name).shape or not torch.isfinite(value).all():
                raise ValueError(f"invalid saved statistic: {name}")
            setattr(result, name, value.clone())
        return result

    @torch.no_grad()
    def fit(
        self,
        target_dim: int,
        teacher_signatures: Sequence[Any],
        *,
        variance_rtol: float = 1e-7,
        variance_atol: float = 1e-12,
        min_correlation: float = 0.0,
        max_whiten_rank: int | None = None,
        provenance: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Return a frozen-basis artifact; generalized eigenvalues are correlations.

        ``max_whiten_rank`` optionally truncates the variance eigenspace further.
        This trades compute for losing directions *before* CorrCA and is recorded.
        The defaults retain every numerically nondegenerate variance direction.
        Positive correlation alone does not establish out-of-sample stability.
        """
        target_dim = int(target_dim)
        if target_dim < 1 or target_dim > self.feature_dim:
            raise ValueError("target_dim must be in [1, feature_dim]")
        if not (0 <= variance_rtol < 1) or variance_atol < 0 or not (0 <= min_correlation < 1):
            raise ValueError("invalid variance cutoff or minimum correlation")
        if max_whiten_rank is not None and int(max_whiten_rank) < target_dim:
            raise ValueError("max_whiten_rank cannot be smaller than target_dim")
        signatures = _signatures(teacher_signatures)
        mean, within, cross = self.covariances()
        variance, vectors = torch.linalg.eigh(within)
        cutoff = max(variance_atol, float(variance[-1]) * variance_rtol)
        keep = torch.nonzero(variance > cutoff).flatten()
        covariance_rank = len(keep)
        if max_whiten_rank is not None:
            keep = keep[-int(max_whiten_rank):]
        if len(keep) < target_dim:
            raise ValueError(
                f"insufficient covariance rank: {len(keep)} < target_dim={target_dim} "
                f"(numerical rank={covariance_rank}, cutoff={cutoff:.3g}); zero padding is forbidden"
            )
        whitening = vectors[:, keep] / variance[keep].sqrt().unsqueeze(0)
        reduced = whitening.T @ cross @ whitening
        reduced = (reduced + reduced.T) * 0.5
        correlations, directions = torch.linalg.eigh(reduced)
        order = torch.argsort(correlations, descending=True)
        correlations, directions = correlations[order], directions[:, order]
        if correlations.max() > 1 + 1e-5 or correlations.min() < -1 - 1e-5:
            raise ValueError("CorrCA spectrum outside [-1,1]; paired statistics are inconsistent")
        reliable_rank = int((correlations > min_correlation).sum())
        if reliable_rank < target_dim:
            raise ValueError(
                f"insufficient correlation rank: {reliable_rank} < target_dim={target_dim} "
                f"above min_correlation={min_correlation}; zero padding is forbidden"
            )
        projection = whitening @ directions[:, :target_dim]
        # Fix the otherwise arbitrary eigenvector sign for reproducible artifacts.
        pivots = projection.abs().argmax(dim=0)
        signs = torch.sign(projection[pivots, torch.arange(target_dim)])
        projection *= signs.unsqueeze(0)
        ident = torch.eye(target_dim, dtype=torch.float64)
        diagnostics = {
            "paired_images": self.count,
            "covariance_rank": covariance_rank,
            "whitening_rank": len(keep),
            "correlation_rank": reliable_rank,
            "variance_cutoff": cutoff,
            "variance_rtol": float(variance_rtol),
            "variance_atol": float(variance_atol),
            "min_correlation": float(min_correlation),
            "max_whiten_rank": max_whiten_rank,
            "retained_variance_min": float(variance[keep].min()),
            "retained_variance_max": float(variance[keep].max()),
            "selected_correlations": correlations[:target_dim].tolist(),
            "whitening_max_error": float((projection.T @ within @ projection - ident).abs().max()),
            "cross_diagonal_max_error": float(
                (projection.T @ cross @ projection - torch.diag(correlations[:target_dim])).abs().max()
            ),
        }
        return {
            "format_version": ARTIFACT_VERSION,
            "method": "joint_teacher_two_view_corrca",
            "readout_protocol": READOUT_PROTOCOL,
            "input_dim": self.feature_dim,
            "target_dim": target_dim,
            "mean": mean.clone(),
            "projection": projection.contiguous(),
            "alignment": ident,
            "alignment_fitted": False,
            "teacher_signatures": signatures,
            "diagnostics": diagnostics,
            "provenance": json.loads(json.dumps(dict(provenance or {}), allow_nan=False)),
        }


class OrthogonalAlignmentStats:
    """Once-only square Procrustes fit on normalized target/student readouts."""

    def __init__(self, target_dim: int):
        if target_dim < 1:
            raise ValueError("target_dim must be positive")
        self.target_dim = int(target_dim)
        self.count = 0
        self.cross = torch.zeros(self.target_dim, self.target_dim, dtype=torch.float64)

    @torch.no_grad()
    def update(self, targets: Tensor, student_readout: Tensor) -> None:
        target = _matrix(targets, self.target_dim, "alignment targets")
        student = _matrix(student_readout, self.target_dim, "alignment student")
        if target.shape != student.shape:
            raise ValueError("alignment requires matching target/student rows")
        if not len(target):
            return
        if (target.norm(dim=-1) <= 1e-12).any() or (student.norm(dim=-1) <= 1e-12).any():
            raise ValueError("zero readouts cannot calibrate an orthogonal alignment")
        self.cross.add_(F.normalize(target, dim=-1).T @ F.normalize(student, dim=-1))
        self.count += len(target)

    @torch.no_grad()
    def fit(self, artifact: Mapping[str, Any]) -> dict[str, Any]:
        if int(artifact["target_dim"]) != self.target_dim:
            raise ValueError("alignment dimension disagrees with basis")
        if artifact.get("alignment_fitted", False):
            raise ValueError("alignment is already frozen; refitting it is forbidden")
        if self.count < self.target_dim:
            raise ValueError("alignment requires at least target_dim calibration rows")
        u, singular, vh = torch.linalg.svd(self.cross, full_matrices=False)
        rotation = u @ vh
        result = copy.deepcopy(dict(artifact))
        result["alignment"] = rotation
        result["alignment_fitted"] = True
        result["diagnostics"]["alignment"] = {
            "paired_rows": self.count,
            "cross_rank": int((singular > singular.max() * 1e-10).sum()),
            "mean_cosine_before": float(torch.trace(self.cross) / self.count),
            "mean_cosine_after": float(singular.sum() / self.count),
            "orthogonality_max_error": float(
                (rotation.T @ rotation - torch.eye(self.target_dim, dtype=torch.float64)).abs().max()
            ),
        }
        return result


def fit_orthogonal_alignment(
    artifact: Mapping[str, Any], teacher_concat: Tensor, student_readout: Tensor
) -> dict[str, Any]:
    """Convenience one-batch fit; use OrthogonalAlignmentStats for streaming."""
    x = _matrix(teacher_concat, int(artifact["input_dim"]), "teacher_concat")
    targets = (x - artifact["mean"].double().cpu()) @ artifact["projection"].double().cpu()
    stats = OrthogonalAlignmentStats(int(artifact["target_dim"]))
    stats.update(targets, student_readout)
    return stats.fit(artifact)


def compose_student_readout(student_cls: Tensor, student_patches: Tensor) -> Tensor:
    """Concatenate final CLS and patch mean, without an auxiliary projection."""
    if student_cls.ndim < 2 or student_patches.ndim != student_cls.ndim + 1:
        raise ValueError("expected CLS [...,D] and patch tokens [...,P,D]")
    if student_cls.shape[:-1] != student_patches.shape[:-2] or student_cls.shape[-1] != student_patches.shape[-1]:
        raise ValueError("CLS and patch token batch/feature dimensions must match")
    if student_patches.shape[-2] == 0:
        raise ValueError("patch mean requires at least one patch")
    return torch.cat((student_cls.float(), student_patches.float().mean(dim=-2)), dim=-1)


class FrozenJointTarget(nn.Module):
    """Parameter-free frozen target, and direct cosine loss on the student.

    ``forward`` is useful before alignment during offline calibration.  Training
    callers should set ``require_alignment=True``.  ``expected_teacher_signatures``
    checks teacher order, checkpoint and preprocessing identities supplied by the
    caller; dimensions alone cannot detect a swapped teacher bank.
    """

    def __init__(
        self,
        artifact: Mapping[str, Any] | str | Path,
        *,
        expected_teacher_signatures: Sequence[Any] | None = None,
        require_alignment: bool = False,
    ):
        super().__init__()
        if isinstance(artifact, (str, Path)):
            artifact = torch.load(artifact, map_location="cpu", weights_only=True)
        if artifact.get("format_version") != ARTIFACT_VERSION or artifact.get("method") != "joint_teacher_two_view_corrca":
            raise ValueError("unsupported joint-teacher artifact")
        if artifact.get("readout_protocol") != READOUT_PROTOCOL:
            raise ValueError("artifact readout protocol does not match final CLS + patch mean")
        self.input_dim, self.target_dim = int(artifact["input_dim"]), int(artifact["target_dim"])
        self.teacher_signatures = _signatures(artifact["teacher_signatures"])
        if expected_teacher_signatures is not None and self.teacher_signatures != _signatures(expected_teacher_signatures):
            raise ValueError("teacher signatures/order do not match the frozen calibration artifact")
        self.alignment_fitted = bool(artifact.get("alignment_fitted", False))
        if require_alignment and not self.alignment_fitted:
            raise ValueError("the once-only orthogonal alignment has not been fitted")
        mean = torch.as_tensor(artifact["mean"], dtype=torch.float64, device="cpu")
        projection = torch.as_tensor(artifact["projection"], dtype=torch.float64, device="cpu")
        rotation = torch.as_tensor(artifact["alignment"], dtype=torch.float64, device="cpu")
        if mean.shape != (self.input_dim,) or projection.shape != (self.input_dim, self.target_dim):
            raise ValueError("invalid basis shape")
        if rotation.shape != (self.target_dim, self.target_dim):
            raise ValueError("alignment must be square; dimensional padding/compression is forbidden")
        if not all(torch.isfinite(t).all() for t in (mean, projection, rotation)):
            raise ValueError("non-finite frozen basis")
        identity = torch.eye(self.target_dim, dtype=torch.float64)
        if not torch.allclose(rotation.T @ rotation, identity, atol=1e-5, rtol=1e-5):
            raise ValueError("alignment is not orthogonal; free affine/ridge decoders are forbidden")
        self.register_buffer("mean", mean.float().clone())
        # Fold the fixed rotation once, avoiding a second 2048x2048 matmul per image.
        self.register_buffer("projection", (projection @ rotation).float().contiguous())
        self.diagnostics = copy.deepcopy(artifact["diagnostics"])

    @torch.no_grad()
    def forward(self, teacher_concat: Tensor) -> Tensor:
        if teacher_concat.ndim < 2 or teacher_concat.shape[-1] != self.input_dim:
            raise ValueError(f"teacher concat must have final dimension {self.input_dim}")
        with torch.autocast(device_type=teacher_concat.device.type, enabled=False):
            # Whitening can amplify cancellation error. Disabling autocast alone
            # does not disable the training loop's global TF32 matmul setting.
            cuda = teacher_concat.device.type == "cuda"
            previous_tf32 = torch.backends.cuda.matmul.allow_tf32 if cuda else None
            try:
                if cuda:
                    torch.backends.cuda.matmul.allow_tf32 = False
                target = (teacher_concat.detach().float() - self.mean) @ self.projection
            finally:
                if cuda:
                    torch.backends.cuda.matmul.allow_tf32 = previous_tf32
            if not torch.isfinite(target).all():
                raise ValueError("non-finite joint-teacher target")
            if (target.norm(dim=-1) <= 1e-12).any():
                raise ValueError("zero projected target; calibration/input compatibility must be checked")
            return F.normalize(target, dim=-1)

    def loss(
        self, student_cls: Tensor, student_patches: Tensor, teacher_concat: Tensor
    ) -> tuple[Tensor, dict[str, Tensor]]:
        with torch.autocast(device_type=student_cls.device.type, enabled=False):
            readout = compose_student_readout(student_cls, student_patches)
            if readout.shape[-1] != self.target_dim or readout.shape[:-1] != teacher_concat.shape[:-1]:
                raise ValueError("actual student readout must match target dimension and image/view order")
            if readout.numel() == 0:
                raise ValueError("joint-teacher loss requires a nonempty batch")
            if not torch.isfinite(readout).all():
                raise ValueError("non-finite student readout")
            target = self(teacher_concat)
            student = F.normalize(readout, dim=-1)
            cosine = (student * target).sum(dim=-1)
            loss = (1 - cosine).mean()
            metrics = {
                "joint_loss": loss.detach(),
                "joint_cosine": cosine.mean().detach(),
                "joint_mse": (student - target).square().mean().detach(),
                "joint_student_norm": readout.norm(dim=-1).mean().detach(),
                "joint_target_norm": target.norm(dim=-1).mean().detach(),
            }
            return loss, metrics
