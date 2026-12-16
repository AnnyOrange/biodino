"""Fixed, training-only CorrCA teacher target supervising the actual global readout."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
from torch import nn

from .joint_teacher_distill import FrozenJointTarget


class JointTeacherObjective(nn.Module):
    def __init__(self, cfg, student_dim: int):
        super().__init__()
        from .joint_teacher_models import JointTeacherPool

        opts = cfg.joint_teacher
        artifact = Path(str(opts.target_artifact))
        diagnostics = json.loads(artifact.with_name('diagnostics.json').read_text())
        with artifact.open('rb') as stream:
            actual_digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        if actual_digest != diagnostics['artifact_sha256']:
            raise ValueError('Frozen joint target differs from its calibration audit')
        self.pool = JointTeacherPool.from_manifest(
            str(opts.teacher_manifest), cfg=cfg,
            student_mean=list(cfg.crops.rgb_mean), student_std=list(cfg.crops.rgb_std),
            device="cuda", chunk_size=int(opts.teacher_chunk_size),
        )
        self.target = FrozenJointTarget(
            str(artifact), expected_teacher_signatures=self.pool.signatures,
            require_alignment=True,
        ).cuda()
        if self.target.target_dim != 2 * student_dim:
            raise ValueError("Joint target must supervise the existing CLS + patch mean readout dimension")
        self.ramp_updates = int(opts.ramp_updates)
        self.start_update = int(opts.start_update)
        self.loss_weight = float(opts.loss_weight)

    def forward(self, *, student_cls, student_patches, images, iteration, **unused):
        # Each global crop has its own target. The fixed basis was estimated from
        # same-content paired augmentations, NOT these independently cropped views.
        shape = student_cls.shape[:2]
        with torch.no_grad():
            teacher_features = self.pool(images.flatten(0, 1))
        loss, metrics = self.target.loss(
            student_cls.flatten(0, 1), student_patches.flatten(0, 1), teacher_features,
        )
        ramp = min(1.0, max(0, int(iteration) - self.start_update + 1) / max(1, self.ramp_updates))
        weight = self.loss_weight * ramp
        metrics.update(joint_weight=weight, joint_global_views=float(shape[0]))
        return weight * loss, metrics
