"""Numerical contracts for offline CorrCA and direct frozen-target distillation."""
import copy

import pytest
import torch
import torch.nn.functional as F

from dinov3.train.joint_teacher_distill import (
    FrozenJointTarget,
    JointTeacherStats,
    OrthogonalAlignmentStats,
    compose_student_readout,
    fit_orthogonal_alignment,
)


def _private_views(n=512):
    generator = torch.Generator().manual_seed(13)
    signal = torch.randn(n, 3, generator=generator, dtype=torch.float64)
    noise1 = torch.randn(n, 2, generator=generator, dtype=torch.float64)
    noise2 = torch.randn(n, 2, generator=generator, dtype=torch.float64)
    # Each teacher sees the shared direction plus its OWN stable private one.
    first = torch.cat((signal[:, :2], noise1[:, :1], signal[:, [0, 2]], noise1[:, 1:]), dim=1)
    second = torch.cat((signal[:, :2], noise2[:, :1], signal[:, [0, 2]], noise2[:, 1:]), dim=1)
    return first, second, signal


def _fit(first, second, target_dim, **kwargs):
    stats = JointTeacherStats(first.shape[1])
    stats.update(first, second)
    return stats.fit(target_dim, [{"name": "teacher_a", "checkpoint": "sha256:a"}], **kwargs)


def test_streamed_centered_statistics_match_direct_formula_and_merge():
    generator = torch.Generator().manual_seed(21)
    # Large offsets reveal the cancellation error of raw-second-moment methods.
    x = torch.randn(113, 7, generator=generator, dtype=torch.float64) + 1e6
    y = 0.7 * x + torch.randn(113, 7, generator=generator, dtype=torch.float64) + 3e5
    streamed = JointTeacherStats(7)
    for begin, end in ((0, 1), (1, 30), (30, 39), (39, 113)):
        streamed.update(x[begin:end], y[begin:end])
    expected_mean = (x.mean(0) + y.mean(0)) / 2
    xc, yc = x - expected_mean, y - expected_mean
    expected_v = (xc.T @ xc + yc.T @ yc) / (2 * len(x))
    expected_c = (xc.T @ yc + yc.T @ xc) / (2 * len(x))
    mean, v, c = streamed.covariances()
    torch.testing.assert_close(mean, expected_mean, atol=1e-9, rtol=0)
    torch.testing.assert_close(v, expected_v, atol=2e-9, rtol=1e-8)
    torch.testing.assert_close(c, expected_c, atol=2e-9, rtol=1e-8)
    left, right = JointTeacherStats(7), JointTeacherStats(7)
    left.update(x[:31], y[:31])
    right.update(x[31:], y[31:])
    left.merge(right)
    for actual, expected in zip(left.covariances(), streamed.covariances()):
        torch.testing.assert_close(actual, expected, atol=2e-9, rtol=1e-8)
    restored = JointTeacherStats.from_state_dict(streamed.state_dict())
    for actual, expected in zip(restored.covariances(), streamed.covariances()):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_corrca_retains_two_private_directions_and_rejects_view_noise():
    first, second, signal = _private_views()
    artifact = _fit(first, second, 3, min_correlation=0.8)
    assert artifact["diagnostics"]["covariance_rank"] == 5  # shared coordinate is repeated
    assert artifact["diagnostics"]["correlation_rank"] == 3
    assert artifact["diagnostics"]["whitening_max_error"] < 1e-10
    assert artifact["diagnostics"]["cross_diagonal_max_error"] < 1e-10
    projected1 = (first - artifact["mean"]) @ artifact["projection"]
    projected2 = (second - artifact["mean"]) @ artifact["projection"]
    torch.testing.assert_close(projected1, projected2, atol=1e-10, rtol=1e-10)
    # This assertion checks actual span retention, not a particular arbitrary basis.
    centered_signal = signal - signal.mean(0)
    decoder = torch.linalg.lstsq(projected1, centered_signal).solution
    torch.testing.assert_close(projected1 @ decoder, centered_signal, atol=1e-10, rtol=1e-10)
    assert torch.linalg.matrix_rank(projected1) == 3
    with pytest.raises(ValueError, match="insufficient correlation rank"):
        _fit(first, second, 4, min_correlation=0.8)


def test_duplicating_shared_teacher_coordinates_does_not_remove_private_geometry():
    first, second, _ = _private_views()
    original = _fit(first, second, 3, min_correlation=0.8)
    repeat_first = torch.cat((first, first[:, :1].repeat(1, 5)), dim=-1)
    repeat_second = torch.cat((second, second[:, :1].repeat(1, 5)), dim=-1)
    repeated = _fit(repeat_first, repeat_second, 3, min_correlation=0.8)
    a = FrozenJointTarget(original)(first)
    b = FrozenJointTarget(repeated)(repeat_first)
    # Eigencoordinates can rotate; the final normalized geometry should agree.
    torch.testing.assert_close(a @ a.T, b @ b.T, atol=3e-6, rtol=3e-6)


def test_rank_deficiency_fails_instead_of_padding_or_whitening_noise():
    generator = torch.Generator().manual_seed(4)
    one = torch.randn(30, 1, generator=generator, dtype=torch.float64)
    features = torch.cat((one, 2 * one, 3 * one, torch.ones_like(one)), dim=1)
    with pytest.raises(ValueError, match="insufficient covariance rank"):
        _fit(features, features, 2)
    tiny = torch.randn(30, 1, generator=generator, dtype=torch.float64) * 1e-8
    with pytest.raises(ValueError, match="insufficient covariance rank"):
        _fit(torch.cat((one, tiny), 1), torch.cat((one, tiny), 1), 2)
    with pytest.raises(ValueError, match="insufficient correlation rank"):
        _fit(features, -features, 1)


def test_orthogonal_alignment_preserves_geometry_and_reproduces_initial_student():
    generator = torch.Generator().manual_seed(9)
    features = torch.randn(80, 6, generator=generator, dtype=torch.float64)
    artifact = _fit(features, features, 4)
    target = (features - artifact["mean"]) @ artifact["projection"]
    rotation, _ = torch.linalg.qr(torch.randn(4, 4, generator=generator, dtype=torch.float64))
    student = target @ rotation
    aligned = fit_orthogonal_alignment(artifact, features, student)
    assert not artifact["alignment_fitted"]  # original artifact was not mutated
    torch.testing.assert_close(aligned["alignment"], rotation, atol=1e-10, rtol=1e-10)
    frozen = FrozenJointTarget(aligned, require_alignment=True)
    actual = frozen(features)
    torch.testing.assert_close(actual, F.normalize(student.float(), dim=-1), atol=2e-6, rtol=2e-6)
    before = FrozenJointTarget(artifact)(features)
    torch.testing.assert_close(actual @ actual.T, before @ before.T, atol=2e-6, rtol=2e-6)
    loss, metrics = frozen.loss(student[:, :2], student[:, None, 2:].repeat(1, 3, 1), features)
    assert abs(float(loss)) < 1e-6
    assert float(metrics["joint_mse"]) < 1e-10
    streamed = OrthogonalAlignmentStats(4)
    streamed.update(target[:17], student[:17])
    streamed.update(target[17:], student[17:])
    torch.testing.assert_close(streamed.fit(artifact)["alignment"], aligned["alignment"])
    with pytest.raises(ValueError, match="already frozen"):
        streamed.fit(aligned)
    with pytest.raises(ValueError, match="has not been fitted"):
        FrozenJointTarget(artifact, require_alignment=True)


def test_loss_gradient_reaches_actual_cls_and_all_patches_only(tmp_path):
    generator = torch.Generator().manual_seed(5)
    features = torch.randn(64, 6, generator=generator, dtype=torch.float64)
    artifact = _fit(features, features, 4)
    artifact_path = tmp_path / "joint_basis.pth"
    torch.save(artifact, artifact_path)
    target = FrozenJointTarget(artifact_path, expected_teacher_signatures=artifact["teacher_signatures"])
    snapshot = copy.deepcopy(target.state_dict())
    teacher = features[:7].float().requires_grad_()
    cls = torch.randn(7, 2, generator=generator, requires_grad=True)
    patches = torch.randn(7, 5, 2, generator=generator, requires_grad=True)
    loss, metrics = target.loss(cls, patches, teacher)
    loss.backward()
    assert teacher.grad is None
    assert not list(target.parameters())
    assert cls.grad is not None and cls.grad.norm() > 0 and torch.isfinite(cls.grad).all()
    assert patches.grad is not None and patches.grad.norm() > 0 and torch.isfinite(patches.grad).all()
    torch.testing.assert_close(patches.grad[:, 0], patches.grad[:, -1])
    assert all(not metric.requires_grad for metric in metrics.values())
    torch.testing.assert_close(metrics["joint_mse"], 2 * loss.detach() / 4)
    target.train()
    target.loss(cls, patches, teacher)
    for key, value in snapshot.items():
        torch.testing.assert_close(target.state_dict()[key], value, atol=0, rtol=0)
    reloaded = FrozenJointTarget(artifact)
    torch.testing.assert_close(reloaded(features), target(features), atol=0, rtol=0)


def test_bad_inputs_and_free_affine_alignment_are_rejected():
    first, second, _ = _private_views()
    artifact = _fit(first, second, 4)
    with pytest.raises(ValueError, match="signatures/order"):
        FrozenJointTarget(artifact, expected_teacher_signatures=[{"name": "different"}])
    corrupt = copy.deepcopy(artifact)
    corrupt["alignment"][0, 0] = 2
    with pytest.raises(ValueError, match="not orthogonal"):
        FrozenJointTarget(corrupt)
    frozen = FrozenJointTarget(artifact)
    with pytest.raises(ValueError, match="actual student readout"):
        frozen.loss(torch.randn(8, 3), torch.randn(8, 2, 3), first[:8])
    with pytest.raises(ValueError, match="zero projected target"):
        frozen(artifact["mean"].unsqueeze(0))
    stats = JointTeacherStats(6)
    with pytest.raises(ValueError, match="identical shapes"):
        stats.update(first[:3], second[:4])
    with pytest.raises(ValueError, match="non-finite"):
        stats.update(first * torch.nan, second)
    with pytest.raises(ValueError, match="at least two"):
        stats.fit(2, ["teacher"])


def test_actual_readout_preserves_view_batch_order_and_patch_mean():
    cls = torch.arange(24.0).reshape(2, 3, 4)
    patches = torch.arange(120.0).reshape(2, 3, 5, 4)
    actual = compose_student_readout(cls, patches)
    assert actual.shape == (2, 3, 8)
    torch.testing.assert_close(actual[..., :4], cls)
    torch.testing.assert_close(actual[..., 4:], patches.mean(-2))
