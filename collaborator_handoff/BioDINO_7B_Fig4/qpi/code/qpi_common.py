#!/usr/bin/env python3
"""Shared paths/identity helpers for the QPI Fig.4 handoff package.

Everything that was hard-coded on our host (suxin) is a parameter here.  The
protocol constants themselves live in score_qpi_features.py / robustness_lc.py
and are unchanged from our run (scripts/qpi_fig4_20261116, 2026-11-16).

Environment variables (each can also be given as a CLI flag, CLI wins):
  QPI_DATA_ROOT     MorphoGenie QPI 'ProcessedDatasets' directory (contains CCy/, LC/Selected/, ...)
  QPI_FEATURE_DIR   directory holding <encoder>_to_<task>.npz/.json  (default: <package>/data/features)
  QPI_OUT_DIR       directory for scores / robustness / plots           (default: ./qpi_outputs)
  QPI_NEW_ENCODER   name of the new (reference) encoder                 (default: BioDINO7B)
  DINOV3_REPO       dinov3 repository root, importable as `dinov3`      (extraction only)
  QPI_CKPT          backbone checkpoint                                 (extraction only)
  QPI_CONFIG        backbone config yaml (student.fp8_enabled MUST be false) (extraction only)
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

PACKAGE = Path(__file__).resolve().parents[1]
DATA = PACKAGE / 'data'
SHIPPED_FEATURES = DATA / 'features'

# The four released MorphoGenie VAE encoders (features shipped; VAEs not needed).
MORPHOGENIE = ('CCy', 'LC', 'CPA', 'EMT')
# Our BioPanorama L/lw5 step 79543 features (shipped; optional extra column).
BIOPANORAMA = 'BioPanorama'
RESERVED = set(MORPHOGENIE) | {BIOPANORAMA}

TASK_ROOTS = {'CCy': 'CCy', 'LC': 'LC/Selected',
              'Batches': 'Batches/WithCellTypes', 'TCells': 'T-Cells'}


def env_path(name: str, default: str | Path | None) -> Path | None:
    value = os.environ.get(name)
    if value:
        return Path(value)
    return Path(default) if default is not None else None


def default_feature_dir() -> Path:
    return env_path('QPI_FEATURE_DIR', SHIPPED_FEATURES)


def default_out_dir() -> Path:
    return env_path('QPI_OUT_DIR', Path.cwd() / 'qpi_outputs')


def default_new_encoder() -> str:
    return os.environ.get('QPI_NEW_ENCODER', 'BioDINO7B')


def feature_key(encoder: str) -> str:
    """MorphoGenie: sampled 10-D code (as in the released inference); DINOv3-style: 'mean'."""
    return 'sample' if encoder in MORPHOGENIE else 'mean'


def files_for(qpi_root: Path, task: str) -> list[Path]:
    base = qpi_root / TASK_ROOTS[task]
    paths = sorted(base.rglob('*.png'))
    if not paths:
        raise FileNotFoundError(f'No PNGs under {base}')
    return paths


def label_for(qpi_root: Path, path: Path, task: str) -> str:
    if task == 'Batches':
        return path.relative_to(qpi_root / 'Batches/WithCellTypes').parts[1]
    return path.relative_to(qpi_root / TASK_ROOTS[task]).parts[0]


def paths_sha256(rel_paths) -> str:
    return hashlib.sha256('\n'.join(rel_paths).encode()).hexdigest()


def shipped_identity(task: str, feature_dir: Path | None = None):
    """Canonical (paths, labels) for a task, taken from our shipped BioPanorama features."""
    feature_dir = feature_dir or SHIPPED_FEATURES
    path = feature_dir / f'{BIOPANORAMA}_to_{task}.npz'
    if not path.exists():
        path = SHIPPED_FEATURES / f'{BIOPANORAMA}_to_{task}.npz'
    with np.load(path, allow_pickle=False) as z:
        return z['paths'].astype(str), z['labels'].astype(str)


def check_identity_against_package(task: str, rel_paths, labels) -> None:
    """Refuse to continue unless image list/order/labels equal ours exactly."""
    ref_paths, ref_labels = shipped_identity(task)
    rel_paths = np.asarray(rel_paths).astype(str)
    labels = np.asarray(labels).astype(str)
    if len(rel_paths) != len(ref_paths) or not np.array_equal(rel_paths, ref_paths):
        raise SystemExit(f'[{task}] image list differs from the shipped manifest '
                         f'({len(rel_paths)} vs {len(ref_paths)} files, sha {paths_sha256(rel_paths)} vs '
                         f'{paths_sha256(ref_paths)}). Check QPI_DATA_ROOT (see README).')
    if not np.array_equal(labels, ref_labels):
        raise SystemExit(f'[{task}] labels differ from the shipped manifest.')
    split = DATA / f'{task}_split.json'
    if split.exists():
        s = json.loads(split.read_text())
        if s['paths_sha256'] != paths_sha256(rel_paths):
            raise SystemExit(f'[{task}] paths_sha256 differs from {split}')
