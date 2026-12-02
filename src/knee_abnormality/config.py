"""Shared configuration, path resolution, and cross-platform device utilities."""

from __future__ import annotations

import os
from pathlib import Path
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
ARCHIVE_DIR = DATA_DIR / "archive"
TRAIN_IMAGES_DIR = ARCHIVE_DIR / "train_series"
TEST_IMAGES_DIR = ARCHIVE_DIR / "test_series"
PSEUDO_TRAIN_CSV = ARCHIVE_DIR / "pseudolabeled-train.csv"
TRAIN_CSV = ARCHIVE_DIR / "train.csv"
TRAIN_SERIES_CSV = ARCHIVE_DIR / "train_series.csv"
TEST_CSV = ARCHIVE_DIR / "test.csv"
TEST_SERIES_CSV = ARCHIVE_DIR / "test_series.csv"
SAMPLE_SUBMISSION_CSV = ARCHIVE_DIR / "sample_submission.csv"

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
CHECKPOINTS_DIR = OUTPUTS_DIR / "checkpoints"
FIGURES_DIR = OUTPUTS_DIR / "figures"
METRICS_DIR = OUTPUTS_DIR / "metrics"

PATHOLOGY_COLS: list[str] = [
    "ACL",
    "MCL",
    "Medial Meniscus",
    "Lateral Meniscus",
    "Medial OA",
    "Lateral OA",
    "PF OA",
    "Effusion",
    "Synovitis",
    "Baker's",
    "Contusion",
    "Fracture",
]

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def ensure_output_dirs() -> None:
    """Create standard output directories if they do not exist."""
    for directory in (CHECKPOINTS_DIR, FIGURES_DIR, METRICS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def get_device(preferred: str | None = None) -> torch.device:
    """Select compute device with CUDA > Apple Silicon MPS > CPU priority."""
    if preferred:
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_dataloader_kwargs(device: torch.device, num_workers: int | None = None) -> dict:
    """Return cross-platform DataLoader keyword arguments safe on macOS and Windows."""
    if num_workers is None:
        num_workers = 4 if os.name == "nt" else 2
    kwargs: dict = {
        "num_workers": num_workers,
        "pin_memory": device.type == "cuda",
    }
    if num_workers > 0:
        kwargs["persistent_workers"] = True
    return kwargs
