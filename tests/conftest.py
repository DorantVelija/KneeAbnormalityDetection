"""Shared pytest fixtures for the knee_abnormality test suite."""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image


def _write_tiny_jpeg(path: Path, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 255, size=(32, 32, 3), dtype=np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode="RGB").save(path, format="JPEG")


@pytest.fixture
def tiny_series_tree(tmp_path: Path) -> Path:
    """A minimal on-disk Study -> Series -> slice tree, real JPEGs, for build_series_index()."""
    root = tmp_path / "train_series"
    # study_a: two series (sagittal-like, coronal-like), 3 slices each
    for series in ("series_sag", "series_cor"):
        for i in range(3):
            _write_tiny_jpeg(root / "study_a" / series / f"slice_{i:03d}.jpg", seed=i)
    # study_b: one series, 1 slice (sparse)
    _write_tiny_jpeg(root / "study_b" / "series_only" / "slice_000.jpg", seed=99)
    return root


@pytest.fixture
def tiny_jpeg_bytes() -> bytes:
    rng = np.random.default_rng(1)
    arr = rng.integers(0, 255, size=(32, 32, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="JPEG")
    return buf.getvalue()


@pytest.fixture
def pathology_cols():
    from knee_abnormality.config import PATHOLOGY_COLS
    return PATHOLOGY_COLS


@pytest.fixture
def labels_df(pathology_cols):
    """A tiny synthetic labels dataframe matching the real pseudolabeled-train.csv shape:
    StudyInstanceUID in column 0, followed by the 12 binary pathology columns."""
    rng = np.random.default_rng(2)
    rows = []
    for i in range(6):
        row = {"StudyInstanceUID": f"study_{i}"}
        row.update({c: int(rng.random() < 0.3) for c in pathology_cols})
        rows.append(row)
    return pd.DataFrame(rows)
