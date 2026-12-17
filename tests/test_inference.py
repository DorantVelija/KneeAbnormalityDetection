"""Unit tests for src/knee_abnormality/inference.py (checkpoint discovery, ensemble
scoring, threshold loading, image encoding)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn
from PIL import Image

from knee_abnormality.inference import (
    ensemble_probabilities,
    find_checkpoint,
    image_to_base64_png,
    load_thresholds,
    overlay_heatmap,
)


def test_find_checkpoint_returns_first_existing_candidate(tmp_path):
    (tmp_path / "best_resnet50_model.pth").write_bytes(b"fake")
    found = find_checkpoint("resnet50", checkpoints_dir=tmp_path)
    assert found == tmp_path / "best_resnet50_model.pth"


def test_find_checkpoint_respects_priority_order(tmp_path):
    # plane_ablation_resnet50_axial.pth is listed first in CHECKPOINT_CANDIDATES
    (tmp_path / "best_resnet50_model.pth").write_bytes(b"fake")
    (tmp_path / "plane_ablation_resnet50_axial.pth").write_bytes(b"fake")
    found = find_checkpoint("resnet50", checkpoints_dir=tmp_path)
    assert found.name == "plane_ablation_resnet50_axial.pth"


def test_find_checkpoint_returns_none_when_absent(tmp_path):
    assert find_checkpoint("resnet50", checkpoints_dir=tmp_path) is None


def test_load_thresholds_falls_back_to_default_when_file_missing(tmp_path, pathology_cols):
    thresholds = load_thresholds(metrics_csv=tmp_path / "nope.csv", label_cols=pathology_cols)
    assert thresholds.shape == (len(pathology_cols),)
    assert np.allclose(thresholds, 0.5)


def test_load_thresholds_reads_valid_values(tmp_path, pathology_cols):
    df = pd.DataFrame({
        "Pathology": pathology_cols,
        "Optimal_Threshold": [0.3] * len(pathology_cols),
    })
    csv_path = tmp_path / "thresholds.csv"
    df.to_csv(csv_path, index=False)
    thresholds = load_thresholds(metrics_csv=csv_path, label_cols=pathology_cols)
    assert np.allclose(thresholds, 0.3)


def test_load_thresholds_ignores_out_of_range_values(tmp_path, pathology_cols):
    df = pd.DataFrame({
        "Pathology": pathology_cols,
        "Optimal_Threshold": [1.5] * len(pathology_cols),  # invalid, must fall back
    })
    csv_path = tmp_path / "thresholds.csv"
    df.to_csv(csv_path, index=False)
    thresholds = load_thresholds(metrics_csv=csv_path, label_cols=pathology_cols, default=0.5)
    assert np.allclose(thresholds, 0.5)


class _StubModel(nn.Module):
    """Deterministic stand-in for a real backbone: returns a fixed logit per call."""

    def __init__(self, logit_value: float, num_classes: int = 12):
        super().__init__()
        self.logit_value = logit_value
        self.num_classes = num_classes

    def forward(self, x):
        batch = x.shape[0]
        return torch.full((batch, self.num_classes), self.logit_value)


def test_ensemble_probabilities_averages_sigmoid_outputs():
    device = torch.device("cpu")
    models = {
        "a": (_StubModel(0.0), None),   # sigmoid(0) = 0.5
        "b": (_StubModel(100.0), None),  # sigmoid(100) ~= 1.0
    }
    batch = torch.zeros(3, 3, 224, 224)
    probs = ensemble_probabilities(models, batch, device)
    assert probs.shape == (3, 12)
    assert np.allclose(probs, 0.75, atol=1e-3)  # mean of 0.5 and ~1.0


def test_ensemble_probabilities_single_model_matches_its_own_sigmoid():
    device = torch.device("cpu")
    models = {"only": (_StubModel(0.0), None)}
    batch = torch.zeros(1, 3, 224, 224)
    probs = ensemble_probabilities(models, batch, device)
    assert np.allclose(probs, 0.5, atol=1e-6)


def test_ensemble_probabilities_raises_with_no_models():
    with pytest.raises(RuntimeError):
        ensemble_probabilities({}, torch.zeros(1, 3, 224, 224), torch.device("cpu"))


def test_image_to_base64_png_round_trip():
    img = Image.new("RGB", (16, 16), color=(10, 20, 30))
    encoded = image_to_base64_png(img)
    assert isinstance(encoded, str)
    import base64
    import io
    decoded = Image.open(io.BytesIO(base64.b64decode(encoded)))
    assert decoded.size == (16, 16)


def test_overlay_heatmap_matches_input_size():
    img = Image.new("RGB", (40, 30))
    heatmap = np.random.default_rng(0).random((10, 10))
    out = overlay_heatmap(img, heatmap)
    assert out.size == (40, 30)
    assert out.mode == "RGB"
