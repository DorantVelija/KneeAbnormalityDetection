"""Unit tests for src/knee_abnormality/ablation.py (extracted from
scripts/benchmark_densenet_ensemble.py during the scripts/ consolidation refactor)."""
from __future__ import annotations

import numpy as np

from knee_abnormality.ablation import (
    align_oof_by_study,
    bootstrap_macro_auroc,
    select_nested_blend_weight,
    summarize_model,
)


def test_bootstrap_macro_auroc_perfect_separation_is_near_one():
    y_true = np.array([[0], [0], [1], [1]] * 10, dtype=np.float32)
    y_prob = np.array([[0.1], [0.2], [0.8], [0.9]] * 10, dtype=np.float32)
    lo, hi = bootstrap_macro_auroc(y_true, y_prob, n_boot=200, seed=1)
    assert lo > 0.9
    assert hi <= 1.0001


def test_bootstrap_macro_auroc_constant_prediction_is_exactly_half():
    y_true = np.array([[0], [1]] * 20, dtype=np.float32)
    y_prob = np.full_like(y_true, 0.5)
    lo, hi = bootstrap_macro_auroc(y_true, y_prob, n_boot=200, seed=1)
    assert lo == 0.5
    assert hi == 0.5


def test_summarize_model_returns_per_class_and_macro_row():
    y_true = np.array([[0, 1], [1, 0], [1, 1], [0, 0]], dtype=np.float32)
    y_prob = np.array([[0.2, 0.8], [0.7, 0.3], [0.9, 0.9], [0.1, 0.1]], dtype=np.float32)
    per_class, macro = summarize_model(
        "TestModel", y_true, y_prob, thresholds=np.array([0.5, 0.5]), n_boot=50,
        label_cols=["A", "B"],
    )
    assert list(per_class["Pathology"]) == ["A", "B"]
    assert (per_class["Model"] == "TestModel").all()
    assert macro["Model"] == "TestModel"
    assert macro["Pathology"] == "MACRO"
    assert 0.0 <= macro["AUROC"] <= 1.0


def test_align_oof_by_study_matches_studies_across_two_architectures():
    res_oof = {
        "slice_uids": np.array(["s1", "s2", "s3"]),
        "slice_true": np.array([[1], [0], [1]], dtype=np.float32),
        "slice_prob": np.array([[0.9], [0.1], [0.8]], dtype=np.float32),
        "slice_folds": np.array([0, 0, 1]),
    }
    dense_oof = {
        "slice_uids": np.array(["s3", "s1", "s2"]),  # deliberately different order
        "slice_true": np.array([[1], [1], [0]], dtype=np.float32),
        "slice_prob": np.array([[0.7], [0.6], [0.2]], dtype=np.float32),
        "slice_folds": np.array([1, 0, 0]),
    }
    r_uids, r_true, r_prob, d_prob_aligned, r_folds = align_oof_by_study(res_oof, dense_oof, pooling="mean")
    assert list(r_uids) == ["s1", "s2", "s3"]
    # dense probs must be realigned to the resnet study order (s1, s2, s3), not dense's own order
    assert np.allclose(d_prob_aligned.ravel(), [0.6, 0.2, 0.7])


def test_select_nested_blend_weight_blends_within_bounds():
    y_true = np.array([[0], [1], [0], [1]] * 5, dtype=np.float32)
    p_res = np.full_like(y_true, 0.6)
    p_dense = np.full_like(y_true, 0.4)
    fold_ids = np.array([0, 0, 1, 1] * 5)

    avg_weight, blended = select_nested_blend_weight(y_true, p_res, p_dense, fold_ids)
    assert 0.0 <= avg_weight <= 1.0
    assert blended.shape == y_true.shape
    assert np.all((blended >= 0.4 - 1e-6) & (blended <= 0.6 + 1e-6))
