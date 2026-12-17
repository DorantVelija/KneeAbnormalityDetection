"""Unit tests for src/knee_abnormality/data.py (MRI preprocessing, indexing, sampling)."""
from __future__ import annotations

import os

import pandas as pd
import pytest
import torch

from knee_abnormality.data import (
    DiagnosticKneeDataset,
    _center_out_order,
    build_series_index,
    filter_series_by_plane,
    get_transforms,
    select_study_slices,
    to_long_path,
)


def test_to_long_path_on_posix_is_unchanged_abspath(tmp_path):
    if os.name == "nt":
        pytest.skip("Windows-only behavior tested in test_to_long_path_prefix_shape")
    rel = "some/relative/path.jpg"
    assert to_long_path(rel) == os.path.abspath(rel)
    assert not to_long_path(rel).startswith("\\\\?\\")


def test_build_series_index_maps_study_series_slices(tiny_series_tree):
    study_to_series, uid_map = build_series_index(tiny_series_tree)

    assert set(study_to_series.keys()) == {"study_a", "study_b"}
    assert set(study_to_series["study_a"].keys()) == {"series_sag", "series_cor"}
    assert len(study_to_series["study_a"]["series_sag"]) == 3
    assert len(study_to_series["study_b"]["series_only"]) == 1
    # uid_map is keyed by both study and series folder names
    assert len(uid_map["study_a"]) == 6
    assert len(uid_map["series_sag"]) == 3


@pytest.mark.parametrize(
    "n,expected",
    [
        (0, []),
        (1, [0]),
        (5, [2, 1, 3, 0, 4]),
        (4, [2, 1, 3, 0]),
    ],
)
def test_center_out_order(n, expected):
    assert _center_out_order(n) == expected


def test_select_study_slices_series_aware_round_robin():
    study_to_series = {"s1": {"A": ["a0", "a1", "a2", "a3", "a4", "a5", "a6"]}}
    selected = select_study_slices(
        "s1", study_to_series, uid_map={}, priority_lookup={}, central_slices=3,
    )
    # center-out order of 7 items is [3,2,4,1,5,0,6]; first 3 taken from series A
    assert selected == ["a3", "a2", "a4"]


def test_select_study_slices_missing_uid_returns_empty():
    assert select_study_slices("ghost", {}, uid_map={}, priority_lookup={}, central_slices=5) == []


def test_select_study_slices_central_window_strategy():
    # NOTE: the window is [mid-half : mid+half+1], so an even central_slices returns
    # central_slices + 1 items (e.g. 4 -> 5). This test documents that exact contract.
    uid_map = {"s1": [f"img{i}" for i in range(10)]}
    selected = select_study_slices(
        "s1", study_to_series={}, uid_map=uid_map, priority_lookup={},
        central_slices=4, strategy="central_window",
    )
    assert selected == ["img3", "img4", "img5", "img6", "img7"]


def test_filter_series_by_plane_none_passthrough():
    s2s = {"s1": {"A": ["x"]}}
    assert filter_series_by_plane(s2s, None, "Axial") is s2s
    assert filter_series_by_plane(s2s, pd.DataFrame(), "Axial") is s2s


def test_filter_series_by_plane_drops_non_matching_series():
    s2s = {"s1": {"sag": ["x1"], "axi": ["x2"]}}
    meta = pd.DataFrame({
        "StudyInstanceUID": ["s1", "s1"],
        "SeriesInstanceUID": ["sag", "axi"],
        "Anatomical_Plane": ["Sagittal", "Axial"],
    })
    filtered = filter_series_by_plane(s2s, meta, "Axial")
    assert list(filtered["s1"].keys()) == ["axi"]


def test_filter_series_by_plane_drops_study_with_no_matching_plane():
    s2s = {"s1": {"sag": ["x1"]}}
    meta = pd.DataFrame({
        "StudyInstanceUID": ["s1"], "SeriesInstanceUID": ["sag"], "Anatomical_Plane": ["Sagittal"],
    })
    filtered = filter_series_by_plane(s2s, meta, "Axial")
    assert filtered == {}


def test_get_transforms_output_shape():
    from PIL import Image
    train_tf, eval_tf = get_transforms(img_size=224)
    img = Image.new("RGB", (64, 64))
    for tf in (train_tf, eval_tf):
        out = tf(img)
        assert out.shape == (3, 224, 224)
        assert isinstance(out, torch.Tensor)


def test_diagnostic_dataset_deduplicates_repeated_study_rows(pathology_cols):
    """Regression test for the Week 2/3 duplicate-StudyInstanceUID bug: a label row that
    appears twice must not double-count that study's slices."""
    study_to_series = {"dup_study": {"A": ["p0", "p1", "p2", "p3", "p4"]}}
    row = {"StudyInstanceUID": "dup_study", **{c: 0 for c in pathology_cols}}
    df = pd.DataFrame([row, row])  # same study, two rows

    ds = DiagnosticKneeDataset(
        df, study_to_series, uid_map={}, label_cols=pathology_cols,
        central_slices=5, strategy="series_aware",
    )
    assert len(ds) == 5  # not 10
    assert ds.study_uids.count("dup_study") == 5


def test_diagnostic_dataset_skips_study_with_no_slices(pathology_cols):
    row = {"StudyInstanceUID": "missing_study", **{c: 0 for c in pathology_cols}}
    df = pd.DataFrame([row])
    ds = DiagnosticKneeDataset(df, study_to_series={}, uid_map={}, label_cols=pathology_cols)
    assert len(ds) == 0


def test_diagnostic_dataset_sparse_study_contributes_fewer_than_requested(pathology_cols):
    study_to_series = {"sparse": {"A": ["only_slice"]}}
    row = {"StudyInstanceUID": "sparse", **{c: 0 for c in pathology_cols}}
    df = pd.DataFrame([row])
    ds = DiagnosticKneeDataset(
        df, study_to_series, uid_map={}, label_cols=pathology_cols, central_slices=5,
    )
    assert len(ds) == 1


def test_diagnostic_dataset_getitem_applies_transform_and_returns_label(
    tiny_series_tree, pathology_cols,
):
    study_to_series, uid_map = build_series_index(tiny_series_tree)
    row = {"StudyInstanceUID": "study_a", **{c: 0 for c in pathology_cols}}
    row[pathology_cols[0]] = 1
    df = pd.DataFrame([row])
    _, eval_tf = get_transforms()
    ds = DiagnosticKneeDataset(
        df, study_to_series, uid_map, label_cols=pathology_cols,
        transform=eval_tf, central_slices=2,
    )
    assert len(ds) == 2
    image, label, uid = ds[0]
    assert image.shape == (3, 224, 224)
    assert label.shape == (len(pathology_cols),)
    assert label[0] == 1.0
    assert uid == "study_a"
