"""Dataset indexing, cross-platform path handling, transforms, and slice sampling."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms

from .config import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    PATHOLOGY_COLS,
    PSEUDO_TRAIN_CSV,
    TRAIN_IMAGES_DIR,
    TRAIN_SERIES_CSV,
)

PLANE_PRIORITY = {"Sagittal": 0, "Coronal": 1, "Axial": 2}


def to_long_path(path: str | Path) -> str:
    """Prefix Windows paths with \\\\?\\ to avoid MAX_PATH errors on nested DICOM UIDs."""
    abs_path = os.path.abspath(str(path))
    if os.name == "nt" and not abs_path.startswith("\\\\?\\"):
        return "\\\\?\\" + abs_path
    return abs_path


def resolve_data_paths(
    data_dir: str | Path | None = None,
    csv_path: str | Path | None = None,
    series_csv_path: str | Path | None = None,
) -> tuple[Path, Path, Path | None]:
    """Locate train_series directory, label CSV, and optional series metadata CSV."""
    img_candidates = [Path(data_dir)] if data_dir else [
        TRAIN_IMAGES_DIR,
        Path("data/archive/train_series"),
        Path("archive/train_series"),
    ]
    csv_candidates = [Path(csv_path)] if csv_path else [
        PSEUDO_TRAIN_CSV,
        Path("data/archive/pseudolabeled-train.csv"),
        Path("archive/pseudolabeled-train.csv"),
    ]
    series_candidates = [Path(series_csv_path)] if series_csv_path else [
        TRAIN_SERIES_CSV,
        Path("data/archive/train_series.csv"),
        Path("archive/train_series.csv"),
    ]

    resolved_img = next((p for p in img_candidates if p.exists()), None)
    resolved_csv = next((p for p in csv_candidates if p.exists()), None)
    resolved_series = next((p for p in series_candidates if p.exists()), None)

    if resolved_img is None or resolved_csv is None:
        raise FileNotFoundError(
            "Could not locate train_series and pseudolabeled-train.csv. "
            "See README.md for Kaggle dataset download and placement instructions."
        )
    return resolved_img, resolved_csv, resolved_series


def build_series_index(
    root_dir: str | Path,
) -> tuple[dict[str, dict[str, list[str]]], dict[str, list[str]]]:
    """Single-pass os.walk indexing images by (StudyUID -> SeriesUID -> slices) and flat UID."""
    study_to_series: dict[str, dict[str, list[str]]] = {}
    uid_map: dict[str, list[str]] = {}
    root_str = str(root_dir)

    for walk_root, _, files in os.walk(to_long_path(root_str)):
        valid_files = sorted(
            f for f in files if not f.startswith(".") and not f.endswith(".csv")
        )
        if not valid_files:
            continue

        clean_root = walk_root.replace("\\\\?\\", "")
        full_paths = [os.path.join(clean_root, f) for f in valid_files]
        parts = Path(clean_root).parts

        if len(parts) >= 2:
            study_uid, series_uid = parts[-2], parts[-1]
            study_to_series.setdefault(study_uid, {})[series_uid] = full_paths

        for part in parts[-2:]:
            uid_map.setdefault(part, []).extend(full_paths)

    for uid in uid_map:
        uid_map[uid].sort()

    return study_to_series, uid_map


def _build_series_priority_lookup(
    series_meta_df: pd.DataFrame | None,
) -> dict[str, list[str]]:
    """Order each study's SeriesInstanceUIDs by Fluid_Sensitive and anatomical plane."""
    if series_meta_df is None or series_meta_df.empty:
        return {}

    meta = series_meta_df.copy()
    meta["plane_rank"] = meta["Anatomical_Plane"].map(PLANE_PRIORITY).fillna(3)
    meta["fluid_rank"] = -pd.to_numeric(meta["Fluid_Sensitive"], errors="coerce").fillna(0)
    meta = meta.sort_values(
        by=["StudyInstanceUID", "fluid_rank", "plane_rank", "SeriesInstanceUID"]
    )
    return (
        meta.groupby("StudyInstanceUID")["SeriesInstanceUID"]
        .apply(lambda s: [str(x) for x in s])
        .to_dict()
    )


def _center_out_order(n: int) -> list[int]:
    """Return indices ordered from the center of a sequence outward."""
    if n <= 0:
        return []
    mid = n // 2
    order = [mid]
    offset = 1
    while mid - offset >= 0 or mid + offset < n:
        if mid - offset >= 0:
            order.append(mid - offset)
        if mid + offset < n:
            order.append(mid + offset)
        offset += 1
    return order


def filter_series_by_plane(
    study_to_series: dict[str, dict[str, list[str]]],
    series_meta_df: pd.DataFrame | None,
    plane: str | None,
) -> dict[str, dict[str, list[str]]]:
    """Restrict each study's series to a single Anatomical_Plane (Sagittal/Coronal/Axial).

    Used for the plane-restricted input ablation: a study with no series in the requested
    plane is dropped (empty dict), which DiagnosticKneeDataset already treats as "no slices".
    """
    if plane is None or series_meta_df is None or series_meta_df.empty:
        return study_to_series

    plane_series = set(
        series_meta_df.loc[
            series_meta_df["Anatomical_Plane"] == plane, "SeriesInstanceUID"
        ].astype(str)
    )

    filtered: dict[str, dict[str, list[str]]] = {}
    for uid, series_dict in study_to_series.items():
        kept = {s: paths for s, paths in series_dict.items() if s in plane_series}
        if kept:
            filtered[uid] = kept
    return filtered


def select_study_slices(
    uid: str,
    study_to_series: dict[str, dict[str, list[str]]],
    uid_map: dict[str, list[str]],
    priority_lookup: dict[str, list[str]],
    central_slices: int = 5,
    strategy: str = "series_aware",
) -> list[str]:
    """Select central diagnostic slices for a study without outer boundary noise."""
    if strategy == "central_window" or uid not in study_to_series:
        all_images = uid_map.get(uid, [])
        if central_slices and len(all_images) > central_slices:
            mid = len(all_images) // 2
            half = central_slices // 2
            return all_images[max(0, mid - half) : mid + half + 1]
        return list(all_images)

    series_dict = study_to_series[uid]
    preferred_order = priority_lookup.get(uid, [])
    ordered_series = [s for s in preferred_order if s in series_dict]
    remaining_series = sorted(s for s in series_dict if s not in set(ordered_series))
    ordered_series.extend(remaining_series)

    if not ordered_series:
        return []

    if not central_slices:
        combined = []
        for s in ordered_series:
            combined.extend(series_dict[s])
        return combined

    # Round-robin central slice per series so every study covers multiple planes
    cursors = {s: iter(_center_out_order(len(series_dict[s]))) for s in ordered_series}
    selected: list[str] = []
    while len(selected) < central_slices and cursors:
        exhausted = []
        for s in ordered_series:
            if s not in cursors:
                continue
            try:
                idx = next(cursors[s])
                selected.append(series_dict[s][idx])
                if len(selected) >= central_slices:
                    break
            except StopIteration:
                exhausted.append(s)
        for s in exhausted:
            cursors.pop(s, None)

    return selected


def get_transforms(img_size: int = 224) -> tuple[transforms.Compose, transforms.Compose]:
    """Return medical-grade training augmentations and deterministic eval transforms."""
    normalize = transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    train_transform = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.1, contrast=0.2),
            transforms.ToTensor(),
            normalize,
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            normalize,
        ]
    )
    return train_transform, eval_transform


class DiagnosticKneeDataset(Dataset):
    """Study-indexed MRI slice dataset supporting multi-label training and OOF eval."""

    def __init__(
        self,
        dataframe: pd.DataFrame,
        study_to_series: dict[str, dict[str, list[str]]],
        uid_map: dict[str, list[str]],
        label_cols: Iterable[str] = PATHOLOGY_COLS,
        transform=None,
        central_slices: int = 5,
        strategy: str = "series_aware",
        series_meta_df: pd.DataFrame | None = None,
        has_labels: bool = True,
    ) -> None:
        self.transform = transform
        self.has_labels = has_labels
        self.label_cols = list(label_cols)
        self.image_paths: list[str] = []
        self.labels: list[np.ndarray] = []
        self.study_uids: list[str] = []

        # A StudyInstanceUID that appears twice in `dataframe` (e.g. a CSV export glitch)
        # would otherwise silently get double the slice weight in training/eval, since the
        # loop below adds one dataset entry per row. Found via the Week 2 duplicate-data test.
        dataframe = dataframe.drop_duplicates(subset=dataframe.columns[0], keep="first")

        priority_lookup = _build_series_priority_lookup(series_meta_df)

        for _, row in dataframe.iterrows():
            uid = str(row.iloc[0])
            chosen_slices = select_study_slices(
                uid=uid,
                study_to_series=study_to_series,
                uid_map=uid_map,
                priority_lookup=priority_lookup,
                central_slices=central_slices,
                strategy=strategy,
            )
            if not chosen_slices:
                continue

            if has_labels:
                targets = row[self.label_cols].values.astype(np.float32)
            else:
                targets = np.zeros(len(self.label_cols), dtype=np.float32)

            for img_path in chosen_slices:
                self.image_paths.append(img_path)
                self.labels.append(targets)
                self.study_uids.append(uid)

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int):
        raw_path = self.image_paths[idx]
        with Image.open(to_long_path(raw_path)) as img:
            image = img.convert("RGB")
        if self.transform:
            image = self.transform(image)
        label = torch.tensor(self.labels[idx], dtype=torch.float32)
        return image, label, self.study_uids[idx]


def save_sample_batch_plot(
    dataloader,
    save_path: str | Path,
    max_items: int = 4,
) -> None:
    """Save a visual sanity-check grid of un-normalized MRI slices."""
    images, labels, study_uids = next(iter(dataloader))
    count = min(images.size(0), max_items)
    fig, axes = plt.subplots(1, count, figsize=(4 * count, 4.5))
    if count == 1:
        axes = [axes]

    mean = np.array(IMAGENET_MEAN)
    std = np.array(IMAGENET_STD)
    for i, ax in enumerate(axes):
        img = images[i].permute(1, 2, 0).cpu().numpy()
        img = np.clip(img * std + mean, 0.0, 1.0)
        ax.imshow(img)
        pos_count = int((labels[i] > 0.5).sum().item())
        ax.set_title(f"Study: {study_uids[i][-8:]}\nPositives: {pos_count}")
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=180)
    plt.close()
