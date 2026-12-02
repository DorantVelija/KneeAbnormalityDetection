"""Inference script for single-study diagnosis or test_series CSV submission."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import DataLoader

from knee_abnormality.config import (
    CHECKPOINTS_DIR,
    METRICS_DIR,
    PATHOLOGY_COLS,
    TEST_CSV,
    TEST_IMAGES_DIR,
    TEST_SERIES_CSV,
    ensure_output_dirs,
    get_dataloader_kwargs,
    get_device,
)
from knee_abnormality.data import (
    DiagnosticKneeDataset,
    build_series_index,
    get_transforms,
    select_study_slices,
    to_long_path,
)
from knee_abnormality.models import create_model, load_checkpoint
from knee_abnormality.validation import aggregate_study_predictions


def _predict_study_folder(
    study_dir: Path,
    models_with_weights: list[tuple[torch.nn.Module, float]],
    device: torch.device,
    central_slices: int,
) -> np.ndarray:
    study_to_series, uid_map = build_series_index(study_dir.parent)
    study_uid = study_dir.name
    slices = select_study_slices(
        study_uid,
        study_to_series,
        uid_map,
        priority_lookup={},
        central_slices=central_slices,
        strategy="series_aware",
    )
    if not slices:
        raise FileNotFoundError(f"No MRI slice files found inside {study_dir}")

    _, eval_tf = get_transforms()
    tensors = []
    for path in slices:
        with Image.open(to_long_path(path)) as img:
            tensors.append(eval_tf(img.convert("RGB")))
    batch = torch.stack(tensors).to(device)

    total_weight = sum(w for _, w in models_with_weights)
    blended = np.zeros((len(slices), len(PATHOLOGY_COLS)), dtype=np.float32)

    with torch.no_grad():
        for model, weight in models_with_weights:
            probs = torch.sigmoid(model(batch)).cpu().numpy()
            blended += (weight / total_weight) * probs

    return blended.mean(axis=0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run inference on a knee MRI study or test_series.")
    parser.add_argument("--study-dir", type=Path, default=None, help="Path to a single <StudyInstanceUID> folder.")
    parser.add_argument("--resnet-checkpoint", type=Path, default=CHECKPOINTS_DIR / "best_kfold_resnet50.pth")
    parser.add_argument("--densenet-checkpoint", type=Path, default=None)
    parser.add_argument("--resnet-weight", type=float, default=0.5)
    parser.add_argument("--central-slices", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--pooling", choices=["mean", "max", "top2_mean"], default="mean")
    parser.add_argument("--output-csv", type=Path, default=METRICS_DIR / "submission.csv")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    ensure_output_dirs()
    device = get_device(args.device)

    models_with_weights: list[tuple[torch.nn.Module, float]] = []
    if args.resnet_checkpoint and args.resnet_checkpoint.exists():
        res_model = create_model("resnet50", num_classes=len(PATHOLOGY_COLS), pretrained=False, device=device)
        load_checkpoint(res_model, args.resnet_checkpoint, device)
        res_model.eval()
        models_with_weights.append((res_model, args.resnet_weight))

    if args.densenet_checkpoint and args.densenet_checkpoint.exists():
        dense_model = create_model("densenet121", num_classes=len(PATHOLOGY_COLS), pretrained=False, device=device)
        load_checkpoint(dense_model, args.densenet_checkpoint, device)
        dense_model.eval()
        models_with_weights.append((dense_model, 1.0 - args.resnet_weight))

    if not models_with_weights:
        raise FileNotFoundError("No valid model checkpoint found. Provide --resnet-checkpoint and/or --densenet-checkpoint.")

    if args.study_dir is not None:
        probs = _predict_study_folder(args.study_dir, models_with_weights, device, args.central_slices)
        print(f"\nStudy Predictions ({args.study_dir.name}):")
        for col, p in zip(PATHOLOGY_COLS, probs):
            flag = "POSITIVE" if p >= 0.5 else "negative"
            print(f"  {col:<18} {p:.4f} [{flag}]")
        return

    if not TEST_CSV.exists() or not TEST_IMAGES_DIR.exists():
        raise FileNotFoundError("Could not find test.csv or test_series directory.")

    test_df = pd.read_csv(TEST_CSV)
    series_meta = pd.read_csv(TEST_SERIES_CSV) if TEST_SERIES_CSV.exists() else None
    study_to_series, uid_map = build_series_index(TEST_IMAGES_DIR)
    _, eval_tf = get_transforms()

    ds = DiagnosticKneeDataset(
        test_df,
        study_to_series,
        uid_map,
        label_cols=PATHOLOGY_COLS,
        transform=eval_tf,
        central_slices=args.central_slices,
        series_meta_df=series_meta,
        has_labels=False,
    )
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, **get_dataloader_kwargs(device))

    total_weight = sum(w for _, w in models_with_weights)
    all_uids: list[str] = []
    all_probs: list[np.ndarray] = []

    with torch.no_grad():
        for images, _, uids in loader:
            images = images.to(device, non_blocking=True)
            blended = np.zeros((images.size(0), len(PATHOLOGY_COLS)), dtype=np.float32)
            for model, weight in models_with_weights:
                probs = torch.sigmoid(model(images)).cpu().numpy()
                blended += (weight / total_weight) * probs
            all_probs.append(blended)
            all_uids.extend(list(uids))

    slice_probs = np.vstack(all_probs)
    dummy_true = np.zeros_like(slice_probs)
    unique_uids, _, study_probs = aggregate_study_predictions(
        np.array(all_uids, dtype=object), dummy_true, slice_probs, pooling=args.pooling
    )

    out_df = pd.DataFrame(study_probs, columns=PATHOLOGY_COLS)
    out_df.insert(0, "StudyInstanceUID", unique_uids)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.output_csv, index=False)
    print(f"Saved predictions for {len(out_df)} test studies to {args.output_csv}")


if __name__ == "__main__":
    main()
