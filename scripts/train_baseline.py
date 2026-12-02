"""Train leak-free ResNet50 baseline with study-grouped holdout and study-level eval."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import pandas as pd
import torch.optim as optim
from torch.utils.data import DataLoader

from knee_abnormality.config import (
    CHECKPOINTS_DIR,
    FIGURES_DIR,
    METRICS_DIR,
    PATHOLOGY_COLS,
    ensure_output_dirs,
    get_dataloader_kwargs,
    get_device,
)
from knee_abnormality.data import (
    DiagnosticKneeDataset,
    build_series_index,
    get_transforms,
    resolve_data_paths,
    save_sample_batch_plot,
)
from knee_abnormality.losses import build_loss
from knee_abnormality.models import create_model
from knee_abnormality.trainer import fit_model
from knee_abnormality.validation import (
    aggregate_study_predictions,
    audit_split_overlap,
    evaluate_multilabel,
    fit_optimal_thresholds,
    make_group_holdout_split,
    run_inference,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train leak-free ResNet50 baseline.")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--central-slices", type=int, default=5)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=CHECKPOINTS_DIR / "best_resnet50_baseline.pth",
    )
    args = parser.parse_args()

    ensure_output_dirs()
    device = get_device(args.device)
    print(f"Running ResNet50 Baseline on device: {device}")

    img_dir, csv_path, series_csv_path = resolve_data_paths()
    df = pd.read_csv(csv_path)
    series_meta = pd.read_csv(series_csv_path) if series_csv_path else None
    study_to_series, uid_map = build_series_index(img_dir)

    train_idx, val_idx = make_group_holdout_split(df, test_size=0.2, random_state=42)
    train_df, val_df = df.iloc[train_idx], df.iloc[val_idx]
    audit = audit_split_overlap(
        train_df["StudyInstanceUID"], val_df["StudyInstanceUID"], strict=True
    )
    print(f"Leakage audit passed: {audit}")

    _, eval_tf = get_transforms()
    train_ds = DiagnosticKneeDataset(
        train_df,
        study_to_series,
        uid_map,
        label_cols=PATHOLOGY_COLS,
        transform=eval_tf,
        central_slices=args.central_slices,
        series_meta_df=series_meta,
    )
    val_ds = DiagnosticKneeDataset(
        val_df,
        study_to_series,
        uid_map,
        label_cols=PATHOLOGY_COLS,
        transform=eval_tf,
        central_slices=args.central_slices,
        series_meta_df=series_meta,
    )

    dl_kwargs = get_dataloader_kwargs(device, args.num_workers)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, **dl_kwargs)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, **dl_kwargs)
    print(f"Train slices: {len(train_ds)} | Val slices: {len(val_ds)}")

    if len(train_ds) > 0:
        plot_loader = DataLoader(train_ds, batch_size=4, shuffle=True, num_workers=0)
        save_sample_batch_plot(plot_loader, FIGURES_DIR / "sample_mri_batch.png")

    model = create_model("resnet50", num_classes=len(PATHOLOGY_COLS), pretrained=True, device=device)
    criterion = build_loss("bce")
    optimizer = optim.AdamW(model.parameters(), lr=args.lr)

    model, history = fit_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        label_cols=PATHOLOGY_COLS,
        epochs=args.epochs,
        checkpoint_path=args.checkpoint,
        tag="ResNet50-Baseline",
    )

    uids, y_true, y_prob = run_inference(model, val_loader, device)
    _, study_true, study_prob = aggregate_study_predictions(uids, y_true, y_prob, pooling="mean")
    thresholds = fit_optimal_thresholds(study_true, study_prob)
    metrics_df = evaluate_multilabel(study_true, study_prob, PATHOLOGY_COLS, thresholds=thresholds)
    metrics_df.to_csv(METRICS_DIR / "baseline_holdout_metrics.csv", index=False)
    pd.DataFrame(history).to_csv(METRICS_DIR / "baseline_history.csv", index=False)
    print("\nHoldout Study-Level Summary:")
    print(metrics_df.to_string(index=False))


if __name__ == "__main__":
    main()
