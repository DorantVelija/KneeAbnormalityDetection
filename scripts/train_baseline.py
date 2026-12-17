"""Train a leak-free ResNet50 on a study-grouped holdout, with a config-driven loss choice.

Replaces the former train_baseline.py (BCE, no augmentation) and train_focal.py (Focal Loss,
MRI-safe augmentation) with a single entry point: pass --loss bce for the original baseline
recipe, or --loss focal (with --alpha/--gamma) for the augmented Focal Loss recipe.
"""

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

# Preserves the exact filenames each original script used, so existing references
# (notebooks, saved checkpoints on the training PC) keep working unchanged.
_RUN_NAME = {"bce": "baseline", "focal": "focal"}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a leak-free ResNet50 baseline (BCE or Focal Loss, config-driven)."
    )
    parser.add_argument("--loss", choices=["bce", "focal"], default="bce")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--alpha", type=float, default=0.25, help="Focal Loss alpha (ignored for --loss bce).")
    parser.add_argument("--gamma", type=float, default=2.0, help="Focal Loss gamma (ignored for --loss bce).")
    parser.add_argument("--central-slices", type=int, default=5)
    parser.add_argument(
        "--augment", action=argparse.BooleanOptionalAction, default=None,
        help="MRI-safe train-time augmentation. Defaults to on for --loss focal, off for --loss bce "
             "(matching the original two scripts); pass --augment/--no-augment to override.",
    )
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    run_name = _RUN_NAME[args.loss]
    checkpoint = args.checkpoint or CHECKPOINTS_DIR / f"best_resnet50_{run_name}.pth"
    augment = args.augment if args.augment is not None else (args.loss == "focal")

    ensure_output_dirs()
    device = get_device(args.device)
    print(f"Running ResNet50 ({args.loss.upper()} loss, augment={augment}) on device: {device}")

    img_dir, csv_path, series_csv_path = resolve_data_paths()
    df = pd.read_csv(csv_path)
    series_meta = pd.read_csv(series_csv_path) if series_csv_path else None
    study_to_series, uid_map = build_series_index(img_dir)

    train_idx, val_idx = make_group_holdout_split(df, test_size=0.2, random_state=42)
    train_df, val_df = df.iloc[train_idx], df.iloc[val_idx]
    audit = audit_split_overlap(train_df["StudyInstanceUID"], val_df["StudyInstanceUID"], strict=True)
    print(f"Leakage audit passed: {audit}")

    train_tf, eval_tf = get_transforms()
    common = dict(
        label_cols=PATHOLOGY_COLS, central_slices=args.central_slices, series_meta_df=series_meta,
    )
    train_ds = DiagnosticKneeDataset(
        train_df, study_to_series, uid_map, transform=train_tf if augment else eval_tf, **common
    )
    val_ds = DiagnosticKneeDataset(val_df, study_to_series, uid_map, transform=eval_tf, **common)

    dl_kwargs = get_dataloader_kwargs(device, args.num_workers)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, **dl_kwargs)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, **dl_kwargs)
    print(f"Train slices: {len(train_ds)} | Val slices: {len(val_ds)}")

    if len(train_ds) > 0:
        plot_loader = DataLoader(train_ds, batch_size=4, shuffle=True, num_workers=0)
        save_sample_batch_plot(plot_loader, FIGURES_DIR / "sample_mri_batch.png")

    model = create_model("resnet50", num_classes=len(PATHOLOGY_COLS), pretrained=True, device=device)
    criterion = build_loss(args.loss, alpha=args.alpha, gamma=args.gamma)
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
        checkpoint_path=checkpoint,
        tag=f"ResNet50-{run_name.capitalize()}",
    )

    uids, y_true, y_prob = run_inference(model, val_loader, device)
    _, study_true, study_prob = aggregate_study_predictions(uids, y_true, y_prob, pooling="mean")
    thresholds = fit_optimal_thresholds(study_true, study_prob)
    metrics_df = evaluate_multilabel(study_true, study_prob, PATHOLOGY_COLS, thresholds=thresholds)
    metrics_df.to_csv(METRICS_DIR / f"{run_name}_holdout_metrics.csv", index=False)
    pd.DataFrame(history).to_csv(METRICS_DIR / f"{run_name}_history.csv", index=False)
    print(f"\n{run_name.capitalize()} Holdout Study-Level Summary:")
    print(metrics_df.to_string(index=False))


if __name__ == "__main__":
    main()
