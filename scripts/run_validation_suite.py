"""Week 5 refactored: Leak-free 5-fold study-grouped CV, nested OOF calibration, and gold subgroup audit."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import pandas as pd

from knee_abnormality.config import (
    CHECKPOINTS_DIR,
    FIGURES_DIR,
    METRICS_DIR,
    PATHOLOGY_COLS,
    ensure_output_dirs,
    get_device,
)
from knee_abnormality.data import build_series_index, resolve_data_paths
from knee_abnormality.trainer import run_kfold_experiment
from knee_abnormality.validation import (
    plot_calibration_curves,
    plot_kfold_summary,
    plot_roc_and_pr,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run leak-free 5-fold validation suite.")
    parser.add_argument("--arch", choices=["resnet50", "densenet121"], default="resnet50")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--loss", choices=["bce", "focal"], default="focal")
    parser.add_argument("--central-slices", type=int, default=5)
    parser.add_argument("--strategy", choices=["series_aware", "central_window"], default="series_aware")
    parser.add_argument("--pooling", choices=["mean", "max", "top2_mean"], default="mean")
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    ensure_output_dirs()
    device = get_device(args.device)
    print(f"Running Validation Suite ({args.arch}, loss={args.loss}, pooling={args.pooling}) on: {device}")

    img_dir, csv_path, series_csv_path = resolve_data_paths()
    df = pd.read_csv(csv_path)
    series_meta = pd.read_csv(series_csv_path) if series_csv_path else None
    study_to_series, uid_map = build_series_index(img_dir)

    ckpt_path = CHECKPOINTS_DIR / f"best_kfold_{args.arch}.pth"
    oof_path = METRICS_DIR / f"oof_{args.arch}.npz"

    results = run_kfold_experiment(
        arch=args.arch,
        df=df,
        study_to_series=study_to_series,
        uid_map=uid_map,
        series_meta=series_meta,
        label_cols=PATHOLOGY_COLS,
        device=device,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        loss_name=args.loss,
        central_slices=args.central_slices,
        strategy=args.strategy,
        pooling=args.pooling,
        n_splits=5,
        checkpoint_path=ckpt_path,
        oof_path=oof_path,
        num_workers=args.num_workers,
    )

    fold_df = results["fold_summary"]
    overall_df = results["overall_metrics"]
    subgroup_df = results["subgroup_metrics"]

    fold_df.to_csv(METRICS_DIR / f"validity_kfold_summary_{args.arch}.csv", index=False)
    overall_df.to_csv(METRICS_DIR / f"validity_oof_metrics_{args.arch}.csv", index=False)
    if not subgroup_df.empty:
        subgroup_df.to_csv(METRICS_DIR / f"validity_gold_vs_pseudo_{args.arch}.csv", index=False)

    plot_roc_and_pr(
        results["study_true"],
        results["study_prob"],
        PATHOLOGY_COLS,
        FIGURES_DIR / f"validity_roc_pr_{args.arch}.png",
        title_prefix=f"{args.arch.upper()} Study-Level OOF",
    )
    plot_calibration_curves(
        {args.arch.upper(): (results["study_true"], results["study_prob"])},
        FIGURES_DIR / f"validity_calibration_{args.arch}.png",
    )
    plot_kfold_summary(
        fold_df,
        FIGURES_DIR / f"validity_kfold_stability_{args.arch}.png",
        title=f"5-Fold Study-Grouped CV Stability ({args.arch.upper()}, {args.epochs} Epochs)",
    )

    print("\n=== 5-FOLD STUDY-LEVEL SUMMARY ===")
    print(fold_df.to_string(index=False))
    print("\n=== PER-PATHOLOGY OOF METRICS (NESTED THRESHOLDS) ===")
    print(overall_df.to_string(index=False))
    if not subgroup_df.empty:
        print("\n=== GOLD VS PSEUDO SUBGROUP VALIDATION ===")
        print(subgroup_df.to_string(index=False))


if __name__ == "__main__":
    main()
