"""Verify Kaggle dataset integrity, study/series mapping, and zero-leakage splits."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import pandas as pd
from torch.utils.data import DataLoader

from knee_abnormality.config import FIGURES_DIR, PATHOLOGY_COLS, ensure_output_dirs
from knee_abnormality.data import (
    DiagnosticKneeDataset,
    build_series_index,
    get_transforms,
    resolve_data_paths,
    save_sample_batch_plot,
)
from knee_abnormality.validation import (
    audit_split_overlap,
    make_group_holdout_split,
    make_group_kfold_splits,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify RSNA Knee MRI dataset and splits.")
    parser.add_argument("--central-slices", type=int, default=5)
    parser.add_argument(
        "--strategy",
        choices=["series_aware", "central_window"],
        default="series_aware",
    )
    parser.add_argument("--save-batch-plot", action="store_true")
    args = parser.parse_args()

    ensure_output_dirs()
    img_dir, csv_path, series_csv_path = resolve_data_paths()
    df = pd.read_csv(csv_path)
    series_meta = pd.read_csv(series_csv_path) if series_csv_path else None

    print("=== Dataset Verification ===")
    print(f"Images root:      {img_dir}")
    print(f"Labels CSV:       {csv_path} ({len(df)} rows, {df['StudyInstanceUID'].nunique()} unique studies)")
    print(f"Series metadata:  {series_csv_path}")

    if "label_source" in df.columns:
        print("\nLabel source distribution:")
        print(df["label_source"].value_counts().to_string())

    print("\nPathology positivity counts:")
    for col in PATHOLOGY_COLS:
        pos = int(df[col].sum())
        pct = pos / len(df) * 100.0
        print(f"  {col:<18} {pos:>4} ({pct:>5.1f}%)")

    study_to_series, uid_map = build_series_index(img_dir)
    matched = sum(1 for uid in df["StudyInstanceUID"].astype(str) if uid in study_to_series or uid in uid_map)
    print(f"\nIndexed studies in folder tree: {len(study_to_series)} (matched to CSV: {matched}/{len(df)})")

    _, eval_tf = get_transforms()
    ds = DiagnosticKneeDataset(
        df,
        study_to_series,
        uid_map,
        label_cols=PATHOLOGY_COLS,
        transform=eval_tf,
        central_slices=args.central_slices,
        strategy=args.strategy,
        series_meta_df=series_meta,
    )
    print(f"Diagnostic slices selected ({args.strategy}, max {args.central_slices}/study): {len(ds)}")

    train_idx, val_idx = make_group_holdout_split(df)
    holdout_audit = audit_split_overlap(
        df.iloc[train_idx]["StudyInstanceUID"],
        df.iloc[val_idx]["StudyInstanceUID"],
        strict=True,
    )
    print(f"\nGroupShuffleSplit audit: {holdout_audit}")

    folds = make_group_kfold_splits(df, n_splits=5)
    for fold_num, (tr_i, va_i) in enumerate(folds, start=1):
        res = audit_split_overlap(
            df.iloc[tr_i]["StudyInstanceUID"],
            df.iloc[va_i]["StudyInstanceUID"],
            strict=True,
        )
        print(f"  GroupKFold Fold {fold_num}: {res}")

    if args.save_batch_plot and len(ds) > 0:
        loader = DataLoader(ds, batch_size=4, shuffle=True, num_workers=0)
        out_fig = FIGURES_DIR / "sample_mri_batch.png"
        save_sample_batch_plot(loader, out_fig)
        print(f"\nSaved sample batch plot to {out_fig}")


if __name__ == "__main__":
    main()
