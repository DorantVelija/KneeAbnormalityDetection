"""Week 8: Plane-restricted input ablation (addresses supervisor feedback to test different inputs).

Trains four ResNet50 models from scratch on the *identical* GroupShuffleSplit(test_size=0.2,
random_state=42) study-grouped holdout used in Week 6/7, varying only which anatomical-plane
series each model is allowed to draw its central slices from:

    all       - current production input: round-robin across Sagittal + Coronal + Axial series
                (series_aware sampling, as used by every other checkpoint in this repo)
    sagittal  - only Sagittal series
    coronal   - only Coronal series
    axial     - only Axial series

Every model sees the same number of central slices per study (--central-slices) and the same
training recipe (FocalLoss, AdamW, CosineAnnealingLR), so differences in holdout AUROC/PR-AUC
are attributable to the *input plane*, not to data volume or optimisation. This directly tests
the Week 7 hypothesis that "off-plane slices" (axial slices with little diagnostic content on
the joint line) hurt the mixed-input model, and whether a single clean plane generalises better.

Output: outputs/metrics/plane_input_ablation.csv, outputs/figures/plane_input_ablation.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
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
    filter_series_by_plane,
    get_transforms,
    resolve_data_paths,
)
from knee_abnormality.losses import build_loss
from knee_abnormality.models import create_model
from knee_abnormality.trainer import fit_model
from knee_abnormality.validation import (
    aggregate_study_predictions,
    audit_split_overlap,
    compute_ece,
    evaluate_multilabel,
    make_group_holdout_split,
    run_inference,
)

PLANE_CONFIGS: dict[str, str | None] = {
    "all": None,
    "sagittal": "Sagittal",
    "coronal": "Coronal",
    "axial": "Axial",
}


def load_labels(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df["StudyInstanceUID"] = df.iloc[:, 0].astype(str)
    label_cols = list(df.columns[2:14])
    if label_cols != PATHOLOGY_COLS:
        raise ValueError(f"Unexpected label columns {label_cols}; expected {PATHOLOGY_COLS}")
    return df


def run_plane_config(
    plane_key: str,
    plane_value: str | None,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    study_to_series: dict,
    uid_map: dict,
    series_meta: pd.DataFrame,
    device: torch.device,
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, dict, int, int]:
    """Train one plane-restricted ResNet50 and return (per_class_metrics, macro_row, n_train_slices, n_val_slices)."""
    filtered_s2s = filter_series_by_plane(study_to_series, series_meta, plane_value)

    train_tf, eval_tf = get_transforms()
    common = dict(
        label_cols=PATHOLOGY_COLS,
        central_slices=args.central_slices,
        strategy="series_aware",
        series_meta_df=series_meta,
    )
    train_ds = DiagnosticKneeDataset(train_df, filtered_s2s, uid_map, transform=train_tf, **common)
    val_ds = DiagnosticKneeDataset(val_df, filtered_s2s, uid_map, transform=eval_tf, **common)
    n_train_studies = len(set(train_ds.study_uids))
    n_val_studies = len(set(val_ds.study_uids))
    print(
        f"\n=== [{plane_key.upper()}] train slices={len(train_ds)} ({n_train_studies} studies) | "
        f"val slices={len(val_ds)} ({n_val_studies} studies) ==="
    )

    dl_kwargs = get_dataloader_kwargs(device, args.num_workers)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, **dl_kwargs)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, **dl_kwargs)

    model = create_model("resnet50", num_classes=len(PATHOLOGY_COLS), pretrained=True, device=device)
    criterion = build_loss("focal")
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))

    ckpt_path = CHECKPOINTS_DIR / f"plane_ablation_resnet50_{plane_key}.pth"
    model, history = fit_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        label_cols=PATHOLOGY_COLS,
        epochs=args.epochs,
        checkpoint_path=ckpt_path,
        scheduler=scheduler,
        pooling=args.pooling,
        tag=f"plane-{plane_key}",
    )
    pd.DataFrame(history).to_csv(METRICS_DIR / f"plane_ablation_history_{plane_key}.csv", index=False)

    uids, slice_true, slice_prob = run_inference(model, val_loader, device)
    s_uids, s_true, s_prob = aggregate_study_predictions(uids, slice_true, slice_prob, pooling=args.pooling)

    per_class = evaluate_multilabel(s_true, s_prob, PATHOLOGY_COLS)
    per_class.insert(0, "Input", plane_key)

    macro = {
        "Input": plane_key,
        "N_Train_Studies": n_train_studies,
        "N_Val_Studies": n_val_studies,
        "N_Train_Slices": len(train_ds),
        "N_Val_Slices": len(val_ds),
        "Macro_AUROC": round(float(per_class["AUROC"].mean()), 4),
        "Macro_PR_AUC": round(float(per_class["PR_AUC"].mean()), 4),
        "Default_Macro_F1": round(float(per_class["Default_F1_0.5"].mean()), 4),
        "Mean_Brier_Score": round(float(per_class["Brier_Score"].mean()), 4),
        "Mean_ECE": round(compute_ece(s_true, s_prob), 4),
    }
    return per_class, macro, len(train_ds), len(val_ds)


def plot_plane_ablation(per_class_map: dict[str, pd.DataFrame], macro_df: pd.DataFrame, save_path: Path) -> None:
    palette = {"all": "#2563eb", "sagittal": "#f59e0b", "coronal": "#10b981", "axial": "#ef4444"}
    names = list(per_class_map.keys())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 6.5), gridspec_kw={"width_ratios": [2.4, 1]})

    x = np.arange(len(PATHOLOGY_COLS))
    width = 0.8 / len(names)
    for i, name in enumerate(names):
        offset = (i - (len(names) - 1) / 2) * width
        ax1.bar(x + offset, per_class_map[name]["AUROC"].values, width, label=name, color=palette.get(name))
    ax1.set_xticks(x)
    ax1.set_xticklabels(PATHOLOGY_COLS, rotation=30, ha="right")
    ax1.set_ylim(0.3, 1.0)
    ax1.axhline(0.5, color="grey", lw=1, ls=":")
    ax1.set_ylabel("Study-level AUROC")
    ax1.set_title("Week 8: Per-Pathology AUROC by Input Plane (Same Holdout, Same Recipe)")
    ax1.legend(loc="lower right")
    ax1.grid(axis="y", alpha=0.3)

    metrics = ["Macro_AUROC", "Macro_PR_AUC", "Default_Macro_F1", "Mean_Brier_Score"]
    mx = np.arange(len(metrics))
    for i, name in enumerate(names):
        row = macro_df[macro_df["Input"] == name].iloc[0]
        vals = [row[m] for m in metrics]
        offset = (i - (len(names) - 1) / 2) * width
        bars = ax2.bar(mx + offset, vals, width, label=name, color=palette.get(name))
        for bar, v in zip(bars, vals):
            ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", fontsize=7, rotation=90)
    ax2.set_xticks(mx)
    ax2.set_xticklabels(["Macro\nAUROC", "Macro\nPR-AUC", "Default\nF1", "Brier\n(lower=better)"])
    ax2.set_ylim(0, 1.1)
    ax2.set_title("Macro Summary by Input Plane")
    ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Week 8: plane-restricted input ablation.")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--central-slices", type=int, default=3)
    parser.add_argument("--pooling", choices=["mean", "max", "top2_mean"], default="mean")
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument(
        "--only", nargs="*", choices=list(PLANE_CONFIGS), default=None,
        help="Run only a subset of plane configs (default: all four).",
    )
    args = parser.parse_args()

    ensure_output_dirs()
    device = get_device(args.device)
    print(f"Week 8 plane-input ablation on device: {device}")

    img_dir, csv_path, series_csv_path = resolve_data_paths()
    df = load_labels(csv_path)
    series_meta = pd.read_csv(series_csv_path) if series_csv_path else None
    study_to_series, uid_map = build_series_index(img_dir)

    train_idx, val_idx = make_group_holdout_split(df, test_size=0.2, random_state=42)
    train_df, val_df = df.iloc[train_idx], df.iloc[val_idx]
    audit = audit_split_overlap(train_df["StudyInstanceUID"], val_df["StudyInstanceUID"], strict=True)
    print(f"Leakage audit passed (same split as Week 6/7): {audit}")

    plane_keys = args.only if args.only else list(PLANE_CONFIGS)

    per_class_map: dict[str, pd.DataFrame] = {}
    macro_rows: list[dict] = []
    for plane_key in plane_keys:
        per_class, macro, _, _ = run_plane_config(
            plane_key, PLANE_CONFIGS[plane_key], train_df, val_df,
            study_to_series, uid_map, series_meta, device, args,
        )
        per_class_map[plane_key] = per_class
        macro_rows.append(macro)
        # Flush partial results after every config so a long run can be inspected early.
        macro_df_partial = pd.DataFrame(macro_rows)
        macro_df_partial.to_csv(METRICS_DIR / "plane_input_ablation_macro.csv", index=False)
        pd.concat(list(per_class_map.values()), ignore_index=True).to_csv(
            METRICS_DIR / "plane_input_ablation_per_class.csv", index=False
        )

    macro_df = pd.DataFrame(macro_rows)
    if len(per_class_map) > 1:
        plot_plane_ablation(per_class_map, macro_df, FIGURES_DIR / "plane_input_ablation.png")
        print(f"Saved {FIGURES_DIR / 'plane_input_ablation.png'}")

    print("\n=== WEEK 8 PLANE-INPUT ABLATION (STUDY-LEVEL HOLDOUT) ===")
    print(macro_df.to_string(index=False))
    print(f"\nSaved {METRICS_DIR / 'plane_input_ablation_macro.csv'}")
    print(f"Saved {METRICS_DIR / 'plane_input_ablation_per_class.csv'}")


if __name__ == "__main__":
    main()
