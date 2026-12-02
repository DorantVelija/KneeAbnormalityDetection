"""Leak-free study-grouped validation, calibration, subgroup audit, and plotting."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
import torch


def make_group_holdout_split(
    df: pd.DataFrame,
    group_col: str = "StudyInstanceUID",
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Create a deterministic, zero-leakage study-grouped train/val index split."""
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    groups = df[group_col].astype(str).values
    train_idx, val_idx = next(gss.split(df, groups=groups))
    return train_idx, val_idx


def make_group_kfold_splits(
    df: pd.DataFrame,
    n_splits: int = 5,
    group_col: str = "StudyInstanceUID",
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Create deterministic K-Fold splits grouped strictly by StudyInstanceUID."""
    gkf = GroupKFold(n_splits=n_splits)
    groups = df[group_col].astype(str).values
    return list(gkf.split(df, groups=groups))


def audit_split_overlap(
    train_uids: Iterable[str],
    val_uids: Iterable[str],
    strict: bool = True,
) -> dict[str, float | int]:
    """Verify zero patient/study overlap between training and validation sets."""
    train_set = set(str(u) for u in train_uids)
    val_set = set(str(u) for u in val_uids)
    overlap = train_set & val_set
    val_total = len(val_set)
    overlap_pct = (len(overlap) / val_total * 100.0) if val_total else 0.0

    if strict and overlap:
        raise AssertionError(
            f"Data leakage detected: {len(overlap)}/{val_total} "
            f"({overlap_pct:.1f}%) validation studies appear in training."
        )

    return {
        "train_studies": len(train_set),
        "val_studies": val_total,
        "overlap_studies": len(overlap),
        "overlap_pct": round(overlap_pct, 2),
    }


def run_inference(
    model: torch.nn.Module,
    loader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run model inference and return (study_uids, y_true, y_prob)."""
    model.eval()
    all_uids: list[str] = []
    all_targets: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []

    use_autocast = device.type == "cuda"
    with torch.no_grad():
        for images, labels, uids in loader:
            images = images.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_autocast):
                logits = model(images)
                probs = torch.sigmoid(logits)
            all_probs.append(probs.cpu().numpy())
            all_targets.append(labels.numpy())
            all_uids.extend(list(uids))

    return (
        np.array(all_uids, dtype=object),
        np.vstack(all_targets),
        np.vstack(all_probs),
    )


def aggregate_study_predictions(
    study_uids: np.ndarray,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    pooling: str = "mean",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pool slice-level probabilities into study-level (patient-level) predictions."""
    order: dict[str, list[int]] = {}
    for idx, uid in enumerate(study_uids):
        order.setdefault(str(uid), []).append(idx)

    unique_uids = []
    agg_true = []
    agg_prob = []

    for uid, indices in order.items():
        unique_uids.append(uid)
        agg_true.append(y_true[indices[0]])
        slice_probs = y_prob[indices]
        if pooling == "mean":
            pooled = slice_probs.mean(axis=0)
        elif pooling == "max":
            pooled = slice_probs.max(axis=0)
        elif pooling == "top2_mean":
            k = min(2, len(slice_probs))
            top_k = np.sort(slice_probs, axis=0)[-k:]
            pooled = top_k.mean(axis=0)
        else:
            raise ValueError(f"Unknown pooling='{pooling}'. Use 'mean', 'max', or 'top2_mean'.")
        agg_prob.append(pooled)

    return np.array(unique_uids, dtype=object), np.vstack(agg_true), np.vstack(agg_prob)


def fit_optimal_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    grid: np.ndarray | None = None,
) -> np.ndarray:
    """Fit per-pathology probability thresholds maximizing F1 (run on OOF/train only)."""
    if grid is None:
        grid = np.arange(0.15, 0.86, 0.05)

    thresholds = []
    for i in range(y_true.shape[1]):
        yt = y_true[:, i]
        yp = y_prob[:, i]
        best_t, best_f1 = 0.5, -1.0
        for t in grid:
            score = f1_score(yt, (yp >= t).astype(int), zero_division=0)
            if score > best_f1:
                best_f1 = score
                best_t = float(t)
        thresholds.append(round(best_t, 2))
    return np.array(thresholds, dtype=np.float32)


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error across uniform probability bins."""
    yt = y_true.ravel()
    yp = y_prob.ravel()
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    total = len(yt)
    if total == 0:
        return 0.0
    for low, high in zip(bins[:-1], bins[1:]):
        if high == 1.0:
            mask = (yp >= low) & (yp <= high)
        else:
            mask = (yp >= low) & (yp < high)
        count = int(mask.sum())
        if count > 0:
            acc = float(yt[mask].mean())
            conf = float(yp[mask].mean())
            ece += (count / total) * abs(acc - conf)
    return float(ece)


def evaluate_multilabel(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    label_cols: list[str],
    thresholds: np.ndarray | None = None,
) -> pd.DataFrame:
    """Compute AUROC, PR-AUC, F1 (default & calibrated), Brier score, and ECE per class."""
    if thresholds is None:
        thresholds = np.full(len(label_cols), 0.5, dtype=np.float32)

    rows = []
    for i, col in enumerate(label_cols):
        yt = y_true[:, i]
        yp = y_prob[:, i]
        thresh = float(thresholds[i])

        has_both = len(np.unique(yt)) >= 2
        auroc = roc_auc_score(yt, yp) if has_both else np.nan
        prauc = average_precision_score(yt, yp) if has_both else np.nan
        default_f1 = f1_score(yt, (yp >= 0.5).astype(int), zero_division=0)
        cal_f1 = f1_score(yt, (yp >= thresh).astype(int), zero_division=0)
        brier = brier_score_loss(yt, yp)
        ece = compute_ece(yt, yp, n_bins=10)

        rows.append(
            {
                "Pathology": col,
                "Support_Positives": int(yt.sum()),
                "Prevalence": round(float(yt.mean()), 4),
                "AUROC": round(float(auroc), 4) if not np.isnan(auroc) else np.nan,
                "PR_AUC": round(float(prauc), 4) if not np.isnan(prauc) else np.nan,
                "Default_F1_0.5": round(float(default_f1), 4),
                "Applied_Threshold": round(thresh, 2),
                "Calibrated_F1": round(float(cal_f1), 4),
                "Brier_Score": round(float(brier), 4),
                "ECE": round(float(ece), 4),
            }
        )

    return pd.DataFrame(rows)


def evaluate_nested_oof(
    study_uids: np.ndarray,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    fold_ids: np.ndarray,
    label_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Evaluate K-Fold OOF predictions with zero-leakage nested threshold calibration."""
    unique_folds = sorted(np.unique(fold_ids))
    fold_summaries = []
    oof_calibrated_preds = np.zeros_like(y_true, dtype=int)

    for fold in unique_folds:
        val_mask = fold_ids == fold
        train_mask = ~val_mask
        oof_thresholds = fit_optimal_thresholds(y_true[train_mask], y_prob[train_mask])
        fold_df = evaluate_multilabel(
            y_true[val_mask], y_prob[val_mask], label_cols, thresholds=oof_thresholds
        )
        oof_calibrated_preds[val_mask] = (y_prob[val_mask] >= oof_thresholds).astype(int)

        fold_summaries.append(
            {
                "Fold": int(fold),
                "N_Studies": int(len(np.unique(study_uids[val_mask]))),
                "Macro_AUROC": round(float(fold_df["AUROC"].mean()), 4),
                "Macro_PR_AUC": round(float(fold_df["PR_AUC"].mean()), 4),
                "Default_Macro_F1": round(float(fold_df["Default_F1_0.5"].mean()), 4),
                "OOF_Calibrated_Macro_F1": round(float(fold_df["Calibrated_F1"].mean()), 4),
                "Mean_Brier_Score": round(float(fold_df["Brier_Score"].mean()), 4),
                "Mean_ECE": round(float(fold_df["ECE"].mean()), 4),
            }
        )

    global_thresholds = fit_optimal_thresholds(y_true, y_prob)
    overall_df = evaluate_multilabel(y_true, y_prob, label_cols, thresholds=global_thresholds)

    # Replace Calibrated_F1 with unbiased nested-OOF F1 per class
    nested_f1s = [
        round(float(f1_score(y_true[:, i], oof_calibrated_preds[:, i], zero_division=0)), 4)
        for i in range(len(label_cols))
    ]
    overall_df["Nested_OOF_F1"] = nested_f1s

    return pd.DataFrame(fold_summaries), overall_df, global_thresholds


def evaluate_by_label_source(
    df: pd.DataFrame,
    study_uids: np.ndarray,
    study_y_true: np.ndarray,
    study_y_prob: np.ndarray,
    label_cols: list[str],
    thresholds: np.ndarray,
) -> pd.DataFrame:
    """Compare validation metrics on gold radiologist labels vs LLM pseudo-labels."""
    if "label_source" not in df.columns:
        return pd.DataFrame()

    source_map = (
        df.drop_duplicates("StudyInstanceUID")
        .set_index("StudyInstanceUID")["label_source"]
        .to_dict()
    )
    sources = np.array([source_map.get(str(u), "unknown") for u in study_uids])

    rows = []
    for src in ("gold", "pseudo"):
        mask = sources == src
        if mask.sum() == 0:
            continue
        metrics_df = evaluate_multilabel(
            study_y_true[mask],
            study_y_prob[mask],
            label_cols,
            thresholds=thresholds,
        )
        rows.append(
            {
                "Label_Source": src,
                "N_Studies": int(mask.sum()),
                "Macro_AUROC": round(float(metrics_df["AUROC"].mean()), 4),
                "Macro_PR_AUC": round(float(metrics_df["PR_AUC"].mean()), 4),
                "Default_Macro_F1": round(float(metrics_df["Default_F1_0.5"].mean()), 4),
                "Calibrated_Macro_F1": round(float(metrics_df["Calibrated_F1"].mean()), 4),
                "Mean_Brier_Score": round(float(metrics_df["Brier_Score"].mean()), 4),
                "Mean_ECE": round(float(metrics_df["ECE"].mean()), 4),
            }
        )
    return pd.DataFrame(rows)


def plot_roc_and_pr(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    label_cols: list[str],
    save_path: str | Path,
    title_prefix: str = "",
) -> None:
    """Plot per-pathology ROC and Precision-Recall curves side by side."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
    colors = plt.cm.tab20(np.linspace(0, 1, len(label_cols)))

    for i, (col, color) in enumerate(zip(label_cols, colors)):
        yt = y_true[:, i]
        yp = y_prob[:, i]
        if len(np.unique(yt)) < 2:
            continue

        fpr, tpr, _ = roc_curve(yt, yp)
        auroc = roc_auc_score(yt, yp)
        ax1.plot(fpr, tpr, color=color, lw=1.8, label=f"{col[:18]} (AUC={auroc:.3f})")

        prec, rec, _ = precision_recall_curve(yt, yp)
        ap = average_precision_score(yt, yp)
        ax2.plot(rec, prec, color=color, lw=1.8, label=f"{col[:18]} (AP={ap:.3f})")

    prefix = f"{title_prefix} - " if title_prefix else ""
    ax1.plot([0, 1], [0, 1], "k--", lw=1)
    ax1.set_title(f"{prefix}Multi-Label ROC Curves")
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate")
    ax1.legend(loc="lower right", fontsize=8)
    ax1.grid(alpha=0.3)

    ax2.set_title(f"{prefix}Precision-Recall Curves")
    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision")
    ax2.legend(loc="upper right", fontsize=8)
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def plot_calibration_curves(
    model_probs: dict[str, tuple[np.ndarray, np.ndarray]],
    save_path: str | Path,
) -> None:
    """Plot reliability diagram comparing one or more models."""
    plt.figure(figsize=(8, 6))
    plt.plot([0, 1], [0, 1], "k--", label="Perfect Calibration")
    palette = ["#1f77b4", "#2ca02c", "#d62728", "#9467bd"]

    for idx, (name, (yt, yp)) in enumerate(model_probs.items()):
        prob_true, prob_pred = calibration_curve(
            yt.ravel(), yp.ravel(), n_bins=10, strategy="uniform"
        )
        brier = brier_score_loss(yt.ravel(), yp.ravel())
        ece = compute_ece(yt, yp, n_bins=10)
        color = palette[idx % len(palette)]
        plt.plot(
            prob_pred,
            prob_true,
            "s-",
            color=color,
            lw=2,
            label=f"{name} (Brier={brier:.4f}, ECE={ece:.4f})",
        )

    plt.title("Study-Level Probability Calibration Curve")
    plt.xlabel("Mean Predicted Probability")
    plt.ylabel("Observed Positive Fraction")
    plt.legend(loc="upper left")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def plot_kfold_summary(
    fold_df: pd.DataFrame,
    save_path: str | Path,
    title: str = "5-Fold Study-Grouped Cross-Validation Stability",
) -> None:
    """Plot per-fold AUROC and nested-OOF calibrated F1."""
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    x = np.arange(len(fold_df))
    width = 0.35

    f1_col = (
        "OOF_Calibrated_Macro_F1"
        if "OOF_Calibrated_Macro_F1" in fold_df.columns
        else "Calibrated_Macro_F1"
    )
    ax.bar(x - width / 2, fold_df["Macro_AUROC"], width, label="Macro AUROC", color="#1f77b4")
    ax.bar(x + width / 2, fold_df[f1_col], width, label="OOF Calibrated F1", color="#2ca02c")

    mean_auc, std_auc = fold_df["Macro_AUROC"].mean(), fold_df["Macro_AUROC"].std()
    mean_f1, std_f1 = fold_df[f1_col].mean(), fold_df[f1_col].std()
    ax.axhline(mean_auc, color="#1f77b4", linestyle="--", alpha=0.75, label=f"Mean AUROC: {mean_auc:.3f} ± {std_auc:.3f}")
    ax.axhline(mean_f1, color="#2ca02c", linestyle="--", alpha=0.75, label=f"Mean F1: {mean_f1:.3f} ± {std_f1:.3f}")

    ax.set_ylabel("Score")
    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels([f"Fold {f}" for f in fold_df["Fold"]])
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower right")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def plot_model_comparison_bars(
    per_class_metrics: dict[str, pd.DataFrame],
    metric_col: str,
    save_path: str | Path,
    title: str,
) -> None:
    """Plot grouped bar chart comparing models across all 12 knee pathologies."""
    model_names = list(per_class_metrics.keys())
    pathologies = per_class_metrics[model_names[0]]["Pathology"].tolist()
    x = np.arange(len(pathologies))
    width = 0.8 / max(1, len(model_names))
    palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

    fig, ax = plt.subplots(figsize=(14, 6))
    for i, name in enumerate(model_names):
        vals = per_class_metrics[name][metric_col].values
        offset = (i - (len(model_names) - 1) / 2) * width
        ax.bar(x + offset, vals, width, label=name, color=palette[i % len(palette)])

    ax.set_xticks(x)
    ax.set_xticklabels(pathologies, rotation=30, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel(metric_col)
    ax.set_title(title)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()
