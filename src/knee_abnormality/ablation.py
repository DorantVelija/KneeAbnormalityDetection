"""Reusable ensemble/OOF-blending and ablation-reporting logic, shared by any script that
compares multiple architectures on the same holdout or K-fold OOF predictions (originally
embedded in scripts/benchmark_densenet_ensemble.py).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .config import PATHOLOGY_COLS
from .validation import aggregate_study_predictions, compute_ece, evaluate_multilabel


def bootstrap_macro_auroc(
    y_true: np.ndarray, y_prob: np.ndarray, n_boot: int = 1000, seed: int = 42
) -> tuple[float, float]:
    """Study-level bootstrap 95% CI for macro AUROC."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    scores = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        aucs = [
            roc_auc_score(y_true[idx, c], y_prob[idx, c])
            for c in range(y_true.shape[1])
            if len(np.unique(y_true[idx, c])) == 2
        ]
        if aucs:
            scores.append(np.mean(aucs))
    return float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))


def summarize_model(
    name: str, y_true: np.ndarray, y_prob: np.ndarray, thresholds: np.ndarray, n_boot: int,
    label_cols: list[str] = PATHOLOGY_COLS,
) -> tuple[pd.DataFrame, dict]:
    """Per-class metrics table plus one macro summary row (with bootstrap CI) for one model."""
    per_class = evaluate_multilabel(y_true, y_prob, label_cols, thresholds=thresholds)
    per_class.insert(0, "Model", name)
    lo, hi = bootstrap_macro_auroc(y_true, y_prob, n_boot=n_boot) if n_boot > 0 else (np.nan, np.nan)
    macro = {
        "Model": name,
        "Pathology": "MACRO",
        "Support_Positives": int(y_true.sum()),
        "Prevalence": round(float(y_true.mean()), 4),
        "AUROC": round(float(per_class["AUROC"].mean()), 4),
        "PR_AUC": round(float(per_class["PR_AUC"].mean()), 4),
        "Default_F1_0.5": round(float(per_class["Default_F1_0.5"].mean()), 4),
        "Applied_Threshold": np.nan,
        "Calibrated_F1": round(float(per_class["Calibrated_F1"].mean()), 4),
        "Brier_Score": round(float(per_class["Brier_Score"].mean()), 4),
        "ECE": round(compute_ece(y_true, y_prob), 4),
        "AUROC_CI95_Low": round(lo, 4),
        "AUROC_CI95_High": round(hi, 4),
    }
    return per_class, macro


def plot_ablation(
    per_class_map: dict[str, pd.DataFrame], macro_df: pd.DataFrame, save_path: Path,
    label_cols: list[str] = PATHOLOGY_COLS,
) -> None:
    """Two-panel figure: per-pathology AUROC and macro metric comparison."""
    palette = {"ResNet50": "#2563eb", "DenseNet121": "#f59e0b", "Ensemble": "#10b981"}
    names = list(per_class_map.keys())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 6.5), gridspec_kw={"width_ratios": [2.4, 1]})

    x = np.arange(len(label_cols))
    width = 0.8 / len(names)
    for i, name in enumerate(names):
        offset = (i - (len(names) - 1) / 2) * width
        ax1.bar(x + offset, per_class_map[name]["AUROC"].values, width, label=name, color=palette.get(name))
    ax1.set_xticks(x)
    ax1.set_xticklabels(label_cols, rotation=30, ha="right")
    ax1.set_ylim(0.4, 1.0)
    ax1.axhline(0.5, color="grey", lw=1, ls=":")
    ax1.set_ylabel("Study-level AUROC")
    ax1.set_title("Per-Pathology AUROC on GroupShuffleSplit(0.2, seed=42) Holdout")
    ax1.legend(loc="lower right")
    ax1.grid(axis="y", alpha=0.3)

    metrics = ["AUROC", "PR_AUC", "Calibrated_F1", "Brier_Score"]
    mx = np.arange(len(metrics))
    for i, name in enumerate(names):
        row = macro_df[macro_df["Model"] == name].iloc[0]
        vals = [row[m] for m in metrics]
        offset = (i - (len(names) - 1) / 2) * width
        bars = ax2.bar(mx + offset, vals, width, label=name, color=palette.get(name))
        for bar, v in zip(bars, vals):
            ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", fontsize=7, rotation=90)
        if not np.isnan(row.get("AUROC_CI95_Low", np.nan)):
            ax2.errorbar(
                mx[0] + offset,
                row["AUROC"],
                yerr=[[row["AUROC"] - row["AUROC_CI95_Low"]], [row["AUROC_CI95_High"] - row["AUROC"]]],
                fmt="none",
                ecolor="black",
                capsize=3,
            )
    ax2.set_xticks(mx)
    ax2.set_xticklabels(["Macro AUROC\n(95% CI)", "Macro\nPR-AUC", "Calibrated\nF1", "Brier\n(lower=better)"])
    ax2.set_ylim(0, 1.1)
    ax2.set_title("Macro Summary")
    ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def load_oof(npz_path: Path) -> dict:
    """Load a saved K-fold OOF predictions .npz (as written by trainer.run_kfold_experiment)."""
    data = np.load(npz_path, allow_pickle=True)
    return {k: data[k] for k in data.files}


def recompute_study_oof_for_pooling(oof: dict, pooling: str):
    """Pool slice-level OOF predictions per study while preserving fold assignments."""
    fold_map = {str(u): int(f) for u, f in zip(oof["slice_uids"], oof["slice_folds"])}
    uids, y_true, y_prob = aggregate_study_predictions(
        oof["slice_uids"], oof["slice_true"], oof["slice_prob"], pooling=pooling
    )
    fold_ids = np.array([fold_map[str(u)] for u in uids], dtype=np.int32)
    return uids, y_true, y_prob, fold_ids


def align_oof_by_study(res_oof: dict, dense_oof: dict, pooling: str):
    """Pool two architectures' OOF predictions to study level and align them to the same
    study order, so their probabilities can be blended index-for-index."""
    r_uids, r_true, r_prob, r_folds = recompute_study_oof_for_pooling(res_oof, pooling)
    d_uids, _, d_prob, _ = recompute_study_oof_for_pooling(dense_oof, pooling)
    dense_idx = {str(u): i for i, u in enumerate(d_uids)}
    aligned_indices = [dense_idx[str(u)] for u in r_uids]
    return r_uids, r_true, r_prob, d_prob[aligned_indices], r_folds


def select_nested_blend_weight(y_true, p_res, p_dense, fold_ids):
    """Choose a ResNet/DenseNet soft-voting blend weight on train-OOF folds only, so the
    chosen weight is never fit on the same fold it is then scored on (leak-free blending)."""
    blended = np.zeros_like(p_res)
    chosen_weights = []
    grid = np.linspace(0.0, 1.0, 11)
    for fold in sorted(np.unique(fold_ids)):
        val_mask = fold_ids == fold
        tr_mask = ~val_mask
        best_w, best_auc = 0.5, -1.0
        for w in grid:
            cand = w * p_res[tr_mask] + (1.0 - w) * p_dense[tr_mask]
            aucs = [
                roc_auc_score(y_true[tr_mask, c], cand[:, c])
                for c in range(y_true.shape[1])
                if len(np.unique(y_true[tr_mask, c])) >= 2
            ]
            mean_auc = float(np.mean(aucs))
            if mean_auc > best_auc:
                best_auc, best_w = mean_auc, float(w)
        chosen_weights.append(best_w)
        blended[val_mask] = best_w * p_res[val_mask] + (1.0 - best_w) * p_dense[val_mask]
    return float(np.mean(chosen_weights)), blended
