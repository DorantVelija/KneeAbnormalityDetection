"""Week 6: DenseNet121 vs ResNet50 vs Soft-Voting Ensemble architectural ablation.

Modes
-----
holdout (default)
    Trains DenseNet121 (ImageNet DEFAULT weights, 12-logit head) for 4 epochs with FocalLoss,
    AdamW(lr=1e-4), CosineAnnealingLR and FP16 AMP on CUDA on the GroupShuffleSplit(test_size=0.2,
    random_state=42) study-grouped training split, saves outputs/checkpoints/best_densenet121_model.pth,
    then evaluates ResNet50, DenseNet121 and a soft-voting ensemble (0.5 * p_resnet + 0.5 * p_densenet)
    on the exact same holdout studies.
    Outputs: outputs/metrics/ablation_ensemble_metrics.csv, outputs/figures/ablation_comparison.png

kfold
    Original controlled 5-fold GroupKFold OOF benchmark with nested blend-weight selection.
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
from sklearn.metrics import roc_auc_score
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
from knee_abnormality.data import DiagnosticKneeDataset, build_series_index, get_transforms, resolve_data_paths
from knee_abnormality.inference import find_checkpoint, load_thresholds
from knee_abnormality.losses import FocalLoss
from knee_abnormality.models import create_model, load_checkpoint
from knee_abnormality.trainer import fit_model, run_kfold_experiment
from knee_abnormality.validation import (
    aggregate_study_predictions,
    audit_split_overlap,
    compute_ece,
    evaluate_by_label_source,
    evaluate_multilabel,
    evaluate_nested_oof,
    make_group_holdout_split,
    plot_calibration_curves,
    plot_model_comparison_bars,
    plot_roc_and_pr,
    run_inference,
)

DENSENET_CKPT = CHECKPOINTS_DIR / "best_densenet121_model.pth"
RESNET_HOLDOUT_CKPT = CHECKPOINTS_DIR / "best_resnet50_holdout.pth"


# ---------------------------------------------------------------------------
# Holdout ablation (default mode)
# ---------------------------------------------------------------------------


def load_labels(csv_path: Path) -> pd.DataFrame:
    """Load labels with StudyInstanceUID in column 0 and 12 pathologies in columns 2:14."""
    df = pd.read_csv(csv_path)
    df["StudyInstanceUID"] = df.iloc[:, 0].astype(str)
    label_cols = list(df.columns[2:14])
    if label_cols != PATHOLOGY_COLS:
        raise ValueError(f"Unexpected label columns {label_cols}; expected {PATHOLOGY_COLS}")
    return df


def build_holdout_loaders(args: argparse.Namespace, device: torch.device):
    """Build the GroupShuffleSplit(0.2, 42) train/holdout loaders shared by every model."""
    img_dir, csv_path, series_csv_path = resolve_data_paths()
    df = load_labels(csv_path)
    series_meta = pd.read_csv(series_csv_path) if series_csv_path else None
    study_to_series, uid_map = build_series_index(img_dir)

    train_idx, val_idx = make_group_holdout_split(df, test_size=0.2, random_state=42)
    train_df, val_df = df.iloc[train_idx], df.iloc[val_idx]
    audit = audit_split_overlap(train_df["StudyInstanceUID"], val_df["StudyInstanceUID"], strict=True)
    print(f"Leakage audit passed: {audit}")

    train_tf, eval_tf = get_transforms()
    common = dict(
        label_cols=PATHOLOGY_COLS,
        central_slices=args.central_slices,
        strategy=args.strategy,
        series_meta_df=series_meta,
    )
    train_ds = DiagnosticKneeDataset(train_df, study_to_series, uid_map, transform=train_tf, **common)
    val_ds = DiagnosticKneeDataset(val_df, study_to_series, uid_map, transform=eval_tf, **common)
    print(f"Train slices: {len(train_ds)} | Holdout slices: {len(val_ds)}")

    dl_kwargs = get_dataloader_kwargs(device, args.num_workers)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, **dl_kwargs)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, **dl_kwargs)
    return df, train_loader, val_loader


def train_holdout_model(arch, train_loader, val_loader, device, args, checkpoint_path: Path):
    """Train one backbone with the shared Week 6 recipe and save its best holdout checkpoint."""
    model = create_model(arch, num_classes=len(PATHOLOGY_COLS), pretrained=True, device=device)
    criterion = FocalLoss(alpha=0.25, gamma=2.0).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))
    model, history = fit_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        label_cols=PATHOLOGY_COLS,
        epochs=args.epochs,
        checkpoint_path=checkpoint_path,
        scheduler=scheduler,
        pooling=args.pooling,
        tag=arch,
    )
    pd.DataFrame(history).to_csv(METRICS_DIR / f"ablation_history_{arch}.csv", index=False)
    return model


def bootstrap_macro_auroc(y_true: np.ndarray, y_prob: np.ndarray, n_boot: int = 1000, seed: int = 42):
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


def summarize_model(name: str, y_true: np.ndarray, y_prob: np.ndarray, thresholds: np.ndarray, n_boot: int):
    per_class = evaluate_multilabel(y_true, y_prob, PATHOLOGY_COLS, thresholds=thresholds)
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


def plot_ablation(per_class_map: dict[str, pd.DataFrame], macro_df: pd.DataFrame, save_path: Path) -> None:
    """Two-panel figure: per-pathology AUROC and macro metric comparison."""
    palette = {"ResNet50": "#2563eb", "DenseNet121": "#f59e0b", "Ensemble": "#10b981"}
    names = list(per_class_map.keys())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 6.5), gridspec_kw={"width_ratios": [2.4, 1]})

    x = np.arange(len(PATHOLOGY_COLS))
    width = 0.8 / len(names)
    for i, name in enumerate(names):
        offset = (i - (len(names) - 1) / 2) * width
        ax1.bar(x + offset, per_class_map[name]["AUROC"].values, width, label=name, color=palette.get(name))
    ax1.set_xticks(x)
    ax1.set_xticklabels(PATHOLOGY_COLS, rotation=30, ha="right")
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


def run_holdout_ablation(args: argparse.Namespace) -> None:
    device = get_device(args.device)
    print(f"Week 6 holdout ablation (ResNet50 vs DenseNet121 vs Soft-Voting Ensemble) on: {device}")
    if device.type != "cuda" and not args.allow_cpu_training and not args.eval_only:
        print("ERROR: no CUDA device detected. Training is intended for the RTX 5070; "
              "pass --allow-cpu-training to train anyway or --eval-only to evaluate existing checkpoints.")
        sys.exit(1)
    if args.eval_only and not DENSENET_CKPT.exists():
        print(f"ERROR: --eval-only requires {DENSENET_CKPT}")
        sys.exit(1)
    if args.eval_only and args.retrain_resnet:
        print("ERROR: --eval-only and --retrain-resnet are mutually exclusive.")
        sys.exit(1)

    df, train_loader, val_loader = build_holdout_loaders(args, device)

    # --- DenseNet121 ---
    if args.eval_only:
        dense = create_model("densenet121", num_classes=len(PATHOLOGY_COLS), pretrained=False, device=device)
        load_checkpoint(dense, DENSENET_CKPT, device)
        print(f"Loaded DenseNet121 from {DENSENET_CKPT}")
    else:
        dense = train_holdout_model("densenet121", train_loader, val_loader, device, args, DENSENET_CKPT)

    # --- ResNet50 ---
    if args.retrain_resnet:
        resnet = train_holdout_model("resnet50", train_loader, val_loader, device, args, RESNET_HOLDOUT_CKPT)
        resnet_ckpt = RESNET_HOLDOUT_CKPT
    else:
        resnet_ckpt = args.resnet_checkpoint or find_checkpoint("resnet50")
        if resnet_ckpt is None:
            raise FileNotFoundError("No ResNet50 checkpoint found; run with --retrain-resnet.")
        resnet = create_model("resnet50", num_classes=len(PATHOLOGY_COLS), pretrained=False, device=device)
        load_checkpoint(resnet, resnet_ckpt, device)
        print(f"Loaded ResNet50 from {resnet_ckpt}")
        if Path(resnet_ckpt).name != RESNET_HOLDOUT_CKPT.name:
            print("WARNING: this ResNet50 checkpoint was NOT trained on the GroupShuffleSplit(42) "
                  "training split (legacy row-level split or K-fold). Holdout metrics for ResNet50 "
                  "and the Ensemble may be optimistically biased. Use --retrain-resnet for a leak-free ablation.")

    # --- Inference on the identical holdout loader ---
    uids, slice_true, p_res_slice = run_inference(resnet, val_loader, device)
    uids_d, _, p_dense_slice = run_inference(dense, val_loader, device)
    assert list(uids) == list(uids_d), "Holdout ordering mismatch between models."
    p_ens_slice = 0.5 * p_res_slice + 0.5 * p_dense_slice

    np.savez_compressed(
        METRICS_DIR / "holdout_predictions.npz",
        slice_uids=uids,
        slice_true=slice_true,
        p_resnet=p_res_slice,
        p_densenet=p_dense_slice,
        p_ensemble=p_ens_slice,
    )

    thresholds = load_thresholds()
    per_class_map, macro_rows, all_rows = {}, [], []
    study_probs = {}
    for name, slice_prob in (("ResNet50", p_res_slice), ("DenseNet121", p_dense_slice), ("Ensemble", p_ens_slice)):
        s_uids, s_true, s_prob = aggregate_study_predictions(uids, slice_true, slice_prob, pooling=args.pooling)
        study_probs[name] = s_prob
        per_class, macro = summarize_model(name, s_true, s_prob, thresholds, args.n_bootstrap)
        per_class_map[name] = per_class
        macro_rows.append(macro)
        all_rows.append(per_class)

    macro_df = pd.DataFrame(macro_rows)
    out_df = pd.concat(all_rows + [macro_df], ignore_index=True)
    out_df.insert(1, "Resnet_Checkpoint", Path(resnet_ckpt).name)
    out_df.insert(2, "Pooling", args.pooling)
    out_csv = METRICS_DIR / "ablation_ensemble_metrics.csv"
    out_df.to_csv(out_csv, index=False)

    plot_ablation(per_class_map, macro_df, FIGURES_DIR / "ablation_comparison.png")
    plot_calibration_curves(
        {name: (s_true, p) for name, p in study_probs.items()},
        FIGURES_DIR / "ablation_calibration.png",
    )

    sub_rows = []
    for name, p in study_probs.items():
        sub = evaluate_by_label_source(df, s_uids, s_true, p, PATHOLOGY_COLS, thresholds)
        if not sub.empty:
            sub.insert(0, "Model", name)
            sub_rows.append(sub)
    if sub_rows:
        pd.concat(sub_rows, ignore_index=True).to_csv(METRICS_DIR / "ablation_gold_vs_pseudo.csv", index=False)

    print("\n=== WEEK 6 HOLDOUT ABLATION (STUDY-LEVEL, n=%d studies) ===" % len(s_uids))
    print(macro_df.to_string(index=False))
    print(f"\nSaved {out_csv}")
    print(f"Saved {FIGURES_DIR / 'ablation_comparison.png'}")


# ---------------------------------------------------------------------------
# 5-fold GroupKFold OOF benchmark (--mode kfold)
# ---------------------------------------------------------------------------


def _load_oof(npz_path: Path) -> dict:
    data = np.load(npz_path, allow_pickle=True)
    return {k: data[k] for k in data.files}


def _recompute_study_oof_for_pooling(oof: dict, pooling: str):
    """Pool slice-level OOF predictions per study while preserving fold assignments."""
    fold_map = {str(u): int(f) for u, f in zip(oof["slice_uids"], oof["slice_folds"])}
    uids, y_true, y_prob = aggregate_study_predictions(
        oof["slice_uids"], oof["slice_true"], oof["slice_prob"], pooling=pooling
    )
    fold_ids = np.array([fold_map[str(u)] for u in uids], dtype=np.int32)
    return uids, y_true, y_prob, fold_ids


def _align_oof_by_study(res_oof: dict, dense_oof: dict, pooling: str):
    r_uids, r_true, r_prob, r_folds = _recompute_study_oof_for_pooling(res_oof, pooling)
    d_uids, _, d_prob, _ = _recompute_study_oof_for_pooling(dense_oof, pooling)
    dense_idx = {str(u): i for i, u in enumerate(d_uids)}
    aligned_indices = [dense_idx[str(u)] for u in r_uids]
    return r_uids, r_true, r_prob, d_prob[aligned_indices], r_folds


def _select_nested_blend_weight(y_true, p_res, p_dense, fold_ids):
    """Choose ResNet weight on train-OOF folds only so ensemble blending stays leak-free."""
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


def run_kfold_benchmark(args: argparse.Namespace) -> None:
    device = get_device(args.device)
    print(f"Running Week 6 5-fold benchmark (ResNet50 vs DenseNet121 + Ensemble) on: {device}")

    img_dir, csv_path, series_csv_path = resolve_data_paths()
    df = load_labels(csv_path)
    series_meta = pd.read_csv(series_csv_path) if series_csv_path else None

    res_oof_path = args.load_resnet_oof or (METRICS_DIR / "oof_resnet50.npz")
    dense_oof_path = args.load_densenet_oof or (METRICS_DIR / "oof_densenet121.npz")
    load_res = args.load_resnet_oof is not None and res_oof_path.exists()
    load_dense = args.load_densenet_oof is not None and dense_oof_path.exists()

    study_to_series, uid_map = build_series_index(img_dir) if not (load_res and load_dense) else ({}, {})

    common = dict(
        df=df, study_to_series=study_to_series, uid_map=uid_map, series_meta=series_meta,
        label_cols=PATHOLOGY_COLS, device=device, epochs=args.epochs, batch_size=args.batch_size,
        lr=args.lr, loss_name="focal", central_slices=args.central_slices, strategy=args.strategy,
        pooling=args.pooling, n_splits=5, num_workers=args.num_workers,
    )
    if load_res:
        print(f"Loading precomputed ResNet50 OOF predictions from {res_oof_path}")
        res_oof = _load_oof(res_oof_path)
    else:
        res_oof = run_kfold_experiment(
            arch="resnet50", checkpoint_path=CHECKPOINTS_DIR / "best_kfold_resnet50.pth",
            oof_path=METRICS_DIR / "oof_resnet50.npz", **common,
        )
    if load_dense:
        print(f"Loading precomputed DenseNet121 OOF predictions from {dense_oof_path}")
        dense_oof = _load_oof(dense_oof_path)
    else:
        dense_oof = run_kfold_experiment(
            arch="densenet121", checkpoint_path=CHECKPOINTS_DIR / "best_kfold_densenet121.pth",
            oof_path=METRICS_DIR / "oof_densenet121.npz", **common,
        )

    uids, y_true, p_res, p_dense, fold_ids = _align_oof_by_study(res_oof, dense_oof, args.pooling)
    avg_weight, p_ens = _select_nested_blend_weight(y_true, p_res, p_dense, fold_ids)
    print(f"\nNested OOF blend -> mean ResNet50 weight: {avg_weight:.2f} | DenseNet121: {1.0 - avg_weight:.2f}")

    summary_rows, per_class_map, subgroup_rows = [], {}, []
    for name, probs in {"ResNet50": p_res, "DenseNet121": p_dense, "Ensemble": p_ens}.items():
        fold_df, overall_df, thresholds = evaluate_nested_oof(uids, y_true, probs, fold_ids, PATHOLOGY_COLS)
        per_class_map[name] = overall_df
        summary_rows.append({
            "Model": name,
            "Pooling": args.pooling,
            "Macro_AUROC_Mean": round(float(fold_df["Macro_AUROC"].mean()), 4),
            "Macro_AUROC_Std": round(float(fold_df["Macro_AUROC"].std()), 4),
            "Macro_PR_AUC_Mean": round(float(fold_df["Macro_PR_AUC"].mean()), 4),
            "Nested_OOF_F1_Mean": round(float(fold_df["OOF_Calibrated_Macro_F1"].mean()), 4),
            "Brier_Mean": round(float(fold_df["Mean_Brier_Score"].mean()), 4),
            "ECE_Mean": round(float(fold_df["Mean_ECE"].mean()), 4),
        })
        sub_df = evaluate_by_label_source(df, uids, y_true, probs, PATHOLOGY_COLS, thresholds)
        if not sub_df.empty:
            sub_df.insert(0, "Model", name)
            subgroup_rows.append(sub_df)

    comparison_df = pd.DataFrame(summary_rows)
    comparison_df.to_csv(METRICS_DIR / "week6_model_comparison.csv", index=False)
    per_class_map["Ensemble"].to_csv(METRICS_DIR / "week6_per_class_ensemble.csv", index=False)
    subgroup_all = pd.concat(subgroup_rows, ignore_index=True) if subgroup_rows else pd.DataFrame()
    if not subgroup_all.empty:
        subgroup_all.to_csv(METRICS_DIR / "week6_gold_vs_pseudo.csv", index=False)

    pooling_rows = []
    for pool_mode in ("mean", "max", "top2_mean"):
        p_uids, py_true, pr, pd_prob, pf = _align_oof_by_study(res_oof, dense_oof, pool_mode)
        _, pe = _select_nested_blend_weight(py_true, pr, pd_prob, pf)
        pf_df, _, _ = evaluate_nested_oof(p_uids, py_true, pe, pf, PATHOLOGY_COLS)
        pooling_rows.append({
            "Pooling": pool_mode,
            "Ensemble_Macro_AUROC": round(float(pf_df["Macro_AUROC"].mean()), 4),
            "Ensemble_Macro_PR_AUC": round(float(pf_df["Macro_PR_AUC"].mean()), 4),
            "Ensemble_Nested_F1": round(float(pf_df["OOF_Calibrated_Macro_F1"].mean()), 4),
            "Ensemble_Brier": round(float(pf_df["Mean_Brier_Score"].mean()), 4),
        })
    pooling_df = pd.DataFrame(pooling_rows)
    pooling_df.to_csv(METRICS_DIR / "week6_pooling_ablation.csv", index=False)

    plot_calibration_curves(
        {"ResNet50": (y_true, p_res), "DenseNet121": (y_true, p_dense), "Ensemble": (y_true, p_ens)},
        FIGURES_DIR / "week6_calibration_comparison.png",
    )
    plot_model_comparison_bars(
        per_class_map, "AUROC", FIGURES_DIR / "week6_per_class_auroc.png",
        "Week 6 Architectural Ablation: Study-Level AUROC by Pathology",
    )
    plot_roc_and_pr(
        y_true, p_ens, PATHOLOGY_COLS, FIGURES_DIR / "week6_ensemble_roc_pr.png",
        title_prefix="ResNet50 + DenseNet121 Ensemble",
    )

    print("\n=== WEEK 6 ARCHITECTURAL COMPARISON (5-FOLD STUDY-GROUPED OOF) ===")
    print(comparison_df.to_string(index=False))
    print("\n=== STUDY-LEVEL POOLING ABLATION (ENSEMBLE) ===")
    print(pooling_df.to_string(index=False))
    if not subgroup_all.empty:
        print("\n=== GOLD VS PSEUDO SUBGROUP VALIDATION ===")
        print(subgroup_all.to_string(index=False))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Week 6: DenseNet121 vs ResNet50 + Soft-Voting Ensemble ablation.")
    parser.add_argument("--mode", choices=["holdout", "kfold"], default="holdout")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--central-slices", type=int, default=5)
    parser.add_argument("--strategy", choices=["series_aware", "central_window"], default="series_aware")
    parser.add_argument("--pooling", choices=["mean", "max", "top2_mean"], default="mean")
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    # holdout mode
    parser.add_argument("--retrain-resnet", action="store_true",
                        help="Also retrain ResNet50 on the GroupShuffleSplit train split (leak-free ablation).")
    parser.add_argument("--resnet-checkpoint", type=Path, default=None)
    parser.add_argument("--eval-only", action="store_true",
                        help="Skip DenseNet training if best_densenet121_model.pth already exists.")
    parser.add_argument("--allow-cpu-training", action="store_true")
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    # kfold mode
    parser.add_argument("--load-resnet-oof", type=Path, default=None)
    parser.add_argument("--load-densenet-oof", type=Path, default=None)
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    ensure_output_dirs()
    if args.mode == "kfold":
        run_kfold_benchmark(args)
    else:
        run_holdout_ablation(args)


if __name__ == "__main__":
    main()
