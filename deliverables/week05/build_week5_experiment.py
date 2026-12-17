"""Week 5 deliverable: a controlled experiment comparing the trained AI model against the
non-AI baseline, on the IDENTICAL held-out test set, with the IDENTICAL evaluation code and
criteria for both methods -- not a mathematical argument this time, a real, fresh run of both.

Design:
  - Reuse the exact GroupShuffleSplit(0.2, seed=42) holdout from Weeks 6/7/8 (3,524 train /
    881 held-out studies, 0 leakage).
  - Non-AI baseline: per-pathology prevalence fit ONLY on the 3,524 training studies (no
    leakage into the baseline either), then applied as a constant prediction to all 881
    held-out studies.
  - AI model: the real plane_ablation_resnet50_axial.pth checkpoint (Week 8 winner), run
    fresh on the same 881 held-out studies, Axial-plane slices only (what it was trained on),
    via the project's own real inference code (run_inference, aggregate_study_predictions).
  - Both are scored with the exact same evaluate_multilabel() function, at the same fixed
    0.5 threshold for both (so the comparison is not biased by per-model threshold tuning),
    and both get a bootstrap 95% CI so "AI beats baseline" is a statistical claim, not just
    a point estimate.

Run: python deliverables/week05/build_week5_experiment.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from knee_abnormality.config import CHECKPOINTS_DIR, PATHOLOGY_COLS, get_device  # noqa: E402
from knee_abnormality.data import (  # noqa: E402
    DiagnosticKneeDataset, build_series_index, filter_series_by_plane, get_transforms, resolve_data_paths,
)
from knee_abnormality.models import create_model, load_checkpoint  # noqa: E402
from knee_abnormality.validation import (  # noqa: E402
    aggregate_study_predictions, audit_split_overlap, evaluate_multilabel,
    make_group_holdout_split, run_inference,
)
from torch.utils.data import DataLoader  # noqa: E402

CHECKPOINT = CHECKPOINTS_DIR / "plane_ablation_resnet50_axial.pth"
FIXED_THRESHOLD = 0.5  # same criterion for both methods -- no per-model threshold tuning
N_BOOT = 1000
SEED = 42


def load_labels(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df["StudyInstanceUID"] = df.iloc[:, 0].astype(str)
    label_cols = list(df.columns[2:14])
    assert label_cols == PATHOLOGY_COLS, f"Unexpected label columns: {label_cols}"
    return df


def bootstrap_ci(y_true: np.ndarray, y_prob: np.ndarray, n_boot=N_BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    scores = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        aucs = [roc_auc_score(y_true[idx, c], y_prob[idx, c]) for c in range(y_true.shape[1])
                if len(np.unique(y_true[idx, c])) == 2]
        if aucs:
            scores.append(float(np.mean(aucs)))
    return float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))


def main():
    t_start = time.time()
    device = get_device(None)
    print(f"Week 5 controlled experiment on device: {device}")

    img_dir, csv_path, series_csv_path = resolve_data_paths()
    df = load_labels(csv_path)
    series_meta = pd.read_csv(series_csv_path)
    study_to_series, uid_map = build_series_index(img_dir)

    train_idx, val_idx = make_group_holdout_split(df, test_size=0.2, random_state=SEED)
    train_df, val_df = df.iloc[train_idx].reset_index(drop=True), df.iloc[val_idx].reset_index(drop=True)
    audit = audit_split_overlap(train_df["StudyInstanceUID"], val_df["StudyInstanceUID"], strict=True)
    print(f"Leakage audit passed (identical split to Week 6/7/8): {audit}")

    val_df[["StudyInstanceUID", "label_source"] + PATHOLOGY_COLS].to_csv(HERE / "test_dataset.csv", index=False)

    # ---------------- Non-AI baseline: fit on TRAIN only, applied to the held-out set ----------------
    prevalence = train_df[PATHOLOGY_COLS].mean().values.astype(np.float32)
    y_true = val_df[PATHOLOGY_COLS].values.astype(np.float32)
    y_prob_baseline = np.tile(prevalence, (len(val_df), 1))
    baseline_per_class = evaluate_multilabel(y_true, y_prob_baseline, PATHOLOGY_COLS,
                                              thresholds=np.full(12, FIXED_THRESHOLD))
    baseline_per_class.insert(0, "Method", "Non-AI Baseline (prevalence)")
    baseline_ci = bootstrap_ci(y_true, y_prob_baseline)
    pd.DataFrame(y_prob_baseline, columns=PATHOLOGY_COLS).assign(
        StudyInstanceUID=val_df["StudyInstanceUID"]).to_csv(HERE / "raw_baseline_predictions.csv", index=False)

    # ---------------- AI model: real checkpoint, real fresh inference ----------------
    axial_series = filter_series_by_plane(study_to_series, series_meta, "Axial")
    _, eval_tf = get_transforms()
    val_ds = DiagnosticKneeDataset(
        val_df, axial_series, uid_map, label_cols=PATHOLOGY_COLS, transform=eval_tf,
        central_slices=5, strategy="series_aware", series_meta_df=series_meta,
    )
    print(f"AI eval set: {len(val_ds)} Axial slices across {len(set(val_ds.study_uids))} studies "
          f"(of {len(val_df)} held-out studies total)")
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)

    model = create_model("resnet50", num_classes=len(PATHOLOGY_COLS), pretrained=False, device=device)
    load_checkpoint(model, CHECKPOINT, device)
    model.eval()

    t_infer_start = time.time()
    slice_uids, slice_true, slice_prob = run_inference(model, val_loader, device)
    infer_seconds = time.time() - t_infer_start
    ai_uids, ai_true, ai_prob = aggregate_study_predictions(slice_uids, slice_true, slice_prob, pooling="mean")

    # Align the AI results to the exact same study order as the baseline/test_dataset.csv
    # (some studies may be missing an Axial series entirely; report that explicitly rather than hide it).
    order = {str(u): i for i, u in enumerate(ai_uids)}
    missing = [u for u in val_df["StudyInstanceUID"] if u not in order]
    common = [u for u in val_df["StudyInstanceUID"] if u in order]
    ai_idx = [order[u] for u in common]
    ai_true_aligned = ai_true[ai_idx]
    ai_prob_aligned = ai_prob[ai_idx]
    y_true_common = val_df.set_index("StudyInstanceUID").loc[common, PATHOLOGY_COLS].values.astype(np.float32)
    assert np.allclose(ai_true_aligned, y_true_common), "Label mismatch between dataset and dataloader order!"

    ai_per_class = evaluate_multilabel(ai_true_aligned, ai_prob_aligned, PATHOLOGY_COLS,
                                        thresholds=np.full(12, FIXED_THRESHOLD))
    ai_per_class.insert(0, "Method", "AI Model (ResNet50, Axial)")
    ai_ci = bootstrap_ci(ai_true_aligned, ai_prob_aligned)
    pd.DataFrame(ai_prob_aligned, columns=PATHOLOGY_COLS).assign(StudyInstanceUID=common).to_csv(
        HERE / "raw_ai_predictions.csv", index=False)

    # ---------------- Comparison table ----------------
    comparison = ai_per_class.merge(
        baseline_per_class[["Pathology", "AUROC", "PR_AUC", "Default_F1_0.5", "Brier_Score"]],
        on="Pathology", suffixes=("_AI", "_Baseline"),
    )
    comparison["AUROC_Gain"] = comparison["AUROC_AI"] - comparison["AUROC_Baseline"]
    comparison.to_csv(HERE / "comparison_table.csv", index=False)

    macro_ai = {
        "Method": "AI Model", "Macro_AUROC": round(float(ai_per_class["AUROC"].mean()), 4),
        "Macro_PR_AUC": round(float(ai_per_class["PR_AUC"].mean()), 4),
        "Default_F1": round(float(ai_per_class["Default_F1_0.5"].mean()), 4),
        "Brier": round(float(ai_per_class["Brier_Score"].mean()), 4),
        "AUROC_CI95_Low": round(ai_ci[0], 4), "AUROC_CI95_High": round(ai_ci[1], 4),
    }
    macro_baseline = {
        "Method": "Non-AI Baseline", "Macro_AUROC": round(float(baseline_per_class["AUROC"].mean()), 4),
        "Macro_PR_AUC": round(float(baseline_per_class["PR_AUC"].mean()), 4),
        "Default_F1": round(float(baseline_per_class["Default_F1_0.5"].mean()), 4),
        "Brier": round(float(baseline_per_class["Brier_Score"].mean()), 4),
        "AUROC_CI95_Low": round(baseline_ci[0], 4), "AUROC_CI95_High": round(baseline_ci[1], 4),
    }
    macro_df = pd.DataFrame([macro_ai, macro_baseline])
    macro_df.to_csv(HERE / "macro_comparison.csv", index=False)

    significant = macro_ai["AUROC_CI95_Low"] > macro_baseline["AUROC_CI95_High"]

    # ---------------- AI failure cases (within this fresh run) ----------------
    bce = -(ai_true_aligned * np.log(np.clip(ai_prob_aligned, 1e-7, 1)) +
            (1 - ai_true_aligned) * np.log(np.clip(1 - ai_prob_aligned, 1e-7, 1)))
    fp_mask = (ai_true_aligned == 0) & (ai_prob_aligned >= FIXED_THRESHOLD)
    fail_rows = []
    flat_idx = np.argsort(-np.where(fp_mask, bce, -1), axis=None)[:8]
    for flat in flat_idx:
        i, c = np.unravel_index(flat, bce.shape)
        if not fp_mask[i, c]:
            continue
        fail_rows.append({
            "StudyInstanceUID": common[i][-10:], "False_Positive_Class": PATHOLOGY_COLS[c],
            "Predicted_Prob": round(float(ai_prob_aligned[i, c]), 4), "BCE_Loss": round(float(bce[i, c]), 4),
            "True_Positives_In_Study": ", ".join(
                PATHOLOGY_COLS[j] for j in range(12) if ai_true_aligned[i, j] == 1) or "(none)",
        })
    failure_df = pd.DataFrame(fail_rows)
    failure_df.to_csv(HERE / "ai_failure_cases.csv", index=False)

    # ---------------- Model / experiment log ----------------
    model_log = {
        "experimental_question": "Does the trained ResNet50 (Axial-plane input) model provide a "
            "statistically and practically meaningful improvement over a non-AI prevalence baseline, "
            "evaluated on the identical held-out test set with identical criteria?",
        "hypothesis_h1": "The AI model's Macro AUROC 95% CI will not overlap with the non-AI baseline's "
            "Macro AUROC 95% CI (i.e. the improvement is statistically significant, not sampling noise).",
        "architecture": "ResNet50 (torchvision, ImageNet-pretrained backbone)",
        "checkpoint_file": CHECKPOINT.name,
        "checkpoint_training_input": "Axial-plane series only, 5 central slices/study, 4 epochs, FocalLoss, AdamW",
        "inference_input": "Axial-plane series only (same as training), 5 central slices/study",
        "pooling": "mean (slice -> study level)",
        "fixed_decision_threshold_both_methods": FIXED_THRESHOLD,
        "device": str(device),
        "split": "GroupShuffleSplit(test_size=0.2, random_state=42) -- identical to Weeks 6/7/8",
        "n_train_studies": len(train_df), "n_val_studies_total": len(val_df),
        "n_val_studies_with_axial_series": len(common),
        "n_val_studies_missing_axial_series": len(missing),
        "inference_wall_time_seconds": round(infer_seconds, 2),
        "inference_images_per_second": round(len(val_ds) / infer_seconds, 2),
        "bootstrap_resamples": N_BOOT, "bootstrap_seed": SEED,
        "decision_ai_provides_measurable_value": bool(significant),
        "total_script_wall_time_seconds": round(time.time() - t_start, 2),
    }
    (HERE / "model_log.json").write_text(json.dumps(model_log, indent=2))

    # ---------------- Chart ----------------
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    methods = ["Non-AI Baseline", "AI Model"]
    means = [macro_baseline["Macro_AUROC"], macro_ai["Macro_AUROC"]]
    los = [macro_baseline["AUROC_CI95_Low"], macro_ai["AUROC_CI95_Low"]]
    his = [macro_baseline["AUROC_CI95_High"], macro_ai["AUROC_CI95_High"]]
    colors_ = ["#9AA5AB", "#0E8080"]
    bars = ax.bar(methods, means, color=colors_, width=0.5)
    errs = [[m - l for m, l in zip(means, los)], [h - m for m, h in zip(means, his)]]
    ax.errorbar(methods, means, yerr=errs, fmt="none", ecolor="black", capsize=6, lw=1.6)
    for bar, v in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center", fontsize=11, fontweight="bold")
    ax.set_ylim(0.3, 0.9)
    ax.set_ylabel("Macro AUROC (95% bootstrap CI)")
    ax.set_title(f"Week 5: Controlled Experiment, Same 881 Held-Out Studies, Same Code "
                 f"({'significant' if significant else 'NOT significant'})", fontsize=11.5, loc="left")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(HERE / "experiment_comparison.png", dpi=200, facecolor="white")
    plt.close()

    print("\n=== MACRO COMPARISON ===")
    print(macro_df.to_string(index=False))
    print(f"\nCIs overlap? {'NO -> statistically significant improvement' if significant else 'YES -> not significant'}")
    print(f"\nMissing-Axial-series studies excluded from AI run: {len(missing)} of {len(val_df)}")
    print("\n=== TOP AI FAILURE CASES ===")
    print(failure_df.to_string(index=False))
    print("\nArtifacts written to", HERE)


if __name__ == "__main__":
    main()
