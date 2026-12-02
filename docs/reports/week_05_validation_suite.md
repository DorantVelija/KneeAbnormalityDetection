# Week 5 Report: Statistical, Leakage & Calibration Validity Suite

## Slide-Ready Executive Summary
- **Objective:** Address professor feedback to prioritize **experimental and clinical validity**.
- **Pipeline Upgrades (`week5_validity_suite.py` → `scripts/run_validation_suite.py`):**
  1. **Zero-Leakage Splitting:** Enforced `GroupKFold (k=5)` grouped by `StudyInstanceUID`.
  2. **Central Diagnostic Filtering:** Reduced noisy outer MRI slices down to central diagnostic slices (`central_slices=5`).
  3. **Multi-Dimensional Validity Metrics:** Per-pathology **AUROC** (discrimination), **PR-AUC** (imbalance sensitivity), **Brier Score** + **Reliability Curve** (probability calibration), and **threshold calibration**.

## Observed Results (Initial Week 5 Run)

### 1. Leak-Free 5-Fold `GroupKFold` Stability (2 Epochs, Slice-Level)
From `outputs/metrics/validity_kfold_summary.csv` and `outputs/figures/validity_kfold_boxplot.png`:
- **Fold 1:** Macro AUROC `0.6806` | PR-AUC `0.3670` | Calibrated F1 `0.4112` | Brier `0.1439`
- **Fold 2:** Macro AUROC `0.6787` | PR-AUC `0.3998` | Calibrated F1 `0.4348` | Brier `0.1518`
- **Fold 3:** Macro AUROC `0.6917` | PR-AUC `0.3993` | Calibrated F1 `0.4307` | Brier `0.1456`
- **Fold 4:** Macro AUROC `0.6955` | PR-AUC `0.3867` | Calibrated F1 `0.4208` | Brier `0.1459`
- **Fold 5:** Macro AUROC `0.6740` | PR-AUC `0.3908` | Calibrated F1 `0.4230` | Brier `0.1541`
- **5-Fold Mean ± Std:** Macro AUROC **`0.684 ± 0.009`** | Calibrated Macro F1 **`0.424 ± 0.009`** (tight fold-to-fold variance).

### 2. Critical Methodological Discovery: Legacy Split Leakage Audit
- When Part 1 of the original Week 5 script audited `best_resnet50_model.pth` (trained via `train_test_split(..., random_state=42)`) against `GroupShuffleSplit(..., random_state=42)`, `outputs/metrics/validity_metrics_table.csv` reported AUROCs between **`0.8350` and `0.8974`** (and Brier `0.1040`).
- **Root Cause Verified:** Because `train_test_split` and `GroupShuffleSplit` generate different permutations even with the same `random_state=42`, **677 out of 881 validation studies (76.8%)** in that holdout audit had actually been seen during `main.py` training!
- **Takeaway for Slides:** This directly proves why deterministic `StudyInstanceUID`-grouped splits are mandatory—random-seed coincidences silently inflate apparent AUROC by ~0.18 when leakage isn't explicitly audited!
