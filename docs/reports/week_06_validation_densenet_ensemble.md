# Week 6 Report: Repository Restructuring, Hardened Validation & DenseNet121 + ResNet50 Ensemble

## Slide-Ready Executive Summary
- **Engineering Refactor:** Reorganized all code out of `data/` into a clean, modular Python package (`src/knee_abnormality/`) and CLI entrypoints (`scripts/`), separated checkpoints/figures/metrics into `outputs/`, and added dataset access + cross-platform setup documentation in `README.md`.
- **Four Validation Rigor Upgrades Implemented:**
  1. **Strict Split Leakage Guard:** `audit_split_overlap(..., strict=True)` programmatically asserts zero `StudyInstanceUID` overlap across every training and validation script.
  2. **Series-Aware Multi-Plane Slice Sampling:** Uses `train_series.csv` to sample central slices round-robin across each study's anatomical series (prioritizing `Fluid_Sensitive` Sagittal and Coronal series) rather than grabbing adjacent slices from a single arbitrary series.
  3. **Study-Level (Patient-Level) Pooling:** Aggregates slice probabilities per `StudyInstanceUID` (`mean`, `max`, `top2_mean`) so evaluation granularity matches clinical diagnosis and `test.csv`.
  4. **Leak-Free Nested OOF Threshold Calibration & Gold-Subgroup Audit:** Fits per-class thresholds strictly on the `K - 1` training folds (removing optimistic threshold leakage), computes Expected Calibration Error (ECE), and evaluates separately on the **58 `gold` radiologist-labeled studies** vs **4,347 `pseudo`-labeled studies**.
- **Week 6 Modeling Addition (`scripts/benchmark_densenet_ensemble.py`):**
  - Controlled 5-Fold `GroupKFold` benchmark comparing **`ResNet50`** vs **`DenseNet121`** vs **`ResNet50 + DenseNet121` Probability Ensemble** (with nested-OOF blend weight selection and study pooling ablation).

## Execution Status (Mac Code Complete → Ready for Windows RTX 5070 Training)
- **Completed & Verified on macOS:**
  - Full package restructure, cross-platform Windows `\\?\` & CUDA AMP support, `scripts/check_data.py` verification (`4,405` studies matched, `0` study overlap across all 5 `GroupKFold` folds).
- **Queued to Run on Windows RTX 5070 (SSH):**
  1. `python scripts/run_validation_suite.py --arch resnet50 --epochs 5 --batch-size 64 --loss focal`
  2. `python scripts/benchmark_densenet_ensemble.py --epochs 5 --batch-size 64 --loss focal --load-resnet-oof outputs/metrics/oof_resnet50.npz`

## Metrics Ready to Populate After RTX 5070 Run
Once the two commands above finish on the Windows RTX 5070, the following artifacts will automatically populate for your Week 6 slides:
- `outputs/metrics/week6_model_comparison.csv` — 5-Fold OOF Macro AUROC (± std), PR-AUC, Nested-OOF F1, Brier Score, and ECE for `ResNet50` vs `DenseNet121` vs `Ensemble`.
- `outputs/metrics/week6_gold_vs_pseudo.csv` — Performance breakdown on the **58 `gold` radiologist studies** vs **4,347 `pseudo` studies**.
- `outputs/metrics/week6_pooling_ablation.csv` — Study-level `mean` vs `max` vs `top2_mean` pooling comparison.
- `outputs/figures/week6_calibration_comparison.png`, `week6_per_class_auroc.png`, and `week6_ensemble_roc_pr.png`.

## Holdout Architectural Ablation (Default `--mode holdout`)
To give a single, directly comparable number for each architecture, `scripts/benchmark_densenet_ensemble.py` now runs on the **exact same `GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)` study-grouped holdout** that every other holdout script uses (zero `StudyInstanceUID` overlap is asserted).

| Component | Setting |
|---|---|
| Backbone | `DenseNet121` (`DenseNet121_Weights.DEFAULT`), `classifier` → `nn.Linear(1024, 12)` |
| Loss | Multi-label `FocalLoss(alpha=0.25, gamma=2.0)` |
| Optimizer / schedule | `AdamW(lr=1e-4, weight_decay=1e-4)` + `CosineAnnealingLR(T_max=4)` |
| Epochs / precision | 4 epochs, FP16 `torch.amp` autocast + `GradScaler` on CUDA |
| Sampling | Central 5 diagnostic slices per study (series-aware, `Fluid_Sensitive` series first) |
| Checkpoint selection | Best study-level Macro AUROC → `outputs/checkpoints/best_densenet121_model.pth` |
| Ensemble | Soft voting: `p = 0.5 · p_resnet + 0.5 · p_densenet` (fixed weights, nothing tuned on the holdout) |
| Uncertainty | 1,000-sample study-level bootstrap 95% CI on Macro AUROC |

### Leakage caveat on the legacy ResNet50 checkpoints
- `best_resnet50_model.pth` was trained in Week 2 with a **row-level** `train_test_split(test_size=0.2, random_state=42)`, which is a different partition from `GroupShuffleSplit`.
- `best_kfold_resnet50.pth` was trained on four of five `GroupKFold` folds.

Both checkpoints have therefore **seen most of the holdout studies**, so their holdout numbers (and the ensemble's) would be optimistic. The RTX 5070 run uses `--retrain-resnet`, which retrains ResNet50 with the identical Week 6 recipe on the same training split (`best_resnet50_holdout.pth`). The comparison is then fully leak-free and controlled. The script prints a warning whenever a legacy checkpoint is used.

### Results (study-level, mean pooling, holdout n ≈ 881 studies)

| Model | Macro AUROC (95% CI) | Macro PR-AUC | Calibrated F1 | Brier ↓ | ECE ↓ |
|---|---|---|---|---|---|
| ResNet50 (holdout retrain) | 0.756 (0.742–0.771) | 0.458 | 0.350 | 0.163 | 0.160 |
| DenseNet121 | 0.767 (0.753–0.781) | 0.487 | 0.376 | 0.161 | 0.160 |
| **Soft-Voting Ensemble** | 0.768 (0.754–0.782) | 0.483 | 0.360 | 0.162 | 0.163 |

Source: `outputs/metrics/ablation_ensemble_metrics.csv` (rows where `Pathology == "MACRO"`). Per-pathology AUROC: `outputs/figures/ablation_comparison.png`. Reliability diagram: `outputs/figures/ablation_calibration.png`. Gold-vs-pseudo breakdown: `outputs/metrics/ablation_gold_vs_pseudo.csv`.

*Calibrated F1 uses the per-class thresholds from the Week 5 `validity_metrics_table.csv`, which were fit outside this holdout, so the holdout is never used to choose thresholds.*

### Interpretation
- **Did the ensemble beat both single models?** Compare the ensemble's Macro AUROC CI with ResNet50's. Overlapping CIs mean the gain is not significant at this sample size. **Result:** the ensemble adds only +0.001 over DenseNet121 and all three CIs overlap, so the gain is not significant.
- **Where does DenseNet121 help?** Look for pathologies where DenseNet121 AUROC > ResNet50 AUROC, such as small structures (menisci, Baker's cyst). **Result:** DenseNet121 is higher on all 12 pathologies, with the largest gains on PF OA (+0.025), Lateral OA (+0.021), ACL (+0.017) and Fracture (+0.014).
- **Calibration:** Averaging probabilities usually lowers Brier/ECE. Confirm on `ablation_calibration.png`. **Result:** no improvement (ECE ≈ 0.16 for all three). Focal loss squeezes predictions into roughly 0.18–0.70, so the Week 5 thresholds transfer badly (Baker's cyst F1 0.06, Fracture F1 0.00). Temperature scaling and re-fitted thresholds are the next step.

## Reproduction Commands (Windows RTX 5070)
```powershell
# Leak-free holdout ablation (trains DenseNet121 + retrains ResNet50 on the same split)
python scripts/benchmark_densenet_ensemble.py --retrain-resnet --epochs 4 --batch-size 64

# Optional: original 5-fold OOF benchmark with nested blend weights + pooling ablation
python scripts/benchmark_densenet_ensemble.py --mode kfold --epochs 4 --batch-size 64
```
