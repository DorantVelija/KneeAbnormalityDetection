# Final Defense Summary: RSNA Knee MRI Multi-Label Abnormality Detection

## Problem
Multi-label classification of **12 knee pathologies** (ACL, MCL, Medial/Lateral Meniscus, Medial/Lateral/PF OA, Effusion, Synovitis, Baker's cyst, Contusion, Fracture) from MRI. The dataset has 4,405 studies (4,347 LLM pseudo-labelled + 58 radiologist gold) and 24k series of 224×224 slices.

## Project Arc
| Week | Milestone | Key artefact |
|---|---|---|
| 2 | ETL + ResNet50 baseline; central-slice sampling; Windows long-path + extensionless file handling | `scripts/train_baseline.py` |
| 3 | Focal Loss + MRI-safe augmentation against class imbalance | `scripts/train_focal.py` |
| 4 | Grad-CAM explainability | `scripts/run_gradcam.py` |
| 5 | Leak-free validation: study-grouped 5-fold CV, nested-OOF thresholds, calibration (Brier/ECE), gold-vs-pseudo audit | `scripts/run_validation_suite.py` |
| 6 | Package refactor; DenseNet121 vs ResNet50 vs soft-voting ensemble on an identical holdout with bootstrap CIs | `scripts/benchmark_densenet_ensemble.py` |
| 7 | Multi-pathology Grad-CAM grid, hard-negative mining, FastAPI + React deployment | `scripts/error_analysis_gradcam.py`, `backend/`, `frontend/` |

## Headline Results
| Model | Holdout Macro AUROC (95% CI) | Macro PR-AUC | Calibrated F1 | Brier |
|---|---|---|---|---|
| ResNet50 (Week 5, 5-fold CV reference) | 0.684 ± 0.009 (fold mean ± std; `validity_kfold_summary.csv`) | 0.389 | 0.424 | 0.148 |
| ResNet50 (Week 6 holdout retrain) | [PENDING RTX 5070 RUN] | [PENDING RTX 5070 RUN] | [PENDING RTX 5070 RUN] | [PENDING RTX 5070 RUN] |
| DenseNet121 | [PENDING RTX 5070 RUN] | [PENDING RTX 5070 RUN] | [PENDING RTX 5070 RUN] | [PENDING RTX 5070 RUN] |
| **Soft-Voting Ensemble** | [PENDING RTX 5070 RUN] | [PENDING RTX 5070 RUN] | [PENDING RTX 5070 RUN] | [PENDING RTX 5070 RUN] |

Per-pathology Week 5 numbers (e.g. ACL AUROC 0.88, MCL 0.85) are in `outputs/metrics/validity_metrics_table.csv`.

## Why the Numbers Are Trustworthy (Statistical Validity)
1. **No patient leakage:** every split groups by `StudyInstanceUID` (`GroupShuffleSplit(test_size=0.2, random_state=42)` / `GroupKFold(5)`), and `audit_split_overlap(strict=True)` asserts zero overlap at runtime.
2. **A leak we found and fixed:** the Week 2 checkpoint used a row-level split. Evaluating it on the grouped holdout would have inflated scores, so the Week 6 ablation retrains ResNet50 on the grouped split (`--retrain-resnet`).
3. **No tuning on test data:** ensemble weights are fixed (0.5/0.5), thresholds come from the Week 5 OOF analysis, and the K-fold mode fits blend weights and thresholds with nested OOF.
4. **Uncertainty is reported:** study-level bootstrap 95% CIs for holdout AUROC and fold mean ± std for CV.
5. **Clinically aligned granularity:** slice probabilities are pooled to the study level, which matches how labels and diagnoses are defined.
6. **Label-quality audit:** gold (radiologist) and pseudo (LLM) labels are evaluated separately.

## Explainability & Errors
- The ensemble Grad-CAM grid shows attention on the joint compartments that match the predicted pathology (`gradcam_clinical_grid.png`).
- The main failure mode is **co-occurring degenerative findings** (e.g. Lateral OA predicted in Medial-OA knees, Effusion with Baker's cyst), plus off-plane slices and suspected pseudo-label noise (`hard_negative_errors.png`).

## Deployment
`uvicorn backend.app:app` together with `npm run dev` in `frontend/` gives an end-to-end demo: drag a slice or `.zip` series in and get 12 ranked, threshold-calibrated probabilities with DETECTED/NORMAL badges and a Grad-CAM overlay.

## Limitations & Future Work
- Pseudo-labels cap the achievable accuracy, and there are only 58 gold studies, so gold-subset CIs are wide.
- 2D slice models ignore 3D context. Next steps are a 2.5D/3D backbone or attention-based MIL over the whole series.
- Thresholds maximise F1. A clinical deployment would set sensitivity-first operating points per pathology.
- Research prototype only, not for clinical use.

## Reproduce
See `README.md` → *Commands & Training Workflow*. All training runs on the Windows RTX 5070 (CUDA, FP16 AMP). Development, inference and the dashboard also run on macOS (MPS).
