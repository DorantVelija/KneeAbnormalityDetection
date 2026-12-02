# Week 7 Report: Error Analysis, Explainability Grid & Clinical Deployment Prototype

## Slide-Ready Executive Summary
- **Multi-pathology Grad-CAM grid** (`scripts/error_analysis_gradcam.py`): a 2×4 panel showing four holdout slices, each next to an ensemble Grad-CAM overlay for a *different* confidently detected pathology, with predicted probability and ground truth.
- **Hard-negative mining:** ranks every holdout (slice, pathology) false positive (label 0, probability ≥ calibrated threshold) by BCE loss `−log(1 − p)` and exports the 6 worst slices with their Grad-CAM and a ground-truth vs. predicted probability profile.
- **Deployment:** a FastAPI inference server (`backend/app.py`) and a React + Vite clinical dashboard (`frontend/`). Users can upload a single slice or a whole `.zip` series and get calibrated 12-pathology predictions with a Grad-CAM overlay.

## 1. Explainability: Ensemble Grad-CAM
- Target layers are `layer4[-1].conv3` for ResNet50 and `features[-1]` for DenseNet121.
- For the ensemble, each model's heatmap for the chosen class is computed separately and then averaged and re-normalised. The overlay therefore shows where *both* backbones look.
- The grid picks true-positive slices with the highest probability for four distinct pathologies, so one figure covers several anatomical findings.

Output: `outputs/figures/gradcam_clinical_grid.png` (DenseNet121 + holdout ResNet50 on RTX 5070). It shows Effusion (p=0.80), Medial OA (0.71), Medial Meniscus (0.71) and PF OA (0.66), all true positives.

## 2. Error Analysis: Hard Negatives
| # | Study (suffix) | False-positive class | p | Threshold | BCE loss | True positives in study |
|---|---|---|---|---|---|---|
| 1 | …97798803 | Effusion | 0.76 | 0.45 | 1.41 | ACL, Medial Meniscus, Medial OA, PF OA |
| 2 | …97798803 (adjacent slice) | Effusion | 0.75 | 0.45 | 1.40 | ACL, Medial Meniscus, Medial OA, PF OA |
| 3 | …37531019 | Effusion | 0.73 | 0.45 | 1.31 | ACL, Medial Meniscus |
| 4 | …85010886 | Effusion | 0.71 | 0.45 | 1.25 | Medial Meniscus, Medial OA |
| 5 | …96248845 | Effusion | 0.71 | 0.45 | 1.25 | Medial Meniscus, Medial OA, Synovitis |
| 6 | …23161699 | Medial OA | 0.70 | 0.40 | 1.22 | Medial Meniscus |

**RTX 5070 result:** 5 of the 6 worst false alarms are Effusion, all in knees with other internal damage, which confirms the co-morbidity pattern below.

Source: `outputs/metrics/hard_negative_errors.csv`, `outputs/figures/hard_negative_errors.png`.

**Patterns seen in the Mac smoke test** (6 holdout studies, legacy ResNet50 only; qualitative, not a result):
- **Co-morbidity confusion:** false positives were mostly *anatomically adjacent or co-occurring* findings. Examples are Lateral OA predicted in knees with Medial OA + PF OA, and Effusion predicted in knees with Baker's cyst. The model is learning "degenerative knee" as a whole rather than compartment-specific labels.
- **Off-plane slices:** some errors came from axial slices or slices at the edge of the field of view. Here the attention falls on soft tissue rather than the joint line, which suggests the series-aware sampler sometimes picks slices with little diagnostic content.
- **Label noise:** 4,347 of 4,405 studies have LLM pseudo-labels from radiology reports. Some "false positives" may be findings the report did not mention. The gold-subgroup audit (Week 5/6) is the check for this.

**Proposed mitigations:** plane-specific heads or plane embeddings; study-level multiple-instance pooling (attention MIL) instead of slice-level labels; and per-class threshold re-fitting on gold-labelled studies only.

## 3. Deployment Architecture
```text
React + Vite dashboard (frontend/, :5173)
        │  multipart POST /predict, GET /health
        ▼
FastAPI server (backend/app.py, :8000, CORS *)
        │  loads outputs/checkpoints/*.pth on startup (cuda → mps → cpu)
        ▼
ResNet50 + DenseNet121 soft-voting ensemble  →  per-class thresholds  →  Grad-CAM
```

### API
| Endpoint | Behaviour |
|---|---|
| `GET /health` | Active device, loaded checkpoints, available `.pth` files, 12 labels, active thresholds |
| `POST /predict` | Accepts a `.jpg`/`.png`/extensionless slice **or** a `.zip` series. Zip members are read in memory (never extracted to disk), hidden/`__MACOSX` files and undecodable files are skipped, members are grouped by folder into series, and the **central 5 diagnostic slices** are chosen with the same `select_study_slices` logic used in training. Ensemble probabilities are averaged over the slices, compared with the per-class optimal thresholds from `outputs/metrics/validity_metrics_table.csv` (0.5 fallback), and returned as ranked JSON with a base64 PNG Grad-CAM of the middle slice for the highest-probability pathology. |

### Dashboard
Dark clinical theme (`#0b1120` background, `#111827` panels, cyan/emerald/rose indicators). It has drag-and-drop upload, an Original Slice vs. Grad-CAM Overlay viewer, and 12 ranked probability bars with a threshold marker and DETECTED / NORMAL badges.

### Verification (macOS)
- `fastapi.testclient` check: `/health` 200; `/predict` 200 with a valid schema for a single `.jpeg`, an extensionless slice, a multi-series `.zip` (5/5 slices used, junk/`__MACOSX` ignored), and an injected two-model ensemble. Undecodable upload → 400.
- Live `uvicorn` boot: `access-control-allow-origin: *` confirmed.
- `npm install && npm run build`: zero errors.

## 4. Limitations
- This is a research prototype, **not a medical device**. Thresholds were tuned for F1 on pseudo-labelled data, not for clinical sensitivity targets.
- Single-slice uploads lose the study-level context the models were evaluated on. Prefer `.zip` series.
