# RSNA Knee Abnormality Detection

Multi-label knee MRI abnormality classification across **12 radiological pathologies** (`ACL`, `MCL`, `Medial Meniscus`, `Lateral Meniscus`, `Medial OA`, `Lateral OA`, `PF OA`, `Effusion`, `Synovitis`, `Baker's`, `Contusion`, `Fracture`) with study-grouped cross-validation, probability calibration, Grad-CAM explainability, ResNet50 + DenseNet121 soft-voting ensembling, and a FastAPI + React clinical dashboard.

Code is developed on **macOS** and trained on a **Windows NVIDIA RTX 5070** workstation over SSH.

---

## 1. Repository Structure

```text
knee-abnormality/
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│   └── knee_abnormality/
│       ├── __init__.py
│       ├── config.py        # Paths, 12 pathology classes, cross-platform device & DataLoader config
│       ├── data.py          # Windows \\?\ long-path safety, single-pass indexer, series-aware slice sampling
│       ├── losses.py        # Multi-label FocalLoss and BCEWithLogitsLoss
│       ├── models.py        # ResNet50 & DenseNet121 factories + checkpoint loading
│       ├── trainer.py       # Shared AMP training loop + 5-fold GroupKFold experiment runner
│       ├── validation.py    # Zero-leakage splits, study-level pooling, nested-OOF thresholds, gold-vs-pseudo audit, plots
│       ├── gradcam.py       # Architecture-agnostic Grad-CAM (ResNet50 & DenseNet121)
│       ├── inference.py     # Checkpoint discovery, soft-voting ensemble, thresholds, Grad-CAM overlays
│       └── ablation.py      # Bootstrap CIs, OOF blending/alignment, ablation plotting (shared by benchmark scripts)
├── tests/                             # pytest suite: data.py, models.py, inference.py, ablation.py, FastAPI endpoints
├── scripts/
│   ├── check_data.py                  # Dataset integrity, class balance, and split-leakage verification
│   ├── train_baseline.py              # Leak-free ResNet50, config-driven (--loss bce|focal; focal adds MRI augmentation)
│   ├── run_gradcam.py                 # Grad-CAM: `single` (one checkpoint, one slice) or `grid` (holdout-wide multi-pathology grid + hard-negative mining)
│   ├── run_validation_suite.py        # Week 5: 5-Fold GroupKFold + nested-OOF calibration + gold subgroup audit
│   ├── benchmark_densenet_ensemble.py # Week 6: DenseNet121 training + ResNet50 vs DenseNet121 vs Ensemble holdout ablation (--mode kfold for 5-fold OOF)
│   └── predict.py                     # Single-study diagnosis or Kaggle test_series submission CSV
├── backend/
│   └── app.py                         # FastAPI inference server (GET /health, POST /predict)
├── frontend/                          # React + Vite clinical dashboard (plain JSX + CSS)
├── data/
│   └── archive/                       # Kaggle datasets (see Section 2) — git-ignored
├── outputs/
│   ├── checkpoints/                   # Saved .pth weights — git-ignored (*.pth), kept locally on each machine
│   ├── figures/                       # ROC/PR curves, calibration diagrams, Grad-CAM overlays
│   └── metrics/                       # Evaluation CSVs and saved .npz OOF predictions
└── docs/
    └── reports/                       # Weekly reports (Weeks 2–8) in Markdown + FINAL_DEFENSE_SUMMARY.md
                                        # (.pptx/.docx/.pdf versions are generated locally on demand, not committed)
```

---

## 2. How to Access & Download the Datasets

This project uses two Kaggle datasets:

1. **Pseudolabeled Labels (`pseudolabeled-train.csv`)**  
   - URL: https://www.kaggle.com/datasets/gperdrizet/rsna-knee-abnormality-pseudolabeled-training-data  
   - Contains 4,405 unique knee MRI studies (`4,347` LLM pseudo-labeled + `58` radiologist `gold`-labeled studies) across 12 binary pathology columns.

2. **Preprocessed 224×224 JPEG MRI Slices (`train_series/`, `test_series/`, metadata CSVs)**  
   - URL: https://www.kaggle.com/datasets/alenic/rsna-knee-abnormality-detection-jpeg-224x224  
   - Contains 24,371 series across Sagittal, Coronal, and Axial planes (`train_series/<StudyInstanceUID>/<SeriesInstanceUID>/<slice_files>`).

### Option A: Download with Kaggle CLI (Recommended)

1. Install dependencies (includes `kaggle`) and authenticate with your Kaggle API token (`~/.kaggle/kaggle.json` on macOS/Linux or `%USERPROFILE%\.kaggle\kaggle.json` on Windows, or set `KAGGLE_API_TOKEN`):
   ```bash
   pip install kaggle
   ```
2. Download and extract both datasets into `data/archive/`:
   ```bash
   mkdir -p data/archive

   # 1) MRI JPEG slices & series metadata
   kaggle datasets download -d alenic/rsna-knee-abnormality-detection-jpeg-224x224 -p data/archive --unzip

   # 2) Pseudolabeled + gold ground-truth CSV
   kaggle datasets download -d gperdrizet/rsna-knee-abnormality-pseudolabeled-training-data -p data/archive --unzip
   ```

### Option B: Manual Browser Download

Download the archives from both Kaggle URLs above and unzip them so your `data/archive/` folder looks exactly like this:

```text
data/archive/
├── pseudolabeled-train.csv
├── train.csv
├── train_series.csv
├── test.csv
├── test_series.csv
├── sample_submission.csv
├── train_series/
│   └── <StudyInstanceUID>/
│       └── <SeriesInstanceUID>/
│           └── <slice image files>
└── test_series/
    └── <StudyInstanceUID>/
        └── <SeriesInstanceUID>/
            └── <slice image files>
```

### Verify Data Access & Zero-Leakage Splits

Run this on either macOS or Windows before training:

```bash
python scripts/check_data.py --save-batch-plot
```

---

## 3. Environment Setup

### macOS (Development, Data Checks, Inference & Grad-CAM)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Windows RTX 5070 (GPU Training & 5-Fold Validation over SSH)

> **Important:** Use **Python 3.12.x** (e.g., `3.12.10`) so official CUDA PyTorch wheels install cleanly. In PowerShell, activate the venv without a leading dot (`venv\Scripts\Activate.ps1`).

```powershell
py -3.12 -m venv venv
venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
# RTX 50-series (Blackwell, sm_120) needs CUDA 12.8+ wheels
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

Verify CUDA is visible:
```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

---

## 4. Validation Methodology

1. **Zero Patient/Study Leakage:** All splits (`GroupShuffleSplit` and 5-Fold `GroupKFold`) group strictly on `StudyInstanceUID`, enforced by `audit_split_overlap(..., strict=True)`.
2. **Series-Aware Multi-Plane Sampling:** Using `train_series.csv`, `DiagnosticKneeDataset` samples central slices round-robin across each study's anatomical series (prioritizing `Fluid_Sensitive` Sagittal and Coronal scans), eliminating empty peripheral slices while covering all diagnostic planes.
3. **Study-Level Probability Pooling:** Predictions from slices belonging to the same study are aggregated (`mean`, `max`, or `top2_mean`) to match the study-level clinical ground truth.
4. **Nested Out-of-Fold (OOF) Threshold Calibration:** Per-pathology decision thresholds are fit strictly on the `K - 1` training folds and evaluated on the held-out fold to prevent threshold-selection optimism.
5. **Gold vs. Pseudo Subgroup Audit:** OOF predictions are evaluated separately on the **58 `gold` radiologist-labeled studies** and **4,347 `pseudo`-labeled studies** to verify true clinical generalization.

---

## 5. Commands & Training Workflow

### Run on Windows RTX 5070 (GPU Training & Benchmarks)

1. **Pull latest restructured code & verify dataset:**
   ```bash
   git pull
   python scripts/check_data.py
   ```
2. **Run Week 5 Validation Suite (ResNet50, 5-Fold GroupKFold, Focal Loss, Study-Level OOF):**
   ```bash
   python scripts/run_validation_suite.py --arch resnet50 --epochs 5 --batch-size 64 --loss focal
   ```
   Saves `outputs/checkpoints/best_kfold_resnet50.pth` and `outputs/metrics/oof_resnet50.npz`.
3. **Run Week 6 Holdout Ablation (DenseNet121 training + ResNet50 vs DenseNet121 vs Soft-Voting Ensemble):**
   ```bash
   python scripts/benchmark_densenet_ensemble.py --retrain-resnet --epochs 4 --batch-size 64
   ```
   Trains DenseNet121 (FocalLoss, AdamW 1e-4, CosineAnnealingLR, FP16 AMP) and retrains ResNet50 with the same recipe on the
   `GroupShuffleSplit(test_size=0.2, random_state=42)` training split, then evaluates all three on the identical holdout.
   Saves `outputs/checkpoints/best_densenet121_model.pth`, `best_resnet50_holdout.pth`,
   `outputs/metrics/ablation_ensemble_metrics.csv` and `outputs/figures/ablation_comparison.png`.
   *(Without `--retrain-resnet` the legacy `best_resnet50_model.pth` is used; it was trained on a different split, so its holdout scores are optimistic.)*
   Optional 5-fold OOF variant: `python scripts/benchmark_densenet_ensemble.py --mode kfold --load-resnet-oof outputs/metrics/oof_resnet50.npz`
4. **Run Week 7 Error Analysis (Grad-CAM grid + hard negatives):**
   ```bash
   python scripts/run_gradcam.py grid
   ```
   Saves `outputs/figures/gradcam_clinical_grid.png`, `outputs/figures/hard_negative_errors.png`, `outputs/metrics/hard_negative_errors.csv`.
5. **Run Week 9 Cross-Validation of the Plane-Input Winner (5-fold GroupKFold, Axial-only):**
   ```bash
   python scripts/run_validation_suite.py --arch resnet50 --plane Axial --epochs 4 --batch-size 64 --loss focal
   ```
   Re-validates the Week 8 single-holdout result (Axial-only ResNet50, AUROC 0.775 vs 0.756 for
   all-planes) under proper leak-free 5-fold `GroupKFold` CV instead of one split, confirming the
   win is stable across folds. Saves `outputs/checkpoints/best_kfold_resnet50_axial.pth`,
   `outputs/metrics/oof_resnet50_axial.npz`, `validity_kfold_summary_resnet50_axial.csv`,
   `validity_oof_metrics_resnet50_axial.csv`, `validity_gold_vs_pseudo_resnet50_axial.csv`, and
   `outputs/figures/validity_kfold_stability_resnet50_axial.png` (+ ROC/PR + calibration plots).
   Optionally repeat with `--plane` omitted (all-planes baseline) or `--arch densenet121` for a
   like-for-like comparison.

### Run Locally (macOS or Windows) After Training

- **Generate a single-slice Grad-CAM overlay:**
  ```bash
  python scripts/run_gradcam.py single --arch resnet50 --checkpoint outputs/checkpoints/best_kfold_resnet50.pth
  ```
- **Run single-study inference or generate test submission CSV:**
  ```bash
  python scripts/predict.py --resnet-checkpoint outputs/checkpoints/best_resnet50_holdout.pth --densenet-checkpoint outputs/checkpoints/best_densenet121_model.pth
  ```
- **Run the test suite:**
  ```bash
  pytest
  ```
  Covers MRI preprocessing (`data.py`), model forward-pass shapes (`models.py`), inference helpers
  (`inference.py`), ablation/ensemble utilities (`ablation.py`), and the FastAPI endpoints
  (`backend/app.py`). API tests that need a loaded checkpoint auto-skip on a clean checkout with no
  `outputs/checkpoints/*.pth` present.

---

## 6. Clinical Dashboard (FastAPI + React)

**Backend** (from the repo root; auto-loads the best available checkpoints from `outputs/checkpoints/`):
```bash
uvicorn backend.app:app --host 0.0.0.0 --port 8000
```
- `GET /health`: device, loaded checkpoints, 12 labels, active thresholds.
- `POST /predict` (multipart field `file`): a single `.jpg`/`.png`/extensionless slice, or a `.zip` series. For a zip, the central 5 diagnostic slices are selected, ensemble probabilities are averaged, and per-class thresholds from `outputs/metrics/validity_metrics_table.csv` are applied (0.5 fallback). The response also contains a base64 Grad-CAM overlay of the middle slice for the top pathology.

**Frontend:**
```bash
cd frontend
npm install
npm run dev          # http://localhost:5173  (set VITE_API_URL in frontend/.env if the API is not on localhost:8000)
```

> Checkpoints (`*.pth`) are git-ignored. Copy them into `outputs/checkpoints/` on any machine that serves the API (e.g. `scp` from the Windows PC).

> Research prototype only. Not for clinical diagnosis.
