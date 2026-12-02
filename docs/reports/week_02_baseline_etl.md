# Week 2 Report: Baseline ETL Pipeline, Multi-Label ResNet50 & Hardware Migration

## Slide-Ready Executive Summary
- **Goal:** Build an end-to-end multi-label MRI ETL pipeline and baseline classifier across 12 knee pathologies.
- **Core Bottlenecks Solved:**
  1. **Double-nested DICOM-to-JPEG folders** (`train_series/<StudyUID>/<SeriesUID>/<slices>`) and **extensionless/mixed image filenames** caused initial `glob`-based loaders to return `0` samples or hang across 18,000+ scans. Replaced with a **single-pass `os.walk` index** mapping all studies in under 1 second.
  2. **macOS `spawn` multiprocessing crash:** Wrapped execution in `if __name__ == "__main__":` and moved dataset classes to top-level modules.
  3. **Compute bottleneck:** Initial Apple Silicon MPS runs required ~3h 26m per epoch across all 654k slices; migrated training to a **Windows NVIDIA RTX 5070 (CUDA 12.4, Python 3.12.10)** with mixed precision (`torch.amp`).

## Technical Implementation
- **Backbone:** ImageNet-pretrained `ResNet50` with a 12-output linear classification head (`BCEWithLogitsLoss`, `AdamW`, `lr=1e-4`).
- **Dataset Scope:** `pseudolabeled-train.csv` (**4,405 unique studies** across 12 pathologies: `ACL`, `MCL`, `Medial Meniscus`, `Lateral Meniscus`, `Medial OA`, `Lateral OA`, `PF OA`, `Effusion`, `Synovitis`, `Baker's`, `Contusion`, `Fracture`).
- **Visual Sanity Check:** Generated `outputs/figures/sample_mri_batch.png` verifying image un-normalization and label alignment.

## Key Limitation Identified
- Random row-level `train_test_split` and full-slice ingestion (~30 slices/series) introduced peripheral non-diagnostic slices and lacked strict patient-grouped validation—motivating the Weeks 3–6 improvements.
