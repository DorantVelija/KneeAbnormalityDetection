# Week 4 Report: Explainable AI (Grad-CAM) & 12-Class Head Alignment

## Slide-Ready Executive Summary
- **Goal:** Ensure predictions are clinically interpretable—confirming the CNN attends to intra-articular knee anatomy (menisci, cruciate ligaments, joint space) rather than background padding or border artifacts.
- **Implementation (`src/knee_abnormality/gradcam.py`, `scripts/run_gradcam.py`):**
  - Dependency-free Grad-CAM module hooking forward activations and backward gradients on `ResNet50.layer4[-1].conv3` (and extended in Week 6 to `DenseNet121.features[-1]`).
  - Generates 3-panel clinical proof overlays (`Original MRI Slice` | `Network Attention Heatmap` | `Clinical Overlay` with pathology name and predicted sigmoid probability) saved to `outputs/figures/gradcam_proof.png`.

## Critical Bug Fixed
- Resolved a `[12, 2048]` vs `[10, 2048]` tensor shape mismatch caused by early drafts hardcoding 10 classes while the dataset and trained checkpoint (`outputs/checkpoints/best_resnet50_model.pth`) use all **12 pathology columns** (`df.columns[2:14]`).
- Updated slice selection in `scripts/run_gradcam.py` to sample central fluid-sensitive sagittal/coronal slices from positive studies rather than picking an arbitrary first file from `os.walk`.
