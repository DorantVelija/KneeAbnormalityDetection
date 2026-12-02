# Week 3 Report: Countering Class Imbalance with Multi-Label Focal Loss & MRI Augmentations

## Slide-Ready Executive Summary
- **Problem:** Severe class imbalance across the 4,405 knee MRI studies causes standard binary cross-entropy models to under-predict rare, clinically critical pathologies:
  - Most common: `Effusion` (**2,262** positives, 51.4%), `Medial Meniscus` (**1,984**, 45.0%), `PF OA` (**1,631**, 37.0%).
  - Rarest: `Fracture` (**268**, 6.1%), `MCL` (**407**, 9.2%), `Contusion` (**477**, 10.8%).
- **Solution Implemented (`scripts/train_focal.py`, `src/knee_abnormality/losses.py`):**
  1. **Multi-Label Focal Loss** ($\alpha = 0.25, \gamma = 2.0$) down-weighting easy negative slices and focusing gradient updates on hard positive cases.
  2. **Medical-Grade Spatial & Scanner Augmentations:** `RandomHorizontalFlip(p=0.5)`, `RandomRotation(15°)` for knee positioning variance, and `ColorJitter(brightness=0.1, contrast=0.2)` for scanner/coil intensity variance.

## Refactored Engineering Improvements (vs. Initial Draft)
- Fixed missing Windows `\\?\` long-path handling and replaced naive `images[:5]` (which picked outer boundary slices!) with **central diagnostic slice selection**.
- Enabled CUDA mixed precision (`torch.amp`) and **study-grouped holdout splits** (`GroupShuffleSplit`) so no patient studies cross between training and validation.
- Standardized checkpoint selection on **study-level Macro AUROC** rather than threshold-dependent F1 at `0.5`.
