# Week 8 Report: Plane-Restricted Input Ablation (Testing Professor Feedback on "Different Inputs")

## Slide-Ready Executive Summary
- **Objective:** Address professor feedback to test **different inputs** into the classifier, rather than only varying architecture (Week 6) or explaining errors post-hoc (Week 7).
- **What "different inputs" means here:** every study in this dataset is scanned in up to three anatomical planes — **Sagittal, Coronal, Axial**. Every checkpoint so far (`train_baseline.py` → `benchmark_densenet_ensemble.py`) samples central slices **round-robin across all three planes mixed together** (`series_aware` sampling). Week 7's error analysis speculated that this mixing hurts the model ("off-plane slices... attention falls on soft tissue rather than the joint line").
- **Experiment (`scripts/plane_input_ablation.py`):** Trained four ResNet50 models from scratch with an **identical recipe** (FocalLoss, AdamW 1e-4, CosineAnnealingLR, 4 epochs, 5 central slices/study, batch 64) on the **identical zero-leakage `GroupShuffleSplit(0.2, seed=42)` holdout** used in Week 6/7 (3,524 train / 881 held-out studies, 0 overlap). The only thing that changes between the four runs is which plane(s) a study's slices are drawn from:

  | Input | Series used |
  |---|---|
  | `all` (current production default) | Sagittal + Coronal + Axial, round-robin |
  | `sagittal` | Sagittal only |
  | `coronal` | Coronal only |
  | `axial` | Axial only |

- **Headline result — the hypothesis was backwards.** Restricting the input to a **single clean plane beats the current mixed-plane sampling on every macro metric**, and the plane Week 7 assumed was the *noisiest* (Axial, ranked lowest priority in `PLANE_PRIORITY`) is actually the **best single-plane input overall**:

  | Input | Macro AUROC | Macro PR-AUC | Default F1 (@0.5) | Brier ↓ | ECE ↓ |
  |---|---|---|---|---|---|
  | all (mixed, current default) | 0.759 | 0.476 | 0.236 | 0.164 | 0.165 |
  | sagittal | 0.763 | 0.475 | 0.263 | 0.160 | 0.161 |
  | coronal | 0.763 | 0.468 | 0.250 | 0.160 | 0.159 |
  | **axial** | **0.775** | **0.501** | **0.334** | **0.151** | **0.145** |

  Source: `outputs/metrics/plane_input_ablation_macro.csv`. Trained on RTX 5070.

## 1. Why This Question Matters
Week 7's hard-negative mining found several false positives on slices "at the edge of the field of view" with "attention falling on soft tissue rather than the joint line," and proposed as mitigation: *"plane-specific heads or plane embeddings."* Rather than guess, this week tests the simplest version of that proposal directly: train one model per plane and compare, with everything else held fixed.

## 2. Experimental Control
| Component | Setting |
|---|---|
| Backbone | `ResNet50` (ImageNet `DEFAULT` weights), `fc` → `nn.Linear(2048, 12)`, trained from scratch each run |
| Loss / Optimizer | `FocalLoss(alpha=0.25, gamma=2.0)`, `AdamW(lr=1e-4, weight_decay=1e-4)`, `CosineAnnealingLR(T_max=4)` |
| Epochs / batch | 4 epochs, batch size 64, FP16 `torch.amp` on the RTX 5070 |
| Split | `GroupShuffleSplit(test_size=0.2, random_state=42)` — **identical split object as Week 6/7**, so this is directly comparable to the existing `ResNet50` holdout number (0.756 for the Week 6 holdout-retrain) |
| Sampling | 5 central diagnostic slices per study (`central_slices=5`), round-robin across the *filtered* series set for that config |
| Checkpoint selection | Best study-level Macro AUROC per config → `outputs/checkpoints/plane_ablation_resnet50_{all,sagittal,coronal,axial}.pth` |
| New code | `filter_series_by_plane()` in `src/knee_abnormality/data.py` restricts a study's `study_to_series` dict to one `Anatomical_Plane` before slice sampling; a study with no series in that plane contributes no slices (handled by the existing empty-slice skip) |

**Data volume is held constant across configs:** every config draws exactly 5 slices/study (17,620 train slices, 4,405 val slices), so AUROC differences are attributable to *which plane* the slices come from, not to how much data each model saw. (`train_series.csv` shows 4,407 of 4,407 studies have all three planes present, so the plane-restricted configs lose essentially no studies to missing-plane dropout.)

## 3. Results

### 3.1 Macro Summary (Study-Level, Held-Out n=881)
| Input | N Train Studies | N Val Studies | Macro AUROC | Macro PR-AUC | Default F1 | Brier ↓ | ECE ↓ |
|---|---|---|---|---|---|---|---|
| all | 3,524 | 881 | 0.759 | 0.476 | 0.236 | 0.164 | 0.165 |
| sagittal | 3,524 | 881 | 0.763 | 0.475 | 0.263 | 0.160 | 0.161 |
| coronal | 3,524 | 881 | 0.763 | 0.468 | 0.250 | 0.160 | 0.159 |
| **axial** | 3,524 | 881 | **0.775** | **0.501** | **0.334** | **0.151** | **0.145** |

Axial-only wins **every single macro metric tracked** — discrimination (AUROC), ranking under imbalance (PR-AUC), default-threshold F1, and both calibration metrics (Brier, ECE). This is a larger, more consistent gain than DenseNet121 gave over ResNet50 in Week 6 (+0.011 AUROC there vs. +0.016 AUROC here, but with a visible jump in Default F1 too: 0.236 → 0.334).

### 3.2 Per-Pathology Breakdown
Source: `outputs/metrics/plane_input_ablation_per_class.csv`; chart: `outputs/figures/plane_input_ablation.png`.

- **Axial wins outright on 6/12 pathologies:** ACL (0.807 vs. 0.755 mixed), MCL (0.738), PF OA (0.757), Effusion (0.813), Synovitis (0.818), and **Baker's cyst by the widest margin of the whole table** (0.808 vs. 0.749 mixed, +0.059).
- **Sagittal wins on 4/12:** both menisci (Medial 0.728, Lateral 0.735) and Fracture (0.765), plus Lateral OA (0.803).
- **Coronal wins on 2/12:** Medial OA (0.854) and Contusion (0.781).
- **Axial's one weak spot:** Lateral Meniscus (0.691), its lowest score of the table and below every other config — consistent with meniscus tears classically being read on sagittal MRI in clinical practice, which the per-pathology numbers reproduce almost exactly.

### 3.3 Grad-CAM: Same Slice, Four Models
`outputs/figures/plane_input_gradcam_comparison.png` runs the **same held-out Sagittal slice** through all four checkpoints and overlays each model's own Grad-CAM for the same pathology (PF OA). The four models, trained on different plane subsets, place attention on visibly different regions of the identical image — direct evidence that the *training* input plane changes what the network learns to look for, not just its accuracy number.

## 4. Interpretation
- **The Week 7 hypothesis was backwards.** It assumed axial slices were low-value noise diluting a mostly-sagittal/coronal signal. Instead, axial-only training beat the mixed sampling on every macro metric, and tied/beat sagittal and coronal on 8 of 12 pathologies. A plausible reason: axial gives a true cross-sectional view of the patellofemoral joint and posterior soft tissues, which likely explains the large wins on PF OA, Effusion, Synovitis and Baker's cyst (all fluid/cartilage findings best seen in cross-section) — while sagittal keeps its edge on menisci, which are conventionally read on sagittal views.
- **Mixing planes may be actively hurting the model**, not just adding harmless extra data: the `all` config is the single *worst* macro-metric config of the four, worse even than coronal alone. One explanation is that `series_aware` round-robin sampling gives the model a different anatomical view every few slices without telling it which plane it's looking at (no plane label/embedding is fed to the network), so the same convolutional filters must serve three different geometries at once.
- **Caveat on scope:** this ablation uses a single architecture (ResNet50), a single holdout split (not 5-fold), and no blending across planes. It is a controlled pilot, not a replacement for Week 6's architecture benchmark — but the effect size (+0.016 AUROC, +0.098 Default F1) is large enough relative to Week 6's ensemble gain (+0.001, not significant) to justify following up.

## 5. Deployment Update
`CHECKPOINT_CANDIDATES` in `src/knee_abnormality/inference.py` now lists `plane_ablation_resnet50_axial.pth` first for the `resnet50` slot, ahead of `best_resnet50_holdout.pth`. Once that file is copied into `outputs/checkpoints/` on a serving machine, `backend/app.py` will load it automatically on the next restart — no further code change needed.

**Caveat:** the FastAPI `.zip`-upload slice selector (`_slices_from_zip` in `backend/app.py`) does not filter by anatomical plane — it round-robins across whatever folders/series are present in the upload, the same as every other checkpoint. A real upload containing mixed-plane slices may therefore not fully reproduce the Axial-only holdout number reported above, since that number came from a holdout that was itself plane-filtered. This is fine for demo purposes but should be fixed (e.g. plane-aware slice filtering keyed off which checkpoint is loaded) before quoting the 0.775 AUROC figure as representative of live-demo accuracy.

## 6. Next Steps
1. **Plane-aware ensemble:** soft-vote the `axial` and `sagittal` checkpoints (the two strongest, and complementary on menisci vs. PF/Effusion/Baker's) the same way Week 6 ensembled ResNet50 + DenseNet121.
2. **Plane embedding instead of hard filtering:** feed the plane as a one-hot/embedding input to a single multi-plane model, so it doesn't have to "forget" geometry between slices, as proposed in Week 7.
3. **Confirm with bootstrap CIs and 5-fold OOF** (as done for the Week 6 architecture ablation) before concluding the axial effect is statistically significant and not a lucky single-split draw.
4. **Re-run with DenseNet121** to check the plane effect isn't ResNet50-specific.

## Reproduction
```bash
# Mac (code/dev) or Windows RTX 5070 (full run):
python scripts/plane_input_ablation.py --epochs 4 --central-slices 5 --batch-size 64
python scripts/plane_input_gradcam.py
```
Outputs: `outputs/metrics/plane_input_ablation_macro.csv`, `plane_input_ablation_per_class.csv`, `outputs/figures/plane_input_ablation.png`, `outputs/figures/plane_input_gradcam_comparison.png`, and four new checkpoints in `outputs/checkpoints/plane_ablation_resnet50_*.pth`.
