"""Week 7: Multi-pathology Grad-CAM clinical grid + hard-negative error mining on the holdout split.

Outputs
-------
outputs/figures/gradcam_clinical_grid.png   2x4 grid: 4 holdout slices (original | Grad-CAM overlay),
                                            each for a different confidently-predicted pathology.
outputs/figures/hard_negative_errors.png    Top-6 highest-loss false-positive ("hard negative") slices:
                                            overlay for the offending class + GT vs predicted probabilities.
outputs/metrics/hard_negative_errors.csv    Tabular version of the mined errors.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import DataLoader

from knee_abnormality.config import (
    FIGURES_DIR,
    METRICS_DIR,
    PATHOLOGY_COLS,
    ensure_output_dirs,
    get_dataloader_kwargs,
    get_device,
)
from knee_abnormality.data import (
    DiagnosticKneeDataset,
    build_series_index,
    get_transforms,
    resolve_data_paths,
    to_long_path,
)
from knee_abnormality.inference import (
    ensemble_gradcam,
    ensemble_probabilities,
    load_ensemble,
    load_thresholds,
    overlay_heatmap,
)
from knee_abnormality.validation import audit_split_overlap, make_group_holdout_split

EPS = 1e-6


def load_holdout_dataset(central_slices: int, strategy: str) -> DiagnosticKneeDataset:
    img_dir, csv_path, series_csv_path = resolve_data_paths()
    df = pd.read_csv(csv_path)
    df["StudyInstanceUID"] = df.iloc[:, 0].astype(str)
    series_meta = pd.read_csv(series_csv_path) if series_csv_path else None
    study_to_series, uid_map = build_series_index(img_dir)

    train_idx, val_idx = make_group_holdout_split(df, test_size=0.2, random_state=42)
    audit_split_overlap(df.iloc[train_idx]["StudyInstanceUID"], df.iloc[val_idx]["StudyInstanceUID"], strict=True)
    _, eval_tf = get_transforms()
    return DiagnosticKneeDataset(
        df.iloc[val_idx],
        study_to_series,
        uid_map,
        label_cols=PATHOLOGY_COLS,
        transform=eval_tf,
        central_slices=central_slices,
        strategy=strategy,
        series_meta_df=series_meta,
    )


def predict_slices(models, ds, device, batch_size, num_workers) -> tuple[np.ndarray, np.ndarray]:
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, **get_dataloader_kwargs(device, num_workers))
    probs, targets = [], []
    for images, labels, _ in loader:
        probs.append(ensemble_probabilities(models, images, device))
        targets.append(labels.numpy())
    return np.vstack(probs), np.vstack(targets)


def load_display_image(path: str) -> Image.Image:
    with Image.open(to_long_path(path)) as img:
        return img.convert("RGB").resize((224, 224))


def select_grid_cases(probs, targets, n_cases: int = 4) -> list[tuple[int, int]]:
    """Pick confident true-positive slices, each for a different pathology."""
    cases, used_classes, used_slices = [], set(), set()
    tp_scores = np.where(targets > 0.5, probs, -1.0)
    order = np.dstack(np.unravel_index(np.argsort(-tp_scores, axis=None), tp_scores.shape))[0]
    for slice_idx, cls in order:
        if tp_scores[slice_idx, cls] <= 0:
            break
        if cls in used_classes or slice_idx in used_slices:
            continue
        cases.append((int(slice_idx), int(cls)))
        used_classes.add(cls)
        used_slices.add(slice_idx)
        if len(cases) == n_cases:
            break
    if len(cases) < n_cases:  # fall back to highest-probability predictions
        flat = np.argsort(-probs, axis=None)
        for slice_idx, cls in np.dstack(np.unravel_index(flat, probs.shape))[0]:
            if slice_idx in used_slices or cls in used_classes:
                continue
            cases.append((int(slice_idx), int(cls)))
            used_slices.add(slice_idx)
            used_classes.add(cls)
            if len(cases) == n_cases:
                break
    return cases


def make_clinical_grid(models, ds, probs, targets, device, save_path: Path) -> None:
    cases = select_grid_cases(probs, targets, n_cases=4)
    fig, axes = plt.subplots(2, 4, figsize=(18, 9.5))
    fig.patch.set_facecolor("#0b1120")
    for i, (slice_idx, cls) in enumerate(cases):
        row, col = divmod(i, 2)
        ax_orig, ax_cam = axes[row, col * 2], axes[row, col * 2 + 1]
        image = load_display_image(ds.image_paths[slice_idx])
        tensor, _, uid = ds[slice_idx]
        heatmap = ensemble_gradcam(models, tensor, cls, device)
        gt = "POSITIVE" if targets[slice_idx, cls] > 0.5 else "negative"

        ax_orig.imshow(image)
        ax_orig.set_title(f"Original slice\nStudy …{uid[-8:]}", color="white", fontsize=10)
        ax_cam.imshow(overlay_heatmap(image, heatmap))
        ax_cam.set_title(
            f"{PATHOLOGY_COLS[cls]}  p={probs[slice_idx, cls]:.2f}\nGround truth: {gt}",
            color="#22d3ee",
            fontsize=10,
        )
        for ax in (ax_orig, ax_cam):
            ax.axis("off")
    for j in range(len(cases), 4):
        row, col = divmod(j, 2)
        axes[row, col * 2].axis("off")
        axes[row, col * 2 + 1].axis("off")
    fig.suptitle("Ensemble Grad-CAM: Multi-Pathology Clinical Grid (Holdout Studies)", color="white", fontsize=14)
    plt.tight_layout(rect=(0, 0, 1, 0.95))
    plt.savefig(save_path, dpi=180, facecolor=fig.get_facecolor())
    plt.close()


def mine_hard_negatives(probs, targets, thresholds, top_k: int = 6) -> pd.DataFrame:
    """Rank false-positive (label=0, p>=threshold) slice/class pairs by BCE loss -log(1-p)."""
    fp_mask = (targets < 0.5) & (probs >= thresholds[None, :])
    loss = -np.log(np.clip(1.0 - probs, EPS, 1.0))
    loss = np.where(fp_mask, loss, -np.inf)
    worst_class = loss.argmax(axis=1)
    worst_loss = loss[np.arange(len(loss)), worst_class]
    order = np.argsort(-worst_loss)
    rows = []
    for slice_idx in order[:top_k]:
        if not np.isfinite(worst_loss[slice_idx]):
            break
        cls = int(worst_class[slice_idx])
        rows.append({
            "slice_index": int(slice_idx),
            "false_positive_class": PATHOLOGY_COLS[cls],
            "class_index": cls,
            "predicted_prob": round(float(probs[slice_idx, cls]), 4),
            "threshold": round(float(thresholds[cls]), 2),
            "bce_loss": round(float(worst_loss[slice_idx]), 4),
            "true_positives": ", ".join(c for c, t in zip(PATHOLOGY_COLS, targets[slice_idx]) if t > 0.5) or "None",
        })
    return pd.DataFrame(rows)


def make_hard_negative_figure(models, ds, probs, targets, errors: pd.DataFrame, device, save_path: Path) -> None:
    n = len(errors)
    if n == 0:
        print("No false-positive slices found above calibrated thresholds; skipping hard-negative figure.")
        return
    rows = int(np.ceil(n / 2))
    fig, axes = plt.subplots(rows, 4, figsize=(22, 5.2 * rows), gridspec_kw={"width_ratios": [1, 1.4, 1, 1.4]})
    axes = np.atleast_2d(axes)
    y = np.arange(len(PATHOLOGY_COLS))
    for i, rec in enumerate(errors.itertuples(index=False)):
        r, c = divmod(i, 2)
        ax_img, ax_bar = axes[r, c * 2], axes[r, c * 2 + 1]
        image = load_display_image(ds.image_paths[rec.slice_index])
        tensor, _, uid = ds[rec.slice_index]
        heatmap = ensemble_gradcam(models, tensor, rec.class_index, device)
        ax_img.imshow(overlay_heatmap(image, heatmap))
        ax_img.set_title(
            f"#{i + 1} FP: {rec.false_positive_class}\np={rec.predicted_prob:.2f} (thr {rec.threshold:.2f}) "
            f"loss={rec.bce_loss:.2f}\nStudy …{uid[-8:]}",
            fontsize=9,
        )
        ax_img.axis("off")

        p = probs[rec.slice_index]
        t = targets[rec.slice_index]
        colors = ["#e11d48" if j == rec.class_index else "#0891b2" for j in y]
        ax_bar.barh(y, p, color=colors, alpha=0.85, label="Predicted prob")
        ax_bar.scatter(t, y, marker="D", color="#10b981", zorder=3, label="Ground truth (0/1)")
        ax_bar.set_yticks(y)
        ax_bar.set_yticklabels(PATHOLOGY_COLS, fontsize=8)
        ax_bar.invert_yaxis()
        ax_bar.set_xlim(0, 1.05)
        ax_bar.grid(axis="x", alpha=0.3)
        if i == 0:
            ax_bar.legend(loc="lower right", fontsize=8)
    for j in range(n, rows * 2):
        r, c = divmod(j, 2)
        axes[r, c * 2].axis("off")
        axes[r, c * 2 + 1].axis("off")
    fig.suptitle("Top Hard-Negative Errors (highest-loss false positives on holdout)", fontsize=14)
    plt.tight_layout(rect=(0, 0, 1, 0.97))
    plt.savefig(save_path, dpi=160)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Week 7 Grad-CAM clinical grid + hard-negative error analysis.")
    parser.add_argument("--central-slices", type=int, default=5)
    parser.add_argument("--strategy", choices=["series_aware", "central_window"], default="series_aware")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--max-studies", type=int, default=None, help="Debug: limit holdout studies for quick runs.")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    ensure_output_dirs()
    device = get_device(args.device)
    models = load_ensemble(device)
    if not models:
        raise FileNotFoundError("No checkpoints found in outputs/checkpoints/.")
    for arch, (_, ckpt) in models.items():
        print(f"Loaded {arch}: {ckpt.name}")
    print(f"Device: {device}")

    ds = load_holdout_dataset(args.central_slices, args.strategy)
    if args.max_studies:
        keep = set(list(dict.fromkeys(ds.study_uids))[: args.max_studies])
        idx = [i for i, u in enumerate(ds.study_uids) if u in keep]
        ds.image_paths = [ds.image_paths[i] for i in idx]
        ds.labels = [ds.labels[i] for i in idx]
        ds.study_uids = [ds.study_uids[i] for i in idx]
    print(f"Holdout slices: {len(ds)}")

    probs, targets = predict_slices(models, ds, device, args.batch_size, args.num_workers)
    thresholds = load_thresholds()

    grid_path = FIGURES_DIR / "gradcam_clinical_grid.png"
    make_clinical_grid(models, ds, probs, targets, device, grid_path)
    print(f"Saved {grid_path}")

    errors = mine_hard_negatives(probs, targets, thresholds, top_k=args.top_k)
    errors.insert(1, "study_uid", [ds.study_uids[i] for i in errors["slice_index"]] if len(errors) else [])
    errors.to_csv(METRICS_DIR / "hard_negative_errors.csv", index=False)
    hn_path = FIGURES_DIR / "hard_negative_errors.png"
    make_hard_negative_figure(models, ds, probs, targets, errors, device, hn_path)
    if len(errors):
        print(f"Saved {hn_path}")
        print(errors.to_string(index=False))


if __name__ == "__main__":
    main()
