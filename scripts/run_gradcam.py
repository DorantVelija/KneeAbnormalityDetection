"""Grad-CAM explainability: a single CLI with two modes.

    single  Original Week 4 behavior: one checkpoint, one slice (or an auto-picked positive
            study), save a 3-panel original/heatmap/overlay figure.
    grid    Original Week 7 behavior: the full ensemble on the holdout split, a 2x4
            multi-pathology clinical grid, and hard-negative (highest-loss false positive)
            mining with its own figure + CSV.

Replaces the former run_gradcam.py and error_analysis_gradcam.py.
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
from torch.utils.data import DataLoader

from knee_abnormality.config import (
    CHECKPOINTS_DIR,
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
    select_study_slices,
    to_long_path,
)
from knee_abnormality.gradcam import GradCAM
from knee_abnormality.inference import (
    ensemble_gradcam,
    ensemble_probabilities,
    load_ensemble,
    load_thresholds,
    overlay_heatmap,
)
from knee_abnormality.models import create_model, load_checkpoint
from knee_abnormality.validation import audit_split_overlap, make_group_holdout_split

EPS = 1e-6


def load_display_image(path: str, size: tuple[int, int] = (224, 224)) -> Image.Image:
    """Open an MRI slice from disk and resize it for display (shared by both modes)."""
    with Image.open(to_long_path(path)) as img:
        return img.convert("RGB").resize(size)


# ---------------------------------------------------------------------------
# Mode: single
# ---------------------------------------------------------------------------


def _pick_default_slice(img_dir: Path, csv_path: Path, series_csv_path: Path | None) -> tuple[Path, str]:
    df = pd.read_csv(csv_path)
    series_meta = pd.read_csv(series_csv_path) if series_csv_path else None
    study_to_series, uid_map = build_series_index(img_dir)

    priority_lookup = {}
    if series_meta is not None:
        priority_lookup = (
            series_meta.sort_values(by=["StudyInstanceUID", "Fluid_Sensitive"], ascending=[True, False])
            .groupby("StudyInstanceUID")["SeriesInstanceUID"]
            .apply(lambda s: [str(x) for x in s])
            .to_dict()
        )

    pos_mask = df[PATHOLOGY_COLS].sum(axis=1) > 0
    candidate_df = df[pos_mask] if pos_mask.any() else df

    for _, row in candidate_df.iterrows():
        uid = str(row.iloc[0])
        slices = select_study_slices(
            uid, study_to_series, uid_map, priority_lookup, central_slices=5, strategy="series_aware",
        )
        if slices:
            return Path(slices[0]), uid

    raise FileNotFoundError(f"No valid MRI slices found under {img_dir}")


def run_single(args: argparse.Namespace) -> None:
    ensure_output_dirs()
    device = get_device(args.device)
    model = create_model(args.arch, num_classes=len(PATHOLOGY_COLS), pretrained=False, device=device)

    if args.checkpoint.exists():
        load_checkpoint(model, args.checkpoint, device)
        print(f"Loaded checkpoint: {args.checkpoint}")
    else:
        print(f"Warning: {args.checkpoint} not found; using untrained weights for demo.")

    if args.image is not None:
        image_path = args.image
        study_label = image_path.parent.parent.name
    else:
        img_dir, csv_path, series_csv_path = resolve_data_paths()
        image_path, study_label = _pick_default_slice(img_dir, csv_path, series_csv_path)

    print(f"Running Grad-CAM on study {study_label} | slice: {image_path.name}")
    original_img = load_display_image(image_path)

    _, eval_tf = get_transforms()
    input_tensor = eval_tf(original_img).unsqueeze(0).to(device)

    grad_cam = GradCAM(model, arch=args.arch)
    try:
        heatmap, pred_idx, probs = grad_cam(input_tensor, class_idx=args.class_idx)
    finally:
        grad_cam.close()

    pathology = PATHOLOGY_COLS[pred_idx]
    prob = float(probs[pred_idx])

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(original_img)
    axes[0].set_title(f"Original MRI Slice\n(Study ...{study_label[-8:]})")
    axes[0].axis("off")

    axes[1].imshow(heatmap, cmap="jet")
    axes[1].set_title(f"{args.arch.upper()} Attention (Grad-CAM)")
    axes[1].axis("off")

    axes[2].imshow(original_img)
    axes[2].imshow(heatmap, cmap="jet", alpha=0.5)
    axes[2].set_title(f"Clinical Overlay\n{pathology} (p={prob:.3f})")
    axes[2].axis("off")

    plt.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(args.output, dpi=200)
    plt.close()
    print(f"Saved Grad-CAM overlay to {args.output}")


# ---------------------------------------------------------------------------
# Mode: grid
# ---------------------------------------------------------------------------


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
        df.iloc[val_idx], study_to_series, uid_map, label_cols=PATHOLOGY_COLS, transform=eval_tf,
        central_slices=central_slices, strategy=strategy, series_meta_df=series_meta,
    )


def predict_slices(models, ds, device, batch_size, num_workers) -> tuple[np.ndarray, np.ndarray]:
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, **get_dataloader_kwargs(device, num_workers))
    probs, targets = [], []
    for images, labels, _ in loader:
        probs.append(ensemble_probabilities(models, images, device))
        targets.append(labels.numpy())
    return np.vstack(probs), np.vstack(targets)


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
    if len(cases) < n_cases:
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
            color="#22d3ee", fontsize=10,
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


def run_grid(args: argparse.Namespace) -> None:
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


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Grad-CAM explainability (single slice, or full holdout grid + error mining).")
    sub = parser.add_subparsers(dest="mode", required=True)

    p_single = sub.add_parser("single", help="One checkpoint, one slice: 3-panel original/heatmap/overlay figure.")
    p_single.add_argument("--arch", choices=["resnet50", "densenet121"], default="resnet50")
    p_single.add_argument("--checkpoint", type=Path, default=CHECKPOINTS_DIR / "best_kfold_resnet50.pth")
    p_single.add_argument("--image", type=Path, default=None)
    p_single.add_argument("--class-idx", type=int, default=None)
    p_single.add_argument("--output", type=Path, default=FIGURES_DIR / "gradcam_proof.png")
    p_single.add_argument("--device", type=str, default=None)

    p_grid = sub.add_parser("grid", help="Full ensemble, holdout-wide: multi-pathology grid + hard-negative mining.")
    p_grid.add_argument("--central-slices", type=int, default=5)
    p_grid.add_argument("--strategy", choices=["series_aware", "central_window"], default="series_aware")
    p_grid.add_argument("--batch-size", type=int, default=64)
    p_grid.add_argument("--num-workers", type=int, default=None)
    p_grid.add_argument("--top-k", type=int, default=6)
    p_grid.add_argument("--max-studies", type=int, default=None, help="Debug: limit holdout studies for quick runs.")
    p_grid.add_argument("--device", type=str, default=None)

    args = parser.parse_args()
    if args.mode == "single":
        run_single(args)
    else:
        run_grid(args)


if __name__ == "__main__":
    main()
