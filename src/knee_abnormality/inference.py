"""Shared inference helpers: checkpoint discovery, ensemble scoring, thresholds, Grad-CAM overlays."""

from __future__ import annotations

import base64
import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn

from .config import CHECKPOINTS_DIR, METRICS_DIR, PATHOLOGY_COLS
from .gradcam import GradCAM
from .models import create_model, load_checkpoint

# Preference order per architecture. Holdout-trained weights come first because they are
# the only ones guaranteed not to have seen the GroupShuffleSplit(42) holdout studies.
# plane_ablation_resnet50_axial.pth (Week 8) is listed first: on the identical holdout it
# beat best_resnet50_holdout.pth on every macro metric (0.775 vs 0.756 AUROC). It was trained
# on Axial-only input, so it expects Axial series slices specifically, not the mixed-plane
# sampling the other checkpoints assume.
CHECKPOINT_CANDIDATES: dict[str, list[str]] = {
    "resnet50": [
        "plane_ablation_resnet50_axial.pth",
        "best_resnet50_holdout.pth",
        "best_resnet50_model.pth",
        "best_kfold_resnet50.pth",
    ],
    "densenet121": [
        "best_densenet121_model.pth",
        "best_kfold_densenet121.pth",
    ],
}


def find_checkpoint(arch: str, checkpoints_dir: Path = CHECKPOINTS_DIR) -> Path | None:
    """Return the first existing checkpoint for an architecture, or None."""
    for name in CHECKPOINT_CANDIDATES[arch]:
        path = checkpoints_dir / name
        if path.exists():
            return path
    return None


def load_ensemble(
    device: torch.device,
    checkpoints_dir: Path = CHECKPOINTS_DIR,
    num_classes: int = len(PATHOLOGY_COLS),
) -> dict[str, tuple[nn.Module, Path]]:
    """Load every available architecture checkpoint into eval-mode models."""
    loaded: dict[str, tuple[nn.Module, Path]] = {}
    for arch in CHECKPOINT_CANDIDATES:
        ckpt = find_checkpoint(arch, checkpoints_dir)
        if ckpt is None:
            continue
        model = create_model(arch, num_classes=num_classes, pretrained=False, device=device)
        load_checkpoint(model, ckpt, device)
        model.eval()
        loaded[arch] = (model, ckpt)
    return loaded


def load_thresholds(
    metrics_csv: Path = METRICS_DIR / "validity_metrics_table.csv",
    label_cols: list[str] = PATHOLOGY_COLS,
    default: float = 0.5,
) -> np.ndarray:
    """Read per-class optimal thresholds from a metrics table, falling back to 0.5."""
    thresholds = np.full(len(label_cols), default, dtype=np.float32)
    if not metrics_csv.exists():
        return thresholds
    try:
        table = pd.read_csv(metrics_csv)
    except Exception:
        return thresholds
    col = next(
        (c for c in ("Optimal_Threshold", "Applied_Threshold") if c in table.columns), None
    )
    if col is None or "Pathology" not in table.columns:
        return thresholds
    lookup = dict(zip(table["Pathology"].astype(str), table[col]))
    for i, name in enumerate(label_cols):
        value = lookup.get(name)
        if value is not None and np.isfinite(value) and 0.0 < float(value) < 1.0:
            thresholds[i] = float(value)
    return thresholds


@torch.no_grad()
def ensemble_probabilities(
    models: dict[str, tuple[nn.Module, Path]] | list[nn.Module],
    batch: torch.Tensor,
    device: torch.device,
) -> np.ndarray:
    """Soft-voting ensemble: equal-weight mean of per-model sigmoid probabilities."""
    module_list = [m for m, _ in models.values()] if isinstance(models, dict) else list(models)
    if not module_list:
        raise RuntimeError("No models loaded for inference.")
    batch = batch.to(device)
    use_amp = device.type == "cuda"
    probs = []
    for model in module_list:
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(batch)
        probs.append(torch.sigmoid(logits.float()).cpu().numpy())
    return np.mean(probs, axis=0)


def ensemble_gradcam(
    models: dict[str, tuple[nn.Module, Path]],
    image_tensor: torch.Tensor,
    class_idx: int,
    device: torch.device,
) -> np.ndarray:
    """Average Grad-CAM heatmaps of every loaded model for a single class."""
    heatmaps = []
    x = image_tensor.unsqueeze(0).to(device) if image_tensor.dim() == 3 else image_tensor.to(device)
    for arch, (model, _) in models.items():
        cam = GradCAM(model, arch=arch)
        try:
            with torch.enable_grad():
                heatmap, _, _ = cam(x, class_idx=class_idx, output_size=tuple(x.shape[-2:]))
        finally:
            cam.close()
        heatmaps.append(heatmap)
    merged = np.mean(heatmaps, axis=0)
    merged = merged - merged.min()
    return merged / (merged.max() + 1e-7)


def overlay_heatmap(image: Image.Image, heatmap: np.ndarray, alpha: float = 0.45) -> Image.Image:
    """Blend a [0,1] heatmap (jet colormap) over an RGB image."""
    base = image.convert("RGB")
    heat = Image.fromarray(np.uint8(heatmap * 255)).resize(base.size, Image.BILINEAR)
    colored = matplotlib.colormaps["jet"](np.asarray(heat) / 255.0)[..., :3]
    base_arr = np.asarray(base, dtype=np.float32) / 255.0
    blended = (1.0 - alpha) * base_arr + alpha * colored
    return Image.fromarray(np.uint8(np.clip(blended, 0.0, 1.0) * 255))


def image_to_base64_png(image: Image.Image) -> str:
    """Encode a PIL image as a base64 PNG string (no data: prefix)."""
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")
