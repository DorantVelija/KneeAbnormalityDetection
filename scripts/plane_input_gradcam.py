"""Week 8: Grad-CAM comparison across the four plane-restricted checkpoints.

Runs the *same* Sagittal slice from one held-out study through all four
plane_ablation_resnet50_{all,sagittal,coronal,axial}.pth checkpoints and overlays each
model's own Grad-CAM for the same pathology, to visualise how restricting the training
input plane changes what the network learns to look at.

Output: outputs/figures/plane_input_gradcam_comparison.png
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image

from knee_abnormality.config import CHECKPOINTS_DIR, FIGURES_DIR, PATHOLOGY_COLS, ensure_output_dirs, get_device
from knee_abnormality.data import (
    build_series_index,
    filter_series_by_plane,
    get_transforms,
    resolve_data_paths,
    select_study_slices,
    to_long_path,
)
from knee_abnormality.gradcam import GradCAM
from knee_abnormality.models import create_model, load_checkpoint
from knee_abnormality.validation import make_group_holdout_split

PLANE_KEYS = ["all", "sagittal", "coronal", "axial"]


def main() -> None:
    ensure_output_dirs()
    device = get_device(None)
    print(f"Device: {device}")

    img_dir, csv_path, series_csv_path = resolve_data_paths()
    df = pd.read_csv(csv_path)
    df["StudyInstanceUID"] = df.iloc[:, 0].astype(str)
    series_meta = pd.read_csv(series_csv_path)
    study_to_series, uid_map = build_series_index(img_dir)

    _, val_idx = make_group_holdout_split(df, test_size=0.2, random_state=42)
    val_df = df.iloc[val_idx].reset_index(drop=True)

    sagittal_series = filter_series_by_plane(study_to_series, series_meta, "Sagittal")

    # Pick the first held-out study (with all three planes present) that has >= 2 positives,
    # so the chosen pathology is clinically meaningful.
    chosen_uid, chosen_label, chosen_col = None, None, None
    for _, row in val_df.iterrows():
        uid = str(row["StudyInstanceUID"])
        if uid not in sagittal_series:
            continue
        label_vals = row[PATHOLOGY_COLS].values.astype(np.float32)
        if label_vals.sum() < 2:
            continue
        chosen_uid = uid
        chosen_col = PATHOLOGY_COLS[int(np.argmax(label_vals))]
        chosen_label = label_vals
        break

    if chosen_uid is None:
        raise RuntimeError("No suitable held-out study found.")
    class_idx = PATHOLOGY_COLS.index(chosen_col)
    print(f"Study: ...{chosen_uid[-10:]} | Target pathology: {chosen_col} | Positives: {int(chosen_label.sum())}")

    slice_path = select_study_slices(
        chosen_uid, sagittal_series, uid_map, priority_lookup={}, central_slices=1, strategy="series_aware",
    )[0]
    print(f"Slice: {slice_path}")

    _, eval_tf = get_transforms()
    with Image.open(to_long_path(slice_path)) as img:
        pil_img = img.convert("RGB")
    tensor = eval_tf(pil_img).unsqueeze(0)

    fig, axes = plt.subplots(1, len(PLANE_KEYS) + 1, figsize=(4.2 * (len(PLANE_KEYS) + 1), 4.6))
    axes[0].imshow(pil_img, cmap="gray")
    axes[0].set_title("Input Slice\n(Sagittal)")
    axes[0].axis("off")

    for i, plane_key in enumerate(PLANE_KEYS, start=1):
        ckpt = CHECKPOINTS_DIR / f"plane_ablation_resnet50_{plane_key}.pth"
        model = create_model("resnet50", num_classes=len(PATHOLOGY_COLS), pretrained=False, device=device)
        load_checkpoint(model, ckpt, device)
        model.eval()

        cam = GradCAM(model, arch="resnet50")
        try:
            with torch.enable_grad():
                heatmap, _, probs = cam(tensor.to(device), class_idx=class_idx, output_size=(224, 224))
        finally:
            cam.close()

        base = np.asarray(pil_img.resize((224, 224)), dtype=np.float32) / 255.0
        colored = matplotlib.colormaps["jet"](heatmap)[..., :3]
        blended = np.clip(0.55 * base + 0.45 * colored, 0.0, 1.0)

        axes[i].imshow(blended)
        axes[i].set_title(f"Trained on: {plane_key}\np({chosen_col})={probs[class_idx]:.2f}")
        axes[i].axis("off")

    fig.suptitle(
        f"Week 8: Same Input Slice, Four Plane-Restricted Models — Target: {chosen_col} "
        f"(Study ...{chosen_uid[-8:]})",
        fontsize=12,
    )
    plt.tight_layout()
    out_path = FIGURES_DIR / "plane_input_gradcam_comparison.png"
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
