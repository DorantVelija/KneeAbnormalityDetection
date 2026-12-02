"""Week 4 refactored: Grad-CAM explainability visualization with pathology names."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

from knee_abnormality.config import (
    CHECKPOINTS_DIR,
    FIGURES_DIR,
    PATHOLOGY_COLS,
    ensure_output_dirs,
    get_device,
)
from knee_abnormality.data import (
    build_series_index,
    get_transforms,
    resolve_data_paths,
    select_study_slices,
    to_long_path,
)
from knee_abnormality.gradcam import GradCAM
from knee_abnormality.models import create_model, load_checkpoint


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

    # Prefer a positive study so Grad-CAM highlights an actual abnormality
    pos_mask = df[PATHOLOGY_COLS].sum(axis=1) > 0
    candidate_df = df[pos_mask] if pos_mask.any() else df

    for _, row in candidate_df.iterrows():
        uid = str(row.iloc[0])
        slices = select_study_slices(
            uid,
            study_to_series,
            uid_map,
            priority_lookup,
            central_slices=5,
            strategy="series_aware",
        )
        if slices:
            return Path(slices[0]), uid

    raise FileNotFoundError(f"No valid MRI slices found under {img_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Grad-CAM clinical overlay.")
    parser.add_argument("--arch", choices=["resnet50", "densenet121"], default="resnet50")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=CHECKPOINTS_DIR / "best_kfold_resnet50.pth",
    )
    parser.add_argument("--image", type=Path, default=None)
    parser.add_argument("--class-idx", type=int, default=None)
    parser.add_argument("--output", type=Path, default=FIGURES_DIR / "gradcam_proof.png")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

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
    with Image.open(to_long_path(image_path)) as img:
        original_img = img.convert("RGB").resize((224, 224))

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


if __name__ == "__main__":
    main()
