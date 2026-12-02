"""FastAPI inference server for the knee MRI ResNet50 + DenseNet121 soft-voting ensemble.

Run from the repo root:
    uvicorn backend.app:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import io
import sys
import zipfile
from pathlib import Path, PurePosixPath

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError
import torch

from knee_abnormality.config import CHECKPOINTS_DIR, PATHOLOGY_COLS, get_device
from knee_abnormality.data import get_transforms, select_study_slices
from knee_abnormality.inference import (
    ensemble_gradcam,
    ensemble_probabilities,
    image_to_base64_png,
    load_ensemble,
    load_thresholds,
    overlay_heatmap,
)

CENTRAL_SLICES = 5
MAX_UPLOAD_BYTES = 200 * 1024 * 1024
MAX_ZIP_MEMBERS = 5000

app = FastAPI(title="Knee MRI Abnormality Inference API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

DEVICE = get_device()
MODELS = load_ensemble(DEVICE)
THRESHOLDS = load_thresholds()
_, EVAL_TF = get_transforms()


def _is_hidden(name: str) -> bool:
    parts = PurePosixPath(name).parts
    return any(p.startswith(".") or p == "__MACOSX" for p in parts)


def _open_image(raw: bytes) -> Image.Image | None:
    try:
        with Image.open(io.BytesIO(raw)) as img:
            return img.convert("RGB")
    except (UnidentifiedImageError, OSError):
        return None


def _slices_from_zip(raw: bytes) -> tuple[list[Image.Image], list[str], int]:
    """Read images from a zip in memory (nothing is extracted to disk) and select the central
    diagnostic slices. Members are grouped by parent folder (= series); extensionless files are
    accepted and anything PIL cannot decode is skipped.
    """
    try:
        archive = zipfile.ZipFile(io.BytesIO(raw))
    except zipfile.BadZipFile as exc:
        raise HTTPException(status_code=400, detail="Invalid .zip archive.") from exc

    members = [m for m in archive.infolist() if not m.is_dir() and not _is_hidden(m.filename)]
    if len(members) > MAX_ZIP_MEMBERS:
        raise HTTPException(status_code=413, detail=f"Zip has more than {MAX_ZIP_MEMBERS} files.")

    # Keep only members PIL can identify (header-only parse; extensionless files are fine).
    decodable: dict[str, bytes] = {}
    for m in members:
        data = archive.read(m.filename)
        try:
            with Image.open(io.BytesIO(data)):
                decodable[m.filename] = data
        except (UnidentifiedImageError, OSError):
            continue

    series: dict[str, list[str]] = {}
    for name in decodable:
        series.setdefault(str(PurePosixPath(name).parent), []).append(name)
    for names in series.values():
        names.sort()  # same lexicographic ordering as build_series_index during training

    study = "upload"
    selected = select_study_slices(
        uid=study,
        study_to_series={study: series},
        uid_map={},
        priority_lookup={},
        central_slices=CENTRAL_SLICES,
        strategy="series_aware",
    ) if series else []
    images, names = [], []
    for name in selected:
        img = _open_image(decodable[name])
        if img is not None:
            images.append(img)
            names.append(name)
    return images, names, len(members)


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok" if MODELS else "no_models_loaded",
        "device": str(DEVICE),
        "loaded_checkpoints": {arch: ckpt.name for arch, (_, ckpt) in MODELS.items()},
        "available_checkpoints": sorted(p.name for p in CHECKPOINTS_DIR.glob("*.pth")),
        "ensemble": "soft_voting_mean" if len(MODELS) > 1 else "single_model",
        "labels": PATHOLOGY_COLS,
        "num_classes": len(PATHOLOGY_COLS),
        "thresholds": {c: round(float(t), 2) for c, t in zip(PATHOLOGY_COLS, THRESHOLDS)},
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> dict:
    if not MODELS:
        raise HTTPException(status_code=503, detail="No model checkpoints loaded from outputs/checkpoints/.")

    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty upload.")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Upload too large.")

    filename = file.filename or "upload"
    is_zip = filename.lower().endswith(".zip") or zipfile.is_zipfile(io.BytesIO(raw))
    if is_zip:
        images, names, total_files = _slices_from_zip(raw)
        input_type = "series_zip"
    else:
        img = _open_image(raw)
        images, names, total_files = ([img], [filename], 1) if img is not None else ([], [], 1)
        input_type = "single_slice"
    if not images:
        raise HTTPException(status_code=400, detail="No decodable MRI image found in upload.")

    batch = torch.stack([EVAL_TF(img) for img in images])
    slice_probs = ensemble_probabilities(MODELS, batch, DEVICE)
    probs = slice_probs.mean(axis=0)

    per_model = {}
    if len(MODELS) > 1:
        for arch, entry in MODELS.items():
            per_model[arch] = [
                round(float(p), 4) for p in ensemble_probabilities({arch: entry}, batch, DEVICE).mean(axis=0)
            ]

    top_idx = int(np.argmax(probs))
    mid = len(images) // 2
    heatmap = ensemble_gradcam(MODELS, batch[mid], top_idx, DEVICE)
    display = images[mid].resize((224, 224))

    predictions = []
    for i, name in enumerate(PATHOLOGY_COLS):
        p, t = float(probs[i]), float(THRESHOLDS[i])
        predictions.append({
            "pathology": name,
            "probability": round(p, 4),
            "threshold": round(t, 2),
            "detected": bool(p >= t),
        })
    predictions.sort(key=lambda r: r["probability"], reverse=True)

    return {
        "filename": filename,
        "input_type": input_type,
        "num_files_received": total_files,
        "num_slices_used": len(images),
        "slices_used": names,
        "device": str(DEVICE),
        "models": {arch: ckpt.name for arch, (_, ckpt) in MODELS.items()},
        "predictions": predictions,
        "per_model_probabilities": per_model,
        "detected": [r["pathology"] for r in predictions if r["detected"]],
        "top_pathology": PATHOLOGY_COLS[top_idx],
        "top_probability": round(float(probs[top_idx]), 4),
        "gradcam": {
            "pathology": PATHOLOGY_COLS[top_idx],
            "slice": names[mid],
            "original_png_base64": image_to_base64_png(display),
            "overlay_png_base64": image_to_base64_png(overlay_heatmap(display, heatmap)),
        },
        "disclaimer": "Research prototype. Not for clinical diagnosis.",
    }
