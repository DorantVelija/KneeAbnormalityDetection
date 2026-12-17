"""Integration tests for backend/app.py (FastAPI endpoints).

Importing backend.app loads whatever real checkpoints exist in outputs/checkpoints/ on
this machine (or none, if run on a fresh checkout without them) -- that's the real
startup behavior, so these tests exercise it rather than mocking it away. Tests that need
an actual loaded model are skipped automatically when no checkpoint is available, so the
suite still passes on a clean CI checkout.
"""
from __future__ import annotations

import io
import sys
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from backend.app import app  # noqa: E402

client = TestClient(app)


def _has_models() -> bool:
    health = client.get("/health").json()
    return bool(health.get("loaded_checkpoints"))


def _tiny_jpeg_bytes() -> bytes:
    img = Image.new("RGB", (64, 64), color=(50, 60, 70))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def test_health_returns_200_and_expected_shape():
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert "status" in body
    assert body["num_classes"] == 12
    assert len(body["labels"]) == 12
    assert "thresholds" in body


def test_predict_rejects_empty_upload():
    resp = client.post("/predict", files={"file": ("empty.jpg", b"", "image/jpeg")})
    assert resp.status_code == 400
    assert "empty" in resp.json()["detail"].lower()


def test_predict_rejects_undecodable_file():
    resp = client.post(
        "/predict", files={"file": ("fake.jpg", b"this is not an image", "image/jpeg")}
    )
    assert resp.status_code == 400


def test_predict_rejects_invalid_zip():
    resp = client.post(
        "/predict", files={"file": ("fake.zip", b"not a real zip", "application/zip")}
    )
    assert resp.status_code == 400
    assert "zip" in resp.json()["detail"].lower()


def test_predict_rejects_oversized_upload(monkeypatch):
    import backend.app as app_module
    monkeypatch.setattr(app_module, "MAX_UPLOAD_BYTES", 10)
    resp = client.post(
        "/predict", files={"file": ("big.jpg", _tiny_jpeg_bytes(), "image/jpeg")}
    )
    assert resp.status_code == 413


@pytest.mark.skipif(not _has_models(), reason="No model checkpoint loaded on this machine")
def test_predict_valid_single_slice_returns_ranked_predictions():
    resp = client.post(
        "/predict", files={"file": ("slice.jpg", _tiny_jpeg_bytes(), "image/jpeg")}
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["input_type"] == "single_slice"
    assert len(body["predictions"]) == 12
    probs = [p["probability"] for p in body["predictions"]]
    assert probs == sorted(probs, reverse=True)  # ranked descending
    assert all(0.0 <= p <= 1.0 for p in probs)
    assert "disclaimer" in body
    assert "not for clinical diagnosis" in body["disclaimer"].lower()


@pytest.mark.skipif(not _has_models(), reason="No model checkpoint loaded on this machine")
def test_predict_valid_zip_series_returns_ranked_predictions():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for i in range(3):
            zf.writestr(f"series_1/slice_{i}.jpg", _tiny_jpeg_bytes())
    resp = client.post(
        "/predict", files={"file": ("series.zip", buf.getvalue(), "application/zip")}
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["input_type"] == "series_zip"
    assert body["num_slices_used"] <= 5
    assert len(body["predictions"]) == 12
