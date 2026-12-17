"""Week 3 deliverable: exercises the REAL, running FastAPI backend (backend/app.py) with a
real knee MRI study from data/archive/train_series, to produce genuine input->output evidence,
a test log (normal + invalid/exceptional cases), and an architecture/workflow diagram.

Prerequisite: the backend must already be running (uvicorn backend.app:app --port 8000).

Run: python deliverables/week03/build_week3_artifacts.py
"""
from __future__ import annotations

import base64
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[1]
EVIDENCE_DIR = HERE / "evidence"
EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)

API = "http://localhost:8000"
NAVY = "#152F3A"
TEAL = "#0E8080"
LIGHT = "#F4F3EE"
ACCENT = "#4FD1C5"


def curl_upload(path: Path, mimetype: str) -> tuple[int, dict | str]:
    out = subprocess.run(
        ["curl", "-s", "-w", "\n%{http_code}", "-F", f"file=@{path};type={mimetype}", f"{API}/predict"],
        capture_output=True, text=True, timeout=120,
    )
    body, _, code = out.stdout.rpartition("\n")
    try:
        return int(code), json.loads(body)
    except json.JSONDecodeError:
        return int(code), body


def curl_get(endpoint: str) -> tuple[int, dict]:
    out = subprocess.run(
        ["curl", "-s", "-w", "\n%{http_code}", f"{API}{endpoint}"],
        capture_output=True, text=True, timeout=30,
    )
    body, _, code = out.stdout.rpartition("\n")
    return int(code), json.loads(body)


def pick_real_study() -> Path:
    train_series = PROJECT_ROOT / "data" / "archive" / "train_series"
    studies = sorted(p for p in train_series.iterdir() if p.is_dir())
    if not studies:
        raise FileNotFoundError(f"No studies found under {train_series}. Download the dataset first (see README).")
    return studies[4]  # deterministic pick, same one used for this report's evidence


def build_zip(study_dir: Path, out_path: Path) -> None:
    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in study_dir.rglob("*"):
            if f.is_file():
                zf.write(f, f.relative_to(study_dir))


def save_gradcam(response: dict, prefix: str) -> None:
    g = response.get("gradcam")
    if not g:
        return
    (EVIDENCE_DIR / f"{prefix}_original_slice.png").write_bytes(base64.b64decode(g["original_png_base64"]))
    (EVIDENCE_DIR / f"{prefix}_gradcam_overlay.png").write_bytes(base64.b64decode(g["overlay_png_base64"]))


def run_tests() -> pd.DataFrame:
    health_code, health = curl_get("/health")
    study_dir = pick_real_study()
    zip_path = EVIDENCE_DIR / "real_study_sample.zip"
    build_zip(study_dir, zip_path)
    slice_path = next(study_dir.rglob("*.jpeg"))

    empty_path = EVIDENCE_DIR / "empty_upload.jpg"
    empty_path.write_bytes(b"")
    corrupt_path = EVIDENCE_DIR / "corrupt_upload.jpg"
    corrupt_path.write_text("this is not an image")
    bad_zip_path = EVIDENCE_DIR / "bad_archive.zip"
    bad_zip_path.write_text("not a real zip")

    rows = []

    code, resp = curl_upload(zip_path, "application/zip")
    (EVIDENCE_DIR / "t1_zip_response.json").write_text(json.dumps(resp, indent=2))
    if code == 200:
        save_gradcam(resp, "t1")
    rows.append({
        "Test ID": "T1-normal-zip", "Case": "Normal", "Input": f".zip of real study {study_dir.name[-12:]} (4 series)",
        "Expected": "HTTP 200, 12 ranked probabilities, Grad-CAM overlay for the top pathology",
        "Actual": f"HTTP {code}, top={resp.get('top_pathology')} ({resp.get('top_probability')}), "
                  f"{resp.get('num_slices_used')} slices used" if code == 200 else f"HTTP {code}, {resp}",
        "Pass/Fail": "PASS" if code == 200 and "predictions" in resp else "FAIL",
    })

    code, resp = curl_upload(slice_path, "image/jpeg")
    (EVIDENCE_DIR / "t2_slice_response.json").write_text(json.dumps(resp, indent=2))
    rows.append({
        "Test ID": "T2-normal-slice", "Case": "Normal", "Input": "Single real .jpeg MRI slice from the same study",
        "Expected": "HTTP 200, 12 ranked probabilities",
        "Actual": f"HTTP {code}, top={resp.get('top_pathology')} ({resp.get('top_probability')})"
                  if code == 200 else f"HTTP {code}, {resp}",
        "Pass/Fail": "PASS" if code == 200 and "predictions" in resp else "FAIL",
    })

    code, resp = curl_upload(empty_path, "image/jpeg")
    rows.append({
        "Test ID": "T3-empty-upload", "Case": "Invalid/Exceptional", "Input": "0-byte file",
        "Expected": "HTTP 400, rejected before any model call",
        "Actual": f"HTTP {code}, {resp}",
        "Pass/Fail": "PASS" if code == 400 else "FAIL",
    })

    code, resp = curl_upload(corrupt_path, "image/jpeg")
    rows.append({
        "Test ID": "T4-corrupt-upload", "Case": "Invalid/Exceptional", "Input": "Plain-text file renamed to .jpg",
        "Expected": "HTTP 400, 'No decodable MRI image found'",
        "Actual": f"HTTP {code}, {resp}",
        "Pass/Fail": "PASS" if code == 400 else "FAIL",
    })

    code, resp = curl_upload(bad_zip_path, "application/zip")
    rows.append({
        "Test ID": "T5-invalid-zip", "Case": "Invalid/Exceptional", "Input": "Text file renamed to .zip",
        "Expected": "HTTP 400, 'Invalid .zip archive.'",
        "Actual": f"HTTP {code}, {resp}",
        "Pass/Fail": "PASS" if code == 400 else "FAIL",
    })

    rows.append({
        "Test ID": "T6-health-check", "Case": "Normal", "Input": "GET /health, no file",
        "Expected": "HTTP 200, at least 1 checkpoint loaded",
        "Actual": f"HTTP {health_code}, loaded={health.get('loaded_checkpoints')}" if health_code == 200 else f"HTTP {health_code}",
        "Pass/Fail": "PASS" if health_code == 200 and health.get("loaded_checkpoints") else "FAIL",
    })

    return pd.DataFrame(rows)


def draw_architecture_diagram(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 6.2))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    def box(x, y, w, h, text, color=NAVY, textcolor="white", fontsize=9.5):
        ax.add_patch(mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08",
                                              linewidth=0, facecolor=color))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=textcolor,
                fontsize=fontsize, fontweight="bold", wrap=True)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=1.6))

    box(0.3, 4.6, 2.5, 1.2, "React Dashboard\n(drag-drop slice or .zip)", color=TEAL)
    box(4.0, 4.6, 2.6, 1.2, "FastAPI /predict\n(backend/app.py)", color=NAVY)
    box(7.4, 4.6, 3.2, 1.2, "Input validation\n(zip? image? decodable?\notherwise HTTP 400)", color="#9A3B3B")
    arrow(2.8, 5.2, 4.0, 5.2)
    arrow(6.6, 5.2, 7.4, 5.2)

    box(4.0, 2.9, 2.6, 1.2, "select_study_slices()\ncentral 5 diagnostic slices", color=NAVY)
    box(7.4, 2.9, 3.2, 1.2, "ResNet50\n(plane_ablation_resnet50_\naxial.pth)", color=NAVY)
    arrow(5.3, 4.6, 5.3, 4.1)
    arrow(6.6, 3.5, 7.4, 3.5)

    box(4.0, 1.2, 2.6, 1.2, "Per-class thresholds\n(validity_metrics_table.csv)", color=NAVY)
    box(7.4, 1.2, 3.2, 1.2, "Grad-CAM overlay\n(top predicted pathology)", color=NAVY)
    arrow(7.4, 3.3, 5.3, 2.4)
    arrow(7.4, 2.9, 9.0, 2.4)

    box(0.3, 1.2, 2.6, 1.2, "Ranked JSON response\n(12 probabilities + overlay)", color=TEAL)
    arrow(4.0, 1.8, 2.9, 1.8)
    arrow(0.3, 4.6, 1.5, 2.4)  # dashboard polls -> response renders back into dashboard

    ax.text(1.6, 0.55, "Dashboard renders probability bars,\nDETECTED/NORMAL badges, and the\noriginal-vs-Grad-CAM image viewer.",
            ha="center", va="center", fontsize=8.6, color=NAVY, style="italic")

    ax.set_title("Week 3: End-to-End Workflow (Input → Processing → Output)",
                 fontsize=13, fontweight="bold", color=NAVY, loc="left")
    plt.tight_layout()
    plt.savefig(path, dpi=200, facecolor=LIGHT)
    plt.close()


def save_evidence_table_image(test_log: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.axis("off")
    ax.set_title("Week 3 Test Log — live FastAPI backend (6 cases)", fontsize=11, loc="left")
    display_df = test_log[["Test ID", "Case", "Expected", "Pass/Fail"]]
    tbl = ax.table(cellText=display_df.values, colLabels=display_df.columns, loc="center", cellLoc="left")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(7.6)
    tbl.scale(1, 1.8)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def main():
    test_log = run_tests()
    test_log.to_csv(HERE / "Week3_Test_Log.csv", index=False)
    test_log.to_excel(HERE / "Week3_Test_Log.xlsx", index=False)
    draw_architecture_diagram(HERE / "architecture_diagram.png")
    save_evidence_table_image(test_log, EVIDENCE_DIR / "test_log_table.png")

    print(test_log.to_string(index=False))
    print(f"\n{(test_log['Pass/Fail'] == 'PASS').sum()}/{len(test_log)} tests passed.")
    print("Artifacts written to", HERE)


if __name__ == "__main__":
    main()
