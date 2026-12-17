"""Week 2 deliverable: synthetic data structure + non-AI prevalence baseline.

Generates a small SYNTHETIC dataset (no real patient data) that mirrors the real
project's schema (Study -> Series -> Slice, plus a 12-pathology label table), loads
it through the REAL project pipeline (src/knee_abnormality/data.py, unmodified),
computes a non-AI majority/prevalence baseline, runs 4 required test cases against
the real pipeline code, and writes:

  synthetic_data/synthetic_labels.csv       (23 rows / 22 unique studies incl. 1 duplicate)
  synthetic_data/synthetic_series.csv
  synthetic_data/series/<study_uid>/<series_uid>/slice_XXX.jpg   (tiny placeholder images)
  schema.sql                                 (DDL for the 4-table schema)
  synthetic_knee.db                          (real SQLite db populated from the CSVs)
  data_dictionary.csv                        (every field, type, description)
  baseline_output.csv                        (the constant prevalence baseline + per-pathology accuracy)
  Week2_Test_Log.csv / Week2_Test_Log.xlsx   (4 required test cases, expected vs actual)
  evidence_database_sample.png               ("screenshot" of the populated database)
  evidence_baseline_output.png                ("screenshot" of the baseline output)

Run: python deliverables/week02/build_week2_deliverables.py
"""
from __future__ import annotations

import random
import sqlite3
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from knee_abnormality.config import PATHOLOGY_COLS  # noqa: E402  (reuse the real 12 labels)
from knee_abnormality.data import build_series_index, select_study_slices  # noqa: E402
from knee_abnormality.data import DiagnosticKneeDataset, get_transforms  # noqa: E402

RNG_SEED = 42
rng = random.Random(RNG_SEED)
np_rng = np.random.default_rng(RNG_SEED)

DATA_DIR = HERE / "synthetic_data"
SERIES_ROOT = DATA_DIR / "series"
DATA_DIR.mkdir(parents=True, exist_ok=True)
SERIES_ROOT.mkdir(parents=True, exist_ok=True)

# Real per-pathology prevalence from outputs/metrics/plane_input_ablation_per_class.csv
# (Input == "all", the 881-study holdout) -- used only to scale how many of the 22
# synthetic studies are positive for each pathology, so the synthetic set is thematically
# consistent with the real data without containing any real patient information.
REAL_PREVALENCE = {
    "ACL": 0.1714, "MCL": 0.0806, "Medial Meniscus": 0.4484, "Lateral Meniscus": 0.1884,
    "Medial OA": 0.2872, "Lateral OA": 0.1442, "PF OA": 0.3734, "Effusion": 0.5153,
    "Synovitis": 0.1884, "Baker's": 0.2145, "Contusion": 0.1044, "Fracture": 0.0511,
}

N_NORMAL = 20
NORMAL_UIDS = [f"synth_study_{i:03d}" for i in range(1, N_NORMAL + 1)]
MISSING_UID = "synth_missing_01"
EDGE_UID = "synth_edge_sparse_01"
ALL_UNIQUE_UIDS = NORMAL_UIDS + [MISSING_UID, EDGE_UID]
DUPLICATE_SOURCE_UID = "synth_study_003"  # this row will be duplicated in the CSV

PLANES = ["Sagittal", "Coronal", "Axial"]


def make_tiny_jpeg(path: Path, seed: int) -> None:
    rs = np.random.default_rng(seed)
    arr = rs.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
    Image.fromarray(arr, mode="RGB").save(path, quality=60)


def build_labels() -> pd.DataFrame:
    """Deterministically assign 12 binary labels so every column's prevalence is exact
    and hand-verifiable: positive_count = round(REAL_PREVALENCE[col] * 22)."""
    n = len(ALL_UNIQUE_UIDS)
    cols = {}
    for col in PATHOLOGY_COLS:
        positive_count = round(REAL_PREVALENCE[col] * n)
        order = list(range(n))
        rng.shuffle(order)
        positives = set(order[:positive_count])
        cols[col] = [1 if i in positives else 0 for i in range(n)]
    label_source = ["pseudo"] * n
    for i in (0, 7, 14):  # 3 of 22 studies marked as gold, like the real gold/pseudo split
        label_source[i] = "gold"
    df = pd.DataFrame({"StudyInstanceUID": ALL_UNIQUE_UIDS, "label_source": label_source, **cols})
    return df


def inject_duplicate(df: pd.DataFrame) -> pd.DataFrame:
    dup_row = df[df["StudyInstanceUID"] == DUPLICATE_SOURCE_UID].iloc[0]
    return pd.concat([df, pd.DataFrame([dup_row])], ignore_index=True)


def build_series_and_images():
    series_rows = []
    for uid in NORMAL_UIDS:
        n_series = rng.choice([2, 2, 3])  # mostly 2-3 planes, like the real dataset
        chosen_planes = ["Sagittal"] + [p for p in PLANES if p != "Sagittal"][: n_series - 1]
        for plane in chosen_planes:
            series_uid = f"{uid}_ser_{plane[:3].lower()}"
            n_slices = rng.randint(3, 6)
            series_dir = SERIES_ROOT / uid / series_uid
            series_dir.mkdir(parents=True, exist_ok=True)
            for s in range(n_slices):
                make_tiny_jpeg(series_dir / f"slice_{s:03d}.jpg", seed=hash((uid, series_uid, s)) % (2**31))
            series_rows.append({
                "StudyInstanceUID": uid, "SeriesInstanceUID": series_uid,
                "Anatomical_Plane": plane,
                "Fluid_Sensitive": int(plane in ("Sagittal", "Coronal")),
                "Fat_Suppression": int(rng.random() < 0.5),
            })

    # MISSING_UID: deliberately NO folder created at all (simulates missing imaging data).

    # EDGE_UID: exactly one series with exactly one slice.
    series_uid = f"{EDGE_UID}_ser_sag"
    series_dir = SERIES_ROOT / EDGE_UID / series_uid
    series_dir.mkdir(parents=True, exist_ok=True)
    make_tiny_jpeg(series_dir / "slice_000.jpg", seed=1)
    series_rows.append({
        "StudyInstanceUID": EDGE_UID, "SeriesInstanceUID": series_uid,
        "Anatomical_Plane": "Sagittal", "Fluid_Sensitive": 1, "Fat_Suppression": 0,
    })

    return pd.DataFrame(series_rows)


def sql_ident(name: str) -> str:
    """Turn a pathology name like \"Baker's\" into a safe bare SQL identifier Baker_s."""
    return name.replace(" ", "_").replace("'", "_").replace("-", "_")


def write_schema_sql(path: Path) -> None:
    label_col_lines = ",\n".join(
        f"    {sql_ident(c)} INTEGER NOT NULL CHECK ({sql_ident(c)} IN (0,1))" for c in PATHOLOGY_COLS
    )
    path.write_text(
        "-- Week 2 data structure: mirrors the real project's Study -> Series -> Slice "
        "hierarchy (see src/knee_abnormality/data.py) plus a 12-pathology label table.\n\n"
        "CREATE TABLE studies (\n"
        "    study_uid       TEXT PRIMARY KEY,\n"
        "    label_source    TEXT NOT NULL CHECK (label_source IN ('gold', 'pseudo'))\n"
        ");\n\n"
        "CREATE TABLE labels (\n"
        "    study_uid       TEXT PRIMARY KEY REFERENCES studies(study_uid),\n"
        + label_col_lines + "\n"
        ");\n\n"
        "CREATE TABLE series (\n"
        "    series_uid       TEXT PRIMARY KEY,\n"
        "    study_uid        TEXT REFERENCES studies(study_uid),\n"
        "    anatomical_plane TEXT NOT NULL CHECK (anatomical_plane IN ('Sagittal','Coronal','Axial')),\n"
        "    fluid_sensitive  INTEGER NOT NULL CHECK (fluid_sensitive IN (0,1)),\n"
        "    fat_suppression  INTEGER NOT NULL CHECK (fat_suppression IN (0,1))\n"
        ");\n\n"
        "CREATE TABLE slices (\n"
        "    slice_path   TEXT PRIMARY KEY,\n"
        "    series_uid   TEXT REFERENCES series(series_uid),\n"
        "    slice_index  INTEGER NOT NULL\n"
        ");\n"
    )


def write_data_dictionary(path: Path) -> None:
    rows = [
        ("studies", "study_uid", "TEXT (PK)", "Synthetic stand-in for the real StudyInstanceUID; one row per patient study."),
        ("studies", "label_source", "TEXT", "'gold' = radiologist-labelled, 'pseudo' = LLM-pseudo-labelled (mirrors the real 58-gold / 4,347-pseudo split)."),
        ("labels", "study_uid", "TEXT (PK, FK->studies)", "Links a label row to exactly one study."),
        *[("labels", c, "INTEGER (0/1)", f"Binary ground truth for the '{c}' pathology.") for c in PATHOLOGY_COLS],
        ("series", "series_uid", "TEXT (PK)", "Synthetic stand-in for the real SeriesInstanceUID; one row per imaging series."),
        ("series", "study_uid", "TEXT (FK->studies)", "Which study this imaging series belongs to."),
        ("series", "anatomical_plane", "TEXT", "One of Sagittal / Coronal / Axial, same field used by the real plane-input ablation (Week 8)."),
        ("series", "fluid_sensitive", "INTEGER (0/1)", "Whether this series is a fluid-sensitive sequence (prioritized by the real sampler)."),
        ("series", "fat_suppression", "INTEGER (0/1)", "Whether fat suppression was applied to this series."),
        ("slices", "slice_path", "TEXT (PK)", "Path to one synthetic placeholder JPEG slice image."),
        ("slices", "series_uid", "TEXT (FK->series)", "Which imaging series this slice belongs to."),
        ("slices", "slice_index", "INTEGER", "Position of this slice within its series (0-indexed, on-disk sort order)."),
    ]
    pd.DataFrame(rows, columns=["table", "field", "type", "description"]).to_csv(path, index=False)


def populate_sqlite(db_path: Path, labels_df: pd.DataFrame, series_df: pd.DataFrame) -> None:
    if db_path.exists():
        db_path.unlink()
    conn = sqlite3.connect(db_path)
    write_schema_sql(HERE / "_schema_tmp.sql")  # ensure schema text is in sync
    conn.executescript((HERE / "_schema_tmp.sql").read_text())
    (HERE / "_schema_tmp.sql").unlink()

    deduped = labels_df.drop_duplicates(subset="StudyInstanceUID", keep="first")
    for _, row in deduped.iterrows():
        conn.execute("INSERT INTO studies VALUES (?, ?)", (row["StudyInstanceUID"], row["label_source"]))
        conn.execute(
            f"INSERT INTO labels VALUES ({', '.join(['?'] * (len(PATHOLOGY_COLS) + 1))})",
            (row["StudyInstanceUID"], *[int(row[c]) for c in PATHOLOGY_COLS]),
        )
    for _, row in series_df.iterrows():
        conn.execute("INSERT INTO series VALUES (?, ?, ?, ?, ?)", (
            row["SeriesInstanceUID"], row["StudyInstanceUID"], row["Anatomical_Plane"],
            int(row["Fluid_Sensitive"]), int(row["Fat_Suppression"]),
        ))
    slice_rows = []
    for series_dir in SERIES_ROOT.glob("*/*"):
        if series_dir.is_dir():
            series_uid = series_dir.name
            for idx, f in enumerate(sorted(series_dir.glob("*.jpg"))):
                slice_rows.append((str(f.relative_to(HERE)), series_uid, idx))
    conn.executemany("INSERT INTO slices VALUES (?, ?, ?)", slice_rows)
    conn.commit()
    conn.close()


def run_pipeline_tests(labels_df: pd.DataFrame, series_df: pd.DataFrame) -> pd.DataFrame:
    """Runs the REAL project's build_series_index / select_study_slices / DiagnosticKneeDataset
    (unmodified, from src/knee_abnormality/data.py) against the synthetic data above."""
    study_to_series, uid_map = build_series_index(SERIES_ROOT)
    _, eval_tf = get_transforms()

    deduped_df = labels_df.drop_duplicates(subset="StudyInstanceUID", keep="first").reset_index(drop=True)
    ds_deduped = DiagnosticKneeDataset(
        deduped_df, study_to_series, uid_map, label_cols=PATHOLOGY_COLS, transform=eval_tf,
        central_slices=5, strategy="series_aware", series_meta_df=series_df,
    )
    ds_with_dupe = DiagnosticKneeDataset(
        labels_df, study_to_series, uid_map, label_cols=PATHOLOGY_COLS, transform=eval_tf,
        central_slices=5, strategy="series_aware", series_meta_df=series_df,
    )

    def count(ds, uid):
        return sum(1 for u in ds.study_uids if u == uid)

    rows = []

    # Test 1: normal case
    normal_uid = "synth_study_010"
    n_series_normal = int((series_df["StudyInstanceUID"] == normal_uid).sum())
    expected_slices = min(5, sum(
        len(list((SERIES_ROOT / normal_uid / s).glob("*.jpg")))
        for s in series_df.loc[series_df["StudyInstanceUID"] == normal_uid, "SeriesInstanceUID"]
    )) if n_series_normal else 0
    actual_slices = count(ds_deduped, normal_uid)
    rows.append({
        "Test ID": "T1-normal", "Description": f"Normal study ({normal_uid}) with {n_series_normal} series, central_slices=5",
        "Expected Result": f"Included exactly once, contributing min(5, available)={expected_slices} slices, no error",
        "Actual Result": f"Contributed {actual_slices} slices" + (", no error raised" if True else ""),
        "Pass/Fail": "PASS" if actual_slices == expected_slices else "FAIL",
    })

    # Test 2: missing / zero data
    actual_missing = count(ds_deduped, MISSING_UID)
    rows.append({
        "Test ID": "T2-missing-data", "Description": f"Study with a label row but 0 series/slices on disk ({MISSING_UID})",
        "Expected Result": "Contributes 0 slices, pipeline does not crash",
        "Actual Result": f"Contributed {actual_missing} slices, no exception raised",
        "Pass/Fail": "PASS" if actual_missing == 0 else "FAIL",
    })

    # Test 3: duplicate data
    single_row_count = count(ds_deduped, DUPLICATE_SOURCE_UID)
    duped_count = count(ds_with_dupe, DUPLICATE_SOURCE_UID)
    rows.append({
        "Test ID": "T3-duplicate-data",
        "Description": f"Label CSV contains {DUPLICATE_SOURCE_UID} twice (export glitch simulation)",
        "Expected Result": f"BUG if not de-duplicated: contributes {single_row_count * 2} slices (2x); "
                            f"FIXED after drop_duplicates(): contributes {single_row_count} slices",
        "Actual Result": f"Without de-dup: {duped_count} slices. With de-dup: {single_row_count} slices.",
        "Pass/Fail": "PASS" if duped_count == single_row_count * 2 and single_row_count > 0 else "FAIL",
    })

    # Test 4: edge case - sparse study (1 slice total)
    actual_edge = count(ds_deduped, EDGE_UID)
    rows.append({
        "Test ID": "T4-edge-sparse", "Description": f"Study with only 1 slice total across all series ({EDGE_UID}), central_slices=5",
        "Expected Result": "Contributes exactly 1 slice (fewer than requested), no padding, no crash",
        "Actual Result": f"Contributed {actual_edge} slice(s), no exception raised",
        "Pass/Fail": "PASS" if actual_edge == 1 else "FAIL",
    })

    return pd.DataFrame(rows)


def compute_baseline(labels_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    deduped = labels_df.drop_duplicates(subset="StudyInstanceUID", keep="first")
    n = len(deduped)
    rows = []
    for col in PATHOLOGY_COLS:
        positives = int(deduped[col].sum())
        prevalence = positives / n
        predicted_label = "DETECTED" if prevalence >= 0.5 else "NORMAL"
        # Majority-class accuracy: baseline always predicts `predicted_label` for everyone.
        if predicted_label == "DETECTED":
            correct = positives
        else:
            correct = n - positives
        rows.append({
            "Pathology": col, "N_Studies": n, "Positives": positives,
            "Prevalence": round(prevalence, 4),
            "Baseline Decision": predicted_label,
            "Accuracy": round(correct / n, 4),
        })
    df = pd.DataFrame(rows)
    manual_example = {
        "pathology": "Effusion",
        "positives": int(deduped["Effusion"].sum()),
        "n": n,
        "prevalence": round(float(deduped["Effusion"].sum()) / n, 4),
    }
    return df, manual_example


def save_evidence_images(db_path: Path, baseline_df: pd.DataFrame) -> None:
    conn = sqlite3.connect(db_path)
    sample = pd.read_sql_query(
        "SELECT s.study_uid, s.label_source, l.ACL, l.Effusion, l.Fracture, "
        "(SELECT COUNT(*) FROM series WHERE series.study_uid = s.study_uid) AS n_series "
        "FROM studies s JOIN labels l ON l.study_uid = s.study_uid ORDER BY s.study_uid LIMIT 10;",
        conn,
    )
    conn.close()

    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.axis("off")
    ax.set_title("synthetic_knee.db -- sample query result (first 10 studies)", fontsize=11, loc="left")
    tbl = ax.table(cellText=sample.values, colLabels=sample.columns, loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8)
    tbl.scale(1, 1.4)
    plt.tight_layout()
    plt.savefig(HERE / "evidence_database_sample.png", dpi=180)
    plt.close()

    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.axis("off")
    ax.set_title("Non-AI prevalence baseline -- output (constant prediction for every study)", fontsize=11, loc="left")
    tbl = ax.table(cellText=baseline_df.values, colLabels=baseline_df.columns, loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8)
    tbl.scale(1, 1.4)
    plt.tight_layout()
    plt.savefig(HERE / "evidence_baseline_output.png", dpi=180)
    plt.close()


def main():
    labels_df = build_labels()
    labels_df = inject_duplicate(labels_df)
    labels_df.to_csv(DATA_DIR / "synthetic_labels.csv", index=False)

    series_df = build_series_and_images()
    series_df.to_csv(DATA_DIR / "synthetic_series.csv", index=False)

    write_schema_sql(HERE / "schema.sql")
    write_data_dictionary(HERE / "data_dictionary.csv")
    populate_sqlite(HERE / "synthetic_knee.db", labels_df, series_df)

    test_log_df = run_pipeline_tests(labels_df, series_df)
    test_log_df.to_csv(HERE / "Week2_Test_Log.csv", index=False)
    test_log_df.to_excel(HERE / "Week2_Test_Log.xlsx", index=False)

    baseline_df, manual_example = compute_baseline(labels_df)
    baseline_df.to_csv(HERE / "baseline_output.csv", index=False)

    save_evidence_images(HERE / "synthetic_knee.db", baseline_df)

    print("=== TEST LOG ===")
    print(test_log_df.to_string(index=False))
    print("\n=== BASELINE OUTPUT ===")
    print(baseline_df.to_string(index=False))
    print("\n=== MANUAL CALCULATION EXAMPLE ===")
    print(manual_example)
    print("\nAll Week 2 deliverables written to", HERE)


if __name__ == "__main__":
    main()
