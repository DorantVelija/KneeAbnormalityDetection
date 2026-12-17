-- Week 2 data structure: mirrors the real project's Study -> Series -> Slice hierarchy (see src/knee_abnormality/data.py) plus a 12-pathology label table.

CREATE TABLE studies (
    study_uid       TEXT PRIMARY KEY,
    label_source    TEXT NOT NULL CHECK (label_source IN ('gold', 'pseudo'))
);

CREATE TABLE labels (
    study_uid       TEXT PRIMARY KEY REFERENCES studies(study_uid),
    ACL INTEGER NOT NULL CHECK (ACL IN (0,1)),
    MCL INTEGER NOT NULL CHECK (MCL IN (0,1)),
    Medial_Meniscus INTEGER NOT NULL CHECK (Medial_Meniscus IN (0,1)),
    Lateral_Meniscus INTEGER NOT NULL CHECK (Lateral_Meniscus IN (0,1)),
    Medial_OA INTEGER NOT NULL CHECK (Medial_OA IN (0,1)),
    Lateral_OA INTEGER NOT NULL CHECK (Lateral_OA IN (0,1)),
    PF_OA INTEGER NOT NULL CHECK (PF_OA IN (0,1)),
    Effusion INTEGER NOT NULL CHECK (Effusion IN (0,1)),
    Synovitis INTEGER NOT NULL CHECK (Synovitis IN (0,1)),
    Baker_s INTEGER NOT NULL CHECK (Baker_s IN (0,1)),
    Contusion INTEGER NOT NULL CHECK (Contusion IN (0,1)),
    Fracture INTEGER NOT NULL CHECK (Fracture IN (0,1))
);

CREATE TABLE series (
    series_uid       TEXT PRIMARY KEY,
    study_uid        TEXT REFERENCES studies(study_uid),
    anatomical_plane TEXT NOT NULL CHECK (anatomical_plane IN ('Sagittal','Coronal','Axial')),
    fluid_sensitive  INTEGER NOT NULL CHECK (fluid_sensitive IN (0,1)),
    fat_suppression  INTEGER NOT NULL CHECK (fat_suppression IN (0,1))
);

CREATE TABLE slices (
    slice_path   TEXT PRIMARY KEY,
    series_uid   TEXT REFERENCES series(series_uid),
    slice_index  INTEGER NOT NULL
);
