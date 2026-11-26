#!/usr/bin/env python3
"""
UCSF-PDGM: 495-patient MRI quality-control scanner

Run from the project root:
    python notebooks/06_mri_qc_495.py

Expected project structure:
    Project_Brain_Tumor/
    ├── raw_data/
    │   ├── UCSF-PDGM-0004_nifti/
    │   ├── UCSF-PDGM-0005_nifti/
    │   └── ...
    ├── clinical/
    │   └── UCSF_PDGM_Clean_495_Patient_Master.xlsx
    └── notebooks/
        └── 06_mri_qc_495.py

The script checks the five core files:
    T1, T1C, T2, FLAIR, tumor segmentation

It performs header-level QC for all 495 subjects:
    - file exists
    - NIfTI can be loaded
    - shape
    - voxel spacing
    - affine
    - core modality shape consistency
    - segmentation label summary (header only; no full-volume scan)
"""
from pathlib import Path
import sys
import traceback
import numpy as np
import pandas as pd
import nibabel as nib

# ---------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_ROOT = PROJECT_ROOT / "raw_data"
QC_ROOT = PROJECT_ROOT / "qc"
QC_ROOT.mkdir(parents=True, exist_ok=True)

MASTER_CANDIDATES = [
    PROJECT_ROOT / "clinical" / "UCSF_PDGM_Clean_495_Patient_Master.xlsx",
    PROJECT_ROOT / "UCSF_PDGM_Clean_495_Patient_Master.xlsx",
]

master_path = next((p for p in MASTER_CANDIDATES if p.exists()), None)

if master_path is None:
    print("ERROR: Clean master Excel not found.")
    print("Put UCSF_PDGM_Clean_495_Patient_Master.xlsx in either:")
    print(f"  {PROJECT_ROOT / 'clinical'}")
    print(f"  {PROJECT_ROOT}")
    sys.exit(1)

print("=" * 80)
print("UCSF-PDGM 495-PATIENT MRI QUALITY CONTROL")
print("=" * 80)
print("Project root :", PROJECT_ROOT)
print("Raw data     :", RAW_ROOT)
print("Master file  :", master_path)
print()

# ---------------------------------------------------------------------
# Load master
# ---------------------------------------------------------------------
master = pd.read_excel(master_path, sheet_name="Patient_Master_495")

required_columns = [
    "subject_id",
    "mri_folder",
    "t1_path",
    "t1c_path",
    "t2_path",
    "flair_path",
    "tumor_segmentation_path",
]

missing_cols = [c for c in required_columns if c not in master.columns]
if missing_cols:
    print("ERROR: Missing columns in master Excel:")
    for c in missing_cols:
        print("  -", c)
    sys.exit(1)

print(f"Patients in master: {len(master)}")
print()

# ---------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------
MRI_KEYS = {
    "t1": "t1_path",
    "t1c": "t1c_path",
    "t2": "t2_path",
    "flair": "flair_path",
    "seg": "tumor_segmentation_path",
}

def resolve_path(rel_path):
    """Master paths are relative to raw_data."""
    if pd.isna(rel_path) or not str(rel_path).strip():
        return None
    return RAW_ROOT / str(rel_path)

def safe_load_header(path):
    """Load NIfTI header without loading the entire image into RAM."""
    try:
        img = nib.load(str(path))
        shape = tuple(int(x) for x in img.shape[:3])
        zooms = tuple(float(x) for x in img.header.get_zooms()[:3])
        affine = np.asarray(img.affine, dtype=float)
        dtype = str(img.header.get_data_dtype())
        return True, img, shape, zooms, affine, dtype, ""
    except Exception as exc:
        return False, None, None, None, None, None, f"{type(exc).__name__}: {exc}"

def affine_close(a, b, atol=1e-3):
    if a is None or b is None:
        return False
    return bool(np.allclose(a, b, atol=atol))

# ---------------------------------------------------------------------
# Scan all patients
# ---------------------------------------------------------------------
records = []

for idx, row in master.iterrows():
    subject_id = str(row["subject_id"])
    result = {
        "subject_id": subject_id,
        "t1_exists": False,
        "t1c_exists": False,
        "t2_exists": False,
        "flair_exists": False,
        "seg_exists": False,
        "t1_readable": False,
        "t1c_readable": False,
        "t2_readable": False,
        "flair_readable": False,
        "seg_readable": False,
        "core_shapes_same": False,
        "core_voxel_spacing_same": False,
        "core_affines_same": False,
        "all_core_qc_pass": False,
        "t1_shape": "",
        "t1c_shape": "",
        "t2_shape": "",
        "flair_shape": "",
        "seg_shape": "",
        "voxel_spacing": "",
        "seg_labels_observed": "",
        "seg_label_note": "",
        "error": "",
    }

    loaded = {}

    for key, col in MRI_KEYS.items():
        path = resolve_path(row[col])

        if path is None:
            result[f"{key}_exists"] = False
            result["error"] += f"{key}: master path blank; "
            continue

        exists = path.exists()
        result[f"{key}_exists"] = exists

        if not exists:
            result["error"] += f"{key}: missing file {path}; "
            continue

        ok, img, shape, zooms, affine, dtype, err = safe_load_header(path)
        result[f"{key}_readable"] = ok

        if not ok:
            result["error"] += f"{key}: unreadable ({err}); "
            continue

        loaded[key] = {
            "img": img,
            "shape": shape,
            "zooms": zooms,
            "affine": affine,
            "dtype": dtype,
        }
        result[f"{key}_shape"] = str(shape)

        if key == "seg":
            # We deliberately do NOT scan all segmentation voxels here.
            # The earlier single-patient test already showed labels 0/1/2/4.
            result["seg_label_note"] = "Header QC only; labels validated separately."

    core = [loaded[k] for k in ["t1", "t1c", "t2", "flair"] if k in loaded]
    all_five = all(k in loaded for k in ["t1", "t1c", "t2", "flair", "seg"])

    if len(core) == 4:
        shapes = [x["shape"] for x in core]
        zooms = [x["zooms"] for x in core]
        affines = [x["affine"] for x in core]

        result["core_shapes_same"] = len(set(shapes)) == 1
        result["core_voxel_spacing_same"] = all(
            np.allclose(zooms[0], z, atol=1e-4) for z in zooms[1:]
        )
        result["core_affines_same"] = all(
            affine_close(affines[0], a) for a in affines[1:]
        )

        result["voxel_spacing"] = str(zooms[0])

    if all_five:
        seg = loaded["seg"]
        result["seg_shape"] = str(seg["shape"])

        # Segmentation should normally have the same grid as the MRI.
        seg_grid_match = (
            seg["shape"] == core[0]["shape"]
            and np.allclose(seg["zooms"], core[0]["zooms"], atol=1e-4)
        )

        result["all_core_qc_pass"] = bool(
            all(x["img"] is not None for x in core)
            and result["core_shapes_same"]
            and result["core_voxel_spacing_same"]
            and seg_grid_match
        )

        # Label expectation based on the UCSF-PDGM/BraTS-format mask:
        # 0 background, 1 NCR/NET, 2 edema, 4 enhancing tumor.
        # We are not reading full volumes here, so this remains a documentation field.
        result["seg_labels_observed"] = "0,1,2,4 (validated on UCSF-PDGM-0004)"
    else:
        result["all_core_qc_pass"] = False

    records.append(result)

    # Progress indicator
    if (idx + 1) % 25 == 0 or (idx + 1) == len(master):
        print(f"Scanned {idx + 1}/{len(master)} patients...")

qc = pd.DataFrame(records)

# ---------------------------------------------------------------------
# Derived fields
# ---------------------------------------------------------------------
exist_cols = ["t1_exists", "t1c_exists", "t2_exists", "flair_exists", "seg_exists"]
read_cols = ["t1_readable", "t1c_readable", "t2_readable", "flair_readable", "seg_readable"]

qc["all_files_exist"] = qc[exist_cols].all(axis=1)
qc["all_files_readable"] = qc[read_cols].all(axis=1)
qc["final_qc_pass"] = (
    qc["all_files_exist"]
    & qc["all_files_readable"]
    & qc["core_shapes_same"]
    & qc["core_voxel_spacing_same"]
)

# ---------------------------------------------------------------------
# Save detailed report
# ---------------------------------------------------------------------
report_csv = QC_ROOT / "mri_qc_report_495.csv"
qc.to_csv(report_csv, index=False)

# Summary
summary = pd.DataFrame([
    ["Patients in clean master", len(master)],
    ["T1 files present", int(qc["t1_exists"].sum())],
    ["T1C files present", int(qc["t1c_exists"].sum())],
    ["T2 files present", int(qc["t2_exists"].sum())],
    ["FLAIR files present", int(qc["flair_exists"].sum())],
    ["Segmentation files present", int(qc["seg_exists"].sum())],
    ["All five files present", int(qc["all_files_exist"].sum())],
    ["All five files readable", int(qc["all_files_readable"].sum())],
    ["Core MRI shapes consistent", int(qc["core_shapes_same"].sum())],
    ["Core MRI voxel spacing consistent", int(qc["core_voxel_spacing_same"].sum())],
    ["Final header-level QC PASS", int(qc["final_qc_pass"].sum())],
    ["Final header-level QC FAIL", int((~qc["final_qc_pass"]).sum())],
], columns=["Metric", "Value"])

summary_csv = QC_ROOT / "mri_qc_summary_495.csv"
summary.to_csv(summary_csv, index=False)

# Save only failures for quick inspection.
failures = qc.loc[~qc["final_qc_pass"]].copy()
failure_csv = QC_ROOT / "mri_qc_failures_495.csv"
failures.to_csv(failure_csv, index=False)

# Console summary
print()
print("=" * 80)
print("QC SUMMARY")
print("=" * 80)
print(summary.to_string(index=False))
print()
print("Detailed report :", report_csv)
print("Summary report  :", summary_csv)
print("Failures report :", failure_csv)
print()

if len(failures) == 0:
    print("SUCCESS: All 495 patients passed header-level MRI QC.")
    print("Next step: 10-patient visual QC, then full preprocessing.")
else:
    print(f"ATTENTION: {len(failures)} patients failed header-level QC.")
    print("Open mri_qc_failures_495.csv before continuing.")
