from pathlib import Path
import pandas as pd
import numpy as np
import nibabel as nib
import traceback


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_ROOT = PROJECT_ROOT / "raw_data"
OUTPUT_ROOT = PROJECT_ROOT / "preprocessed"
LOG_ROOT = PROJECT_ROOT / "preprocessing_logs"

OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
LOG_ROOT.mkdir(parents=True, exist_ok=True)


# ============================================================
# MASTER FILE
# ============================================================

MASTER_PATH = (
    PROJECT_ROOT
    / "clinical"
    / "UCSF_PDGM_Clean_495_Patient_Master.xlsx"
)

if not MASTER_PATH.exists():
    raise FileNotFoundError(
        f"Master file not found:\n{MASTER_PATH}"
    )


master = pd.read_excel(
    MASTER_PATH,
    sheet_name="Patient_Master_495"
)

print("=" * 80)
print("UCSF-PDGM 495-PATIENT MRI PREPROCESSING")
print("=" * 80)

print(f"Patients in master: {len(master)}")
print(f"Raw data: {RAW_ROOT}")
print(f"Output: {OUTPUT_ROOT}")
print()


# ============================================================
# FILE DEFINITIONS
# ============================================================

MODALITIES = {
    "T1": "t1_path",
    "T1C": "t1c_path",
    "T2": "t2_path",
    "FLAIR": "flair_path",
}

SEGMENTATION_COLUMN = "tumor_segmentation_path"


# ============================================================
# NORMALIZATION
# ============================================================

def normalize_mri(image):
    """
    Z-score normalization on non-zero voxels.

    Background remains zero.
    """

    image = image.astype(np.float32)

    mask = image != 0

    if not np.any(mask):
        raise ValueError(
            "MRI contains no non-zero voxels."
        )

    values = image[mask]

    mean = values.mean()
    std = values.std()

    if std < 1e-8:
        raise ValueError(
            "MRI has near-zero intensity variance."
        )

    normalized = np.zeros_like(
        image,
        dtype=np.float32
    )

    normalized[mask] = (
        (values - mean) / std
    )

    return normalized


# ============================================================
# SAVE MRI
# ============================================================

def save_mri(
    data,
    reference_img,
    output_path
):

    header = reference_img.header.copy()

    header.set_data_dtype(
        np.float32
    )

    # Remove original NIfTI intensity scaling.
    header.set_slope_inter(
        1.0,
        0.0
    )

    output_img = nib.Nifti1Image(
        data.astype(np.float32),
        reference_img.affine,
        header
    )

    output_img.set_qform(
        reference_img.affine,
        code=1
    )

    output_img.set_sform(
        reference_img.affine,
        code=1
    )

    nib.save(
        output_img,
        str(output_path)
    )


# ============================================================
# SAVE SEGMENTATION
# ============================================================

def save_segmentation(
    seg_data,
    reference_img,
    output_path
):

    header = reference_img.header.copy()

    header.set_data_dtype(
        np.uint8
    )

    header.set_slope_inter(
        1.0,
        0.0
    )

    output_img = nib.Nifti1Image(
        seg_data.astype(np.uint8),
        reference_img.affine,
        header
    )

    output_img.set_qform(
        reference_img.affine,
        code=1
    )

    output_img.set_sform(
        reference_img.affine,
        code=1
    )

    nib.save(
        output_img,
        str(output_path)
    )


# ============================================================
# PROCESS ONE PATIENT
# ============================================================

def process_patient(row):

    subject_id = str(
        row["subject_id"]
    )

    patient_folder = str(
        row["mri_folder"]
    )

    raw_patient_dir = (
        RAW_ROOT
        / patient_folder
    )

    output_patient_dir = (
        OUTPUT_ROOT
        / subject_id
    )

    output_patient_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    if not raw_patient_dir.exists():
        raise FileNotFoundError(
            f"Raw patient folder missing:\n"
            f"{raw_patient_dir}"
        )

    processed_stats = {
        "subject_id": subject_id,
        "status": "SUCCESS",
        "error": "",
        "seg_labels": "",
    }

    # --------------------------------------------------------
    # MRI
    # --------------------------------------------------------

    for modality, master_column in MODALITIES.items():

        relative_path = row[
            master_column
        ]

        raw_path = (
            RAW_ROOT
            / str(relative_path)
        )

        if not raw_path.exists():
            raise FileNotFoundError(
                f"{modality} missing:\n{raw_path}"
            )

        print(
            f"    {modality}..."
        )

        # Load
        img = nib.load(
            str(raw_path)
        )

        # Canonical orientation
        canonical_img = (
            nib.as_closest_canonical(img)
        )

        # Load data
        data = canonical_img.get_fdata(
            dtype=np.float32
        )

        # Normalize
        normalized = normalize_mri(
            data
        )

        # Verify normalization
        nonzero = normalized[
            normalized != 0
        ]

        mean = float(
            nonzero.mean()
        )

        std = float(
            nonzero.std()
        )

        if abs(mean) > 1e-4:
            raise ValueError(
                f"{modality}: normalized mean "
                f"unexpectedly {mean}"
            )

        if abs(std - 1.0) > 1e-3:
            raise ValueError(
                f"{modality}: normalized std "
                f"unexpectedly {std}"
            )

        output_path = (
            output_patient_dir
            / f"{modality}.nii.gz"
        )

        save_mri(
            normalized,
            canonical_img,
            output_path
        )

    # --------------------------------------------------------
    # SEGMENTATION
    # --------------------------------------------------------

    print("    SEG...")

    seg_relative_path = row[
        SEGMENTATION_COLUMN
    ]

    seg_raw_path = (
        RAW_ROOT
        / str(seg_relative_path)
    )

    if not seg_raw_path.exists():
        raise FileNotFoundError(
            f"Segmentation missing:\n"
            f"{seg_raw_path}"
        )

    seg_img = nib.load(
        str(seg_raw_path)
    )

    seg_canonical = (
        nib.as_closest_canonical(
            seg_img
        )
    )

    seg_data = seg_canonical.get_fdata()

    # Preserve discrete labels.
    seg_data = np.rint(
        seg_data
    ).astype(np.uint8)

    labels = np.unique(
        seg_data
    )

    processed_stats["seg_labels"] = (
        ",".join(
            str(int(x))
            for x in labels
        )
    )

    allowed_labels = {
        0,
        1,
        2,
        4,
    }

    if not set(
        labels.astype(int)
    ).issubset(
        allowed_labels
    ):
        raise ValueError(
            f"Unexpected segmentation labels: "
            f"{labels}"
        )

    output_seg_path = (
        output_patient_dir
        / "SEG.nii.gz"
    )

    save_segmentation(
        seg_data,
        seg_canonical,
        output_seg_path
    )

    # --------------------------------------------------------
    # FINAL OUTPUT CHECK
    # --------------------------------------------------------

    expected = [
        "T1.nii.gz",
        "T1C.nii.gz",
        "T2.nii.gz",
        "FLAIR.nii.gz",
        "SEG.nii.gz",
    ]

    for filename in expected:

        output_file = (
            output_patient_dir
            / filename
        )

        if not output_file.exists():

            raise FileNotFoundError(
                f"Output missing: "
                f"{output_file}"
            )

    return processed_stats


# ============================================================
# PROCESS ALL PATIENTS
# ============================================================

results = []

for index, row in master.iterrows():

    subject_id = str(
        row["subject_id"]
    )

    print(
        f"\n[{index + 1}/{len(master)}] "
        f"{subject_id}"
    )

    try:

        result = process_patient(
            row
        )

        results.append(
            result
        )

        print(
            "    SUCCESS"
        )

    except Exception as e:

        error_message = (
            f"{type(e).__name__}: {e}"
        )

        print(
            "    FAILED:",
            error_message
        )

        results.append({
            "subject_id": subject_id,
            "status": "FAILED",
            "error": error_message,
            "seg_labels": "",
        })

        # Continue to next patient.
        continue


# ============================================================
# SAVE LOG
# ============================================================

results_df = pd.DataFrame(
    results
)

log_path = (
    LOG_ROOT
    / "preprocessing_results_495.csv"
)

results_df.to_csv(
    log_path,
    index=False
)


# ============================================================
# SUMMARY
# ============================================================

successful = int(
    (
        results_df["status"]
        == "SUCCESS"
    ).sum()
)

failed = int(
    (
        results_df["status"]
        == "FAILED"
    ).sum()
)

print()
print("=" * 80)
print("PREPROCESSING COMPLETE")
print("=" * 80)

print(
    f"Total patients : {len(results_df)}"
)

print(
    f"Successful     : {successful}"
)

print(
    f"Failed         : {failed}"
)

print()
print(
    f"Log saved to:\n{log_path}"
)

if failed == 0:

    print()
    print(
        "SUCCESS: All 495 patients "
        "were preprocessed successfully."
    )

else:

    print()
    print(
        "WARNING: Some patients failed."
    )

    print(
        results_df[
            results_df["status"] == "FAILED"
        ][[
            "subject_id",
            "error"
        ]].to_string(
            index=False
        )
    )
