'''from pathlib import Path

import nibabel as nib
import numpy as np


# ---------------------------------------------------------
# PROJECT PATHS
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_ROOT = PROJECT_ROOT / "raw_data"
OUTPUT_ROOT = PROJECT_ROOT / "preprocessed"

PATIENT = "UCSF-PDGM-0004"

PATIENT_DIR = RAW_ROOT / f"{PATIENT}_nifti"
OUTPUT_DIR = OUTPUT_ROOT / PATIENT

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------
# FILES
# ---------------------------------------------------------

FILES = {
    "T1": f"{PATIENT}_T1.nii.gz",
    "T1C": f"{PATIENT}_T1c.nii.gz",
    "T2": f"{PATIENT}_T2.nii.gz",
    "FLAIR": f"{PATIENT}_FLAIR.nii.gz",
    "SEG": f"{PATIENT}_tumor_segmentation.nii.gz",
}


# ---------------------------------------------------------
# INTENSITY NORMALIZATION
# ---------------------------------------------------------


'''

from pathlib import Path

import nibabel as nib
import numpy as np


# ---------------------------------------------------------
# PROJECT PATHS
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_ROOT = PROJECT_ROOT / "raw_data"
OUTPUT_ROOT = PROJECT_ROOT / "preprocessed"

PATIENT = "UCSF-PDGM-0004"

PATIENT_DIR = RAW_ROOT / f"{PATIENT}_nifti"
OUTPUT_DIR = OUTPUT_ROOT / PATIENT

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------
# FILES
# ---------------------------------------------------------

FILES = {
    "T1": f"{PATIENT}_T1.nii.gz",
    "T1C": f"{PATIENT}_T1c.nii.gz",
    "T2": f"{PATIENT}_T2.nii.gz",
    "FLAIR": f"{PATIENT}_FLAIR.nii.gz",
    "SEG": f"{PATIENT}_tumor_segmentation.nii.gz",
}


# ---------------------------------------------------------
# INTENSITY NORMALIZATION
# ---------------------------------------------------------

def normalize_mri(image):
    """
    Z-score normalize non-zero voxels.

    Background remains zero.
    """

    image = image.astype(np.float32)

    mask = image != 0

    if not np.any(mask):
        raise ValueError("Image contains no non-zero voxels.")

    values = image[mask]

    mean = values.mean()
    std = values.std()

    if std < 1e-8:
        raise ValueError("Image has near-zero intensity variance.")

    normalized = np.zeros_like(image, dtype=np.float32)

    normalized[mask] = (values - mean) / std

    return normalized


# ---------------------------------------------------------
# SAVE MRI WITHOUT ORIGINAL NIFTI SCALING
# ---------------------------------------------------------

def save_mri(data, reference_img, output_path):

    header = reference_img.header.copy()

    header.set_data_dtype(np.float32)

    # IMPORTANT:
    # Remove original intensity scaling.
    header.set_slope_inter(1.0, 0.0)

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


# ---------------------------------------------------------
# PROCESS MRI
# ---------------------------------------------------------

for modality in ["T1", "T1C", "T2", "FLAIR"]:

    input_path = PATIENT_DIR / FILES[modality]

    if not input_path.exists():
        raise FileNotFoundError(
            f"Missing file: {input_path}"
        )

    print(f"\nProcessing {modality}")

    img = nib.load(str(input_path))

    print("Original shape:", img.shape)
    print(
        "Original spacing:",
        img.header.get_zooms()[:3]
    )

    # -----------------------------------------------------
    # Orientation standardization
    # -----------------------------------------------------

    canonical_img = nib.as_closest_canonical(img)

    data = canonical_img.get_fdata(
        dtype=np.float32
    )

    # -----------------------------------------------------
    # Intensity normalization
    # -----------------------------------------------------

    normalized = normalize_mri(data)

    nonzero = normalized[normalized != 0]

    print(
        "Normalized mean:",
        float(nonzero.mean())
    )

    print(
        "Normalized std:",
        float(nonzero.std())
    )

    # -----------------------------------------------------
    # Save
    # -----------------------------------------------------

    output_path = OUTPUT_DIR / f"{modality}.nii.gz"

    save_mri(
        normalized,
        canonical_img,
        output_path
    )

    print("Saved:", output_path)


# ---------------------------------------------------------
# PROCESS SEGMENTATION
# ---------------------------------------------------------

print("\nProcessing segmentation")

seg_path = PATIENT_DIR / FILES["SEG"]

seg_img = nib.load(str(seg_path))

seg_canonical = nib.as_closest_canonical(seg_img)

seg_data = seg_canonical.get_fdata()

# Preserve discrete labels exactly.
seg_data = np.rint(seg_data).astype(np.uint8)

print("Segmentation shape:", seg_data.shape)
print(
    "Segmentation labels:",
    np.unique(seg_data)
)

seg_header = seg_canonical.header.copy()

seg_header.set_data_dtype(np.uint8)
seg_header.set_slope_inter(1.0, 0.0)

seg_output = nib.Nifti1Image(
    seg_data,
    seg_canonical.affine,
    seg_header
)

seg_output.set_qform(
    seg_canonical.affine,
    code=1
)

seg_output.set_sform(
    seg_canonical.affine,
    code=1
)

seg_output_path = OUTPUT_DIR / "SEG.nii.gz"

nib.save(
    seg_output,
    str(seg_output_path)
)

print("Saved:", seg_output_path)

print("\n========================================")
print("PATIENT PREPROCESSING COMPLETE")
print("========================================")
