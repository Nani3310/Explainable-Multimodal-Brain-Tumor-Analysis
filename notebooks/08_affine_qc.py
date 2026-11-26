from pathlib import Path
import nibabel as nib
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_ROOT = PROJECT_ROOT / "raw_data"

PATIENTS = [
    "UCSF-PDGM-0004",
    "UCSF-PDGM-0005",
    "UCSF-PDGM-0007",
    "UCSF-PDGM-0008",
    "UCSF-PDGM-0009",
    "UCSF-PDGM-0010",
    "UCSF-PDGM-0011",
    "UCSF-PDGM-0012",
    "UCSF-PDGM-0013",
    "UCSF-PDGM-0014",
]

MODALITIES = {
    "T1": "_T1.nii.gz",
    "T1C": "_T1c.nii.gz",
    "T2": "_T2.nii.gz",
    "FLAIR": "_FLAIR.nii.gz",
    "SEG": "_tumor_segmentation.nii.gz",
}

for patient in PATIENTS:

    patient_dir = RAW_ROOT / f"{patient}_nifti"

    print(f"\n{'='*70}")
    print(patient)
    print(f"{'='*70}")

    reference_affine = None

    for name, suffix in MODALITIES.items():

        path = patient_dir / f"{patient}{suffix}"

        img = nib.load(str(path))

        print(f"\n{name}")
        print("Shape:", img.shape)
        print("Spacing:", img.header.get_zooms()[:3])
        print("Affine:")
        print(np.round(img.affine, 3))

        if reference_affine is None:
            reference_affine = img.affine
        else:
            same = np.allclose(
                reference_affine,
                img.affine,
                atol=1e-3
            )

            print("Same affine as T1:", same)
