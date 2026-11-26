from pathlib import Path
import nibabel as nib

# Project root = one level above the notebooks folder
PROJECT_ROOT = Path(__file__).resolve().parent.parent

PATIENT_DIR = PROJECT_ROOT / "raw_data" / "UCSF-PDGM-0004_nifti"

FILES = {
    "T1": "UCSF-PDGM-0004_T1.nii.gz",
    "T1C": "UCSF-PDGM-0004_T1c.nii.gz",
    "T2": "UCSF-PDGM-0004_T2.nii.gz",
    "FLAIR": "UCSF-PDGM-0004_FLAIR.nii.gz",
    "SEG": "UCSF-PDGM-0004_tumor_segmentation.nii.gz",
}

print("Project root:", PROJECT_ROOT)
print("Patient folder:", PATIENT_DIR)

for name, filename in FILES.items():
    path = PATIENT_DIR / filename

    if not path.exists():
        print(f"[MISSING] {name}: {path}")
        continue

    try:
        img = nib.load(str(path))

        print(f"\n{name}")
        print("-" * 50)
        print("File:", path)
        print("Shape:", img.shape)
        print("Voxel spacing:", img.header.get_zooms()[:3])
        print("Data type:", img.get_data_dtype())

    except Exception as e:
        print(f"[ERROR] {name}: {e}")
