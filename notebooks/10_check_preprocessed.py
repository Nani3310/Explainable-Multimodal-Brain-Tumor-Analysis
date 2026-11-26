from pathlib import Path
import nibabel as nib
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PATIENT_DIR = (
    PROJECT_ROOT
    / "preprocessed"
    / "UCSF-PDGM-0004"
)

for modality in ["T1", "T1C", "T2", "FLAIR"]:

    path = PATIENT_DIR / f"{modality}.nii.gz"

    img = nib.load(str(path))
    data = img.get_fdata()

    nonzero = data[data != 0]

    print(f"\n{modality}")
    print("-" * 50)
    print("Shape:", data.shape)
    print("Min:", nonzero.min())
    print("Max:", nonzero.max())
    print("Mean:", nonzero.mean())
    print("Std:", nonzero.std())

seg = nib.load(
    str(PATIENT_DIR / "SEG.nii.gz")
).get_fdata()

print("\nSEGMENTATION")
print("-" * 50)
print("Shape:", seg.shape)
print("Labels:", np.unique(seg))
