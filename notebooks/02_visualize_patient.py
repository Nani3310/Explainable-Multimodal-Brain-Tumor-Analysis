from pathlib import Path
import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt

# Project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent

PATIENT_DIR = PROJECT_ROOT / "raw_data" / "UCSF-PDGM-0004_nifti"
OUTPUT_DIR = PROJECT_ROOT / "qc"
OUTPUT_DIR.mkdir(exist_ok=True)

FILES = {
    "T1": "UCSF-PDGM-0004_T1.nii.gz",
    "T1C": "UCSF-PDGM-0004_T1c.nii.gz",
    "T2": "UCSF-PDGM-0004_T2.nii.gz",
    "FLAIR": "UCSF-PDGM-0004_FLAIR.nii.gz",
    "Tumor Mask": "UCSF-PDGM-0004_tumor_segmentation.nii.gz",
}

images = {}

# Load images
for name, filename in FILES.items():

    path = PATIENT_DIR / filename

    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

    img = nib.load(str(path))
    images[name] = img.get_fdata()

    print(f"{name}: shape = {images[name].shape}")

# Middle axial slice
z = images["T1"].shape[2] // 2

fig, axes = plt.subplots(1, 5, figsize=(20, 5))

for ax, (name, data) in zip(axes, images.items()):

    ax.imshow(
        np.rot90(data[:, :, z]),
        cmap="gray"
    )

    ax.set_title(name)
    ax.axis("off")

plt.tight_layout()

# Save instead of plt.show()
output_file = OUTPUT_DIR / "UCSF-PDGM-0004_modalities.png"

plt.savefig(
    output_file,
    dpi=200,
    bbox_inches="tight"
)

plt.close()

print(f"\nSaved visualization to:")
print(output_file)
