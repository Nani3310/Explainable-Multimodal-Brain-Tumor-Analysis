from pathlib import Path
import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PATIENT_DIR = PROJECT_ROOT / "raw_data" / "UCSF-PDGM-0004_nifti"
OUTPUT_DIR = PROJECT_ROOT / "qc"
OUTPUT_DIR.mkdir(exist_ok=True)

flair_path = PATIENT_DIR / "UCSF-PDGM-0004_FLAIR.nii.gz"
seg_path = PATIENT_DIR / "UCSF-PDGM-0004_tumor_segmentation.nii.gz"

flair = nib.load(str(flair_path)).get_fdata()
seg = nib.load(str(seg_path)).get_fdata()

# Middle axial slice
z = flair.shape[2] // 2

plt.figure(figsize=(8, 8))

# Background MRI
plt.imshow(
    np.rot90(flair[:, :, z]),
    cmap="gray"
)

# Tumor mask
mask = np.rot90(seg[:, :, z])

plt.imshow(
    np.ma.masked_where(mask == 0, mask),
    cmap="jet",
    alpha=0.45
)

plt.title("UCSF-PDGM-0004: FLAIR + Tumor Segmentation")
plt.axis("off")

output_file = OUTPUT_DIR / "UCSF-PDGM-0004_segmentation_overlay.png"

plt.savefig(
    output_file,
    dpi=200,
    bbox_inches="tight"
)

plt.close()

print(f"Saved segmentation overlay to:")
print(output_file)
