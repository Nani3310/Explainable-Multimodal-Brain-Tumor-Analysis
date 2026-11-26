from pathlib import Path

import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parent.parent

PATIENT_DIR = (
    PROJECT_ROOT
    / "preprocessed"
    / "UCSF-PDGM-0004"
)

modalities = ["T1", "T1C", "T2", "FLAIR"]

images = {}

for modality in modalities:

    path = PATIENT_DIR / f"{modality}.nii.gz"

    img = nib.load(str(path))

    images[modality] = img.get_fdata()


seg = nib.load(
    str(PATIENT_DIR / "SEG.nii.gz")
).get_fdata()


# Use central tumor slice
tumor_voxels = np.argwhere(seg > 0)

if len(tumor_voxels) > 0:
    z = int(
        (tumor_voxels[:, 2].min()
         + tumor_voxels[:, 2].max()) / 2
    )
else:
    z = images["T1"].shape[2] // 2


fig, axes = plt.subplots(
    1,
    4,
    figsize=(16, 4)
)

for ax, modality in zip(
    axes,
    modalities
):

    ax.imshow(
        np.rot90(images[modality][:, :, z]),
        cmap="gray"
    )

    ax.set_title(modality)
    ax.axis("off")


plt.tight_layout()

output = (
    PROJECT_ROOT
    / "qc"
    / "UCSF-PDGM-0004_preprocessed.png"
)

plt.savefig(
    output,
    dpi=180,
    bbox_inches="tight"
)

plt.close()

print("Saved:", output)
