from pathlib import Path
import nibabel as nib
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent

seg_path = (
    PROJECT_ROOT
    / "raw_data"
    / "UCSF-PDGM-0004_nifti"
    / "UCSF-PDGM-0004_tumor_segmentation.nii.gz"
)

seg = nib.load(str(seg_path)).get_fdata()

print("Segmentation shape:", seg.shape)

labels = np.unique(seg)

print("\nUnique segmentation labels:")

for label in labels:
    print(label)

print("\nVoxel counts:")

for label in labels:
    count = np.sum(seg == label)
    print(f"Label {label}: {count} voxels")
