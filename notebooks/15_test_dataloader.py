from pathlib import Path

import numpy as np
import torch
from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    Orientationd,
    EnsureTyped,
)


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_ROOT = PROJECT_ROOT / "preprocessed"

PATIENT_ID = "UCSF-PDGM-0004"

PATIENT_DIR = DATA_ROOT / PATIENT_ID


# ============================================================
# FILE DICTIONARY
# ============================================================

data = {
    "image": [
        str(PATIENT_DIR / "T1.nii.gz"),
        str(PATIENT_DIR / "T1C.nii.gz"),
        str(PATIENT_DIR / "T2.nii.gz"),
        str(PATIENT_DIR / "FLAIR.nii.gz"),
    ],
    "label": str(PATIENT_DIR / "SEG.nii.gz"),
}


# ============================================================
# TRANSFORMS
# ============================================================

transforms = Compose([
    LoadImaged(
        keys=["image", "label"]
    ),

    EnsureChannelFirstd(
        keys=["image", "label"]
    ),

    Orientationd(
        keys=["image", "label"],
        axcodes="RAS"
    ),

    EnsureTyped(
        keys=["image", "label"],
        dtype=torch.float32
    ),
])


# ============================================================
# LOAD
# ============================================================

print("=" * 70)
print("TESTING MONAI DATA PIPELINE")
print("=" * 70)

sample = transforms(data)


image = sample["image"]
label = sample["label"]


# ============================================================
# INFORMATION
# ============================================================

print("\nIMAGE")
print("-" * 70)

print("Tensor shape:", image.shape)
print("Tensor dtype:", image.dtype)
print("Tensor device:", image.device)

print(
    "Min:",
    image.min().item()
)

print(
    "Max:",
    image.max().item()
)

print(
    "Mean:",
    image.mean().item()
)

print(
    "Std:",
    image.std().item()
)


print("\nLABEL")
print("-" * 70)

print(
    "Tensor shape:",
    label.shape
)

print(
    "Tensor dtype:",
    label.dtype
)

print(
    "Unique labels:",
    torch.unique(label)
)


# ============================================================
# CHANNEL CHECK
# ============================================================

print("\nCHANNEL CHECK")
print("-" * 70)

for i, name in enumerate(
    ["T1", "T1C", "T2", "FLAIR"]
):

    channel = image[i]

    print(
        f"{name}: "
        f"mean={channel.mean().item():.4f}, "
        f"std={channel.std().item():.4f}"
    )


# ============================================================
# FINAL CHECKS
# ============================================================

assert image.ndim == 4
assert label.ndim == 4

assert image.shape[0] == 4
assert label.shape[0] == 1

assert image.shape[1:] == label.shape[1:]

print("\n" + "=" * 70)
print("DATA LOADER TEST PASSED")
print("=" * 70)
