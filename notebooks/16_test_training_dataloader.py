from pathlib import Path

import numpy as np
import pandas as pd
import torch

from monai.data import Dataset, DataLoader
from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    Orientationd,
    RandCropByPosNegLabeld,
    RandFlipd,
    EnsureTyped,
)


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PREPROCESSED_ROOT = PROJECT_ROOT / "preprocessed"
SPLIT_PATH = PROJECT_ROOT / "splits" / "train.csv"


# ============================================================
# LOAD TRAIN SPLIT
# ============================================================

train_df = pd.read_csv(SPLIT_PATH)

print("Training patients:", len(train_df))


# ============================================================
# CREATE MONAI FILE LIST
# ============================================================

data = []

for _, row in train_df.iterrows():

    patient = row["subject_id"]

    patient_dir = (
        PREPROCESSED_ROOT / patient
    )

    sample = {
        "image": [
            str(patient_dir / "T1.nii.gz"),
            str(patient_dir / "T1C.nii.gz"),
            str(patient_dir / "T2.nii.gz"),
            str(patient_dir / "FLAIR.nii.gz"),
        ],
        "label": str(
            patient_dir / "SEG.nii.gz"
        ),
    }

    data.append(sample)


# ============================================================
# LABEL REMAPPING
# ============================================================

def remap_labels(data):

    """
    Convert original UCSF-PDGM/BraTS labels:

        0 -> 0
        1 -> 1
        2 -> 2
        4 -> 3

    to contiguous training labels.
    """

    data = data.copy()

    data[data == 4] = 3

    return data


# ============================================================
# TRANSFORMS
# ============================================================

train_transforms = Compose([

    LoadImaged(
        keys=["image", "label"]
    ),

    EnsureChannelFirstd(
        keys=["image", "label"]
    ),

    Orientationd(
        keys=["image", "label"],
        axcodes="RAS",
        lazy=False,
    ),

    RandCropByPosNegLabeld(
        keys=["image", "label"],
        label_key="label",
        spatial_size=(128, 128, 96),
        pos=1,
        neg=1,
        num_samples=2,
        image_key="image",
        image_threshold=0,
    ),

    RandFlipd(
        keys=["image", "label"],
        prob=0.5,
        spatial_axis=0,
    ),

    RandFlipd(
        keys=["image", "label"],
        prob=0.5,
        spatial_axis=1,
    ),

    EnsureTyped(
        keys=["image", "label"],
        dtype=torch.float32,
    ),
])


# ============================================================
# CREATE DATASET
# ============================================================

train_dataset = Dataset(
    data=data,
    transform=train_transforms,
)


# ============================================================
# CREATE DATALOADER
# ============================================================

train_loader = DataLoader(
    train_dataset,
    batch_size=1,
    shuffle=True,
    num_workers=2,
    pin_memory=torch.cuda.is_available(),
)


# ============================================================
# TEST ONE BATCH
# ============================================================

print("\nLoading first training batch...")

batch = next(iter(train_loader))

images = batch["image"]
labels = batch["label"]


# ------------------------------------------------------------
# Label remapping
# ------------------------------------------------------------

labels = remap_labels(
    labels.numpy()
)

labels = torch.from_numpy(labels)


# ============================================================
# INFORMATION
# ============================================================

print("\nIMAGE")
print("-" * 60)

print("Shape:", images.shape)
print("dtype:", images.dtype)


print("\nLABEL")
print("-" * 60)

print("Shape:", labels.shape)
print("dtype:", labels.dtype)

print(
    "Unique labels:",
    torch.unique(labels)
)


print("\nGPU")
print("-" * 60)

print(
    "CUDA available:",
    torch.cuda.is_available()
)

if torch.cuda.is_available():

    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )


# ============================================================
# ASSERTIONS
# ============================================================

assert images.ndim == 5

assert labels.ndim == 5

assert images.shape[1] == 4

assert images.shape[2:] == labels.shape[2:]

assert set(
    torch.unique(labels).tolist()
).issubset({0, 1, 2, 3})


print("\n" + "=" * 70)
print("TRAINING DATALOADER TEST PASSED")
print("=" * 70)
