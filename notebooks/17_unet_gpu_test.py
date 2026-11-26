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
from monai.networks.nets import UNet
from monai.losses import DiceCELoss


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PREPROCESSED_ROOT = PROJECT_ROOT / "preprocessed"
TRAIN_SPLIT = PROJECT_ROOT / "splits" / "train.csv"


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 70)
print("3D U-NET GPU SMOKE TEST")
print("=" * 70)

print("Device:", device)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))


# ============================================================
# TRAIN DATA
# ============================================================

train_df = pd.read_csv(TRAIN_SPLIT)

data = []

for _, row in train_df.iterrows():

    patient = row["subject_id"]
    patient_dir = PREPROCESSED_ROOT / patient

    data.append({
        "image": [
            str(patient_dir / "T1.nii.gz"),
            str(patient_dir / "T1C.nii.gz"),
            str(patient_dir / "T2.nii.gz"),
            str(patient_dir / "FLAIR.nii.gz"),
        ],
        "label": str(patient_dir / "SEG.nii.gz"),
    })


# ============================================================
# LABEL REMAPPING
# ============================================================

def remap_labels(label):
    """
    Original:
        0 -> 0
        1 -> 1
        2 -> 2
        4 -> 3
    """

    label = label.clone()

    label[label == 4] = 3

    return label


# ============================================================
# TRANSFORMS
# ============================================================

transforms = Compose([
    LoadImaged(keys=["image", "label"]),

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
        num_samples=1,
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
# DATASET + DATALOADER
# ============================================================

dataset = Dataset(
    data=data,
    transform=transforms,
)

loader = DataLoader(
    dataset,
    batch_size=1,
    shuffle=True,
    num_workers=2,
    pin_memory=True,
)


# ============================================================
# MODEL
# ============================================================

model = UNet(
    spatial_dims=3,
    in_channels=4,
    out_channels=4,
    channels=(16, 32, 64, 128, 256),
    strides=(2, 2, 2, 2),
    num_res_units=2,
).to(device)


# ============================================================
# LOSS + OPTIMIZER
# ============================================================

loss_function = DiceCELoss(
    to_onehot_y=True,
    softmax=True,
)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=1e-4,
)


# ============================================================
# GET ONE BATCH
# ============================================================

batch = next(iter(loader))

images = batch["image"].to(device)
labels = batch["label"].to(device)

labels = remap_labels(labels)

print("\nInput shape:", images.shape)
print("Label shape:", labels.shape)
print("Labels:", torch.unique(labels))


# ============================================================
# FORWARD PASS
# ============================================================

print("\nRunning forward pass...")

optimizer.zero_grad(set_to_none=True)

outputs = model(images)

print("Output shape:", outputs.shape)


# ============================================================
# LOSS
# ============================================================

loss = loss_function(
    outputs,
    labels.long()
)

print("Loss:", loss.item())


# ============================================================
# BACKWARD PASS
# ============================================================

print("\nRunning backward pass...")

loss.backward()

optimizer.step()

print("Backward pass successful.")


# ============================================================
# GPU MEMORY
# ============================================================

if torch.cuda.is_available():

    allocated = (
        torch.cuda.memory_allocated()
        / 1024**3
    )

    reserved = (
        torch.cuda.memory_reserved()
        / 1024**3
    )

    print("\nGPU MEMORY")
    print("-" * 50)
    print(
        f"Allocated: {allocated:.2f} GB"
    )
    print(
        f"Reserved : {reserved:.2f} GB"
    )


print("\n" + "=" * 70)
print("3D U-NET GPU SMOKE TEST PASSED")
print("=" * 70)
