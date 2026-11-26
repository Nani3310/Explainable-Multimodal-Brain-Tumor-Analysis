from pathlib import Path

import numpy as np
import pandas as pd
import torch

from monai.data import Dataset, DataLoader
from monai.losses import DiceCELoss
from monai.networks.nets import SwinUNETR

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
TRAIN_CSV = PROJECT_ROOT / "splits" / "train.csv"


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 80)
print("SWIN UNETR GPU SMOKE TEST")
print("=" * 80)

print("Device:", device)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))


# ============================================================
# LOAD TRAIN SPLIT
# ============================================================

train_df = pd.read_csv(TRAIN_CSV)

print("Training patients:", len(train_df))


# ============================================================
# BUILD DATA LIST
# ============================================================

data = []

for _, row in train_df.iterrows():

    patient = row["subject_id"]

    patient_dir = (
        PREPROCESSED_ROOT / patient
    )

    data.append({
        "image": [
            str(patient_dir / "T1.nii.gz"),
            str(patient_dir / "T1C.nii.gz"),
            str(patient_dir / "T2.nii.gz"),
            str(patient_dir / "FLAIR.nii.gz"),
        ],
        "label": str(
            patient_dir / "SEG.nii.gz"
        ),
    })


# ============================================================
# LABEL REMAPPING
# ============================================================

def remap_labels(label):

    label = label.clone()

    # Original:
    # 0 = background
    # 1 = NCR/NET
    # 2 = edema
    # 4 = enhancing tumor
    #
    # Model:
    # 0 = background
    # 1 = NCR/NET
    # 2 = edema
    # 3 = enhancing tumor

    label[label == 4] = 3

    return label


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
        axcodes="RAS",
        labels=None,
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

    RandFlipd(
        keys=["image", "label"],
        prob=0.5,
        spatial_axis=2,
    ),

    EnsureTyped(
        keys=["image", "label"],
        dtype=torch.float32,
    ),
])


# ============================================================
# DATASET / DATALOADER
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
    pin_memory=torch.cuda.is_available(),
)


# ============================================================
# SWIN UNETR
# ============================================================

model = SwinUNETR(
    in_channels=4,
    out_channels=4,
    feature_size=24,
    use_checkpoint=False,
).to(device)


# ============================================================
# LOSS
# ============================================================

loss_function = DiceCELoss(
    to_onehot_y=True,
    softmax=True,
    include_background=False,
)


# ============================================================
# GET BATCH
# ============================================================

batch = next(iter(loader))

images = batch["image"].to(
    device,
    non_blocking=True,
)

labels = batch["label"].to(
    device,
    non_blocking=True,
)

labels = remap_labels(labels)

print("\nInput shape:", images.shape)
print("Label shape:", labels.shape)
print("Labels:", torch.unique(labels))


# ============================================================
# FORWARD
# ============================================================

print("\nRunning forward pass...")

model.train()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=1e-4,
)

optimizer.zero_grad(
    set_to_none=True
)

with torch.amp.autocast(
    "cuda",
    enabled=torch.cuda.is_available(),
):

    outputs = model(images)

    loss = loss_function(
        outputs,
        labels.long(),
    )


print("Output shape:", outputs.shape)
print("Loss:", loss.item())


# ============================================================
# BACKWARD
# ============================================================

print("\nRunning backward pass...")

loss.backward()

optimizer.step()

print("Backward pass successful.")


# ============================================================
# MEMORY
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


print("\n" + "=" * 80)
print("SWIN UNETR GPU SMOKE TEST PASSED")
print("=" * 80)
