from pathlib import Path

import numpy as np
import pandas as pd
import torch

from monai.data import Dataset, DataLoader
from monai.inferers import sliding_window_inference
from monai.losses import DiceCELoss
from monai.metrics import DiceMetric, MeanIoU

from monai.networks.nets import UNet

from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    Orientationd,
    RandCropByPosNegLabeld,
    RandFlipd,
    EnsureTyped,
)

from monai.transforms.transform import MapTransform


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PREPROCESSED_ROOT = PROJECT_ROOT / "preprocessed"
SPLIT_ROOT = PROJECT_ROOT / "splits"
MODEL_ROOT = PROJECT_ROOT / "models"
RESULT_ROOT = PROJECT_ROOT / "results"

MODEL_ROOT.mkdir(parents=True, exist_ok=True)
RESULT_ROOT.mkdir(parents=True, exist_ok=True)

TRAIN_CSV = SPLIT_ROOT / "train.csv"
VAL_CSV = SPLIT_ROOT / "validation.csv"

SEED = 42

PATCH_SIZE = (128, 128, 96)

BATCH_SIZE = 1

NUM_WORKERS = 2

NUM_EPOCHS = 30

LEARNING_RATE = 1e-4

VAL_EVERY = 1

NUM_CLASSES = 4

IN_CHANNELS = 4

USE_AMP = True


# ============================================================
# REPRODUCIBILITY
# ============================================================

torch.manual_seed(SEED)
np.random.seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print("=" * 80)
print("3D U-NET BASELINE TRAINING")
print("=" * 80)

print("Device:", device)

if torch.cuda.is_available():

    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )

    print(
        "VRAM:",
        f"{torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB"
    )


# ============================================================
# LABEL REMAPPING
# ============================================================

class RemapSegmentationLabels(MapTransform):

    """
    Original UCSF-PDGM / BraTS style labels:

        0 = background
        1 = NCR/NET
        2 = edema
        4 = enhancing tumor

    Model labels:

        0 = background
        1 = NCR/NET
        2 = edema
        3 = enhancing tumor
    """

    def __init__(self, keys):
        super().__init__(keys)

    def __call__(self, data):

        d = dict(data)

        for key in self.keys:

            label = d[key]

            label = label.clone() if torch.is_tensor(label) else label.copy()

            label[label == 4] = 3

            d[key] = label

        return d


# ============================================================
# LOAD SPLITS
# ============================================================

train_df = pd.read_csv(TRAIN_CSV)
val_df = pd.read_csv(VAL_CSV)

print()
print("Train patients:", len(train_df))
print("Validation patients:", len(val_df))


# ============================================================
# BUILD FILE LIST
# ============================================================

def build_data_list(df):

    data = []

    for _, row in df.iterrows():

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

    return data


train_data = build_data_list(train_df)
val_data = build_data_list(val_df)


# ============================================================
# TRAIN TRANSFORMS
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

    RemapSegmentationLabels(
        keys=["label"]
    ),

    RandCropByPosNegLabeld(
        keys=["image", "label"],
        label_key="label",
        spatial_size=PATCH_SIZE,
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
# VALIDATION TRANSFORMS
# ============================================================

val_transforms = Compose([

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

    RemapSegmentationLabels(
        keys=["label"]
    ),

    EnsureTyped(
        keys=["image", "label"],
        dtype=torch.float32,
    ),
])


# ============================================================
# DATASETS
# ============================================================

train_dataset = Dataset(
    data=train_data,
    transform=train_transforms,
)

val_dataset = Dataset(
    data=val_data,
    transform=val_transforms,
)


# ============================================================
# DATALOADERS
# ============================================================

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=torch.cuda.is_available(),
)

val_loader = DataLoader(
    val_dataset,
    batch_size=1,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=torch.cuda.is_available(),
)


# ============================================================
# MODEL
# ============================================================

model = UNet(
    spatial_dims=3,
    in_channels=IN_CHANNELS,
    out_channels=NUM_CLASSES,
    channels=(16, 32, 64, 128, 256),
    strides=(2, 2, 2, 2),
    num_res_units=2,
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
# OPTIMIZER
# ============================================================

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=1e-5,
)


# ============================================================
# METRICS
# ============================================================

dice_metric = DiceMetric(
    include_background=False,
    reduction="mean",
    ignore_empty=True,
)

iou_metric = MeanIoU(
    include_background=False,
    reduction="mean",
    ignore_empty=True,
)


# ============================================================
# AMP
# ============================================================

scaler = torch.cuda.amp.GradScaler(
    enabled=USE_AMP and torch.cuda.is_available()
)


# ============================================================
# TRAINING STATE
# ============================================================

best_val_dice = -1.0
best_epoch = -1


train_losses = []
val_dice_scores = []
val_iou_scores = []


# ============================================================
# TRAINING LOOP
# ============================================================

for epoch in range(1, NUM_EPOCHS + 1):

    print()
    print("=" * 80)
    print(f"EPOCH {epoch}/{NUM_EPOCHS}")
    print("=" * 80)

    # --------------------------------------------------------
    # TRAIN
    # --------------------------------------------------------

    model.train()

    epoch_loss = 0.0

    step_count = 0

    for batch in train_loader:

        images = batch["image"].to(
            device,
            non_blocking=True,
        )

        labels = batch["label"].to(
            device,
            non_blocking=True,
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        with torch.cuda.amp.autocast(
            enabled=USE_AMP and torch.cuda.is_available()
        ):

            outputs = model(images)

            loss = loss_function(
                outputs,
                labels.long(),
            )

        scaler.scale(loss).backward()

        scaler.step(optimizer)

        scaler.update()

        epoch_loss += loss.item()

        step_count += 1

        if step_count % 25 == 0:

            print(
                f"Step {step_count}/{len(train_loader)} "
                f"Loss={loss.item():.4f}"
            )

    epoch_loss /= max(
        step_count,
        1,
    )

    train_losses.append(
        epoch_loss
    )

    print(
        f"\nEpoch training loss: "
        f"{epoch_loss:.4f}"
    )


    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    if epoch % VAL_EVERY == 0:

        model.eval()

        dice_metric.reset()
        iou_metric.reset()

        print("\nRunning validation...")

        with torch.no_grad():

            for val_batch in val_loader:

                val_images = val_batch[
                    "image"
                ].to(
                    device,
                    non_blocking=True,
                )

                val_labels = val_batch[
                    "label"
                ].to(
                    device,
                    non_blocking=True,
                )

                # --------------------------------------------
                # Sliding-window inference
                # --------------------------------------------

                val_outputs = (
                    sliding_window_inference(
                        inputs=val_images,
                        roi_size=PATCH_SIZE,
                        sw_batch_size=1,
                        predictor=model,
                        overlap=0.5,
                        mode="gaussian",
                    )
                )

                # Convert logits → class prediction
                val_pred = torch.argmax(
                    val_outputs,
                    dim=1,
                    keepdim=True,
                )

                # One-hot conversion
                pred_onehot = torch.nn.functional.one_hot(
                    val_pred.squeeze(1).long(),
                    num_classes=NUM_CLASSES,
                ).permute(
                    0, 4, 1, 2, 3
                ).float()

                label_onehot = torch.nn.functional.one_hot(
                    val_labels.squeeze(1).long(),
                    num_classes=NUM_CLASSES,
                ).permute(
                    0, 4, 1, 2, 3
                ).float()

                dice_metric(
                    pred_onehot,
                    label_onehot,
                )

                iou_metric(
                    pred_onehot,
                    label_onehot,
                )


        val_dice = float(
            dice_metric.aggregate().item()
        )

        val_iou = float(
            iou_metric.aggregate().item()
        )

        val_dice_scores.append(
            val_dice
        )

        val_iou_scores.append(
            val_iou
        )

        print(
            f"Validation Dice: {val_dice:.4f}"
        )

        print(
            f"Validation IoU : {val_iou:.4f}"
        )


        # ----------------------------------------------------
        # SAVE BEST MODEL
        # ----------------------------------------------------

        if val_dice > best_val_dice:

            best_val_dice = val_dice

            best_epoch = epoch

            checkpoint = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_dice": val_dice,
                "val_iou": val_iou,
            }

            checkpoint_path = (
                MODEL_ROOT
                / "unet_best.pth"
            )

            torch.save(
                checkpoint,
                checkpoint_path,
            )

            print(
                f"Best model saved: "
                f"{checkpoint_path}"
            )


# ============================================================
# SAVE TRAINING HISTORY
# ============================================================

history = pd.DataFrame({
    "epoch": list(
        range(
            1,
            NUM_EPOCHS + 1,
        )
    ),
    "train_loss": train_losses,
    "val_dice": val_dice_scores,
    "val_iou": val_iou_scores,
})

history_path = (
    RESULT_ROOT
    / "unet_training_history.csv"
)

history.to_csv(
    history_path,
    index=False,
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print()
print("=" * 80)
print("TRAINING COMPLETE")
print("=" * 80)

print(
    f"Best validation Dice: "
    f"{best_val_dice:.4f}"
)

print(
    f"Best epoch: "
    f"{best_epoch}"
)

print(
    f"Checkpoint: "
    f"{MODEL_ROOT / 'unet_best.pth'}"
)

print(
    f"History: "
    f"{history_path}"
)
