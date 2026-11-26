from pathlib import Path

import numpy as np
import pandas as pd
import torch

from monai.data import Dataset, DataLoader
from monai.inferers import sliding_window_inference
from monai.losses import DiceCELoss
from monai.metrics import DiceMetric, MeanIoU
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

# ------------------------------------------------------------
# Experiment settings
# ------------------------------------------------------------

SEED = 42

PATCH_SIZE = (128, 128, 96)

BATCH_SIZE = 1

NUM_WORKERS = 2

# FIRST TEST RUN:
# Keep this at 1.
# After successful completion, change to 30.
NUM_EPOCHS = 30

LEARNING_RATE = 1e-4

WEIGHT_DECAY = 1e-5

VAL_EVERY = 1

NUM_CLASSES = 4

IN_CHANNELS = 4

FEATURE_SIZE = 24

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
print("SWIN UNETR BASELINE TRAINING")
print("=" * 80)

print("Device:", device)

if torch.cuda.is_available():

    gpu_name = torch.cuda.get_device_name(0)

    gpu_memory = (
        torch.cuda.get_device_properties(0)
        .total_memory
        / 1024**3
    )

    print("GPU:", gpu_name)
    print(f"VRAM: {gpu_memory:.2f} GB")

print()
print("Patch size:", PATCH_SIZE)
print("Batch size:", BATCH_SIZE)
print("Epochs:", NUM_EPOCHS)
print("Learning rate:", LEARNING_RATE)
print("Feature size:", FEATURE_SIZE)
print()


# ============================================================
# LABEL REMAPPING
# ============================================================

class RemapSegmentationLabels(MapTransform):
    """
    Original UCSF-PDGM/BraTS-style labels:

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

            if torch.is_tensor(label):

                label = label.clone()

            else:

                label = np.array(
                    label,
                    copy=True
                )

            label[label == 4] = 3

            d[key] = label

        return d


# ============================================================
# LOAD SPLITS
# ============================================================

if not TRAIN_CSV.exists():
    raise FileNotFoundError(
        f"Training split not found:\n{TRAIN_CSV}"
    )

if not VAL_CSV.exists():
    raise FileNotFoundError(
        f"Validation split not found:\n{VAL_CSV}"
    )

train_df = pd.read_csv(TRAIN_CSV)

val_df = pd.read_csv(VAL_CSV)

print("Train patients:", len(train_df))
print("Validation patients:", len(val_df))


# ============================================================
# BUILD FILE LIST
# ============================================================

def build_data_list(df):

    data = []

    for _, row in df.iterrows():

        patient = str(
            row["subject_id"]
        )

        patient_dir = (
            PREPROCESSED_ROOT / patient
        )

        required_files = [
            patient_dir / "T1.nii.gz",
            patient_dir / "T1C.nii.gz",
            patient_dir / "T2.nii.gz",
            patient_dir / "FLAIR.nii.gz",
            patient_dir / "SEG.nii.gz",
        ]

        for file_path in required_files:

            if not file_path.exists():

                raise FileNotFoundError(
                    f"Missing file for {patient}:\n"
                    f"{file_path}"
                )

        data.append({
            "image": [
                str(
                    patient_dir / "T1.nii.gz"
                ),
                str(
                    patient_dir / "T1C.nii.gz"
                ),
                str(
                    patient_dir / "T2.nii.gz"
                ),
                str(
                    patient_dir / "FLAIR.nii.gz"
                ),
            ],

            "label": str(
                patient_dir / "SEG.nii.gz"
            ),

            "subject_id": patient,
        })

    return data


train_data = build_data_list(
    train_df
)

val_data = build_data_list(
    val_df
)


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
        labels=None,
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
        labels=None,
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

print()
print("Creating Swin UNETR model...")

model = SwinUNETR(
    in_channels=IN_CHANNELS,
    out_channels=NUM_CLASSES,
    feature_size=FEATURE_SIZE,
    use_checkpoint=False,
).to(device)

print("Model created successfully.")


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

    weight_decay=WEIGHT_DECAY,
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

use_cuda_amp = (
    USE_AMP
    and torch.cuda.is_available()
)

scaler = torch.amp.GradScaler(
    "cuda",
    enabled=use_cuda_amp,
)


# ============================================================
# TRAINING STATE
# ============================================================

best_val_dice = -1.0

best_val_iou = -1.0

best_epoch = -1

train_losses = []

val_dice_scores = []

val_iou_scores = []


# ============================================================
# TRAINING LOOP
# ============================================================

for epoch in range(
    1,
    NUM_EPOCHS + 1
):

    print()
    print("=" * 80)
    print(
        f"EPOCH {epoch}/{NUM_EPOCHS}"
    )
    print("=" * 80)


    # ========================================================
    # TRAIN
    # ========================================================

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


        # ----------------------------------------------------
        # Forward + loss
        # ----------------------------------------------------

        with torch.amp.autocast(
            "cuda",
            enabled=use_cuda_amp,
        ):

            outputs = model(
                images
            )

            loss = loss_function(
                outputs,
                labels.long(),
            )


        # ----------------------------------------------------
        # Backward
        # ----------------------------------------------------

        scaler.scale(
            loss
        ).backward()

        scaler.step(
            optimizer
        )

        scaler.update()


        # ----------------------------------------------------
        # Statistics
        # ----------------------------------------------------

        epoch_loss += (
            loss.item()
        )

        step_count += 1


        if (
            step_count % 25 == 0
            or step_count == len(train_loader)
        ):

            print(
                f"Step "
                f"{step_count}/{len(train_loader)} "
                f"Loss={loss.item():.4f}"
            )


    epoch_loss /= max(
        step_count,
        1
    )

    train_losses.append(
        epoch_loss
    )

    print()
    print(
        f"Epoch training loss: "
        f"{epoch_loss:.4f}"
    )


    # ========================================================
    # VALIDATION
    # ========================================================

    if epoch % VAL_EVERY == 0:

        model.eval()

        dice_metric.reset()

        iou_metric.reset()

        print()
        print(
            "Running validation..."
        )


        with torch.no_grad():

            for val_index, val_batch in enumerate(
                val_loader,
                start=1,
            ):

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


                # ------------------------------------------------
                # Sliding-window inference
                # ------------------------------------------------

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


                # ------------------------------------------------
                # Convert logits → class labels
                # ------------------------------------------------

                val_pred = torch.argmax(
                    val_outputs,

                    dim=1,

                    keepdim=True,
                )


                # ------------------------------------------------
                # One-hot conversion
                # ------------------------------------------------

                pred_onehot = (
                    torch.nn.functional.one_hot(
                        val_pred.squeeze(1).long(),
                        num_classes=NUM_CLASSES,
                    )
                    .permute(
                        0,
                        4,
                        1,
                        2,
                        3,
                    )
                    .float()
                )


                label_onehot = (
                    torch.nn.functional.one_hot(
                        val_labels.squeeze(1).long(),
                        num_classes=NUM_CLASSES,
                    )
                    .permute(
                        0,
                        4,
                        1,
                        2,
                        3,
                    )
                    .float()
                )


                dice_metric(
                    pred_onehot,
                    label_onehot,
                )

                iou_metric(
                    pred_onehot,
                    label_onehot,
                )


                if (
                    val_index % 10 == 0
                    or val_index == len(val_loader)
                ):

                    print(
                        f"Validation "
                        f"{val_index}/{len(val_loader)}"
                    )


        # ====================================================
        # AGGREGATE METRICS
        # ====================================================

        val_dice = float(
            dice_metric
            .aggregate()
            .item()
        )

        val_iou = float(
            iou_metric
            .aggregate()
            .item()
        )


        val_dice_scores.append(
            val_dice
        )

        val_iou_scores.append(
            val_iou
        )


        print()
        print(
            f"Validation Dice: "
            f"{val_dice:.4f}"
        )

        print(
            f"Validation IoU : "
            f"{val_iou:.4f}"
        )


        # ====================================================
        # SAVE BEST MODEL
        # ====================================================

        if val_dice > best_val_dice:

            best_val_dice = val_dice

            best_val_iou = val_iou

            best_epoch = epoch


            checkpoint = {

                "epoch": epoch,

                "model_state_dict":
                    model.state_dict(),

                "optimizer_state_dict":
                    optimizer.state_dict(),

                "val_dice":
                    val_dice,

                "val_iou":
                    val_iou,

                "patch_size":
                    PATCH_SIZE,

                "feature_size":
                    FEATURE_SIZE,

                "num_classes":
                    NUM_CLASSES,

                "in_channels":
                    IN_CHANNELS,

                "learning_rate":
                    LEARNING_RATE,

                "seed":
                    SEED,
            }


            checkpoint_path = (
                MODEL_ROOT
                / "swinunetr_best.pth"
            )


            torch.save(
                checkpoint,
                checkpoint_path,
            )


            print(
                "Best model saved:"
            )

            print(
                checkpoint_path
            )


        # ----------------------------------------------------
        # Clear temporary GPU cache
        # ----------------------------------------------------

        if torch.cuda.is_available():

            torch.cuda.empty_cache()


# ============================================================
# SAVE TRAINING HISTORY
# ============================================================

history_path = (
    RESULT_ROOT
    / "swinunetr_training_history.csv"
)

history = pd.DataFrame({

    "epoch":
        list(
            range(
                1,
                NUM_EPOCHS + 1
            )
        ),

    "train_loss":
        train_losses,

    "val_dice":
        val_dice_scores,

    "val_iou":
        val_iou_scores,
})


history.to_csv(
    history_path,
    index=False,
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print()
print("=" * 80)
print("SWIN UNETR TRAINING COMPLETE")
print("=" * 80)

print(
    f"Best validation Dice: "
    f"{best_val_dice:.4f}"
)

print(
    f"Best validation IoU: "
    f"{best_val_iou:.4f}"
)

print(
    f"Best epoch: "
    f"{best_epoch}"
)

print(
    "Checkpoint:"
)

print(
    MODEL_ROOT
    / "swinunetr_best.pth"
)

print(
    "History:"
)

print(
    history_path
)

print()
print("=" * 80)
