from pathlib import Path

import numpy as np
import pandas as pd
import torch

from monai.data import Dataset, DataLoader
from monai.inferers import sliding_window_inference
from monai.networks.nets import UNet
from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    Orientationd,
    EnsureTyped,
)
from monai.metrics import DiceMetric


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PREPROCESSED_ROOT = PROJECT_ROOT / "preprocessed"
SPLIT_ROOT = PROJECT_ROOT / "splits"
MODEL_ROOT = PROJECT_ROOT / "models"
RESULT_ROOT = PROJECT_ROOT / "results"

TEST_CSV = SPLIT_ROOT / "test.csv"
CHECKPOINT = MODEL_ROOT / "unet_best.pth"

RESULT_ROOT.mkdir(parents=True, exist_ok=True)


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 80)
print("3D U-NET TEST-SET EVALUATION")
print("=" * 80)

print("Device:", device)

if torch.cuda.is_available():
    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )


# ============================================================
# LOAD TEST SPLIT
# ============================================================

test_df = pd.read_csv(TEST_CSV)

print(
    "Test patients:",
    len(test_df)
)


# ============================================================
# BUILD DATA LIST
# ============================================================

test_data = []

for _, row in test_df.iterrows():

    patient = row["subject_id"]

    patient_dir = (
        PREPROCESSED_ROOT / patient
    )

    test_data.append({
        "image": [
            str(patient_dir / "T1.nii.gz"),
            str(patient_dir / "T1C.nii.gz"),
            str(patient_dir / "T2.nii.gz"),
            str(patient_dir / "FLAIR.nii.gz"),
        ],
        "label": str(
            patient_dir / "SEG.nii.gz"
        ),
        "subject_id": patient,
    })


# ============================================================
# LABEL REMAPPING
# ============================================================

def remap_label_tensor(label):
    """
    Original:
        0 = background
        1 = NCR/NET
        2 = edema
        4 = enhancing tumor

    Model:
        0 = background
        1 = NCR/NET
        2 = edema
        3 = enhancing tumor
    """

    label = label.clone()

    label[label == 4] = 3

    return label


# ============================================================
# TRANSFORMS
# ============================================================

test_transforms = Compose([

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

    EnsureTyped(
        keys=["image", "label"],
        dtype=torch.float32,
    ),
])


# ============================================================
# DATASET / DATALOADER
# ============================================================

test_dataset = Dataset(
    data=test_data,
    transform=test_transforms,
)

test_loader = DataLoader(
    test_dataset,
    batch_size=1,
    shuffle=False,
    num_workers=2,
    pin_memory=torch.cuda.is_available(),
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
# LOAD CHECKPOINT
# ============================================================

checkpoint = torch.load(
    CHECKPOINT,
    map_location=device,
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

print(
    "Loaded checkpoint from epoch:",
    checkpoint["epoch"]
)

print(
    "Validation Dice stored in checkpoint:",
    checkpoint["val_dice"]
)


# ============================================================
# METRIC HELPERS
# ============================================================

def dice_binary(pred, target):

    pred = pred.astype(bool)
    target = target.astype(bool)

    intersection = np.logical_and(
        pred,
        target
    ).sum()

    denominator = pred.sum() + target.sum()

    if denominator == 0:
        return np.nan

    return (
        2.0 * intersection / denominator
    )


def iou_binary(pred, target):

    pred = pred.astype(bool)
    target = target.astype(bool)

    intersection = np.logical_and(
        pred,
        target
    ).sum()

    union = np.logical_or(
        pred,
        target
    ).sum()

    if union == 0:
        return np.nan

    return intersection / union


# ============================================================
# EVALUATION
# ============================================================

model.eval()

all_results = []

with torch.no_grad():

    for index, batch in enumerate(
        test_loader,
        start=1
    ):

        patient_id = batch[
            "subject_id"
        ][0]

        images = batch[
            "image"
        ].to(
            device,
            non_blocking=True,
        )

        labels = batch[
            "label"
        ].to(
            device,
            non_blocking=True,
        )

        labels = remap_label_tensor(
            labels
        )

        print(
            f"\n[{index}/{len(test_loader)}] "
            f"{patient_id}"
        )

        # ----------------------------------------------------
        # Sliding-window inference
        # ----------------------------------------------------

        outputs = (
            sliding_window_inference(
                inputs=images,
                roi_size=(128, 128, 96),
                sw_batch_size=1,
                predictor=model,
                overlap=0.5,
                mode="gaussian",
            )
        )

        predictions = torch.argmax(
            outputs,
            dim=1,
        )

        prediction = (
            predictions[0]
            .cpu()
            .numpy()
        )

        target = (
            labels[0, 0]
            .cpu()
            .numpy()
        )

        # ----------------------------------------------------
        # Region definitions
        # ----------------------------------------------------

        # Enhancing Tumor
        pred_et = prediction == 3
        true_et = target == 3

        # Tumor Core = NCR/NET + Enhancing Tumor
        pred_tc = np.isin(
            prediction,
            [1, 3]
        )

        true_tc = np.isin(
            target,
            [1, 3]
        )

        # Whole Tumor = NCR/NET + Edema + Enhancing Tumor
        pred_wt = np.isin(
            prediction,
            [1, 2, 3]
        )

        true_wt = np.isin(
            target,
            [1, 2, 3]
        )

        result = {
            "subject_id": patient_id,

            "dice_et": dice_binary(
                pred_et,
                true_et,
            ),

            "dice_tc": dice_binary(
                pred_tc,
                true_tc,
            ),

            "dice_wt": dice_binary(
                pred_wt,
                true_wt,
            ),

            "iou_et": iou_binary(
                pred_et,
                true_et,
            ),

            "iou_tc": iou_binary(
                pred_tc,
                true_tc,
            ),

            "iou_wt": iou_binary(
                pred_wt,
                true_wt,
            ),
        }

        all_results.append(
            result
        )


# ============================================================
# SAVE PATIENT-LEVEL RESULTS
# ============================================================

results_df = pd.DataFrame(
    all_results
)

patient_results_path = (
    RESULT_ROOT
    / "unet_test_patient_results.csv"
)

results_df.to_csv(
    patient_results_path,
    index=False,
)


# ============================================================
# SUMMARY
# ============================================================

summary = {
    "Test patients": len(results_df),

    "Mean Dice ET":
        results_df["dice_et"].mean(),

    "Mean Dice TC":
        results_df["dice_tc"].mean(),

    "Mean Dice WT":
        results_df["dice_wt"].mean(),

    "Mean IoU ET":
        results_df["iou_et"].mean(),

    "Mean IoU TC":
        results_df["iou_tc"].mean(),

    "Mean IoU WT":
        results_df["iou_wt"].mean(),
}


print()
print("=" * 80)
print("FINAL U-NET TEST RESULTS")
print("=" * 80)

for key, value in summary.items():

    if isinstance(value, (float, np.floating)):

        print(
            f"{key}: {value:.4f}"
        )

    else:

        print(
            f"{key}: {value}"
        )


summary_df = pd.DataFrame(
    {
        "Metric": list(summary.keys()),
        "Value": list(summary.values()),
    }
)

summary_path = (
    RESULT_ROOT
    / "unet_test_summary.csv"
)

summary_df.to_csv(
    summary_path,
    index=False,
)

print()
print(
    "Patient results:",
    patient_results_path
)

print(
    "Summary:",
    summary_path
)
