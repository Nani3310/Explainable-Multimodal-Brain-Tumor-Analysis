from pathlib import Path

import numpy as np
import pandas as pd
import torch

from monai.data import Dataset, DataLoader
from monai.inferers import sliding_window_inference
from monai.networks.nets import SwinUNETR
from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    Orientationd,
    EnsureTyped,
)
from monai.transforms.transform import MapTransform


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PREPROCESSED_ROOT = PROJECT_ROOT / "preprocessed"
SPLIT_ROOT = PROJECT_ROOT / "splits"
MODEL_ROOT = PROJECT_ROOT / "models"
RESULT_ROOT = PROJECT_ROOT / "results"

TEST_CSV = SPLIT_ROOT / "test.csv"
CHECKPOINT = MODEL_ROOT / "swinunetr_best.pth"

RESULT_ROOT.mkdir(parents=True, exist_ok=True)


# ============================================================
# CONFIG
# ============================================================

PATCH_SIZE = (128, 128, 96)
NUM_CLASSES = 4
IN_CHANNELS = 4
FEATURE_SIZE = 24


# ============================================================
# LABEL REMAPPING
# ============================================================

class RemapSegmentationLabels(MapTransform):

    def __init__(self, keys):
        super().__init__(keys)

    def __call__(self, data):

        d = dict(data)

        for key in self.keys:

            label = d[key]

            if torch.is_tensor(label):
                label = label.clone()
            else:
                label = np.array(label, copy=True)

            label[label == 4] = 3

            d[key] = label

        return d

def remap_labels(label):
    """
    Convert original segmentation labels:

        0 -> 0
        1 -> 1
        2 -> 2
        4 -> 3
    """

    label = label.clone()

    label[label == 4] = 3

    return label


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 80)
print("SWIN UNETR TEST-SET EVALUATION")
print("=" * 80)

print("Device:", device)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))


# ============================================================
# LOAD TEST SPLIT
# ============================================================

test_df = pd.read_csv(TEST_CSV)

print("Test patients:", len(test_df))


# ============================================================
# BUILD DATA LIST
# ============================================================

test_data = []

for _, row in test_df.iterrows():

    patient = str(row["subject_id"])

    patient_dir = PREPROCESSED_ROOT / patient

    required = [
        patient_dir / "T1.nii.gz",
        patient_dir / "T1C.nii.gz",
        patient_dir / "T2.nii.gz",
        patient_dir / "FLAIR.nii.gz",
        patient_dir / "SEG.nii.gz",
    ]

    for path in required:
        if not path.exists():
            raise FileNotFoundError(
                f"Missing file for {patient}: {path}"
            )

    test_data.append({
        "image": [
            str(patient_dir / "T1.nii.gz"),
            str(patient_dir / "T1C.nii.gz"),
            str(patient_dir / "T2.nii.gz"),
            str(patient_dir / "FLAIR.nii.gz"),
        ],
        "label": str(patient_dir / "SEG.nii.gz"),
        "subject_id": patient,
    })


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

print("\nCreating Swin UNETR...")

model = SwinUNETR(
    in_channels=IN_CHANNELS,
    out_channels=NUM_CLASSES,
    feature_size=FEATURE_SIZE,
    use_checkpoint=False,
).to(device)


# ============================================================
# LOAD BEST CHECKPOINT
# ============================================================

if not CHECKPOINT.exists():
    raise FileNotFoundError(
        f"Checkpoint not found: {CHECKPOINT}"
    )

checkpoint = torch.load(
    CHECKPOINT,
    map_location=device,
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

print(
    "Loaded best checkpoint from epoch:",
    checkpoint["epoch"]
)

print(
    "Stored validation Dice:",
    checkpoint["val_dice"]
)


# ============================================================
# METRIC FUNCTIONS
# ============================================================

def dice_score(pred, target):

    pred = pred.astype(bool)
    target = target.astype(bool)

    intersection = np.logical_and(
        pred,
        target
    ).sum()

    denominator = (
        pred.sum() + target.sum()
    )

    if denominator == 0:
        return np.nan

    return (
        2.0 * intersection
        / denominator
    )


def iou_score(pred, target):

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

    return (
        intersection / union
    )


# ============================================================
# EVALUATION
# ============================================================

model.eval()

patient_results = []

print("\nStarting test evaluation...")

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

        labels = remap_labels(
            labels
        )


        print(
            f"[{index}/{len(test_loader)}] "
            f"{patient_id}"
        )


        # ----------------------------------------------------
        # Sliding-window inference
        # ----------------------------------------------------

        outputs = sliding_window_inference(

            inputs=images,

            roi_size=PATCH_SIZE,

            sw_batch_size=1,

            predictor=model,

            overlap=0.5,

            mode="gaussian",
        )


        predictions = torch.argmax(
            outputs,
            dim=1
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
        # REGION DEFINITIONS
        # ----------------------------------------------------

        # Enhancing Tumor
        pred_et = prediction == 3
        true_et = target == 3

        # Tumor Core
        pred_tc = np.isin(
            prediction,
            [1, 3]
        )

        true_tc = np.isin(
            target,
            [1, 3]
        )

        # Whole Tumor
        pred_wt = np.isin(
            prediction,
            [1, 2, 3]
        )

        true_wt = np.isin(
            target,
            [1, 2, 3]
        )


        # ----------------------------------------------------
        # METRICS
        # ----------------------------------------------------

        result = {

            "subject_id": patient_id,

            "dice_et":
                dice_score(
                    pred_et,
                    true_et,
                ),

            "dice_tc":
                dice_score(
                    pred_tc,
                    true_tc,
                ),

            "dice_wt":
                dice_score(
                    pred_wt,
                    true_wt,
                ),

            "iou_et":
                iou_score(
                    pred_et,
                    true_et,
                ),

            "iou_tc":
                iou_score(
                    pred_tc,
                    true_tc,
                ),

            "iou_wt":
                iou_score(
                    pred_wt,
                    true_wt,
                ),
        }

        patient_results.append(
            result
        )


# ============================================================
# SAVE PATIENT RESULTS
# ============================================================

results_df = pd.DataFrame(
    patient_results
)

patient_results_path = (
    RESULT_ROOT
    / "swinunetr_test_patient_results.csv"
)

results_df.to_csv(
    patient_results_path,
    index=False
)


# ============================================================
# SUMMARY
# ============================================================

summary = {

    "Test patients":
        len(results_df),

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


# ============================================================
# PRINT RESULTS
# ============================================================

print()
print("=" * 80)
print("FINAL SWIN UNETR TEST RESULTS")
print("=" * 80)

for key, value in summary.items():

    if isinstance(
        value,
        (float, np.floating)
    ):

        print(
            f"{key}: {value:.4f}"
        )

    else:

        print(
            f"{key}: {value}"
        )


# ============================================================
# SAVE SUMMARY
# ============================================================

summary_df = pd.DataFrame({

    "Metric":
        list(summary.keys()),

    "Value":
        list(summary.values()),
})

summary_path = (
    RESULT_ROOT
    / "swinunetr_test_summary.csv"
)

summary_df.to_csv(
    summary_path,
    index=False
)


print()
print(
    "Patient results:"
)
print(
    patient_results_path
)

print()
print(
    "Summary:"
)
print(
    summary_path
)

print()
print("=" * 80)
print("SWIN UNETR TEST EVALUATION COMPLETE")
print("=" * 80)
