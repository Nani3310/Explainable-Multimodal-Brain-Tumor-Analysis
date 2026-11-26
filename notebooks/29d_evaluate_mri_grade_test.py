from pathlib import Path
import random

import nibabel as nib
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from monai.networks.nets import SwinUNETR
from monai.transforms import Resize

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)


# =============================================================================
# CONFIG
# =============================================================================

PROJECT_ROOT = Path.home() / "Desktop" / "Project_Brain_Tumor"

INDEX_FILE = (
    PROJECT_ROOT
    / "clinical_processed"
    / "mri_grade_index.csv"
)

GRADE_CHECKPOINT = (
    PROJECT_ROOT
    / "models"
    / "mri_grade_swin_finetune_best.pth"
)

RESULT_DIR = (
    PROJECT_ROOT
    / "results"
)

RESULT_DIR.mkdir(
    exist_ok=True
)

TEST_RESULTS_FILE = (
    RESULT_DIR
    / "mri_grade_swin_finetune_test_results.csv"
)

TEST_PREDICTIONS_FILE = (
    RESULT_DIR
    / "mri_grade_swin_finetune_test_predictions.csv"
)

TEST_CONFUSION_FILE = (
    RESULT_DIR
    / "mri_grade_swin_finetune_test_confusion_matrix.csv"
)


# =============================================================================
# PARAMETERS
# =============================================================================

TARGET_SHAPE = (
    96,
    96,
    96,
)

BATCH_SIZE = 1

NUM_WORKERS = 2

SEED = 42

DROPOUT = 0.35

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


# =============================================================================
# REPRODUCIBILITY
# =============================================================================

random.seed(SEED)
np.random.seed(SEED)

torch.manual_seed(SEED)

if torch.cuda.is_available():

    torch.cuda.manual_seed_all(
        SEED
    )


# =============================================================================
# LABEL MAPPING
# =============================================================================

GRADE_TO_CLASS = {
    2: 0,
    3: 1,
    4: 2,
}

CLASS_TO_GRADE = {
    0: 2,
    1: 3,
    2: 4,
}


# =============================================================================
# DATASET
# =============================================================================

class MRIGradeDataset(Dataset):

    def __init__(
        self,
        dataframe,
    ):

        self.df = (
            dataframe
            .reset_index(drop=True)
            .copy()
        )

        self.resize = Resize(
            spatial_size=TARGET_SHAPE,
            mode="trilinear",
        )

    def __len__(self):

        return len(
            self.df
        )

    def load_volume(
        self,
        path,
    ):

        img = nib.load(
            path
        )

        volume = img.get_fdata(
            dtype=np.float32
        )

        if not np.isfinite(
            volume
        ).all():

            raise ValueError(
                f"NaN/Inf detected in {path}"
            )

        volume = torch.from_numpy(
            volume
        ).float()

        # [H,W,D] -> [1,H,W,D]
        volume = volume.unsqueeze(
            0
        )

        volume = self.resize(
            volume
        )

        # [1,H,W,D] -> [H,W,D]
        volume = volume.squeeze(
            0
        )

        return volume

    def __getitem__(
        self,
        idx,
    ):

        row = self.df.iloc[
            idx
        ]

        paths = [
            row["t1_path"],
            row["t1c_path"],
            row["t2_path"],
            row["flair_path"],
        ]

        volumes = [
            self.load_volume(
                path
            )
            for path
            in paths
        ]

        # [4,96,96,96]
        image = torch.stack(
            volumes,
            dim=0
        )

        grade = int(
            row["grade"]
        )

        label = (
            GRADE_TO_CLASS[
                grade
            ]
        )

        return {

            "image":
                image,

            "label":
                torch.tensor(
                    label,
                    dtype=torch.long
                ),

            "subject_id":
                row["subject_id"],
        }


# =============================================================================
# MODEL ARCHITECTURE
# =============================================================================

class MultiScaleSwinGradeClassifier(
    nn.Module
):

    def __init__(
        self,
        swin_unetr,
        num_classes=3,
        dropout=0.35,
    ):

        super().__init__()

        # Same encoder used in Notebook 29C
        self.encoder = (
            swin_unetr.swinViT
        )

        self.pool = (
            nn.AdaptiveAvgPool3d(
                1
            )
        )

        # Last 3 feature scales:
        #
        # 96 + 192 + 384 = 672
        #
        self.expected_dim = (
            96
            + 192
            + 384
        )

        self.classifier = (
            nn.Sequential(

                nn.Linear(
                    self.expected_dim,
                    256
                ),

                nn.LayerNorm(
                    256
                ),

                nn.GELU(),

                nn.Dropout(
                    dropout
                ),

                nn.Linear(
                    256,
                    64
                ),

                nn.GELU(),

                nn.Dropout(
                    dropout
                ),

                nn.Linear(
                    64,
                    num_classes
                ),
            )
        )

    def forward(
        self,
        x,
        return_features=False,
    ):

        hidden_states = (
            self.encoder(
                x,
                normalize=True
            )
        )

        # Same three scales used in 29C
        selected = [

            hidden_states[-3],

            hidden_states[-2],

            hidden_states[-1],
        ]

        pooled_features = []

        for feature in selected:

            pooled = self.pool(
                feature
            )

            pooled = (
                torch.flatten(
                    pooled,
                    1
                )
            )

            pooled_features.append(
                pooled
            )

        fused = torch.cat(
            pooled_features,
            dim=1
        )

        if (
            fused.shape[1]
            != self.expected_dim
        ):

            raise RuntimeError(

                f"Expected fused feature dimension "
                f"{self.expected_dim}, "
                f"got {fused.shape[1]}."
            )

        logits = (
            self.classifier(
                fused
            )
        )

        if return_features:

            return (
                logits,
                fused
            )

        return logits


# =============================================================================
# START
# =============================================================================

print(
    "=" * 80
)

print(
    "MRI-ONLY GRADE — HELD-OUT TEST EVALUATION"
)

print(
    "=" * 80
)


# =============================================================================
# LOAD INDEX
# =============================================================================

df = pd.read_csv(
    INDEX_FILE
)

train_df = df[
    df["split"]
    == "train"
].copy()

val_df = df[
    df["split"]
    == "validation"
].copy()

test_df = df[
    df["split"]
    == "test"
].copy()


print(
    f"Train:      {len(train_df)}"
)

print(
    f"Validation: {len(val_df)}"
)

print(
    f"Test:       {len(test_df)}"
)


# =============================================================================
# VERIFY TEST SIZE
# =============================================================================

if len(
    test_df
) != 75:

    raise ValueError(
        f"Expected 75 test subjects, "
        f"found {len(test_df)}"
    )


# =============================================================================
# VERIFY SPLIT OVERLAP
# =============================================================================

train_ids = set(
    train_df[
        "subject_id"
    ].astype(str)
)

val_ids = set(
    val_df[
        "subject_id"
    ].astype(str)
)

test_ids = set(
    test_df[
        "subject_id"
    ].astype(str)
)

if train_ids & test_ids:

    raise RuntimeError(
        "Train-test overlap detected."
    )

if val_ids & test_ids:

    raise RuntimeError(
        "Validation-test overlap detected."
    )

print()

print(
    "Patient overlap check: PASSED"
)


# =============================================================================
# DEVICE
# =============================================================================

print()

print(
    "Device:",
    DEVICE
)

if torch.cuda.is_available():

    print(
        "GPU:",
        torch.cuda.get_device_name(
            0
        )
    )

    print(
        "GPU memory:",
        f"{torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB"
    )


# =============================================================================
# TEST DATASET
# =============================================================================

test_dataset = (
    MRIGradeDataset(
        test_df
    )
)

test_loader = (
    DataLoader(

        test_dataset,

        batch_size=BATCH_SIZE,

        shuffle=False,

        num_workers=NUM_WORKERS,

        pin_memory=True,
    )
)


# =============================================================================
# CREATE BASE SWIN
# =============================================================================

swin_unetr = SwinUNETR(

    in_channels=4,

    out_channels=4,

    feature_size=24,

    use_checkpoint=False,
)


# =============================================================================
# CREATE CLASSIFIER
# =============================================================================

model = (
    MultiScaleSwinGradeClassifier(

        swin_unetr,

        num_classes=3,

        dropout=DROPOUT,
    )
)


# =============================================================================
# LOAD LOCKED GRADE CHECKPOINT
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "LOADING LOCKED MRI-GRADE CHECKPOINT"
)

print(
    "=" * 80
)


if not GRADE_CHECKPOINT.exists():

    raise FileNotFoundError(
        f"Checkpoint not found:\n"
        f"{GRADE_CHECKPOINT}"
    )


checkpoint = torch.load(

    GRADE_CHECKPOINT,

    map_location="cpu",

    weights_only=False,
)


print(
    "Checkpoint epoch:",
    checkpoint[
        "epoch"
    ]
)

print(
    "Stored validation Macro-F1:",
    checkpoint[
        "val_macro_f1"
    ]
)

print(
    "Stored validation Balanced Accuracy:",
    checkpoint[
        "val_balanced_accuracy"
    ]
)

if "val_macro_auc" in checkpoint:

    print(
        "Stored validation Macro-AUROC:",
        checkpoint[
            "val_macro_auc"
        ]
    )


# =============================================================================
# LOAD MODEL WEIGHTS
# =============================================================================

model.load_state_dict(
    checkpoint[
        "model_state_dict"
    ]
)

model = model.to(
    DEVICE
)

model.eval()


# =============================================================================
# VERIFY MODEL OUTPUT
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "MODEL SANITY CHECK"
)

print(
    "=" * 80
)


sample_batch = next(
    iter(
        test_loader
    )
)

sample_image = (
    sample_batch[
        "image"
    ]
    .to(
        DEVICE
    )
)

with torch.no_grad():

    sample_logits = (
        model(
            sample_image
        )
    )


print(
    "Input shape:",
    tuple(
        sample_image.shape
    )
)

print(
    "Output logits shape:",
    tuple(
        sample_logits.shape
    )
)


if tuple(
    sample_logits.shape
) != (
    1,
    3,
):

    raise RuntimeError(
        "Unexpected output shape."
    )


# =============================================================================
# TEST EVALUATION
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "RUNNING HELD-OUT TEST EVALUATION"
)

print(
    "=" * 80
)


y_true = []

y_pred = []

y_prob = []

subject_ids = []


with torch.no_grad():

    for count, batch in enumerate(
        test_loader,
        start=1
    ):

        images = (
            batch[
                "image"
            ]
            .to(
                DEVICE,
                non_blocking=True
            )
        )

        labels = (
            batch[
                "label"
            ]
            .to(
                DEVICE,
                non_blocking=True
            )
        )

        with torch.amp.autocast(

            device_type="cuda",

            enabled=torch.cuda.is_available()
        ):

            logits = (
                model(
                    images
                )
            )


        # Use float32 for stable probabilities
        probabilities = (
            torch.softmax(

                logits.float(),

                dim=1
            )
        )

        predictions = (
            torch.argmax(

                probabilities,

                dim=1
            )
        )


        y_true.extend(

            labels
            .cpu()
            .numpy()
            .tolist()
        )

        y_pred.extend(

            predictions
            .cpu()
            .numpy()
            .tolist()
        )

        y_prob.extend(

            probabilities
            .cpu()
            .numpy()
            .astype(
                np.float64
            )
            .tolist()
        )

        subject_ids.extend(
            batch[
                "subject_id"
            ]
        )


        if (
            count % 10 == 0
            or
            count == len(
                test_loader
            )
        ):

            print(
                f"Evaluated "
                f"{count}/"
                f"{len(test_loader)}"
            )


# =============================================================================
# CONVERT ARRAYS
# =============================================================================

y_true = np.asarray(
    y_true,
    dtype=np.int64
)

y_pred = np.asarray(
    y_pred,
    dtype=np.int64
)

y_prob = np.asarray(
    y_prob,
    dtype=np.float64
)


# =============================================================================
# PROBABILITY CHECK
# =============================================================================

if not np.isfinite(
    y_prob
).all():

    raise RuntimeError(
        "NaN/Inf detected "
        "in test probabilities."
    )


row_sums = (
    y_prob.sum(
        axis=1,
        keepdims=True
    )
)


y_prob = (
    y_prob
    /
    np.clip(
        row_sums,
        1e-12,
        None
    )
)


# =============================================================================
# CALCULATE METRICS
# =============================================================================

accuracy = (
    accuracy_score(
        y_true,
        y_pred
    )
)

balanced_accuracy = (
    balanced_accuracy_score(
        y_true,
        y_pred
    )
)

macro_f1 = (
    f1_score(

        y_true,

        y_pred,

        average="macro",

        zero_division=0
    )
)

weighted_f1 = (
    f1_score(

        y_true,

        y_pred,

        average="weighted",

        zero_division=0
    )
)

macro_precision = (
    precision_score(

        y_true,

        y_pred,

        average="macro",

        zero_division=0
    )
)

macro_recall = (
    recall_score(

        y_true,

        y_pred,

        average="macro",

        zero_division=0
    )
)


# =============================================================================
# AUROC
# =============================================================================

try:

    macro_auc = (
        roc_auc_score(

            y_true,

            y_prob,

            labels=[
                0,
                1,
                2
            ],

            multi_class="ovr",

            average="macro"
        )
    )

except Exception as exc:

    print()

    print(
        "AUROC calculation warning:"
    )

    print(
        repr(
            exc
        )
    )

    macro_auc = np.nan


# =============================================================================
# PRINT TEST RESULTS
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "MRI-ONLY GRADE TEST RESULTS"
)

print(
    "=" * 80
)


print(
    f"Accuracy           : "
    f"{accuracy:.4f}"
)

print(
    f"Balanced Accuracy  : "
    f"{balanced_accuracy:.4f}"
)

print(
    f"Macro F1           : "
    f"{macro_f1:.4f}"
)

print(
    f"Weighted F1        : "
    f"{weighted_f1:.4f}"
)

print(
    f"Macro Precision    : "
    f"{macro_precision:.4f}"
)

print(
    f"Macro Recall       : "
    f"{macro_recall:.4f}"
)

print(
    f"Macro AUROC        : "
    f"{macro_auc:.4f}"
)


# =============================================================================
# CONFUSION MATRIX
# =============================================================================

cm = confusion_matrix(

    y_true,

    y_pred,

    labels=[
        0,
        1,
        2
    ],
)


print()

print(
    "Confusion Matrix"
)

print(
    "Rows = true, Columns = predicted"
)

print(
    "Grades = [2, 3, 4]"
)

print(
    cm
)


# =============================================================================
# CLASSIFICATION REPORT
# =============================================================================

print()

print(
    classification_report(

        y_true,

        y_pred,

        labels=[
            0,
            1,
            2
        ],

        target_names=[
            "Grade 2",
            "Grade 3",
            "Grade 4"
        ],

        zero_division=0
    )
)


# =============================================================================
# SAVE CONFUSION MATRIX
# =============================================================================

cm_df = pd.DataFrame(

    cm,

    index=[
        "True_Grade_2",
        "True_Grade_3",
        "True_Grade_4",
    ],

    columns=[
        "Pred_Grade_2",
        "Pred_Grade_3",
        "Pred_Grade_4",
    ],
)


cm_df.to_csv(
    TEST_CONFUSION_FILE
)


# =============================================================================
# SAVE SUMMARY RESULTS
# =============================================================================

results_df = pd.DataFrame(
    [
        {

            "model":
                "MultiScaleSwinPartialFineTune",

            "selected_epoch":
                checkpoint[
                    "epoch"
                ],

            "validation_macro_f1":
                checkpoint[
                    "val_macro_f1"
                ],

            "validation_balanced_accuracy":
                checkpoint[
                    "val_balanced_accuracy"
                ],

            "validation_macro_auc":
                checkpoint.get(
                    "val_macro_auc",
                    np.nan
                ),

            "test_accuracy":
                accuracy,

            "test_balanced_accuracy":
                balanced_accuracy,

            "test_macro_f1":
                macro_f1,

            "test_weighted_f1":
                weighted_f1,

            "test_macro_precision":
                macro_precision,

            "test_macro_recall":
                macro_recall,

            "test_macro_auc":
                macro_auc,

            "test_n":
                len(
                    y_true
                ),

            "test_grade2_n":
                int(
                    np.sum(
                        y_true
                        == 0
                    )
                ),

            "test_grade3_n":
                int(
                    np.sum(
                        y_true
                        == 1
                    )
                ),

            "test_grade4_n":
                int(
                    np.sum(
                        y_true
                        == 2
                    )
                ),
        }
    ]
)


results_df.to_csv(

    TEST_RESULTS_FILE,

    index=False
)


# =============================================================================
# SAVE PATIENT-LEVEL PREDICTIONS
# =============================================================================

prediction_df = pd.DataFrame(
    {

        "subject_id":
            subject_ids,

        "true_grade":
            [
                CLASS_TO_GRADE[
                    x
                ]
                for x
                in y_true
            ],

        "predicted_grade":
            [
                CLASS_TO_GRADE[
                    x
                ]
                for x
                in y_pred
            ],

        "prob_grade_2":
            y_prob[
                :,
                0
            ],

        "prob_grade_3":
            y_prob[
                :,
                1
            ],

        "prob_grade_4":
            y_prob[
                :,
                2
            ],

        "correct":
            (
                y_true
                ==
                y_pred
            ).astype(
                int
            ),
    }
)


prediction_df.to_csv(

    TEST_PREDICTIONS_FILE,

    index=False
)


# =============================================================================
# PER-CLASS RECALL SUMMARY
# =============================================================================

grade2_mask = (
    y_true
    == 0
)

grade3_mask = (
    y_true
    == 1
)

grade4_mask = (
    y_true
    == 2
)


grade2_recall = (
    np.mean(
        y_pred[
            grade2_mask
        ]
        == 0
    )
)

grade3_recall = (
    np.mean(
        y_pred[
            grade3_mask
        ]
        == 1
    )
)

grade4_recall = (
    np.mean(
        y_pred[
            grade4_mask
        ]
        == 2
    )
)


print()

print(
    "=" * 80
)

print(
    "PER-GRADE RECALL"
)

print(
    "=" * 80
)


print(
    f"Grade 2 Recall: "
    f"{grade2_recall:.4f}"
)

print(
    f"Grade 3 Recall: "
    f"{grade3_recall:.4f}"
)

print(
    f"Grade 4 Recall: "
    f"{grade4_recall:.4f}"
)


# =============================================================================
# FINAL
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "MRI-ONLY GRADE BASELINE COMPLETE"
)

print(
    "=" * 80
)


print(
    f"Selected checkpoint epoch: "
    f"{checkpoint['epoch']}"
)

print()

print(
    f"Validation Macro-F1: "
    f"{checkpoint['val_macro_f1']:.4f}"
)

print(
    f"Validation Balanced Accuracy: "
    f"{checkpoint['val_balanced_accuracy']:.4f}"
)

print()

print(
    "FINAL HELD-OUT TEST RESULTS"
)

print()

print(
    f"Test Accuracy: "
    f"{accuracy:.4f}"
)

print(
    f"Test Balanced Accuracy: "
    f"{balanced_accuracy:.4f}"
)

print(
    f"Test Macro-F1: "
    f"{macro_f1:.4f}"
)

print(
    f"Test Weighted-F1: "
    f"{weighted_f1:.4f}"
)

print(
    f"Test Macro-AUROC: "
    f"{macro_auc:.4f}"
)

print()

print(
    "Saved files:"
)

print(
    TEST_RESULTS_FILE
)

print(
    TEST_PREDICTIONS_FILE
)

print(
    TEST_CONFUSION_FILE
)

print()

print(
    "=" * 80
)
