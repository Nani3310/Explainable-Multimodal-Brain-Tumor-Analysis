from pathlib import Path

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
    average_precision_score,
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

CHECKPOINT_FILE = (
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

PROBABILITY_FILE = (
    RESULT_DIR
    / "mri_grade_g3_validation_probability_audit.csv"
)

THRESHOLD_FILE = (
    RESULT_DIR
    / "mri_grade_g3_threshold_search.csv"
)

SUMMARY_FILE = (
    RESULT_DIR
    / "mri_grade_g3_threshold_summary.csv"
)


# =============================================================================
# PARAMETERS
# =============================================================================

TARGET_SHAPE = (
    96,
    96,
    96,
)

NUM_WORKERS = 2

DROPOUT = 0.35

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


# =============================================================================
# LABEL MAP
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

        volume = volume.unsqueeze(
            0
        )

        volume = self.resize(
            volume
        )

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
            for path in paths
        ]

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
# MODEL
# =============================================================================

class MultiScaleSwinGradeClassifier(nn.Module):

    def __init__(
        self,
        swin_unetr,
        num_classes=3,
        dropout=0.35,
    ):

        super().__init__()

        self.encoder = (
            swin_unetr.swinViT
        )

        self.pool = (
            nn.AdaptiveAvgPool3d(
                1
            )
        )

        self.expected_dim = (
            96
            + 192
            + 384
        )

        self.classifier = nn.Sequential(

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

    def forward(
        self,
        x,
    ):

        hidden_states = (
            self.encoder(
                x,
                normalize=True
            )
        )

        selected = [

            hidden_states[-3],

            hidden_states[-2],

            hidden_states[-1],
        ]

        pooled_features = []

        for feature in selected:

            pooled = (
                self.pool(
                    feature
                )
            )

            pooled = torch.flatten(
                pooled,
                1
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
                f"Expected {self.expected_dim} features, "
                f"got {fused.shape[1]}"
            )

        return self.classifier(
            fused
        )


# =============================================================================
# LOAD VALIDATION DATA ONLY
# =============================================================================

print(
    "=" * 80
)

print(
    "MRI GRADE — GRADE 3 VALIDATION PROBABILITY AUDIT"
)

print(
    "=" * 80
)


df = pd.read_csv(
    INDEX_FILE
)

val_df = df[
    df["split"]
    == "validation"
].copy()


print(
    f"Validation patients: "
    f"{len(val_df)}"
)

print()

print(
    "Validation distribution:"
)

print(
    val_df[
        "grade"
    ].value_counts().sort_index()
)


# =============================================================================
# IMPORTANT SAFETY CHECK
# =============================================================================

if len(
    val_df
) != 74:

    raise RuntimeError(
        f"Expected 74 validation cases, "
        f"found {len(val_df)}"
    )


# =============================================================================
# LOADER
# =============================================================================

val_dataset = (
    MRIGradeDataset(
        val_df
    )
)

val_loader = (
    DataLoader(

        val_dataset,

        batch_size=1,

        shuffle=False,

        num_workers=NUM_WORKERS,

        pin_memory=True,
    )
)


# =============================================================================
# CREATE MODEL
# =============================================================================

swin_unetr = SwinUNETR(

    in_channels=4,

    out_channels=4,

    feature_size=24,

    use_checkpoint=False,
)

model = (
    MultiScaleSwinGradeClassifier(

        swin_unetr,

        num_classes=3,

        dropout=DROPOUT,
    )
)


# =============================================================================
# LOAD CHECKPOINT
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "LOADING 29C CHECKPOINT"
)

print(
    "=" * 80
)


checkpoint = torch.load(

    CHECKPOINT_FILE,

    map_location="cpu",

    weights_only=False,
)


model.load_state_dict(
    checkpoint[
        "model_state_dict"
    ]
)

model = model.to(
    DEVICE
)

model.eval()


print(
    "Checkpoint epoch:",
    checkpoint[
        "epoch"
    ]
)

print(
    "Validation Macro-F1 stored:",
    checkpoint[
        "val_macro_f1"
    ]
)

print(
    "Validation Balanced Accuracy stored:",
    checkpoint[
        "val_balanced_accuracy"
    ]
)


# =============================================================================
# GET VALIDATION PROBABILITIES
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "GENERATING VALIDATION PROBABILITIES"
)

print(
    "=" * 80
)


subject_ids = []

y_true = []

y_prob = []


with torch.no_grad():

    for count, batch in enumerate(
        val_loader,
        start=1
    ):

        image = (
            batch[
                "image"
            ]
            .to(
                DEVICE,
                non_blocking=True
            )
        )

        label = (
            batch[
                "label"
            ]
        )

        with torch.amp.autocast(

            device_type="cuda",

            enabled=torch.cuda.is_available()
        ):

            logits = (
                model(
                    image
                )
            )


        probabilities = torch.softmax(

            logits.float(),

            dim=1
        )


        y_true.extend(

            label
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
                val_loader
            )
        ):

            print(
                f"Processed "
                f"{count}/"
                f"{len(val_loader)}"
            )


y_true = np.asarray(
    y_true,
    dtype=np.int64
)

y_prob = np.asarray(
    y_prob,
    dtype=np.float64
)


# =============================================================================
# NORMALIZE PROBABILITIES
# =============================================================================

row_sum = y_prob.sum(
    axis=1,
    keepdims=True
)

y_prob = (
    y_prob
    /
    np.clip(
        row_sum,
        1e-12,
        None
    )
)


# =============================================================================
# ORIGINAL ARGMAX
# =============================================================================

original_pred = np.argmax(
    y_prob,
    axis=1
)


original_accuracy = (
    accuracy_score(
        y_true,
        original_pred
    )
)

original_balacc = (
    balanced_accuracy_score(
        y_true,
        original_pred
    )
)

original_macro_f1 = (
    f1_score(

        y_true,

        original_pred,

        average="macro",

        zero_division=0
    )
)


print()

print(
    "=" * 80
)

print(
    "ORIGINAL ARGMAX PERFORMANCE"
)

print(
    "=" * 80
)


print(
    f"Accuracy:          "
    f"{original_accuracy:.4f}"
)

print(
    f"Balanced Accuracy: "
    f"{original_balacc:.4f}"
)

print(
    f"Macro-F1:          "
    f"{original_macro_f1:.4f}"
)


print()

print(
    confusion_matrix(

        y_true,

        original_pred,

        labels=[
            0,
            1,
            2
        ]
    )
)


# =============================================================================
# PER-CLASS ROC AUC + PR AUC
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "PER-CLASS PROBABILITY QUALITY"
)

print(
    "=" * 80
)


class_stats = {}


for class_id in [
    0,
    1,
    2
]:

    binary_true = (
        y_true
        == class_id
    ).astype(
        np.int64
    )

    class_probability = (
        y_prob[
            :,
            class_id
        ]
    )

    auc = roc_auc_score(

        binary_true,

        class_probability
    )

    ap = average_precision_score(

        binary_true,

        class_probability
    )

    positive_mean = np.mean(

        class_probability[
            binary_true
            == 1
        ]
    )

    negative_mean = np.mean(

        class_probability[
            binary_true
            == 0
        ]
    )


    grade = CLASS_TO_GRADE[
        class_id
    ]


    class_stats[
        grade
    ] = {

        "auc":
            auc,

        "average_precision":
            ap,

        "positive_mean_probability":
            positive_mean,

        "negative_mean_probability":
            negative_mean,
    }


    print()

    print(
        f"Grade {grade}"
    )

    print(
        f"  ROC-AUC: "
        f"{auc:.4f}"
    )

    print(
        f"  PR-AUC:  "
        f"{ap:.4f}"
    )

    print(
        f"  Mean probability "
        f"for TRUE Grade {grade}: "
        f"{positive_mean:.4f}"
    )

    print(
        f"  Mean probability "
        f"for NOT Grade {grade}: "
        f"{negative_mean:.4f}"
    )


# =============================================================================
# SPECIAL GRADE-3 ANALYSIS
# =============================================================================

g3_probability = (
    y_prob[
        :,
        1
    ]
)

g3_true_mask = (
    y_true
    == 1
)


print()

print(
    "=" * 80
)

print(
    "GRADE 3 PROBABILITY ANALYSIS"
)

print(
    "=" * 80
)


true_g3_probs = (
    g3_probability[
        g3_true_mask
    ]
)

non_g3_probs = (
    g3_probability[
        ~g3_true_mask
    ]
)


print(
    "True Grade-3 probability values:"
)

print(
    np.round(
        np.sort(
            true_g3_probs
        ),
        4
    )
)


print()

print(
    f"True G3 min probability: "
    f"{true_g3_probs.min():.4f}"
)

print(
    f"True G3 max probability: "
    f"{true_g3_probs.max():.4f}"
)

print(
    f"True G3 mean probability: "
    f"{true_g3_probs.mean():.4f}"
)

print(
    f"True G3 median probability: "
    f"{np.median(true_g3_probs):.4f}"
)


print()

print(
    f"Non-G3 mean G3 probability: "
    f"{non_g3_probs.mean():.4f}"
)

print(
    f"Non-G3 max G3 probability: "
    f"{non_g3_probs.max():.4f}"
)


# =============================================================================
# SAVE PATIENT PROBABILITY AUDIT
# =============================================================================

audit_df = pd.DataFrame({

    "subject_id":
        subject_ids,

    "true_grade":
        [
            CLASS_TO_GRADE[x]
            for x
            in y_true
        ],

    "argmax_predicted_grade":
        [
            CLASS_TO_GRADE[x]
            for x
            in original_pred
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
})


audit_df.to_csv(

    PROBABILITY_FILE,

    index=False
)


# =============================================================================
# GRADE-3 THRESHOLD SEARCH
#
# Decision rule:
#
# if P(G3) >= threshold:
#       predict Grade 3
#
# otherwise:
#       choose between Grade 2 and Grade 4
#
# IMPORTANT:
# This uses VALIDATION data only.
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "GRADE 3 THRESHOLD SEARCH — VALIDATION ONLY"
)

print(
    "=" * 80
)


threshold_results = []


for threshold in np.arange(
    0.01,
    0.951,
    0.01
):

    # First choose between G2 and G4
    pred = np.where(

        y_prob[
            :,
            0
        ]
        >=
        y_prob[
            :,
            2
        ],

        0,

        2,
    )


    # Override with Grade 3 when
    # G3 probability crosses threshold
    g3_override = (
        y_prob[
            :,
            1
        ]
        >= threshold
    )

    pred[
        g3_override
    ] = 1


    accuracy = accuracy_score(
        y_true,
        pred
    )

    balacc = (
        balanced_accuracy_score(
            y_true,
            pred
        )
    )

    macro_f1 = f1_score(

        y_true,

        pred,

        average="macro",

        zero_division=0
    )

    macro_precision = precision_score(

        y_true,

        pred,

        average="macro",

        zero_division=0
    )

    macro_recall = recall_score(

        y_true,

        pred,

        average="macro",

        zero_division=0
    )


    g3_tp = np.sum(

        (y_true == 1)
        &
        (pred == 1)
    )

    g3_fn = np.sum(

        (y_true == 1)
        &
        (pred != 1)
    )

    g3_fp = np.sum(

        (y_true != 1)
        &
        (pred == 1)
    )


    g3_recall = (

        g3_tp
        /
        max(
            g3_tp
            +
            g3_fn,
            1
        )
    )

    g3_precision = (

        g3_tp
        /
        max(
            g3_tp
            +
            g3_fp,
            1
        )
    )


    if (
        g3_precision
        +
        g3_recall
        >
        0
    ):

        g3_f1 = (

            2
            *
            g3_precision
            *
            g3_recall
            /
            (
                g3_precision
                +
                g3_recall
            )
        )

    else:

        g3_f1 = 0.0


    threshold_results.append({

        "g3_threshold":
            threshold,

        "accuracy":
            accuracy,

        "balanced_accuracy":
            balacc,

        "macro_f1":
            macro_f1,

        "macro_precision":
            macro_precision,

        "macro_recall":
            macro_recall,

        "g3_precision":
            g3_precision,

        "g3_recall":
            g3_recall,

        "g3_f1":
            g3_f1,

        "number_predicted_g3":
            int(
                np.sum(
                    pred
                    == 1
                )
            ),
    })


threshold_df = pd.DataFrame(
    threshold_results
)


threshold_df.to_csv(

    THRESHOLD_FILE,

    index=False
)


# =============================================================================
# SELECT BEST THRESHOLD
#
# Primary:
# Macro-F1
#
# Tie:
# Balanced Accuracy
# =============================================================================

threshold_df = (
    threshold_df
    .sort_values(

        by=[
            "macro_f1",
            "balanced_accuracy",
            "g3_f1",
        ],

        ascending=[
            False,
            False,
            False,
        ]
    )
    .reset_index(
        drop=True
    )
)


best = (
    threshold_df.iloc[
        0
    ]
)


best_threshold = float(
    best[
        "g3_threshold"
    ]
)


# =============================================================================
# GENERATE BEST THRESHOLD PREDICTIONS
# =============================================================================

best_pred = np.where(

    y_prob[
        :,
        0
    ]
    >=
    y_prob[
        :,
        2
    ],

    0,

    2,
)


best_pred[
    y_prob[
        :,
        1
    ]
    >=
    best_threshold
] = 1


# =============================================================================
# PRINT BEST RESULT
# =============================================================================

print()

print(
    "Best G3 threshold:",
    f"{best_threshold:.2f}"
)

print()

print(
    "Validation performance with threshold:"
)

print(
    f"Accuracy:          "
    f"{best['accuracy']:.4f}"
)

print(
    f"Balanced Accuracy: "
    f"{best['balanced_accuracy']:.4f}"
)

print(
    f"Macro-F1:          "
    f"{best['macro_f1']:.4f}"
)

print(
    f"G3 Precision:      "
    f"{best['g3_precision']:.4f}"
)

print(
    f"G3 Recall:         "
    f"{best['g3_recall']:.4f}"
)

print(
    f"G3 F1:             "
    f"{best['g3_f1']:.4f}"
)

print(
    f"Predicted G3 cases: "
    f"{int(best['number_predicted_g3'])}"
)


print()

print(
    "Threshold-adjusted Confusion Matrix"
)

print(
    "Rows = true, Columns = predicted"
)

print(
    "Grades = [2, 3, 4]"
)

print(

    confusion_matrix(

        y_true,

        best_pred,

        labels=[
            0,
            1,
            2
        ]
    )
)


print()

print(

    classification_report(

        y_true,

        best_pred,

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
# SAVE SUMMARY
# =============================================================================

summary_df = pd.DataFrame(
    [
        {

            "original_accuracy":
                original_accuracy,

            "original_balanced_accuracy":
                original_balacc,

            "original_macro_f1":
                original_macro_f1,

            "g3_auc":
                class_stats[
                    3
                ][
                    "auc"
                ],

            "g3_pr_auc":
                class_stats[
                    3
                ][
                    "average_precision"
                ],

            "best_g3_threshold":
                best_threshold,

            "threshold_accuracy":
                best[
                    "accuracy"
                ],

            "threshold_balanced_accuracy":
                best[
                    "balanced_accuracy"
                ],

            "threshold_macro_f1":
                best[
                    "macro_f1"
                ],

            "threshold_g3_precision":
                best[
                    "g3_precision"
                ],

            "threshold_g3_recall":
                best[
                    "g3_recall"
                ],

            "threshold_g3_f1":
                best[
                    "g3_f1"
                ],
        }
    ]
)


summary_df.to_csv(

    SUMMARY_FILE,

    index=False
)


# =============================================================================
# FINAL
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "G3 VALIDATION AUDIT COMPLETE"
)

print(
    "=" * 80
)

print()

print(
    "IMPORTANT:"
)

print(
    "NO HELD-OUT TEST DATA WAS USED."
)

print()

print(
    "Saved:"
)

print(
    PROBABILITY_FILE
)

print(
    THRESHOLD_FILE
)

print(
    SUMMARY_FILE
)

print(
    "=" * 80
)
