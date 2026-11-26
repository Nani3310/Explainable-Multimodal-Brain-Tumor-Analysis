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
from monai.inferers import sliding_window_inference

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

PROJECT_ROOT = (
    Path.home()
    / "Desktop"
    / "Project_Brain_Tumor"
)

INDEX_FILE = (
    PROJECT_ROOT
    / "clinical_processed"
    / "mri_grade_index.csv"
)

SEGMENTATION_CHECKPOINT = (
    PROJECT_ROOT
    / "models"
    / "swinunetr_best.pth"
)

GRADE_CHECKPOINT = (
    PROJECT_ROOT
    / "models"
    / "mri_grade_tumor_roi_attention_best.pth"
)

RESULT_DIR = (
    PROJECT_ROOT
    / "results"
)

RESULT_DIR.mkdir(
    exist_ok=True
)


# =============================================================================
# OUTPUT FILES
# =============================================================================

TEST_BBOX_FILE = (
    RESULT_DIR
    / "mri_grade_29h_test_predicted_tumor_bboxes.csv"
)

TEST_RESULTS_FILE = (
    RESULT_DIR
    / "mri_grade_29h_test_results.csv"
)

TEST_PREDICTIONS_FILE = (
    RESULT_DIR
    / "mri_grade_29h_test_predictions.csv"
)

TEST_CONFUSION_FILE = (
    RESULT_DIR
    / "mri_grade_29h_test_confusion_matrix.csv"
)

TEST_CLASS_METRICS_FILE = (
    RESULT_DIR
    / "mri_grade_29h_test_per_class_metrics.csv"
)


# =============================================================================
# EXACT 29H SETTINGS
# =============================================================================

SEGMENTATION_ROI_SIZE = (
    128,
    128,
    96,
)

SEGMENTATION_OVERLAP = 0.50

SEGMENTATION_SW_BATCH_SIZE = 1


ROI_MARGIN = (
    12,
    12,
    12,
)

MIN_ROI_SIZE = (
    80,
    80,
    64,
)

GRADE_INPUT_SIZE = (
    96,
    96,
    96,
)

NUM_WORKERS = 2

SEED = 42

DROPOUT = 0.35

REBUILD_TEST_BBOX_CACHE = False


DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


# =============================================================================
# REPRODUCIBILITY
# =============================================================================

random.seed(
    SEED
)

np.random.seed(
    SEED
)

torch.manual_seed(
    SEED
)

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
# MRI LOADING
# =============================================================================

def load_nifti(
    path
):

    image = nib.load(
        str(path)
    )

    volume = image.get_fdata(
        dtype=np.float32
    )

    if not np.isfinite(
        volume
    ).all():

        raise ValueError(
            f"NaN/Inf found in {path}"
        )

    return volume


def load_four_modalities(
    row
):

    t1 = load_nifti(
        row["t1_path"]
    )

    t1c = load_nifti(
        row["t1c_path"]
    )

    t2 = load_nifti(
        row["t2_path"]
    )

    flair = load_nifti(
        row["flair_path"]
    )


    shapes = {
        t1.shape,
        t1c.shape,
        t2.shape,
        flair.shape,
    }


    if len(
        shapes
    ) != 1:

        raise RuntimeError(
            f"Shape mismatch for "
            f"{row['subject_id']}: "
            f"{shapes}"
        )


    image = np.stack(
        [
            t1,
            t1c,
            t2,
            flair,
        ],
        axis=0
    )


    return image.astype(
        np.float32
    )


# =============================================================================
# ROI HELPERS
# =============================================================================

def expand_bbox_to_minimum_size(
    start,
    end,
    volume_shape,
    minimum_size,
):

    start = np.asarray(
        start,
        dtype=np.int64
    )

    end = np.asarray(
        end,
        dtype=np.int64
    )

    volume_shape = np.asarray(
        volume_shape,
        dtype=np.int64
    )

    minimum_size = np.asarray(
        minimum_size,
        dtype=np.int64
    )


    for axis in range(
        3
    ):

        current_size = (
            end[axis]
            -
            start[axis]
        )

        target_size = min(
            minimum_size[axis],
            volume_shape[axis]
        )


        if (
            current_size
            >=
            target_size
        ):

            continue


        center = (
            start[axis]
            +
            end[axis]
        ) // 2


        new_start = (
            center
            -
            target_size // 2
        )

        new_end = (
            new_start
            +
            target_size
        )


        if new_start < 0:

            new_end -= (
                new_start
            )

            new_start = 0


        if (
            new_end
            >
            volume_shape[axis]
        ):

            overflow = (
                new_end
                -
                volume_shape[axis]
            )

            new_start -= (
                overflow
            )

            new_end = (
                volume_shape[axis]
            )


        new_start = max(
            0,
            new_start
        )

        new_end = min(
            volume_shape[axis],
            new_end
        )


        start[axis] = (
            new_start
        )

        end[axis] = (
            new_end
        )


    return (
        start,
        end
    )


def get_predicted_tumor_bbox(
    prediction,
    volume_shape,
):

    # Whole Tumor = every non-background
    # prediction: 1 / 2 / 3

    whole_tumor = (
        prediction
        >
        0
    )


    wt_voxels = int(
        whole_tumor.sum()
    )


    tc_voxels = int(
        np.logical_or(
            prediction == 1,
            prediction == 3
        ).sum()
    )


    et_voxels = int(
        (
            prediction
            ==
            3
        ).sum()
    )


    fallback = False


    if wt_voxels == 0:

        fallback = True

        start = np.array(
            [
                0,
                0,
                0,
            ],
            dtype=np.int64
        )

        end = np.asarray(
            volume_shape,
            dtype=np.int64
        )

        return (
            start,
            end,
            wt_voxels,
            tc_voxels,
            et_voxels,
            fallback,
        )


    coordinates = np.argwhere(
        whole_tumor
    )


    start = coordinates.min(
        axis=0
    )

    end = (
        coordinates.max(
            axis=0
        )
        +
        1
    )


    margin = np.asarray(
        ROI_MARGIN,
        dtype=np.int64
    )


    volume_shape_array = np.asarray(
        volume_shape,
        dtype=np.int64
    )


    start = np.maximum(
        start
        -
        margin,
        0
    )


    end = np.minimum(
        end
        +
        margin,
        volume_shape_array
    )


    (
        start,
        end
    ) = expand_bbox_to_minimum_size(

        start=start,

        end=end,

        volume_shape=volume_shape,

        minimum_size=MIN_ROI_SIZE,
    )


    return (
        start,
        end,
        wt_voxels,
        tc_voxels,
        et_voxels,
        fallback,
    )


# =============================================================================
# LOAD INDEX
# =============================================================================

print(
    "=" * 80
)

print(
    "FINAL 29H HELD-OUT MRI-GRADE TEST EVALUATION"
)

print(
    "=" * 80
)


df = pd.read_csv(
    INDEX_FILE
)


df[
    "subject_id"
] = (
    df[
        "subject_id"
    ]
    .astype(str)
)


train_df = df[
    df["split"]
    ==
    "train"
].copy()


val_df = df[
    df["split"]
    ==
    "validation"
].copy()


test_df = df[
    df["split"]
    ==
    "test"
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
# SPLIT SAFETY
# =============================================================================

train_ids = set(
    train_df[
        "subject_id"
    ]
)

val_ids = set(
    val_df[
        "subject_id"
    ]
)

test_ids = set(
    test_df[
        "subject_id"
    ]
)


if train_ids & val_ids:

    raise RuntimeError(
        "Train-validation overlap detected."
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
    "Split overlap check: PASSED"
)


print()

print(
    "Test grade distribution:"
)

print(
    test_df[
        "grade"
    ]
    .value_counts()
    .sort_index()
)


# =============================================================================
# DEVICE
# =============================================================================

print()

print(
    f"Device: {DEVICE}"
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
# GENERATE PREDICTED TEST ROI
#
# No ground-truth segmentation is used.
# =============================================================================

if (
    TEST_BBOX_FILE.exists()
    and
    not REBUILD_TEST_BBOX_CACHE
):

    print()

    print(
        "=" * 80
    )

    print(
        "LOADING EXISTING TEST ROI CACHE"
    )

    print(
        "=" * 80
    )


    test_bbox_df = pd.read_csv(
        TEST_BBOX_FILE
    )


    test_bbox_df[
        "subject_id"
    ] = (
        test_bbox_df[
            "subject_id"
        ]
        .astype(str)
    )


    cached_ids = set(
        test_bbox_df[
            "subject_id"
        ]
    )


    if not test_ids.issubset(
        cached_ids
    ):

        raise RuntimeError(
            "Existing test ROI cache is incomplete. "
            "Set REBUILD_TEST_BBOX_CACHE=True."
        )


else:

    print()

    print(
        "=" * 80
    )

    print(
        "GENERATING PREDICTED TEST TUMOR ROIs"
    )

    print(
        "=" * 80
    )


    segmentation_model = SwinUNETR(

        in_channels=4,

        out_channels=4,

        feature_size=24,

        use_checkpoint=False,
    )


    segmentation_checkpoint = torch.load(

        SEGMENTATION_CHECKPOINT,

        map_location="cpu",

        weights_only=False,
    )


    segmentation_model.load_state_dict(

        segmentation_checkpoint[
            "model_state_dict"
        ]
    )


    segmentation_model = (
        segmentation_model
        .to(
            DEVICE
        )
    )


    segmentation_model.eval()


    print(
        "Segmentation checkpoint epoch:",
        segmentation_checkpoint[
            "epoch"
        ]
    )


    print(
        "Stored validation Dice:",
        segmentation_checkpoint[
            "val_dice"
        ]
    )


    records = []


    with torch.no_grad():

        for count, (_, row) in enumerate(
            test_df.iterrows(),
            start=1
        ):

            subject_id = str(
                row[
                    "subject_id"
                ]
            )


            image_np = load_four_modalities(
                row
            )


            spatial_shape = (
                image_np.shape[
                    1:
                ]
            )


            image_tensor = (
                torch.from_numpy(
                    image_np
                )
                .unsqueeze(
                    0
                )
                .to(
                    DEVICE
                )
            )


            with torch.amp.autocast(

                device_type="cuda",

                enabled=torch.cuda.is_available()
            ):

                logits = sliding_window_inference(

                    inputs=
                        image_tensor,

                    roi_size=
                        SEGMENTATION_ROI_SIZE,

                    sw_batch_size=
                        SEGMENTATION_SW_BATCH_SIZE,

                    predictor=
                        segmentation_model,

                    overlap=
                        SEGMENTATION_OVERLAP,

                    mode="gaussian",
                )


            prediction = (
                torch.argmax(
                    logits.float(),
                    dim=1
                )[
                    0
                ]
                .cpu()
                .numpy()
                .astype(
                    np.uint8
                )
            )


            (
                start,
                end,
                wt_voxels,
                tc_voxels,
                et_voxels,
                fallback,
            ) = get_predicted_tumor_bbox(

                prediction=
                    prediction,

                volume_shape=
                    spatial_shape,
            )


            crop_shape = (
                end
                -
                start
            )


            records.append(
                {

                    "subject_id":
                        subject_id,

                    "split":
                        "test",

                    "x0":
                        int(
                            start[0]
                        ),

                    "x1":
                        int(
                            end[0]
                        ),

                    "y0":
                        int(
                            start[1]
                        ),

                    "y1":
                        int(
                            end[1]
                        ),

                    "z0":
                        int(
                            start[2]
                        ),

                    "z1":
                        int(
                            end[2]
                        ),

                    "roi_size_x":
                        int(
                            crop_shape[0]
                        ),

                    "roi_size_y":
                        int(
                            crop_shape[1]
                        ),

                    "roi_size_z":
                        int(
                            crop_shape[2]
                        ),

                    "pred_wt_voxels":
                        wt_voxels,

                    "pred_tc_voxels":
                        tc_voxels,

                    "pred_et_voxels":
                        et_voxels,

                    "fallback_full_volume":
                        int(
                            fallback
                        ),
                }
            )


            if (
                count % 10
                ==
                0
                or
                count
                ==
                len(
                    test_df
                )
            ):

                print(
                    f"Test ROI: "
                    f"{count}/"
                    f"{len(test_df)}"
                )


            del (
                image_tensor,
                logits,
                prediction
            )


    test_bbox_df = pd.DataFrame(
        records
    )


    test_bbox_df.to_csv(

        TEST_BBOX_FILE,

        index=False
    )


    print()

    print(
        "Test ROI cache saved:"
    )

    print(
        TEST_BBOX_FILE
    )


    del segmentation_model


    if torch.cuda.is_available():

        torch.cuda.empty_cache()


# =============================================================================
# TEST ROI SUMMARY
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "TEST PREDICTED ROI SUMMARY"
)

print(
    "=" * 80
)


print(
    "ROI records:",
    len(
        test_bbox_df
    )
)


print(
    "Fallback full-volume cases:",
    int(
        test_bbox_df[
            "fallback_full_volume"
        ].sum()
    )
)


print()

print(
    "Median predicted WT voxels:",
    int(
        test_bbox_df[
            "pred_wt_voxels"
        ].median()
    )
)


print(
    "Median predicted TC voxels:",
    int(
        test_bbox_df[
            "pred_tc_voxels"
        ].median()
    )
)


print(
    "Median predicted ET voxels:",
    int(
        test_bbox_df[
            "pred_et_voxels"
        ].median()
    )
)


# =============================================================================
# MERGE TEST INDEX WITH ROI
# =============================================================================

test_roi_df = test_df.merge(

    test_bbox_df,

    on=[
        "subject_id",
        "split",
    ],

    how="inner",

    validate="one_to_one",
)


if len(
    test_roi_df
) != 75:

    raise RuntimeError(
        f"Expected 75 test patients, "
        f"found {len(test_roi_df)}"
    )


# =============================================================================
# TEST DATASET
# =============================================================================

class TumorROIGradeDataset(
    Dataset
):

    def __init__(
        self,
        dataframe,
    ):

        self.df = (
            dataframe
            .reset_index(
                drop=True
            )
            .copy()
        )


        self.resize = Resize(

            spatial_size=
                GRADE_INPUT_SIZE,

            mode="trilinear",
        )


    def __len__(
        self
    ):

        return len(
            self.df
        )


    def __getitem__(
        self,
        idx,
    ):

        row = self.df.iloc[
            idx
        ]


        image = load_four_modalities(
            row
        )


        x0 = int(
            row["x0"]
        )

        x1 = int(
            row["x1"]
        )

        y0 = int(
            row["y0"]
        )

        y1 = int(
            row["y1"]
        )

        z0 = int(
            row["z0"]
        )

        z1 = int(
            row["z1"]
        )


        image = image[
            :,
            x0:x1,
            y0:y1,
            z0:z1
        ]


        image = torch.from_numpy(
            image
        ).float()


        image = self.resize(
            image
        )


        grade = int(
            row[
                "grade"
            ]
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
                str(
                    row[
                        "subject_id"
                    ]
                ),
        }


test_dataset = TumorROIGradeDataset(
    test_roi_df
)


test_loader = DataLoader(

    test_dataset,

    batch_size=1,

    shuffle=False,

    num_workers=NUM_WORKERS,

    pin_memory=True,
)


# =============================================================================
# ATTENTION POOLING
# =============================================================================

class AttentionPool3D(
    nn.Module
):

    def __init__(
        self,
        channels,
    ):

        super().__init__()


        hidden_channels = max(
            channels // 4,
            16
        )


        self.attention = nn.Sequential(

            nn.Conv3d(
                channels,
                hidden_channels,
                kernel_size=1
            ),

            nn.GELU(),

            nn.Conv3d(
                hidden_channels,
                1,
                kernel_size=1
            ),
        )


        self.norm = nn.LayerNorm(
            channels
        )


    def forward(
        self,
        feature_map,
    ):

        batch_size = (
            feature_map.shape[
                0
            ]
        )

        channels = (
            feature_map.shape[
                1
            ]
        )


        scores = (
            self.attention(
                feature_map
            )
        )


        scores = scores.view(
            batch_size,
            1,
            -1
        )


        weights = torch.softmax(

            scores,

            dim=-1
        )


        features = (
            feature_map.view(
                batch_size,
                channels,
                -1
            )
        )


        pooled = (

            features
            *
            weights

        ).sum(
            dim=-1
        )


        pooled = self.norm(
            pooled
        )


        return (
            pooled,
            weights
        )


# =============================================================================
# EXACT 29H MODEL
# =============================================================================

class TumorROIAttentionSwinClassifier(
    nn.Module
):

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


        self.pool_96 = (
            AttentionPool3D(
                96
            )
        )

        self.pool_192 = (
            AttentionPool3D(
                192
            )
        )

        self.pool_384 = (
            AttentionPool3D(
                384
            )
        )


        self.feature_dim = (
            96
            +
            192
            +
            384
        )


        self.classifier = nn.Sequential(

            nn.Linear(
                self.feature_dim,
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


        feature_96 = (
            hidden_states[
                -3
            ]
        )

        feature_192 = (
            hidden_states[
                -2
            ]
        )

        feature_384 = (
            hidden_states[
                -1
            ]
        )


        pooled_96, _ = (
            self.pool_96(
                feature_96
            )
        )

        pooled_192, _ = (
            self.pool_192(
                feature_192
            )
        )

        pooled_384, _ = (
            self.pool_384(
                feature_384
            )
        )


        fused = torch.cat(

            [
                pooled_96,
                pooled_192,
                pooled_384,
            ],

            dim=1
        )


        logits = (
            self.classifier(
                fused
            )
        )


        return logits


# =============================================================================
# LOAD LOCKED 29H CHECKPOINT
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "LOADING LOCKED 29H CHECKPOINT"
)

print(
    "=" * 80
)


grade_checkpoint = torch.load(

    GRADE_CHECKPOINT,

    map_location="cpu",

    weights_only=False,
)


grade_backbone = SwinUNETR(

    in_channels=4,

    out_channels=4,

    feature_size=24,

    use_checkpoint=False,
)


model = TumorROIAttentionSwinClassifier(

    grade_backbone,

    num_classes=3,

    dropout=DROPOUT,
)


model.load_state_dict(

    grade_checkpoint[
        "model_state_dict"
    ]
)


model = model.to(
    DEVICE
)


model.eval()


print(
    "Locked validation-selected epoch:",
    grade_checkpoint[
        "epoch"
    ]
)


print(
    "Validation Macro-F1:",
    grade_checkpoint[
        "val_macro_f1"
    ]
)


print(
    "Validation Balanced Accuracy:",
    grade_checkpoint[
        "val_balanced_accuracy"
    ]
)


print(
    "Validation G2 Recall:",
    grade_checkpoint[
        "val_grade2_recall"
    ]
)


print(
    "Validation G3 Recall:",
    grade_checkpoint[
        "val_grade3_recall"
    ]
)


print(
    "Validation G4 Recall:",
    grade_checkpoint[
        "val_grade4_recall"
    ]
)


# =============================================================================
# TEST EVALUATION
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "RUNNING FINAL HELD-OUT TEST EVALUATION"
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

            logits = model(
                images
            )


        probabilities = torch.softmax(

            logits.float(),

            dim=1
        )


        predictions = torch.argmax(

            probabilities,

            dim=1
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
            count % 10
            ==
            0
            or
            count
            ==
            len(
                test_loader
            )
        ):

            print(
                f"Test: "
                f"{count}/"
                f"{len(test_loader)}"
            )


# =============================================================================
# ARRAYS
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


if not np.isfinite(
    y_prob
).all():

    raise RuntimeError(
        "NaN/Inf found in test probabilities."
    )


y_prob = (

    y_prob

    /

    np.clip(

        y_prob.sum(
            axis=1,
            keepdims=True
        ),

        1e-12,

        None
    )
)


# =============================================================================
# OVERALL METRICS
# =============================================================================

accuracy = accuracy_score(
    y_true,
    y_pred
)


balanced_accuracy = (
    balanced_accuracy_score(
        y_true,
        y_pred
    )
)


macro_f1 = f1_score(

    y_true,

    y_pred,

    average="macro",

    zero_division=0
)


weighted_f1 = f1_score(

    y_true,

    y_pred,

    average="weighted",

    zero_division=0
)


macro_precision = precision_score(

    y_true,

    y_pred,

    average="macro",

    zero_division=0
)


macro_recall = recall_score(

    y_true,

    y_pred,

    average="macro",

    zero_division=0
)


macro_auc = roc_auc_score(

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


# =============================================================================
# PER-CLASS METRICS
# =============================================================================

recalls = recall_score(

    y_true,

    y_pred,

    labels=[
        0,
        1,
        2
    ],

    average=None,

    zero_division=0
)


precisions = precision_score(

    y_true,

    y_pred,

    labels=[
        0,
        1,
        2
    ],

    average=None,

    zero_division=0
)


class_f1s = f1_score(

    y_true,

    y_pred,

    labels=[
        0,
        1,
        2
    ],

    average=None,

    zero_division=0
)


per_class_rows = []


for class_index, grade in enumerate(
    [
        2,
        3,
        4
    ]
):

    binary_true = (
        y_true
        ==
        class_index
    ).astype(
        int
    )


    class_probability = (
        y_prob[
            :,
            class_index
        ]
    )


    class_roc_auc = roc_auc_score(

        binary_true,

        class_probability
    )


    class_pr_auc = average_precision_score(

        binary_true,

        class_probability
    )


    per_class_rows.append(
        {

            "grade":
                grade,

            "precision":
                precisions[
                    class_index
                ],

            "recall":
                recalls[
                    class_index
                ],

            "f1":
                class_f1s[
                    class_index
                ],

            "roc_auc":
                class_roc_auc,

            "pr_auc":
                class_pr_auc,
        }
    )


per_class_df = pd.DataFrame(
    per_class_rows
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
    ]
)


# =============================================================================
# PRINT RESULTS
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "FINAL 29H HELD-OUT TEST RESULTS"
)

print(
    "=" * 80
)


print(
    f"Accuracy:          "
    f"{accuracy:.4f}"
)


print(
    f"Balanced Accuracy: "
    f"{balanced_accuracy:.4f}"
)


print(
    f"Macro-F1:          "
    f"{macro_f1:.4f}"
)


print(
    f"Weighted-F1:       "
    f"{weighted_f1:.4f}"
)


print(
    f"Macro Precision:   "
    f"{macro_precision:.4f}"
)


print(
    f"Macro Recall:      "
    f"{macro_recall:.4f}"
)


print(
    f"Macro-AUROC:       "
    f"{macro_auc:.4f}"
)


print()

print(
    "Per-grade metrics:"
)


print(
    per_class_df.to_string(
        index=False
    )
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
# SAVE OVERALL RESULTS
# =============================================================================

results_df = pd.DataFrame(
    [
        {

            "model":
                "29H_PredictedTumorROI_MultiScaleSwin_Attention",

            "locked_validation_epoch":
                grade_checkpoint[
                    "epoch"
                ],

            "test_n":
                len(
                    y_true
                ),

            "accuracy":
                accuracy,

            "balanced_accuracy":
                balanced_accuracy,

            "macro_f1":
                macro_f1,

            "weighted_f1":
                weighted_f1,

            "macro_precision":
                macro_precision,

            "macro_recall":
                macro_recall,

            "macro_auc":
                macro_auc,

            "grade2_recall":
                recalls[
                    0
                ],

            "grade3_recall":
                recalls[
                    1
                ],

            "grade4_recall":
                recalls[
                    2
                ],

            "grade2_f1":
                class_f1s[
                    0
                ],

            "grade3_f1":
                class_f1s[
                    1
                ],

            "grade4_f1":
                class_f1s[
                    2
                ],

            "ground_truth_segmentation_used_for_roi":
                False,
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

predictions_df = pd.DataFrame(
    {

        "subject_id":
            subject_ids,

        "true_grade":
            [
                CLASS_TO_GRADE[
                    value
                ]
                for value
                in y_true
            ],

        "predicted_grade":
            [
                CLASS_TO_GRADE[
                    value
                ]
                for value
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


predictions_df.to_csv(

    TEST_PREDICTIONS_FILE,

    index=False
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
# SAVE PER-CLASS METRICS
# =============================================================================

per_class_df.to_csv(

    TEST_CLASS_METRICS_FILE,

    index=False
)


# =============================================================================
# FINAL MESSAGE
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "MRI-GRADE FINAL TEST EVALUATION COMPLETE"
)

print(
    "=" * 80
)


print(
    "29H is now LOCKED."
)


print(
    "Do not tune or retrain this MRI-grade model "
    "using these test results."
)


print()

print(
    "Saved:"
)


print(
    TEST_BBOX_FILE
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

print(
    TEST_CLASS_METRICS_FILE
)


print(
    "=" * 80
)
