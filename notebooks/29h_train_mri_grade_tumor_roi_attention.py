from pathlib import Path
import random
import time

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

MODEL_DIR = (
    PROJECT_ROOT
    / "models"
)

RESULT_DIR = (
    PROJECT_ROOT
    / "results"
)

MODEL_DIR.mkdir(
    exist_ok=True
)

RESULT_DIR.mkdir(
    exist_ok=True
)


# =============================================================================
# OUTPUT FILES
# =============================================================================

BBOX_CACHE_FILE = (
    RESULT_DIR
    / "mri_grade_predicted_tumor_roi_bboxes.csv"
)

BEST_MODEL_FILE = (
    MODEL_DIR
    / "mri_grade_tumor_roi_attention_best.pth"
)

HISTORY_FILE = (
    RESULT_DIR
    / "mri_grade_tumor_roi_attention_history.csv"
)

VAL_RESULTS_FILE = (
    RESULT_DIR
    / "mri_grade_tumor_roi_attention_validation.csv"
)

VAL_PREDICTIONS_FILE = (
    RESULT_DIR
    / "mri_grade_tumor_roi_attention_validation_predictions.csv"
)

VAL_CONFUSION_FILE = (
    RESULT_DIR
    / "mri_grade_tumor_roi_attention_validation_confusion_matrix.csv"
)


# =============================================================================
# PARAMETERS
# =============================================================================

# -------------------------------------------------------------------------
# Segmentation inference
# -------------------------------------------------------------------------

SEGMENTATION_ROI_SIZE = (
    128,
    128,
    96,
)

SEGMENTATION_OVERLAP = 0.50

SEGMENTATION_SW_BATCH_SIZE = 1


# -------------------------------------------------------------------------
# Predicted tumor crop
# -------------------------------------------------------------------------

#
# Margin is added around the predicted Whole Tumor.
#
ROI_MARGIN = (
    12,
    12,
    12,
)

#
# Prevent very tiny tumor crops.
#
MIN_ROI_SIZE = (
    80,
    80,
    64,
)


# -------------------------------------------------------------------------
# Grade classifier input size
# -------------------------------------------------------------------------

GRADE_INPUT_SIZE = (
    96,
    96,
    96,
)


# -------------------------------------------------------------------------
# Training
# -------------------------------------------------------------------------

BATCH_SIZE = 1

#
# IMPORTANT:
#
# Keep 1 for the first smoke test.
#
# After it succeeds:
#
# EPOCHS = 30
#
EPOCHS = 30

NUM_WORKERS = 2

SEED = 42

DROPOUT = 0.35

WEIGHT_DECAY = 1e-4


# -------------------------------------------------------------------------
# Differential learning rates
# -------------------------------------------------------------------------

LAYERS3_LR = 1e-5

LAYERS4_LR = 2e-5

HEAD_LR = 5e-4


# -------------------------------------------------------------------------
# ROI cache
#
# Once predicted tumor boxes have been created,
# subsequent runs reuse them.
#
# Set True only if you intentionally want to regenerate them.
# -------------------------------------------------------------------------

REBUILD_BBOX_CACHE = False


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
# WORKER SEEDING
# =============================================================================

def seed_worker(
    worker_id
):

    worker_seed = (
        SEED
        +
        worker_id
    )

    np.random.seed(
        worker_seed
    )

    random.seed(
        worker_seed
    )


loader_generator = (
    torch.Generator()
)

loader_generator.manual_seed(
    SEED
)


# =============================================================================
# BASIC MRI LOADING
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
            f"NaN/Inf detected in {path}"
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
            f"Modality shape mismatch "
            f"for {row['subject_id']}: "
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
# BBOX HELPERS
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

            new_end = (
                new_end
                -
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

            new_start = (
                new_start
                -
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

    #
    # Network class labels:
    #
    # 0 = background
    # 1 = NCR/NET
    # 2 = edema
    # 3 = enhancing tumor
    #
    # Whole Tumor = classes 1,2,3
    #

    whole_tumor = (
        prediction
        >
        0
    )


    tumor_voxels = int(
        whole_tumor.sum()
    )


    et_voxels = int(
        (
            prediction
            ==
            3
        ).sum()
    )


    tc_voxels = int(
        np.logical_or(
            prediction == 1,
            prediction == 3
        ).sum()
    )


    fallback = False


    if tumor_voxels == 0:

        #
        # Rare safety fallback:
        #
        # If segmentation predicts no tumor,
        # use full volume rather than using
        # ground-truth segmentation.
        #

        fallback = True

        start = np.array(
            [
                0,
                0,
                0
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
            tumor_voxels,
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
        tumor_voxels,
        tc_voxels,
        et_voxels,
        fallback,
    )


# =============================================================================
# LOAD DATA INDEX
# =============================================================================

print(
    "=" * 80
)

print(
    "29H — PREDICTED TUMOR ROI + MULTI-SCALE SWIN + ATTENTION POOLING"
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
# SPLIT OVERLAP CHECK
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
# LOAD SEGMENTATION MODEL
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "LOADING SWIN UNETR SEGMENTATION MODEL"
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


# =============================================================================
# PREDICTED ROI GENERATION
#
# IMPORTANT:
#
# Only TRAIN and VALIDATION are processed.
#
# TEST IS NOT TOUCHED.
# =============================================================================

@torch.no_grad()
def generate_predicted_bbox_table(
    dataframe,
    split_name,
):

    records = []


    print()

    print(
        f"Generating predicted tumor ROIs for {split_name}..."
    )


    for index, row in dataframe.iterrows():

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

                inputs=image_tensor,

                roi_size=SEGMENTATION_ROI_SIZE,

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

            prediction=prediction,

            volume_shape=spatial_shape,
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
                    split_name,

                "x0":
                    int(
                        start[
                            0
                        ]
                    ),

                "x1":
                    int(
                        end[
                            0
                        ]
                    ),

                "y0":
                    int(
                        start[
                            1
                        ]
                    ),

                "y1":
                    int(
                        end[
                            1
                        ]
                    ),

                "z0":
                    int(
                        start[
                            2
                        ]
                    ),

                "z1":
                    int(
                        end[
                            2
                        ]
                    ),

                "roi_size_x":
                    int(
                        crop_shape[
                            0
                        ]
                    ),

                "roi_size_y":
                    int(
                        crop_shape[
                            1
                        ]
                    ),

                "roi_size_z":
                    int(
                        crop_shape[
                            2
                        ]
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


        current_number = (
            len(
                records
            )
        )


        if (
            current_number % 10
            ==
            0
            or
            current_number
            ==
            len(
                dataframe
            )
        ):

            print(
                f"{split_name}: "
                f"{current_number}/"
                f"{len(dataframe)}"
            )


        del (
            image_tensor,
            logits,
            prediction
        )


    return pd.DataFrame(
        records
    )


# =============================================================================
# BUILD OR LOAD BBOX CACHE
# =============================================================================

required_ids = (
    train_ids
    |
    val_ids
)


use_existing_cache = False


if (
    BBOX_CACHE_FILE.exists()
    and
    not REBUILD_BBOX_CACHE
):

    bbox_df = pd.read_csv(
        BBOX_CACHE_FILE
    )


    bbox_df[
        "subject_id"
    ] = (
        bbox_df[
            "subject_id"
        ]
        .astype(str)
    )


    cached_ids = set(
        bbox_df[
            "subject_id"
        ]
    )


    if required_ids.issubset(
        cached_ids
    ):

        use_existing_cache = True


if use_existing_cache:

    print()

    print(
        "=" * 80
    )

    print(
        "LOADING EXISTING PREDICTED ROI CACHE"
    )

    print(
        "=" * 80
    )

    print(
        BBOX_CACHE_FILE
    )


else:

    print()

    print(
        "=" * 80
    )

    print(
        "BUILDING PREDICTED TUMOR ROI CACHE"
    )

    print(
        "=" * 80
    )


    train_bbox_df = (
        generate_predicted_bbox_table(

            train_df,

            "train"
        )
    )


    val_bbox_df = (
        generate_predicted_bbox_table(

            val_df,

            "validation"
        )
    )


    bbox_df = pd.concat(

        [
            train_bbox_df,
            val_bbox_df,
        ],

        ignore_index=True
    )


    bbox_df.to_csv(

        BBOX_CACHE_FILE,

        index=False
    )


    print()

    print(
        "ROI cache saved:"
    )

    print(
        BBOX_CACHE_FILE
    )


# =============================================================================
# CACHE SUMMARY
# =============================================================================

bbox_df[
    "subject_id"
] = (
    bbox_df[
        "subject_id"
    ]
    .astype(str)
)


bbox_df = bbox_df[
    bbox_df[
        "subject_id"
    ].isin(
        required_ids
    )
].copy()


print()

print(
    "=" * 80
)

print(
    "PREDICTED ROI SUMMARY"
)

print(
    "=" * 80
)


print(
    "ROI records:",
    len(
        bbox_df
    )
)


print(
    "Fallback full-volume cases:",
    int(
        bbox_df[
            "fallback_full_volume"
        ].sum()
    )
)


print()

print(
    "Median predicted WT voxels:",
    int(
        bbox_df[
            "pred_wt_voxels"
        ].median()
    )
)


print(
    "Median predicted TC voxels:",
    int(
        bbox_df[
            "pred_tc_voxels"
        ].median()
    )
)


print(
    "Median predicted ET voxels:",
    int(
        bbox_df[
            "pred_et_voxels"
        ].median()
    )
)


# =============================================================================
# MERGE ROI INFO WITH INDEX
# =============================================================================

train_roi_df = train_df.merge(

    bbox_df[
        bbox_df[
            "split"
        ]
        ==
        "train"
    ],

    on=[
        "subject_id",
        "split",
    ],

    how="inner",

    validate="one_to_one",
)


val_roi_df = val_df.merge(

    bbox_df[
        bbox_df[
            "split"
        ]
        ==
        "validation"
    ],

    on=[
        "subject_id",
        "split",
    ],

    how="inner",

    validate="one_to_one",
)


if len(
    train_roi_df
) != 346:

    raise RuntimeError(
        f"Expected 346 training ROI records, "
        f"found {len(train_roi_df)}"
    )


if len(
    val_roi_df
) != 74:

    raise RuntimeError(
        f"Expected 74 validation ROI records, "
        f"found {len(val_roi_df)}"
    )


# =============================================================================
# FREE SEGMENTATION MODEL MEMORY
#
# We will create a new Swin model for grade classification.
# =============================================================================

del segmentation_model

if torch.cuda.is_available():

    torch.cuda.empty_cache()


# =============================================================================
# ROI DATASET
# =============================================================================

class TumorROIGradeDataset(
    Dataset
):

    def __init__(
        self,
        dataframe,
        augment=False,
    ):

        self.df = (
            dataframe
            .reset_index(
                drop=True
            )
            .copy()
        )

        self.augment = augment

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
            row[
                "x0"
            ]
        )

        x1 = int(
            row[
                "x1"
            ]
        )

        y0 = int(
            row[
                "y0"
            ]
        )

        y1 = int(
            row[
                "y1"
            ]
        )

        z0 = int(
            row[
                "z0"
            ]
        )

        z1 = int(
            row[
                "z1"
            ]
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


        # ---------------------------------------------------------------------
        # TRAIN AUGMENTATION
        # ---------------------------------------------------------------------

        if self.augment:

            if random.random() < 0.5:

                image = torch.flip(
                    image,
                    dims=[
                        1
                    ]
                )


            if random.random() < 0.5:

                image = torch.flip(
                    image,
                    dims=[
                        2
                    ]
                )


            if random.random() < 0.5:

                image = torch.flip(
                    image,
                    dims=[
                        3
                    ]
                )


            #
            # Mild per-modality intensity scaling.
            #
            # Background remains zero because this
            # is multiplicative augmentation.
            #

            if random.random() < 0.30:

                scaling = torch.empty(
                    (
                        4,
                        1,
                        1,
                        1
                    ),
                    dtype=image.dtype
                ).uniform_(
                    0.90,
                    1.10
                )

                image = (
                    image
                    *
                    scaling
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


# =============================================================================
# DATASETS / LOADERS
# =============================================================================

train_dataset = TumorROIGradeDataset(

    train_roi_df,

    augment=True
)


val_dataset = TumorROIGradeDataset(

    val_roi_df,

    augment=False
)


train_loader = DataLoader(

    train_dataset,

    batch_size=BATCH_SIZE,

    shuffle=True,

    num_workers=NUM_WORKERS,

    pin_memory=True,

    worker_init_fn=
        seed_worker,

    generator=
        loader_generator,
)


val_loader = DataLoader(

    val_dataset,

    batch_size=1,

    shuffle=False,

    num_workers=NUM_WORKERS,

    pin_memory=True,
)


# =============================================================================
# MODERATE CLASS WEIGHTS
#
# Use inverse-square-root weighting.
#
# No oversampling.
# No focal loss.
#
# This avoids the severe over-correction observed
# in 29F / 29F2.
# =============================================================================

train_labels = (
    train_roi_df[
        "grade"
    ]
    .map(
        GRADE_TO_CLASS
    )
    .to_numpy(
        dtype=np.int64
    )
)


class_counts = np.bincount(

    train_labels,

    minlength=3
)


sqrt_inverse_weights = (

    1.0
    /
    np.sqrt(
        class_counts.astype(
            np.float64
        )
    )
)


class_weights = (

    sqrt_inverse_weights
    /
    sqrt_inverse_weights.mean()
)


class_weights_tensor = torch.tensor(

    class_weights,

    dtype=torch.float32,

    device=DEVICE
)


print()

print(
    "=" * 80
)

print(
    "TRAINING CLASS DISTRIBUTION"
)

print(
    "=" * 80
)


print(
    f"Grade 2: {class_counts[0]}"
)

print(
    f"Grade 3: {class_counts[1]}"
)

print(
    f"Grade 4: {class_counts[2]}"
)


print()

print(
    "Moderate sqrt-inverse CE weights:"
)


print(
    f"Grade 2: "
    f"{class_weights[0]:.4f}"
)


print(
    f"Grade 3: "
    f"{class_weights[1]:.4f}"
)


print(
    f"Grade 4: "
    f"{class_weights[2]:.4f}"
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

        #
        # feature_map:
        #
        # [B,C,H,W,D]
        #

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


        #
        # [B,1,H,W,D]
        # ->
        # [B,1,N]
        #

        scores = scores.view(
            batch_size,
            1,
            -1
        )


        weights = torch.softmax(

            scores,

            dim=-1
        )


        #
        # [B,C,H,W,D]
        # ->
        # [B,C,N]
        #

        features = (
            feature_map.view(
                batch_size,
                channels,
                -1
            )
        )


        #
        # Weighted spatial pooling
        #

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
# TUMOR ROI MULTI-SCALE SWIN CLASSIFIER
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


        #
        # Selected feature channels:
        #
        # 96 + 192 + 384
        #

        self.pool_96 = AttentionPool3D(
            96
        )

        self.pool_192 = AttentionPool3D(
            192
        )

        self.pool_384 = AttentionPool3D(
            384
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
        return_feature_shapes=False,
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


        if (
            fused.shape[
                1
            ]
            !=
            self.feature_dim
        ):

            raise RuntimeError(

                f"Expected "
                f"{self.feature_dim} "
                f"features, got "
                f"{fused.shape[1]}"
            )


        logits = (
            self.classifier(
                fused
            )
        )


        if return_feature_shapes:

            return (

                logits,

                [
                    tuple(
                        feature_96.shape
                    ),

                    tuple(
                        feature_192.shape
                    ),

                    tuple(
                        feature_384.shape
                    ),
                ],

                tuple(
                    fused.shape
                ),
            )


        return logits


# =============================================================================
# INITIALIZE FROM SEGMENTATION PRETRAINING
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "INITIALIZING ROI CLASSIFIER FROM SEGMENTATION SWIN"
)

print(
    "=" * 80
)


grade_backbone = SwinUNETR(

    in_channels=4,

    out_channels=4,

    feature_size=24,

    use_checkpoint=False,
)


grade_backbone.load_state_dict(

    segmentation_checkpoint[
        "model_state_dict"
    ]
)


model = TumorROIAttentionSwinClassifier(

    grade_backbone,

    num_classes=3,

    dropout=DROPOUT,
)


# =============================================================================
# FREEZE ENCODER THEN UNFREEZE LAYERS 3 + 4
# =============================================================================

for parameter in (
    model.encoder.parameters()
):

    parameter.requires_grad = False


for parameter in (
    model.encoder.layers3.parameters()
):

    parameter.requires_grad = True


for parameter in (
    model.encoder.layers4.parameters()
):

    parameter.requires_grad = True


# =============================================================================
# PARAMETER GROUPS
# =============================================================================

layers3_parameters = list(

    model.encoder
    .layers3
    .parameters()
)


layers4_parameters = list(

    model.encoder
    .layers4
    .parameters()
)


attention_and_head_parameters = (

    list(
        model.pool_96.parameters()
    )

    +
    list(
        model.pool_192.parameters()
    )

    +
    list(
        model.pool_384.parameters()
    )

    +
    list(
        model.classifier.parameters()
    )
)


total_parameters = sum(

    p.numel()

    for p
    in model.parameters()
)


trainable_parameters = sum(

    p.numel()

    for p
    in model.parameters()

    if p.requires_grad
)


print()

print(
    "Total parameters:",
    f"{total_parameters:,}"
)


print(
    "Trainable parameters:",
    f"{trainable_parameters:,}"
)


print()

print(
    "Encoder layers1/2 frozen: YES"
)

print(
    "Encoder layers3 trainable: YES"
)

print(
    "Encoder layers4 trainable: YES"
)

print(
    "Attention pooling trainable: YES"
)

print(
    "Classifier trainable: YES"
)


model = model.to(
    DEVICE
)


# =============================================================================
# FEATURE SHAPE CHECK
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "ROI FEATURE SHAPE CHECK"
)

print(
    "=" * 80
)


sample_batch = next(
    iter(
        val_loader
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


model.eval()


with torch.no_grad():

    (
        sample_logits,
        feature_shapes,
        fused_shape,
    ) = model(

        sample_image,

        return_feature_shapes=True
    )


print(
    "ROI input shape:",
    tuple(
        sample_image.shape
    )
)


print(
    "Selected feature shapes:"
)


for shape in feature_shapes:

    print(
        " ",
        shape
    )


print(
    "Fused feature shape:",
    fused_shape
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
    3
):

    raise RuntimeError(
        "Unexpected output shape."
    )


# =============================================================================
# LOSS
# =============================================================================

criterion = nn.CrossEntropyLoss(

    weight=
        class_weights_tensor
)


# =============================================================================
# OPTIMIZER
# =============================================================================

optimizer = torch.optim.AdamW(

    [
        {
            "params":
                layers3_parameters,

            "lr":
                LAYERS3_LR,
        },

        {
            "params":
                layers4_parameters,

            "lr":
                LAYERS4_LR,
        },

        {
            "params":
                attention_and_head_parameters,

            "lr":
                HEAD_LR,
        },
    ],

    weight_decay=
        WEIGHT_DECAY,
)


# =============================================================================
# AMP
# =============================================================================

scaler = torch.amp.GradScaler(

    "cuda",

    enabled=torch.cuda.is_available()
)


# =============================================================================
# KEEP FROZEN PARTS IN EVAL MODE
# =============================================================================

def set_frozen_encoder_parts_eval(
    model
):

    if hasattr(
        model.encoder,
        "patch_embed"
    ):

        model.encoder.patch_embed.eval()


    if hasattr(
        model.encoder,
        "layers1"
    ):

        model.encoder.layers1.eval()


    if hasattr(
        model.encoder,
        "layers2"
    ):

        model.encoder.layers2.eval()


# =============================================================================
# EVALUATION
# =============================================================================

@torch.no_grad()
def evaluate(
    model,
    loader,
    criterion,
):

    model.eval()


    total_loss = 0.0


    y_true = []

    y_pred = []

    y_prob = []

    subject_ids = []


    for batch in loader:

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


            loss = criterion(

                logits,

                labels
            )


        probabilities = torch.softmax(

            logits.float(),

            dim=1
        )


        predictions = torch.argmax(

            probabilities,

            dim=1
        )


        total_loss += (
            loss.item()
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
            "NaN/Inf detected in probabilities."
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


    metrics = {

        "loss":
            total_loss
            /
            len(
                loader
            ),

        "accuracy":
            accuracy_score(
                y_true,
                y_pred
            ),

        "balanced_accuracy":
            balanced_accuracy_score(
                y_true,
                y_pred
            ),

        "macro_f1":
            f1_score(

                y_true,

                y_pred,

                average="macro",

                zero_division=0
            ),

        "weighted_f1":
            f1_score(

                y_true,

                y_pred,

                average="weighted",

                zero_division=0
            ),

        "macro_precision":
            precision_score(

                y_true,

                y_pred,

                average="macro",

                zero_division=0
            ),

        "macro_recall":
            recall_score(

                y_true,

                y_pred,

                average="macro",

                zero_division=0
            ),
    }


    try:

        metrics[
            "macro_auc"
        ] = roc_auc_score(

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


    except Exception as exc:

        print(
            "AUROC warning:",
            repr(
                exc
            )
        )


        metrics[
            "macro_auc"
        ] = np.nan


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


    class_f1 = f1_score(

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


    metrics[
        "grade2_recall"
    ] = recalls[
        0
    ]


    metrics[
        "grade3_recall"
    ] = recalls[
        1
    ]


    metrics[
        "grade4_recall"
    ] = recalls[
        2
    ]


    metrics[
        "grade2_f1"
    ] = class_f1[
        0
    ]


    metrics[
        "grade3_f1"
    ] = class_f1[
        1
    ]


    metrics[
        "grade4_f1"
    ] = class_f1[
        2
    ]


    return (

        metrics,

        y_true,

        y_pred,

        y_prob,

        subject_ids,
    )


# =============================================================================
# TRAINING
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "TRAINING TUMOR-ROI ATTENTION CLASSIFIER"
)

print(
    "=" * 80
)


history = []


best_macro_f1 = -1.0

best_balanced_accuracy = -1.0

best_epoch = -1


for epoch in range(
    1,
    EPOCHS + 1
):

    epoch_start = time.time()


    model.train()


    #
    # Keep frozen early encoder blocks
    # in inference mode.
    #

    set_frozen_encoder_parts_eval(
        model
    )


    running_loss = 0.0


    for batch in train_loader:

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


        optimizer.zero_grad(
            set_to_none=True
        )


        with torch.amp.autocast(

            device_type="cuda",

            enabled=torch.cuda.is_available()
        ):

            logits = model(
                images
            )


            loss = criterion(

                logits,

                labels
            )


        scaler.scale(
            loss
        ).backward()


        #
        # Gradient clipping
        #

        scaler.unscale_(
            optimizer
        )


        torch.nn.utils.clip_grad_norm_(

            [
                p
                for p
                in model.parameters()
                if p.requires_grad
            ],

            max_norm=5.0
        )


        scaler.step(
            optimizer
        )


        scaler.update()


        running_loss += (
            loss.item()
        )


    train_loss = (

        running_loss
        /
        len(
            train_loader
        )
    )


    (
        val_metrics,
        _,
        _,
        _,
        _,
    ) = evaluate(

        model,

        val_loader,

        criterion
    )


    epoch_seconds = (

        time.time()
        -
        epoch_start
    )


    history.append(
        {

            "epoch":
                epoch,

            "train_loss":
                train_loss,

            "val_loss":
                val_metrics[
                    "loss"
                ],

            "val_accuracy":
                val_metrics[
                    "accuracy"
                ],

            "val_balanced_accuracy":
                val_metrics[
                    "balanced_accuracy"
                ],

            "val_macro_f1":
                val_metrics[
                    "macro_f1"
                ],

            "val_weighted_f1":
                val_metrics[
                    "weighted_f1"
                ],

            "val_macro_precision":
                val_metrics[
                    "macro_precision"
                ],

            "val_macro_recall":
                val_metrics[
                    "macro_recall"
                ],

            "val_macro_auc":
                val_metrics[
                    "macro_auc"
                ],

            "val_grade2_recall":
                val_metrics[
                    "grade2_recall"
                ],

            "val_grade3_recall":
                val_metrics[
                    "grade3_recall"
                ],

            "val_grade4_recall":
                val_metrics[
                    "grade4_recall"
                ],

            "val_grade2_f1":
                val_metrics[
                    "grade2_f1"
                ],

            "val_grade3_f1":
                val_metrics[
                    "grade3_f1"
                ],

            "val_grade4_f1":
                val_metrics[
                    "grade4_f1"
                ],

            "epoch_seconds":
                epoch_seconds,
        }
    )


    print()

    print(
        f"Epoch {epoch:02d}/{EPOCHS}"
    )


    print(
        f"Train Loss: "
        f"{train_loss:.4f}"
    )


    print(
        f"Val Loss:   "
        f"{val_metrics['loss']:.4f}"
    )


    print(
        f"Val Acc:    "
        f"{val_metrics['accuracy']:.4f}"
    )


    print(
        f"Val BalAcc: "
        f"{val_metrics['balanced_accuracy']:.4f}"
    )


    print(
        f"Val MacroF1:"
        f" {val_metrics['macro_f1']:.4f}"
    )


    print(
        f"Val AUROC:  "
        f"{val_metrics['macro_auc']:.4f}"
    )


    print(
        f"G2 Recall:  "
        f"{val_metrics['grade2_recall']:.4f}"
    )


    print(
        f"G3 Recall:  "
        f"{val_metrics['grade3_recall']:.4f}"
    )


    print(
        f"G4 Recall:  "
        f"{val_metrics['grade4_recall']:.4f}"
    )


    print(
        f"G2 F1:      "
        f"{val_metrics['grade2_f1']:.4f}"
    )


    print(
        f"G3 F1:      "
        f"{val_metrics['grade3_f1']:.4f}"
    )


    print(
        f"G4 F1:      "
        f"{val_metrics['grade4_f1']:.4f}"
    )


    print(
        f"Time:       "
        f"{epoch_seconds:.1f}s"
    )


    # =========================================================================
    # MODEL SELECTION
    #
    # Primary:
    # validation Macro-F1
    #
    # Tie break:
    # validation Balanced Accuracy
    # =========================================================================

    better_model = False


    if (
        val_metrics[
            "macro_f1"
        ]
        >
        best_macro_f1
    ):

        better_model = True


    elif np.isclose(

        val_metrics[
            "macro_f1"
        ],

        best_macro_f1
    ):

        if (
            val_metrics[
                "balanced_accuracy"
            ]
            >
            best_balanced_accuracy
        ):

            better_model = True


    if better_model:

        best_macro_f1 = (
            val_metrics[
                "macro_f1"
            ]
        )


        best_balanced_accuracy = (
            val_metrics[
                "balanced_accuracy"
            ]
        )


        best_epoch = epoch


        torch.save(
            {

                "epoch":
                    epoch,

                "model_state_dict":
                    model.state_dict(),

                "optimizer_state_dict":
                    optimizer.state_dict(),

                "val_macro_f1":
                    best_macro_f1,

                "val_balanced_accuracy":
                    best_balanced_accuracy,

                "val_macro_auc":
                    val_metrics[
                        "macro_auc"
                    ],

                "val_grade2_recall":
                    val_metrics[
                        "grade2_recall"
                    ],

                "val_grade3_recall":
                    val_metrics[
                        "grade3_recall"
                    ],

                "val_grade4_recall":
                    val_metrics[
                        "grade4_recall"
                    ],

                "val_grade2_f1":
                    val_metrics[
                        "grade2_f1"
                    ],

                "val_grade3_f1":
                    val_metrics[
                        "grade3_f1"
                    ],

                "val_grade4_f1":
                    val_metrics[
                        "grade4_f1"
                    ],

                "grade_input_size":
                    GRADE_INPUT_SIZE,

                "roi_margin":
                    ROI_MARGIN,

                "minimum_roi_size":
                    MIN_ROI_SIZE,

                "class_weights":
                    class_weights.tolist(),

                "layers3_lr":
                    LAYERS3_LR,

                "layers4_lr":
                    LAYERS4_LR,

                "head_lr":
                    HEAD_LR,

                "segmentation_checkpoint":
                    str(
                        SEGMENTATION_CHECKPOINT
                    ),

                "segmentation_checkpoint_epoch":
                    segmentation_checkpoint[
                        "epoch"
                    ],

                "roi_source":
                    "predicted_whole_tumor",

                "ground_truth_segmentation_used":
                    False,

                "pooling":
                    "multi_scale_learned_attention",

                "grade_to_class":
                    GRADE_TO_CLASS,
            },

            BEST_MODEL_FILE
        )


        print(
            "*** NEW BEST MODEL SAVED ***"
        )


    pd.DataFrame(
        history
    ).to_csv(

        HISTORY_FILE,

        index=False
    )


# =============================================================================
# LOAD BEST MODEL
# =============================================================================

best_checkpoint = torch.load(

    BEST_MODEL_FILE,

    map_location=DEVICE,

    weights_only=False
)


model.load_state_dict(

    best_checkpoint[
        "model_state_dict"
    ]
)


# =============================================================================
# FINAL VALIDATION
# =============================================================================

(
    val_metrics,
    val_true,
    val_pred,
    val_prob,
    val_subjects,
) = evaluate(

    model,

    val_loader,

    criterion
)


# =============================================================================
# PRINT FINAL RESULTS
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "BEST 29H VALIDATION MODEL"
)

print(
    "=" * 80
)


print(
    f"Best epoch: "
    f"{best_checkpoint['epoch']}"
)


print()

print(
    f"Validation Accuracy: "
    f"{val_metrics['accuracy']:.4f}"
)


print(
    f"Validation Balanced Accuracy: "
    f"{val_metrics['balanced_accuracy']:.4f}"
)


print(
    f"Validation Macro-F1: "
    f"{val_metrics['macro_f1']:.4f}"
)


print(
    f"Validation Weighted-F1: "
    f"{val_metrics['weighted_f1']:.4f}"
)


print(
    f"Validation Macro-AUROC: "
    f"{val_metrics['macro_auc']:.4f}"
)


print()

print(
    f"Grade 2 Recall: "
    f"{val_metrics['grade2_recall']:.4f}"
)


print(
    f"Grade 3 Recall: "
    f"{val_metrics['grade3_recall']:.4f}"
)


print(
    f"Grade 4 Recall: "
    f"{val_metrics['grade4_recall']:.4f}"
)


print()

print(
    f"Grade 2 F1: "
    f"{val_metrics['grade2_f1']:.4f}"
)


print(
    f"Grade 3 F1: "
    f"{val_metrics['grade3_f1']:.4f}"
)


print(
    f"Grade 4 F1: "
    f"{val_metrics['grade4_f1']:.4f}"
)


# =============================================================================
# CONFUSION MATRIX
# =============================================================================

cm = confusion_matrix(

    val_true,

    val_pred,

    labels=[
        0,
        1,
        2
    ]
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

        val_true,

        val_pred,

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
    VAL_CONFUSION_FILE
)


# =============================================================================
# SAVE VALIDATION SUMMARY
# =============================================================================

summary_df = pd.DataFrame(
    [
        {

            "model":
                "PredictedTumorROI_MultiScaleSwin_Attention",

            "best_epoch":
                best_checkpoint[
                    "epoch"
                ],

            "accuracy":
                val_metrics[
                    "accuracy"
                ],

            "balanced_accuracy":
                val_metrics[
                    "balanced_accuracy"
                ],

            "macro_f1":
                val_metrics[
                    "macro_f1"
                ],

            "weighted_f1":
                val_metrics[
                    "weighted_f1"
                ],

            "macro_precision":
                val_metrics[
                    "macro_precision"
                ],

            "macro_recall":
                val_metrics[
                    "macro_recall"
                ],

            "macro_auc":
                val_metrics[
                    "macro_auc"
                ],

            "grade2_recall":
                val_metrics[
                    "grade2_recall"
                ],

            "grade3_recall":
                val_metrics[
                    "grade3_recall"
                ],

            "grade4_recall":
                val_metrics[
                    "grade4_recall"
                ],

            "grade2_f1":
                val_metrics[
                    "grade2_f1"
                ],

            "grade3_f1":
                val_metrics[
                    "grade3_f1"
                ],

            "grade4_f1":
                val_metrics[
                    "grade4_f1"
                ],

            "roi_source":
                "predicted_WT",

            "ground_truth_segmentation_used":
                False,
        }
    ]
)


summary_df.to_csv(

    VAL_RESULTS_FILE,

    index=False
)


# =============================================================================
# SAVE PATIENT-LEVEL PREDICTIONS
# =============================================================================

prediction_df = pd.DataFrame(
    {

        "subject_id":
            val_subjects,

        "true_grade":
            [
                CLASS_TO_GRADE[
                    x
                ]
                for x
                in val_true
            ],

        "predicted_grade":
            [
                CLASS_TO_GRADE[
                    x
                ]
                for x
                in val_pred
            ],

        "prob_grade_2":
            val_prob[
                :,
                0
            ],

        "prob_grade_3":
            val_prob[
                :,
                1
            ],

        "prob_grade_4":
            val_prob[
                :,
                2
            ],

        "correct":
            (
                val_true
                ==
                val_pred
            ).astype(
                int
            ),
    }
)


prediction_df.to_csv(

    VAL_PREDICTIONS_FILE,

    index=False
)


# =============================================================================
# COMPARE AGAINST 29C
# =============================================================================

BASELINE_29C_MACRO_F1 = (
    0.5294252873563218
)

BASELINE_29C_BAL_ACC = (
    0.6440677966101694
)

BASELINE_29C_G2_RECALL = (
    1.0
)

BASELINE_29C_G3_RECALL = (
    0.0
)

BASELINE_29C_G4_RECALL = (
    55.0
    /
    59.0
)


print()

print(
    "=" * 80
)

print(
    "29H VS 29C"
)

print(
    "=" * 80
)


print(
    f"29C Macro-F1: "
    f"{BASELINE_29C_MACRO_F1:.4f}"
)


print(
    f"29H Macro-F1: "
    f"{val_metrics['macro_f1']:.4f}"
)


print(
    f"Change: "
    f"{val_metrics['macro_f1'] - BASELINE_29C_MACRO_F1:+.4f}"
)


print()


print(
    f"29C Balanced Accuracy: "
    f"{BASELINE_29C_BAL_ACC:.4f}"
)


print(
    f"29H Balanced Accuracy: "
    f"{val_metrics['balanced_accuracy']:.4f}"
)


print(
    f"Change: "
    f"{val_metrics['balanced_accuracy'] - BASELINE_29C_BAL_ACC:+.4f}"
)


print()

print(
    "Recall comparison:"
)


print(
    f"G2: "
    f"29C={BASELINE_29C_G2_RECALL:.4f} "
    f"29H={val_metrics['grade2_recall']:.4f}"
)


print(
    f"G3: "
    f"29C={BASELINE_29C_G3_RECALL:.4f} "
    f"29H={val_metrics['grade3_recall']:.4f}"
)


print(
    f"G4: "
    f"29C={BASELINE_29C_G4_RECALL:.4f} "
    f"29H={val_metrics['grade4_recall']:.4f}"
)


# =============================================================================
# FINAL
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "29H TUMOR-ROI ATTENTION MRI-GRADE RUN COMPLETE"
)

print(
    "=" * 80
)


print(
    f"Best epoch: "
    f"{best_checkpoint['epoch']}"
)


print()

print(
    f"Validation Accuracy: "
    f"{val_metrics['accuracy']:.4f}"
)


print(
    f"Validation Balanced Accuracy: "
    f"{val_metrics['balanced_accuracy']:.4f}"
)


print(
    f"Validation Macro-F1: "
    f"{val_metrics['macro_f1']:.4f}"
)


print(
    f"Validation Macro-AUROC: "
    f"{val_metrics['macro_auc']:.4f}"
)


print()

print(
    f"Grade 2 Recall: "
    f"{val_metrics['grade2_recall']:.4f}"
)


print(
    f"Grade 3 Recall: "
    f"{val_metrics['grade3_recall']:.4f}"
)


print(
    f"Grade 4 Recall: "
    f"{val_metrics['grade4_recall']:.4f}"
)


print()

print(
    "HELD-OUT TEST SET HAS NOT BEEN USED."
)


print()

print(
    "Saved:"
)


print(
    BBOX_CACHE_FILE
)

print(
    BEST_MODEL_FILE
)

print(
    HISTORY_FILE
)

print(
    VAL_RESULTS_FILE
)

print(
    VAL_PREDICTIONS_FILE
)

print(
    VAL_CONFUSION_FILE
)


print(
    "=" * 80
)
