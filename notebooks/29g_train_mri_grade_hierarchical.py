from pathlib import Path
import random
import time

import nibabel as nib
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import (
    Dataset,
    DataLoader,
    TensorDataset,
)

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

# Locked best 29C model
GRADE_29C_CHECKPOINT = (
    PROJECT_ROOT
    / "models"
    / "mri_grade_swin_finetune_best.pth"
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

BEST_MODEL_FILE = (
    MODEL_DIR
    / "mri_grade_hierarchical_best.pth"
)

HISTORY_FILE = (
    RESULT_DIR
    / "mri_grade_hierarchical_history.csv"
)

VAL_RESULTS_FILE = (
    RESULT_DIR
    / "mri_grade_hierarchical_validation.csv"
)

VAL_PREDICTIONS_FILE = (
    RESULT_DIR
    / "mri_grade_hierarchical_validation_predictions.csv"
)

VAL_CONFUSION_FILE = (
    RESULT_DIR
    / "mri_grade_hierarchical_validation_confusion_matrix.csv"
)

TRAIN_FEATURE_CACHE = (
    RESULT_DIR
    / "mri_grade_29g_train_features.npz"
)

VAL_FEATURE_CACHE = (
    RESULT_DIR
    / "mri_grade_29g_validation_features.npz"
)


# =============================================================================
# SETTINGS
# =============================================================================

TARGET_SHAPE = (
    96,
    96,
    96,
)

MRI_BATCH_SIZE = 1

FEATURE_BATCH_SIZE = 32

NUM_WORKERS = 2

SEED = 42

DROPOUT = 0.30

HEAD_LR = 1e-3

WEIGHT_DECAY = 1e-4

# Heads are tiny and train quickly after feature extraction
EPOCHS = 100

EARLY_STOPPING_PATIENCE = 20

# If True, regenerate MRI features even if cache exists.
REBUILD_FEATURE_CACHE = False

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
# MRI DATASET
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
                f"NaN/Inf found in {path}"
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
            self.load_volume(path)
            for path
            in paths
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
                str(
                    row["subject_id"]
                ),
        }


# =============================================================================
# EXACT 29C ARCHITECTURE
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

    def extract_features(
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

            pooled = self.pool(
                feature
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
                f"Expected 672 features, "
                f"got {fused.shape[1]}"
            )

        return fused

    def forward(
        self,
        x,
    ):

        features = self.extract_features(
            x
        )

        return self.classifier(
            features
        )


# =============================================================================
# STAGE-1 HEAD
#
# Target:
#
# 0 = Grade 4
# 1 = Lower grade (Grade 2 OR Grade 3)
# =============================================================================

class Stage1Head(nn.Module):

    def __init__(
        self,
        input_dim=672,
        dropout=0.30,
    ):

        super().__init__()

        self.net = nn.Sequential(

            nn.Linear(
                input_dim,
                128
            ),

            nn.LayerNorm(
                128
            ),

            nn.GELU(),

            nn.Dropout(
                dropout
            ),

            nn.Linear(
                128,
                32
            ),

            nn.GELU(),

            nn.Dropout(
                dropout
            ),

            nn.Linear(
                32,
                2
            ),
        )

    def forward(
        self,
        x,
    ):

        return self.net(
            x
        )


# =============================================================================
# STAGE-2 HEAD
#
# Used ONLY for true lower-grade training patients.
#
# Target:
#
# 0 = Grade 2
# 1 = Grade 3
# =============================================================================

class Stage2Head(nn.Module):

    def __init__(
        self,
        input_dim=672,
        dropout=0.30,
    ):

        super().__init__()

        self.net = nn.Sequential(

            nn.Linear(
                input_dim,
                128
            ),

            nn.LayerNorm(
                128
            ),

            nn.GELU(),

            nn.Dropout(
                dropout
            ),

            nn.Linear(
                128,
                32
            ),

            nn.GELU(),

            nn.Dropout(
                dropout
            ),

            nn.Linear(
                32,
                2
            ),
        )

    def forward(
        self,
        x,
    ):

        return self.net(
            x
        )


# =============================================================================
# LOAD INDEX
# =============================================================================

print(
    "=" * 80
)

print(
    "29G — HIERARCHICAL MRI-ONLY GRADE CLASSIFICATION"
)

print(
    "=" * 80
)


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
# SPLIT SAFETY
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
# DISTRIBUTIONS
# =============================================================================

print()

print(
    "Training grade distribution:"
)

print(
    train_df[
        "grade"
    ]
    .value_counts()
    .sort_index()
)


print()

print(
    "Validation grade distribution:"
)

print(
    val_df[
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
# CREATE LOCKED 29C FEATURE EXTRACTOR
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "LOADING LOCKED 29C SWIN MODEL"
)

print(
    "=" * 80
)


swin_unetr = SwinUNETR(

    in_channels=4,

    out_channels=4,

    feature_size=24,

    use_checkpoint=False,
)


feature_model = (
    MultiScaleSwinGradeClassifier(

        swin_unetr,

        num_classes=3,

        dropout=0.35,
    )
)


checkpoint_29c = torch.load(

    GRADE_29C_CHECKPOINT,

    map_location="cpu",

    weights_only=False,
)


feature_model.load_state_dict(

    checkpoint_29c[
        "model_state_dict"
    ]
)


print(
    "29C selected epoch:",
    checkpoint_29c[
        "epoch"
    ]
)

print(
    "29C validation Macro-F1:",
    checkpoint_29c[
        "val_macro_f1"
    ]
)

print(
    "29C validation Balanced Accuracy:",
    checkpoint_29c[
        "val_balanced_accuracy"
    ]
)


# =============================================================================
# FREEZE FEATURE EXTRACTOR COMPLETELY
# =============================================================================

for parameter in (
    feature_model.parameters()
):

    parameter.requires_grad = False


feature_model = feature_model.to(
    DEVICE
)

feature_model.eval()


print()

print(
    "29C feature extractor frozen: YES"
)

print(
    "Feature dimension: 672"
)


# =============================================================================
# MRI LOADERS FOR FEATURE EXTRACTION
# =============================================================================

train_mri_dataset = (
    MRIGradeDataset(
        train_df
    )
)

val_mri_dataset = (
    MRIGradeDataset(
        val_df
    )
)


train_mri_loader = (
    DataLoader(

        train_mri_dataset,

        batch_size=MRI_BATCH_SIZE,

        shuffle=False,

        num_workers=NUM_WORKERS,

        pin_memory=True,
    )
)


val_mri_loader = (
    DataLoader(

        val_mri_dataset,

        batch_size=MRI_BATCH_SIZE,

        shuffle=False,

        num_workers=NUM_WORKERS,

        pin_memory=True,
    )
)


# =============================================================================
# FEATURE EXTRACTION FUNCTION
# =============================================================================

@torch.no_grad()
def extract_dataset_features(
    model,
    loader,
    name,
):

    model.eval()

    features = []

    labels = []

    subject_ids = []


    print()

    print(
        f"Extracting {name} MRI features..."
    )


    for count, batch in enumerate(
        loader,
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


        with torch.amp.autocast(

            device_type="cuda",

            enabled=torch.cuda.is_available()
        ):

            batch_features = (
                model.extract_features(
                    images
                )
            )


        features.append(

            batch_features
            .float()
            .cpu()
            .numpy()
        )


        labels.extend(

            batch[
                "label"
            ]
            .numpy()
            .tolist()
        )


        subject_ids.extend(
            batch[
                "subject_id"
            ]
        )


        if (
            count % 25 == 0
            or
            count == len(
                loader
            )
        ):

            print(
                f"{name}: "
                f"{count}/"
                f"{len(loader)}"
            )


    features = np.concatenate(
        features,
        axis=0
    ).astype(
        np.float32
    )


    labels = np.asarray(
        labels,
        dtype=np.int64
    )


    subject_ids = np.asarray(
        subject_ids,
        dtype=str
    )


    print(
        f"{name} feature shape:",
        features.shape
    )


    return (
        features,
        labels,
        subject_ids,
    )


# =============================================================================
# FEATURE CACHE
# =============================================================================

if (
    TRAIN_FEATURE_CACHE.exists()
    and
    VAL_FEATURE_CACHE.exists()
    and
    not REBUILD_FEATURE_CACHE
):

    print()

    print(
        "=" * 80
    )

    print(
        "LOADING EXISTING 29G FEATURE CACHE"
    )

    print(
        "=" * 80
    )


    train_cache = np.load(
        TRAIN_FEATURE_CACHE
    )

    val_cache = np.load(
        VAL_FEATURE_CACHE
    )


    train_features = (
        train_cache[
            "features"
        ]
    )

    train_labels = (
        train_cache[
            "labels"
        ]
    )

    train_subjects = (
        train_cache[
            "subject_ids"
        ]
    )


    val_features = (
        val_cache[
            "features"
        ]
    )

    val_labels = (
        val_cache[
            "labels"
        ]
    )

    val_subjects = (
        val_cache[
            "subject_ids"
        ]
    )


    print(
        "Train feature shape:",
        train_features.shape
    )

    print(
        "Validation feature shape:",
        val_features.shape
    )


else:

    print()

    print(
        "=" * 80
    )

    print(
        "EXTRACTING LOCKED 29C MRI FEATURES"
    )

    print(
        "=" * 80
    )


    (
        train_features,
        train_labels,
        train_subjects,
    ) = extract_dataset_features(

        feature_model,

        train_mri_loader,

        "Train"
    )


    (
        val_features,
        val_labels,
        val_subjects,
    ) = extract_dataset_features(

        feature_model,

        val_mri_loader,

        "Validation"
    )


    np.savez_compressed(

        TRAIN_FEATURE_CACHE,

        features=train_features,

        labels=train_labels,

        subject_ids=train_subjects,
    )


    np.savez_compressed(

        VAL_FEATURE_CACHE,

        features=val_features,

        labels=val_labels,

        subject_ids=val_subjects,
    )


    print()

    print(
        "Feature cache saved."
    )


# =============================================================================
# FEATURE SHAPE SAFETY
# =============================================================================

if (
    train_features.shape[1]
    != 672
):

    raise RuntimeError(
        "Train feature dimension is not 672."
    )


if (
    val_features.shape[1]
    != 672
):

    raise RuntimeError(
        "Validation feature dimension is not 672."
    )


# =============================================================================
# STANDARDIZE FEATURES USING TRAIN ONLY
# =============================================================================

feature_mean = (
    train_features.mean(
        axis=0
    )
)

feature_std = (
    train_features.std(
        axis=0
    )
)


feature_std[
    feature_std < 1e-6
] = 1.0


train_features_scaled = (

    (
        train_features
        -
        feature_mean
    )
    /
    feature_std
).astype(
    np.float32
)


val_features_scaled = (

    (
        val_features
        -
        feature_mean
    )
    /
    feature_std
).astype(
    np.float32
)


print()

print(
    "=" * 80
)

print(
    "FEATURE STANDARDIZATION"
)

print(
    "=" * 80
)

print(
    "Scaler fitted on TRAIN only: YES"
)

print(
    "Feature dimension:",
    train_features_scaled.shape[1]
)


# =============================================================================
# BUILD STAGE-1 TARGETS
#
# Class 0 = Grade 4
# Class 1 = Lower grade (Grade 2/3)
# =============================================================================

train_stage1_y = np.where(

    train_labels == 2,

    0,

    1

).astype(
    np.int64
)


val_stage1_y = np.where(

    val_labels == 2,

    0,

    1

).astype(
    np.int64
)


stage1_counts = np.bincount(

    train_stage1_y,

    minlength=2
)


print()

print(
    "=" * 80
)

print(
    "STAGE 1"
)

print(
    "=" * 80
)

print(
    "0 = Grade 4"
)

print(
    "1 = Lower Grade (G2/G3)"
)

print()

print(
    f"Grade 4 training cases: "
    f"{stage1_counts[0]}"
)

print(
    f"Lower-grade training cases: "
    f"{stage1_counts[1]}"
)


# =============================================================================
# MODERATE STAGE-1 CLASS WEIGHTS
#
# inverse sqrt frequency
# =============================================================================

stage1_weights = (

    1.0
    /
    np.sqrt(
        stage1_counts.astype(
            np.float64
        )
    )
)


stage1_weights = (

    stage1_weights
    /
    stage1_weights.mean()
)


stage1_weights_tensor = torch.tensor(

    stage1_weights,

    dtype=torch.float32,

    device=DEVICE
)


print()

print(
    "Stage-1 CE weights:"
)

print(
    f"G4:    {stage1_weights[0]:.4f}"
)

print(
    f"Lower: {stage1_weights[1]:.4f}"
)


# =============================================================================
# BUILD STAGE-2 DATA
#
# Only G2/G3.
#
# 0 = G2
# 1 = G3
# =============================================================================

train_lower_mask = (
    train_labels != 2
)

val_lower_mask = (
    val_labels != 2
)


train_stage2_x = (
    train_features_scaled[
        train_lower_mask
    ]
)


train_stage2_original_labels = (
    train_labels[
        train_lower_mask
    ]
)


train_stage2_y = np.where(

    train_stage2_original_labels == 0,

    0,

    1

).astype(
    np.int64
)


val_stage2_x = (
    val_features_scaled[
        val_lower_mask
    ]
)


val_stage2_original_labels = (
    val_labels[
        val_lower_mask
    ]
)


val_stage2_y = np.where(

    val_stage2_original_labels == 0,

    0,

    1

).astype(
    np.int64
)


stage2_counts = np.bincount(

    train_stage2_y,

    minlength=2
)


print()

print(
    "=" * 80
)

print(
    "STAGE 2"
)

print(
    "=" * 80
)

print(
    "0 = Grade 2"
)

print(
    "1 = Grade 3"
)

print()

print(
    f"Grade 2 training cases: "
    f"{stage2_counts[0]}"
)

print(
    f"Grade 3 training cases: "
    f"{stage2_counts[1]}"
)

print()

print(
    "Stage-2 class weighting: NONE"
)

print(
    "Reason: G2/G3 split is already close to balanced."
)


# =============================================================================
# CREATE FEATURE DATASETS
# =============================================================================

stage1_train_dataset = TensorDataset(

    torch.from_numpy(
        train_features_scaled
    ),

    torch.from_numpy(
        train_stage1_y
    ),
)


stage2_train_dataset = TensorDataset(

    torch.from_numpy(
        train_stage2_x
    ),

    torch.from_numpy(
        train_stage2_y
    ),
)


stage1_train_loader = DataLoader(

    stage1_train_dataset,

    batch_size=FEATURE_BATCH_SIZE,

    shuffle=True,
)


stage2_train_loader = DataLoader(

    stage2_train_dataset,

    batch_size=FEATURE_BATCH_SIZE,

    shuffle=True,
)


# =============================================================================
# CREATE HEADS
# =============================================================================

stage1_head = Stage1Head(

    input_dim=672,

    dropout=DROPOUT,

).to(
    DEVICE
)


stage2_head = Stage2Head(

    input_dim=672,

    dropout=DROPOUT,

).to(
    DEVICE
)


# =============================================================================
# LOSSES
# =============================================================================

stage1_criterion = (
    nn.CrossEntropyLoss(
        weight=
            stage1_weights_tensor
    )
)


stage2_criterion = (
    nn.CrossEntropyLoss()
)


# =============================================================================
# OPTIMIZERS
# =============================================================================

stage1_optimizer = (
    torch.optim.AdamW(

        stage1_head.parameters(),

        lr=HEAD_LR,

        weight_decay=WEIGHT_DECAY,
    )
)


stage2_optimizer = (
    torch.optim.AdamW(

        stage2_head.parameters(),

        lr=HEAD_LR,

        weight_decay=WEIGHT_DECAY,
    )
)


# =============================================================================
# VALIDATION FUNCTION
# =============================================================================

@torch.no_grad()
def evaluate_hierarchical(
    stage1_head,
    stage2_head,
    features,
    true_labels,
):

    stage1_head.eval()

    stage2_head.eval()


    x = torch.from_numpy(
        features
    ).float().to(
        DEVICE
    )


    # -------------------------------------------------------------------------
    # Stage 1 probabilities
    #
    # class 0 = G4
    # class 1 = lower grade
    # -------------------------------------------------------------------------

    stage1_logits = (
        stage1_head(
            x
        )
    )


    stage1_prob = torch.softmax(

        stage1_logits.float(),

        dim=1
    )


    p_g4 = (
        stage1_prob[
            :,
            0
        ]
    )


    p_lower = (
        stage1_prob[
            :,
            1
        ]
    )


    # -------------------------------------------------------------------------
    # Stage 2 probabilities
    #
    # class 0 = G2
    # class 1 = G3
    # -------------------------------------------------------------------------

    stage2_logits = (
        stage2_head(
            x
        )
    )


    stage2_prob = torch.softmax(

        stage2_logits.float(),

        dim=1
    )


    p_g2_given_lower = (
        stage2_prob[
            :,
            0
        ]
    )


    p_g3_given_lower = (
        stage2_prob[
            :,
            1
        ]
    )


    # -------------------------------------------------------------------------
    # Hierarchical probability composition
    # -------------------------------------------------------------------------

    p_g2 = (
        p_lower
        *
        p_g2_given_lower
    )


    p_g3 = (
        p_lower
        *
        p_g3_given_lower
    )


    probabilities = torch.stack(

        [
            p_g2,
            p_g3,
            p_g4,
        ],

        dim=1
    )


    probabilities = (
        probabilities
        /
        probabilities.sum(
            dim=1,
            keepdim=True
        )
    )


    predicted = torch.argmax(

        probabilities,

        dim=1
    )


    y_prob = (
        probabilities
        .cpu()
        .numpy()
        .astype(
            np.float64
        )
    )


    y_pred = (
        predicted
        .cpu()
        .numpy()
        .astype(
            np.int64
        )
    )


    y_true = np.asarray(
        true_labels,
        dtype=np.int64
    )


    # -------------------------------------------------------------------------
    # Final three-grade metrics
    # -------------------------------------------------------------------------

    metrics = {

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


    # -------------------------------------------------------------------------
    # Stage-1 diagnostic metrics
    # -------------------------------------------------------------------------

    stage1_pred = torch.argmax(

        stage1_prob,

        dim=1
    ).cpu().numpy()


    stage1_true = np.where(

        y_true == 2,

        0,

        1
    )


    stage1_recalls = recall_score(

        stage1_true,

        stage1_pred,

        labels=[
            0,
            1
        ],

        average=None,

        zero_division=0
    )


    metrics[
        "stage1_g4_recall"
    ] = stage1_recalls[
        0
    ]


    metrics[
        "stage1_lower_recall"
    ] = stage1_recalls[
        1
    ]


    # -------------------------------------------------------------------------
    # Stage-2 diagnostic metrics
    #
    # Evaluate Stage 2 only on TRUE lower-grade patients.
    # -------------------------------------------------------------------------

    lower_mask = (
        y_true != 2
    )


    stage2_pred_all = torch.argmax(

        stage2_prob,

        dim=1
    ).cpu().numpy()


    stage2_true_lower = np.where(

        y_true[
            lower_mask
        ]
        == 0,

        0,

        1
    )


    stage2_pred_lower = (
        stage2_pred_all[
            lower_mask
        ]
    )


    stage2_recalls = recall_score(

        stage2_true_lower,

        stage2_pred_lower,

        labels=[
            0,
            1
        ],

        average=None,

        zero_division=0
    )


    metrics[
        "stage2_g2_recall"
    ] = stage2_recalls[
        0
    ]


    metrics[
        "stage2_g3_recall"
    ] = stage2_recalls[
        1
    ]


    metrics[
        "stage2_accuracy"
    ] = accuracy_score(

        stage2_true_lower,

        stage2_pred_lower
    )


    return (

        metrics,

        y_true,

        y_pred,

        y_prob,
    )


# =============================================================================
# TRAINING
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "TRAINING HIERARCHICAL HEADS"
)

print(
    "=" * 80
)


history = []

best_macro_f1 = -1.0

best_balanced_accuracy = -1.0

best_epoch = -1

epochs_without_improvement = 0


for epoch in range(
    1,
    EPOCHS + 1
):

    epoch_start = time.time()


    # =========================================================================
    # TRAIN STAGE 1
    # =========================================================================

    stage1_head.train()

    stage1_running_loss = 0.0


    for (
        batch_x,
        batch_y
    ) in stage1_train_loader:

        batch_x = (
            batch_x
            .to(
                DEVICE
            )
        )

        batch_y = (
            batch_y
            .to(
                DEVICE
            )
        )


        stage1_optimizer.zero_grad(
            set_to_none=True
        )


        logits = stage1_head(
            batch_x
        )


        loss = stage1_criterion(

            logits,

            batch_y
        )


        loss.backward()


        stage1_optimizer.step()


        stage1_running_loss += (
            loss.item()
            *
            batch_x.shape[0]
        )


    stage1_train_loss = (

        stage1_running_loss
        /
        len(
            stage1_train_dataset
        )
    )


    # =========================================================================
    # TRAIN STAGE 2
    # =========================================================================

    stage2_head.train()

    stage2_running_loss = 0.0


    for (
        batch_x,
        batch_y
    ) in stage2_train_loader:

        batch_x = (
            batch_x
            .to(
                DEVICE
            )
        )

        batch_y = (
            batch_y
            .to(
                DEVICE
            )
        )


        stage2_optimizer.zero_grad(
            set_to_none=True
        )


        logits = stage2_head(
            batch_x
        )


        loss = stage2_criterion(

            logits,

            batch_y
        )


        loss.backward()


        stage2_optimizer.step()


        stage2_running_loss += (
            loss.item()
            *
            batch_x.shape[0]
        )


    stage2_train_loss = (

        stage2_running_loss
        /
        len(
            stage2_train_dataset
        )
    )


    # =========================================================================
    # VALIDATION
    # =========================================================================

    (
        val_metrics,
        _,
        _,
        _,
    ) = evaluate_hierarchical(

        stage1_head,

        stage2_head,

        val_features_scaled,

        val_labels,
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

            "stage1_train_loss":
                stage1_train_loss,

            "stage2_train_loss":
                stage2_train_loss,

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

            "stage1_g4_recall":
                val_metrics[
                    "stage1_g4_recall"
                ],

            "stage1_lower_recall":
                val_metrics[
                    "stage1_lower_recall"
                ],

            "stage2_g2_recall":
                val_metrics[
                    "stage2_g2_recall"
                ],

            "stage2_g3_recall":
                val_metrics[
                    "stage2_g3_recall"
                ],

            "stage2_accuracy":
                val_metrics[
                    "stage2_accuracy"
                ],

            "epoch_seconds":
                epoch_seconds,
        }
    )


    # =========================================================================
    # PRINT
    # =========================================================================

    print()

    print(
        f"Epoch {epoch:03d}/{EPOCHS}"
    )


    print(
        f"Stage1 Loss: "
        f"{stage1_train_loss:.4f}"
    )


    print(
        f"Stage2 Loss: "
        f"{stage2_train_loss:.4f}"
    )


    print(
        f"Val Acc:     "
        f"{val_metrics['accuracy']:.4f}"
    )


    print(
        f"Val BalAcc:  "
        f"{val_metrics['balanced_accuracy']:.4f}"
    )


    print(
        f"Val MacroF1: "
        f"{val_metrics['macro_f1']:.4f}"
    )


    print(
        f"Val AUROC:   "
        f"{val_metrics['macro_auc']:.4f}"
    )


    print(
        f"Final G2 Recall: "
        f"{val_metrics['grade2_recall']:.4f}"
    )


    print(
        f"Final G3 Recall: "
        f"{val_metrics['grade3_recall']:.4f}"
    )


    print(
        f"Final G4 Recall: "
        f"{val_metrics['grade4_recall']:.4f}"
    )


    print(
        f"Stage1 G4 Recall:    "
        f"{val_metrics['stage1_g4_recall']:.4f}"
    )


    print(
        f"Stage1 Lower Recall: "
        f"{val_metrics['stage1_lower_recall']:.4f}"
    )


    print(
        f"Stage2 G2 Recall:    "
        f"{val_metrics['stage2_g2_recall']:.4f}"
    )


    print(
        f"Stage2 G3 Recall:    "
        f"{val_metrics['stage2_g3_recall']:.4f}"
    )


    print(
        f"Stage2 Accuracy:     "
        f"{val_metrics['stage2_accuracy']:.4f}"
    )


    print(
        f"Time: "
        f"{epoch_seconds:.2f}s"
    )


    # =========================================================================
    # SELECT BEST MODEL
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


        epochs_without_improvement = 0


        torch.save(
            {

                "epoch":
                    epoch,

                "stage1_state_dict":
                    stage1_head.state_dict(),

                "stage2_state_dict":
                    stage2_head.state_dict(),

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

                "stage1_g4_recall":
                    val_metrics[
                        "stage1_g4_recall"
                    ],

                "stage1_lower_recall":
                    val_metrics[
                        "stage1_lower_recall"
                    ],

                "stage2_g2_recall":
                    val_metrics[
                        "stage2_g2_recall"
                    ],

                "stage2_g3_recall":
                    val_metrics[
                        "stage2_g3_recall"
                    ],

                "feature_mean":
                    feature_mean,

                "feature_std":
                    feature_std,

                "feature_dim":
                    672,

                "source_29c_checkpoint":
                    str(
                        GRADE_29C_CHECKPOINT
                    ),

                "source_29c_epoch":
                    checkpoint_29c[
                        "epoch"
                    ],

                "stage1_classes":
                    {
                        0: "Grade4",
                        1: "Grade2_or_Grade3",
                    },

                "stage2_classes":
                    {
                        0: "Grade2",
                        1: "Grade3",
                    },
            },

            BEST_MODEL_FILE
        )


        print(
            "*** NEW BEST HIERARCHICAL MODEL SAVED ***"
        )


    else:

        epochs_without_improvement += 1


    pd.DataFrame(
        history
    ).to_csv(

        HISTORY_FILE,

        index=False
    )


    # =========================================================================
    # EARLY STOPPING
    # =========================================================================

    if (
        epochs_without_improvement
        >=
        EARLY_STOPPING_PATIENCE
    ):

        print()

        print(
            f"Early stopping triggered after "
            f"{EARLY_STOPPING_PATIENCE} epochs "
            f"without Macro-F1 improvement."
        )

        break


# =============================================================================
# LOAD BEST MODEL
# =============================================================================

best_checkpoint = torch.load(

    BEST_MODEL_FILE,

    map_location=DEVICE,

    weights_only=False,
)


stage1_head.load_state_dict(

    best_checkpoint[
        "stage1_state_dict"
    ]
)


stage2_head.load_state_dict(

    best_checkpoint[
        "stage2_state_dict"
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
) = evaluate_hierarchical(

    stage1_head,

    stage2_head,

    val_features_scaled,

    val_labels,
)


print()

print(
    "=" * 80
)

print(
    "BEST HIERARCHICAL VALIDATION MODEL"
)

print(
    "=" * 80
)


print(
    f"Best epoch: "
    f"{best_checkpoint['epoch']}"
)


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


print()

print(
    "Stage diagnostics:"
)


print(
    f"Stage1 G4 Recall: "
    f"{val_metrics['stage1_g4_recall']:.4f}"
)


print(
    f"Stage1 Lower Recall: "
    f"{val_metrics['stage1_lower_recall']:.4f}"
)


print(
    f"Stage2 G2 Recall: "
    f"{val_metrics['stage2_g2_recall']:.4f}"
)


print(
    f"Stage2 G3 Recall: "
    f"{val_metrics['stage2_g3_recall']:.4f}"
)


print(
    f"Stage2 Accuracy: "
    f"{val_metrics['stage2_accuracy']:.4f}"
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
                "Hierarchical_29C_Swin_Features",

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

            "stage1_g4_recall":
                val_metrics[
                    "stage1_g4_recall"
                ],

            "stage1_lower_recall":
                val_metrics[
                    "stage1_lower_recall"
                ],

            "stage2_g2_recall":
                val_metrics[
                    "stage2_g2_recall"
                ],

            "stage2_g3_recall":
                val_metrics[
                    "stage2_g3_recall"
                ],

            "stage2_accuracy":
                val_metrics[
                    "stage2_accuracy"
                ],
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
                CLASS_TO_GRADE[x]
                for x
                in val_true
            ],

        "predicted_grade":
            [
                CLASS_TO_GRADE[x]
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
# COMPARISON WITH 29C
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
    "COMPARISON WITH 29C"
)

print(
    "=" * 80
)


print(
    f"29C Macro-F1: "
    f"{BASELINE_29C_MACRO_F1:.4f}"
)

print(
    f"29G Macro-F1: "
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
    f"29G Balanced Accuracy: "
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
    f"29G={val_metrics['grade2_recall']:.4f}"
)


print(
    f"G3: "
    f"29C={BASELINE_29C_G3_RECALL:.4f} "
    f"29G={val_metrics['grade3_recall']:.4f}"
)


print(
    f"G4: "
    f"29C={BASELINE_29C_G4_RECALL:.4f} "
    f"29G={val_metrics['grade4_recall']:.4f}"
)


# =============================================================================
# FINAL
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "29G HIERARCHICAL MRI-GRADE RUN COMPLETE"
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
    "HELD-OUT TEST SET HAS NOT BEEN EVALUATED."
)


print()

print(
    "Saved:"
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
    TRAIN_FEATURE_CACHE
)

print(
    VAL_FEATURE_CACHE
)


print(
    "=" * 80
)
