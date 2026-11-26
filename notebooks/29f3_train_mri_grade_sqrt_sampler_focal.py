from pathlib import Path
import random
import time

import nibabel as nib
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import (
    Dataset,
    DataLoader,
    WeightedRandomSampler,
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

SWIN_CHECKPOINT = (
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

BEST_MODEL_FILE = (
    MODEL_DIR
    / "mri_grade_swin_sqrt_sampler_focal_best.pth"
)

HISTORY_FILE = (
    RESULT_DIR
    / "mri_grade_swin_sqrt_sampler_focal_history.csv"
)

VAL_RESULTS_FILE = (
    RESULT_DIR
    / "mri_grade_swin_sqrt_sampler_focal_validation.csv"
)

VAL_PREDICTIONS_FILE = (
    RESULT_DIR
    / "mri_grade_swin_sqrt_sampler_focal_validation_predictions.csv"
)

VAL_CONFUSION_FILE = (
    RESULT_DIR
    / "mri_grade_swin_sqrt_sampler_focal_validation_confusion_matrix.csv"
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

# -------------------------------------------------------------------------
# DIAGNOSTIC RUN FIRST
# -------------------------------------------------------------------------
EPOCHS = 5

# Partial fine-tuning learning rates
HEAD_LR = 5e-4

ENCODER_LR = 2e-5

WEIGHT_DECAY = 1e-4

NUM_WORKERS = 2

SEED = 42

DROPOUT = 0.35

# Ordinary focal loss
FOCAL_GAMMA = 2.0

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
# DATASET
# =============================================================================

class MRIGradeDataset(Dataset):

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

        # ---------------------------------------------------------------------
        # TRAIN-ONLY AUGMENTATION
        # ---------------------------------------------------------------------

        if self.augment:

            if random.random() < 0.5:

                image = torch.flip(
                    image,
                    dims=[1]
                )

            if random.random() < 0.5:

                image = torch.flip(
                    image,
                    dims=[2]
                )

            if random.random() < 0.5:

                image = torch.flip(
                    image,
                    dims=[3]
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
# LOAD DATA
# =============================================================================

print(
    "=" * 80
)

print(
    "MRI-ONLY GRADE — WEIGHTED SAMPLER + ORDINARY FOCAL LOSS"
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
# SPLIT SAFETY CHECK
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
# DATASETS
# =============================================================================

train_dataset = MRIGradeDataset(
    train_df,
    augment=True
)

val_dataset = MRIGradeDataset(
    val_df,
    augment=False
)


# =============================================================================
# TRAIN LABELS
# =============================================================================

train_labels = (
    train_df[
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


print()

print(
    "Training class counts:"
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


# =============================================================================
# WEIGHTED RANDOM SAMPLER
# =============================================================================
# =============================================================================
# MODERATE SQUARE-ROOT CLASS SAMPLING
# =============================================================================

#
# Previous 29F2 used:
#
#       weight = 1 / n_class
#
# which over-corrected the imbalance.
#
# Here:
#
#       weight = 1 / sqrt(n_class)
#
# provides moderate minority oversampling.
#

sqrt_inverse_frequency = (
    1.0
    /
    np.sqrt(
        class_counts.astype(
            np.float64
        )
    )
)

sample_weights = np.asarray(
    [
        sqrt_inverse_frequency[
            label
        ]
        for label
        in train_labels
    ],
    dtype=np.float64
)


print()
print("Square-root sampling weights:")

print(
    f"Grade 2: "
    f"{sqrt_inverse_frequency[0]:.6f}"
)

print(
    f"Grade 3: "
    f"{sqrt_inverse_frequency[1]:.6f}"
)

print(
    f"Grade 4: "
    f"{sqrt_inverse_frequency[2]:.6f}"
)


relative_weights = (
    sqrt_inverse_frequency
    /
    sqrt_inverse_frequency[2]
)

print()
print("Relative sampling weights (G4 = 1):")

print(
    f"G2 : {relative_weights[0]:.2f}"
)

print(
    f"G3 : {relative_weights[1]:.2f}"
)

print(
    f"G4 : {relative_weights[2]:.2f}"
)

sampler_generator = (
    torch.Generator()
)

sampler_generator.manual_seed(
    SEED
)


train_sampler = WeightedRandomSampler(

    weights=torch.as_tensor(
        sample_weights,
        dtype=torch.double
    ),

    num_samples=len(
        train_dataset
    ),

    replacement=True,

    generator=sampler_generator,
)


print()

print(
    "WeightedRandomSampler: ENABLED"
)

print(
    "Sampling strategy: inverse square-root class frequency"
)

print()

print(
    "NO class-balanced focal alpha weights are used."
)


# =============================================================================
# DATALOADERS
# =============================================================================

train_loader = DataLoader(

    train_dataset,

    batch_size=BATCH_SIZE,

    sampler=train_sampler,

    # Do not use shuffle=True together with sampler.

    num_workers=NUM_WORKERS,

    pin_memory=True,
)


val_loader = DataLoader(

    val_dataset,

    batch_size=1,

    shuffle=False,

    num_workers=NUM_WORKERS,

    pin_memory=True,
)


# =============================================================================
# ORDINARY FOCAL LOSS
# =============================================================================

class FocalLoss(nn.Module):

    def __init__(
        self,
        gamma=2.0,
    ):

        super().__init__()

        self.gamma = gamma

    def forward(
        self,
        logits,
        targets,
    ):

        # Convert to float32 for numerical stability,
        # especially when AMP is enabled.

        logits = logits.float()

        ce_loss = F.cross_entropy(

            logits,

            targets,

            reduction="none"
        )

        # pt = model probability assigned to
        # the correct class.
        pt = torch.exp(
            -ce_loss
        )

        focal_factor = (
            1.0
            -
            pt
        ).pow(
            self.gamma
        )

        focal_loss = (
            focal_factor
            *
            ce_loss
        )

        return focal_loss.mean()


criterion = FocalLoss(
    gamma=FOCAL_GAMMA
)


print()

print(
    f"Focal Loss gamma: {FOCAL_GAMMA}"
)

print(
    "Focal alpha weighting: NONE"
)


# =============================================================================
# LOAD PRETRAINED SWIN UNETR
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "LOADING PRETRAINED SWIN UNETR"
)

print(
    "=" * 80
)


seg_model = SwinUNETR(

    in_channels=4,

    out_channels=4,

    feature_size=24,

    use_checkpoint=False,
)


seg_checkpoint = torch.load(

    SWIN_CHECKPOINT,

    map_location="cpu",

    weights_only=False,
)


seg_model.load_state_dict(

    seg_checkpoint[
        "model_state_dict"
    ]
)


print(
    "Loaded segmentation checkpoint epoch:",
    seg_checkpoint[
        "epoch"
    ]
)

print(
    "Stored segmentation validation Dice:",
    seg_checkpoint[
        "val_dice"
    ]
)


# =============================================================================
# MULTI-SCALE SWIN CLASSIFIER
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

        # ---------------------------------------------------------------------
        # Last 3 feature scales:
        #
        # 96 + 192 + 384 = 672
        # ---------------------------------------------------------------------

        self.expected_dim = (
            96
            +
            192
            +
            384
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
        return_feature_shapes=False,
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
            !=
            self.expected_dim
        ):

            raise RuntimeError(

                f"Expected fused feature dimension "
                f"{self.expected_dim}, "
                f"got {fused.shape[1]}. "
                f"Feature shapes: "
                f"{[tuple(x.shape) for x in selected]}"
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
                        x.shape
                    )
                    for x
                    in selected
                ],

                tuple(
                    fused.shape
                ),
            )

        return logits


model = MultiScaleSwinGradeClassifier(

    seg_model,

    num_classes=3,

    dropout=DROPOUT,
)


# =============================================================================
# FREEZE FULL ENCODER FIRST
# =============================================================================

for parameter in (
    model.encoder.parameters()
):

    parameter.requires_grad = False


# =============================================================================
# UNFREEZE ONLY FINAL SWIN STAGE
# =============================================================================

for parameter in (
    model.encoder.layers4.parameters()
):

    parameter.requires_grad = True


# =============================================================================
# TRAINABLE PARAMETER GROUPS
# =============================================================================

encoder_trainable_parameters = [

    parameter

    for parameter
    in model.encoder.parameters()

    if parameter.requires_grad
]


head_parameters = list(
    model.classifier.parameters()
)


total_params = sum(

    parameter.numel()

    for parameter
    in model.parameters()
)


trainable_params = sum(

    parameter.numel()

    for parameter
    in model.parameters()

    if parameter.requires_grad
)


encoder_trainable_count = sum(

    parameter.numel()

    for parameter
    in encoder_trainable_parameters
)


head_count = sum(

    parameter.numel()

    for parameter
    in head_parameters
)


print()

print(
    "=" * 80
)

print(
    "PARAMETER CONFIGURATION"
)

print(
    "=" * 80
)


print(
    f"Total parameters: "
    f"{total_params:,}"
)

print(
    f"Trainable parameters: "
    f"{trainable_params:,}"
)

print(
    f"Trainable encoder parameters: "
    f"{encoder_trainable_count:,}"
)

print(
    f"Classifier parameters: "
    f"{head_count:,}"
)

print()

print(
    "Early Swin stages frozen: YES"
)

print(
    "Final Swin stage trainable: YES"
)


# =============================================================================
# MOVE MODEL TO GPU
# =============================================================================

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
    "FEATURE SHAPE CHECK"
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
    "Input shape:",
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
    3,
):

    raise RuntimeError(
        "Unexpected model output shape."
    )


# =============================================================================
# OPTIMIZER
# =============================================================================

optimizer = torch.optim.AdamW(

    [
        {
            "params":
                encoder_trainable_parameters,

            "lr":
                ENCODER_LR,
        },

        {
            "params":
                head_parameters,

            "lr":
                HEAD_LR,
        },
    ],

    weight_decay=WEIGHT_DECAY,
)


# =============================================================================
# AMP
# =============================================================================

scaler = torch.amp.GradScaler(

    "cuda",

    enabled=torch.cuda.is_available()
)


# =============================================================================
# EVALUATION FUNCTION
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

    subjects = []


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
            .detach()
            .cpu()
            .numpy()
            .tolist()
        )


        y_pred.extend(

            predictions
            .detach()
            .cpu()
            .numpy()
            .tolist()
        )


        y_prob.extend(

            probabilities
            .detach()
            .cpu()
            .numpy()
            .astype(
                np.float64
            )
            .tolist()
        )


        subjects.extend(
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


    # =========================================================================
    # PROBABILITY SAFETY
    # =========================================================================

    if not np.isfinite(
        y_prob
    ).all():

        raise RuntimeError(
            "NaN/Inf detected in probabilities."
        )


    row_sums = y_prob.sum(
        axis=1,
        keepdims=True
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


    # =========================================================================
    # METRICS
    # =========================================================================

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


    # =========================================================================
    # AUROC
    # =========================================================================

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


    # =========================================================================
    # PER-CLASS RECALL
    # =========================================================================

    class_recalls = recall_score(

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
    ] = class_recalls[
        0
    ]


    metrics[
        "grade3_recall"
    ] = class_recalls[
        1
    ]


    metrics[
        "grade4_recall"
    ] = class_recalls[
        2
    ]


    # =========================================================================
    # PER-CLASS F1
    # =========================================================================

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

        subjects,
    )


# =============================================================================
# TRAINING
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "TRAINING"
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


    # =========================================================================
    # PRINT EPOCH RESULTS
    # =========================================================================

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
    # Validation Macro-F1
    #
    # Tie-break:
    # Validation Balanced Accuracy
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

                "target_shape":
                    TARGET_SHAPE,

                "head_lr":
                    HEAD_LR,

                "encoder_lr":
                    ENCODER_LR,

                "focal_gamma":
                    FOCAL_GAMMA,

                "sampling_strategy":
                    "WeightedRandomSampler_inverse_sqrt_frequency",

                "loss":
                    "ordinary_focal_loss_no_alpha",

                "segmentation_checkpoint":
                    str(
                        SWIN_CHECKPOINT
                    ),

                "segmentation_checkpoint_epoch":
                    seg_checkpoint[
                        "epoch"
                    ],

                "encoder_strategy":
                    "early frozen, layers4 fine-tuned",

                "grade_to_class":
                    GRADE_TO_CLASS,
            },

            BEST_MODEL_FILE
        )


        print(
            "*** NEW BEST MODEL SAVED ***"
        )


    # Save training history every epoch
    pd.DataFrame(
        history
    ).to_csv(

        HISTORY_FILE,

        index=False
    )


# =============================================================================
# LOAD BEST CHECKPOINT
# =============================================================================

best_checkpoint = torch.load(

    BEST_MODEL_FILE,

    map_location=DEVICE,

    weights_only=False,
)


model.load_state_dict(

    best_checkpoint[
        "model_state_dict"
    ]
)


# =============================================================================
# BEST MODEL SUMMARY
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "BEST VALIDATION MODEL"
)

print(
    "=" * 80
)


print(
    f"Best epoch: "
    f"{best_checkpoint['epoch']}"
)


print(
    f"Best validation Macro-F1: "
    f"{best_checkpoint['val_macro_f1']:.4f}"
)


print(
    f"Best validation Balanced Accuracy: "
    f"{best_checkpoint['val_balanced_accuracy']:.4f}"
)


print(
    f"Best validation Macro-AUROC: "
    f"{best_checkpoint['val_macro_auc']:.4f}"
)


print()

print(
    f"Stored G2 Recall: "
    f"{best_checkpoint['val_grade2_recall']:.4f}"
)


print(
    f"Stored G3 Recall: "
    f"{best_checkpoint['val_grade3_recall']:.4f}"
)


print(
    f"Stored G4 Recall: "
    f"{best_checkpoint['val_grade4_recall']:.4f}"
)


# =============================================================================
# FINAL VALIDATION EVALUATION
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


print()

print(
    "=" * 80
)

print(
    "FINAL VALIDATION RESULTS"
)

print(
    "=" * 80
)


for key, value in (
    val_metrics.items()
):

    print(
        f"{key:22s}: "
        f"{value:.4f}"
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


# =============================================================================
# CLASSIFICATION REPORT
# =============================================================================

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
                "MultiScaleSwin_WeightedSampler_OrdinaryFocal",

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
        }
    ]
)


summary_df.to_csv(

    VAL_RESULTS_FILE,

    index=False
)


# =============================================================================
# SAVE PATIENT-LEVEL VALIDATION PREDICTIONS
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
    "COMPARISON WITH 29C BASELINE"
)

print(
    "=" * 80
)


print(
    f"29C Macro-F1: "
    f"{BASELINE_29C_MACRO_F1:.4f}"
)

print(
    f"29F2 Macro-F1: "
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
    f"29F2 Balanced Accuracy: "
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
    f"29F2={val_metrics['grade2_recall']:.4f}"
)


print(
    f"G3: "
    f"29C={BASELINE_29C_G3_RECALL:.4f} "
    f"29F2={val_metrics['grade3_recall']:.4f}"
)


print(
    f"G4: "
    f"29C={BASELINE_29C_G4_RECALL:.4f} "
    f"29F2={val_metrics['grade4_recall']:.4f}"
)


# =============================================================================
# FINAL
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "29F2 MRI-GRADE RUN COMPLETE"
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
    "=" * 80
)
