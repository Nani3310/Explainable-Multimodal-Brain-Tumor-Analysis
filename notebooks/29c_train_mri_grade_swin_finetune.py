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

SWIN_CHECKPOINT = (
    PROJECT_ROOT
    / "models"
    / "swinunetr_best.pth"
)

MODEL_DIR = PROJECT_ROOT / "models"
RESULT_DIR = PROJECT_ROOT / "results"

MODEL_DIR.mkdir(exist_ok=True)
RESULT_DIR.mkdir(exist_ok=True)

BEST_MODEL_FILE = (
    MODEL_DIR
    / "mri_grade_swin_finetune_best.pth"
)

HISTORY_FILE = (
    RESULT_DIR
    / "mri_grade_swin_finetune_history.csv"
)

VAL_RESULTS_FILE = (
    RESULT_DIR
    / "mri_grade_swin_finetune_validation.csv"
)


# =============================================================================
# TRAINING PARAMETERS
# =============================================================================

TARGET_SHAPE = (96, 96, 96)

BATCH_SIZE = 1

# Start with 1.
# After successful smoke test, change to 30.
EPOCHS = 30

HEAD_LR = 5e-4

ENCODER_LR = 2e-5

WEIGHT_DECAY = 1e-4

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
    torch.cuda.manual_seed_all(SEED)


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
            .reset_index(drop=True)
            .copy()
        )

        self.augment = augment

        self.resize = Resize(
            spatial_size=TARGET_SHAPE,
            mode="trilinear",
        )

    def __len__(self):
        return len(self.df)

    def load_volume(self, path):

        img = nib.load(path)

        volume = img.get_fdata(
            dtype=np.float32
        )

        if not np.isfinite(volume).all():
            raise ValueError(
                f"NaN/Inf detected in {path}"
            )

        volume = torch.from_numpy(
            volume
        ).float()

        volume = volume.unsqueeze(0)

        volume = self.resize(
            volume
        )

        volume = volume.squeeze(0)

        return volume

    def __getitem__(self, idx):

        row = self.df.iloc[idx]

        paths = [
            row["t1_path"],
            row["t1c_path"],
            row["t2_path"],
            row["flair_path"],
        ]

        volumes = [
            self.load_volume(path)
            for path in paths
        ]

        image = torch.stack(
            volumes,
            dim=0
        )

        # -------------------------------------------------------------
        # TRAIN-ONLY AUGMENTATION
        # -------------------------------------------------------------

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

        label = GRADE_TO_CLASS[
            grade
        ]

        return {
            "image": image,

            "label": torch.tensor(
                label,
                dtype=torch.long
            ),

            "subject_id":
                row["subject_id"],
        }


# =============================================================================
# LOAD INDEX
# =============================================================================

print("=" * 80)
print("MRI-ONLY GRADE — PARTIALLY FINE-TUNED MULTI-SCALE SWIN")
print("=" * 80)

df = pd.read_csv(
    INDEX_FILE
)

train_df = df[
    df["split"] == "train"
].copy()

val_df = df[
    df["split"] == "validation"
].copy()

test_df = df[
    df["split"] == "test"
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

print()
print(
    f"Device: {DEVICE}"
)

if torch.cuda.is_available():

    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )

    print(
        "GPU memory:",
        f"{torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB"
    )


# =============================================================================
# DATASETS / LOADERS
# =============================================================================

train_dataset = MRIGradeDataset(
    train_df,
    augment=True
)

val_dataset = MRIGradeDataset(
    val_df,
    augment=False
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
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
# CLASS WEIGHTS
# =============================================================================

train_labels = (
    train_df["grade"]
    .map(GRADE_TO_CLASS)
    .values
)

class_counts = np.bincount(
    train_labels,
    minlength=3
)

class_weights = (
    len(train_labels)
    /
    (
        3.0
        * class_counts
    )
)

class_weights = torch.tensor(
    class_weights,
    dtype=torch.float32,
    device=DEVICE
)

print()
print("Training class counts:")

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
    "Class weights:",
    class_weights.cpu().numpy()
)


# =============================================================================
# LOAD PRETRAINED SWIN UNETR
# =============================================================================

print()
print("=" * 80)
print("LOADING PRETRAINED SWIN UNETR")
print("=" * 80)

seg_model = SwinUNETR(
    in_channels=4,
    out_channels=4,
    feature_size=24,
    use_checkpoint=False,
)

seg_checkpoint = torch.load(
    SWIN_CHECKPOINT,
    map_location="cpu",
    weights_only=False
)

seg_model.load_state_dict(
    seg_checkpoint[
        "model_state_dict"
    ]
)

print(
    "Loaded segmentation checkpoint epoch:",
    seg_checkpoint["epoch"]
)

print(
    "Stored segmentation validation Dice:",
    seg_checkpoint["val_dice"]
)


# =============================================================================
# MULTI-SCALE CLASSIFIER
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
            nn.AdaptiveAvgPool3d(1)
        )

        # We will use the last three feature scales.
        #
        # Expected channels for feature_size=24:
        #
        # stage -3 : 96
        # stage -2 : 192
        # stage -1 : 384
        #
        # Total = 672
        #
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
        return_feature_shapes=False,
    ):

        hidden_states = self.encoder(
            x,
            normalize=True
        )

        # Last three Swin scales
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
                f"Expected fused feature dimension "
                f"{self.expected_dim}, "
                f"but got {fused.shape[1]}. "
                f"Selected feature shapes: "
                f"{[tuple(x.shape) for x in selected]}"
            )

        logits = self.classifier(
            fused
        )

        if return_feature_shapes:
            return (
                logits,
                [
                    tuple(x.shape)
                    for x in selected
                ],
                tuple(fused.shape),
            )

        return logits


model = MultiScaleSwinGradeClassifier(
    seg_model,
    num_classes=3,
    dropout=DROPOUT,
)


# =============================================================================
# FREEZE ALL ENCODER PARAMETERS FIRST
# =============================================================================

for parameter in (
    model.encoder.parameters()
):
    parameter.requires_grad = False


# =============================================================================
# UNFREEZE FINAL SWIN STAGE
# =============================================================================

#
# SwinUNETR structure includes:
#
# layers1
# layers2
# layers3
# layers4
#
# Only the final/high-level Swin stage is allowed
# to adapt to tumor grade classification.
#

for parameter in (
    model.encoder.layers4.parameters()
):
    parameter.requires_grad = True


# =============================================================================
# VERIFY TRAINABLE PARAMETER GROUPS
# =============================================================================

head_parameters = list(
    model.classifier.parameters()
)

encoder_trainable_parameters = [
    parameter
    for parameter
    in model.encoder.parameters()
    if parameter.requires_grad
]

total_params = sum(
    p.numel()
    for p in model.parameters()
)

trainable_params = sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
)

encoder_trainable_count = sum(
    p.numel()
    for p in encoder_trainable_parameters
)

head_count = sum(
    p.numel()
    for p in head_parameters
)

print()
print("=" * 80)
print("PARAMETER CONFIGURATION")
print("=" * 80)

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
# FEATURE SHAPE SMOKE CHECK
# =============================================================================

print()
print("=" * 80)
print("FEATURE SHAPE CHECK")
print("=" * 80)

sample_batch = next(
    iter(val_loader)
)

sample_image = (
    sample_batch["image"]
    .to(DEVICE)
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
    tuple(sample_image.shape)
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
    tuple(sample_logits.shape)
)

if tuple(
    sample_logits.shape
) != (1, 3):

    raise RuntimeError(
        "Unexpected classifier output shape."
    )


# =============================================================================
# LOSS
# =============================================================================

criterion = nn.CrossEntropyLoss(
    weight=class_weights
)


# =============================================================================
# OPTIMIZER — DIFFERENTIAL LEARNING RATES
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

    for batch in loader:

        images = batch[
            "image"
        ].to(
            DEVICE,
            non_blocking=True
        )

        labels = batch[
            "label"
        ].to(
            DEVICE,
            non_blocking=True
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

        # Explicit float32 prevents unstable
        # multiclass AUROC from AMP float16 values.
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
            .astype(np.float64)
            .tolist()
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

    # -------------------------------------------------------------------------
    # Probability sanity checks
    # -------------------------------------------------------------------------

    if not np.isfinite(
        y_prob
    ).all():

        raise RuntimeError(
            "NaN/Inf detected in prediction probabilities."
        )

    row_sums = y_prob.sum(
        axis=1,
        keepdims=True
    )

    row_sums[
        row_sums == 0
    ] = 1.0

    y_prob = (
        y_prob
        /
        row_sums
    )

    metrics = {

        "loss":
            total_loss
            /
            len(loader),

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
            labels=[0, 1, 2],
            multi_class="ovr",
            average="macro"
        )

    except Exception as exc:

        print(
            "AUROC calculation warning:",
            repr(exc)
        )

        metrics[
            "macro_auc"
        ] = np.nan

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
print("=" * 80)
print("TRAINING")
print("=" * 80)

history = []

best_macro_f1 = -1.0
best_balanced_accuracy = -1.0
best_epoch = -1


for epoch in range(
    1,
    EPOCHS + 1
):

    start_time = time.time()

    model.train()

    #
    # Frozen stages do not receive gradients.
    # Final Swin stage + classifier remain trainable.
    #

    running_loss = 0.0

    for batch in train_loader:

        images = batch[
            "image"
        ].to(
            DEVICE,
            non_blocking=True
        )

        labels = batch[
            "label"
        ].to(
            DEVICE,
            non_blocking=True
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
        len(train_loader)
    )

    (
        val_metrics,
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
        start_time
    )

    history.append({

        "epoch":
            epoch,

        "train_loss":
            train_loss,

        "val_loss":
            val_metrics["loss"],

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

        "epoch_seconds":
            epoch_seconds,
    })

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
        f"Time:       "
        f"{epoch_seconds:.1f}s"
    )


    # =========================================================================
    # MODEL SELECTION
    #
    # Primary criterion:
    # validation Macro-F1
    #
    # Tie-break:
    # validation Balanced Accuracy
    # =========================================================================

    better_model = False

    if (
        val_metrics["macro_f1"]
        >
        best_macro_f1
    ):

        better_model = True

    elif np.isclose(
        val_metrics["macro_f1"],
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

                "target_shape":
                    TARGET_SHAPE,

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

                "head_lr":
                    HEAD_LR,

                "encoder_lr":
                    ENCODER_LR,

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

print()
print("=" * 80)
print("BEST VALIDATION MODEL")
print("=" * 80)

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


# =============================================================================
# FINAL VALIDATION
# =============================================================================

(
    val_metrics,
    val_true,
    val_pred,
    val_prob,
) = evaluate(
    model,
    val_loader,
    criterion
)

print()
print("=" * 80)
print("FINAL VALIDATION RESULTS")
print("=" * 80)

for key, value in (
    val_metrics.items()
):

    print(
        f"{key:20s}: "
        f"{value:.4f}"
    )


# =============================================================================
# CONFUSION MATRIX
# =============================================================================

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
    confusion_matrix(
        val_true,
        val_pred,
        labels=[0, 1, 2]
    )
)


# =============================================================================
# CLASSIFICATION REPORT
# =============================================================================

print()

print(
    classification_report(
        val_true,
        val_pred,
        labels=[0, 1, 2],
        target_names=[
            "Grade 2",
            "Grade 3",
            "Grade 4"
        ],
        zero_division=0
    )
)


# =============================================================================
# SAVE VALIDATION SUMMARY
# =============================================================================

pd.DataFrame(
    [{
        "best_epoch":
            best_epoch,

        **val_metrics
    }]
).to_csv(
    VAL_RESULTS_FILE,
    index=False
)


# =============================================================================
# FINAL
# =============================================================================

print()
print("=" * 80)
print("MRI GRADE SWIN FINE-TUNING RUN COMPLETE")
print("=" * 80)

print(
    f"Best epoch: "
    f"{best_epoch}"
)

print(
    f"Validation Macro-F1: "
    f"{best_macro_f1:.4f}"
)

print(
    f"Validation Balanced Accuracy: "
    f"{best_balanced_accuracy:.4f}"
)

print()

print(
    "HELD-OUT TEST SET HAS NOT BEEN EVALUATED."
)

print()

print("Files:")

print(
    BEST_MODEL_FILE
)

print(
    HISTORY_FILE
)

print(
    VAL_RESULTS_FILE
)

print("=" * 80)
