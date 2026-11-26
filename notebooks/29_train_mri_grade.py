from pathlib import Path
import time
import random

import nibabel as nib
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from monai.networks.nets import resnet18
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

MODEL_DIR = PROJECT_ROOT / "models"
RESULT_DIR = PROJECT_ROOT / "results"

MODEL_DIR.mkdir(exist_ok=True)
RESULT_DIR.mkdir(exist_ok=True)

BEST_MODEL_FILE = MODEL_DIR / "mri_grade_resnet18_best.pth"

HISTORY_FILE = RESULT_DIR / "mri_grade_training_history.csv"

VAL_RESULTS_FILE = (
    RESULT_DIR
    / "mri_grade_validation_results.csv"
)

TEST_RESULTS_FILE = (
    RESULT_DIR
    / "mri_grade_test_results.csv"
)

TEST_PREDICTIONS_FILE = (
    RESULT_DIR
    / "mri_grade_test_predictions.csv"
)


# =============================================================================
# TRAINING PARAMETERS
# =============================================================================

TARGET_SHAPE = (96, 96, 96)

BATCH_SIZE = 1

EPOCHS = 30

LEARNING_RATE = 1e-4

WEIGHT_DECAY = 1e-5

NUM_WORKERS = 2

SEED = 42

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

class MRGradeDataset(Dataset):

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

        image = nib.load(path)

        volume = image.get_fdata(
            dtype=np.float32
        )

        return volume

    def __getitem__(self, index):

        row = self.df.iloc[index]

        paths = [
            row["t1_path"],
            row["t1c_path"],
            row["t2_path"],
            row["flair_path"],
        ]

        volumes = []

        for path in paths:

            volume = self.load_volume(path)

            volume = torch.from_numpy(
                volume
            ).float()

            # [H,W,D] -> [1,H,W,D]
            volume = volume.unsqueeze(0)

            volume = self.resize(volume)

            volume = volume.squeeze(0)

            volumes.append(volume)

        # [4,H,W,D]
        image = torch.stack(
            volumes,
            dim=0
        )

        # -------------------------------------------------------------
        # Lightweight augmentation — TRAIN ONLY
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

        grade = int(row["grade"])

        label = GRADE_TO_CLASS[grade]

        return {
            "image": image,
            "label": torch.tensor(
                label,
                dtype=torch.long
            ),
            "subject_id": row["subject_id"],
        }


# =============================================================================
# LOAD INDEX
# =============================================================================

print("=" * 80)
print("MRI-ONLY GRADE BASELINE")
print("=" * 80)

df = pd.read_csv(INDEX_FILE)

train_df = df[
    df["split"] == "train"
].copy()

val_df = df[
    df["split"] == "validation"
].copy()

test_df = df[
    df["split"] == "test"
].copy()

print(f"Train:      {len(train_df)}")
print(f"Validation: {len(val_df)}")
print(f"Test:       {len(test_df)}")

print()
print("Device:", DEVICE)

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
# DATASETS
# =============================================================================

train_dataset = MRGradeDataset(
    train_df,
    augment=True
)

val_dataset = MRGradeDataset(
    val_df,
    augment=False
)

test_dataset = MRGradeDataset(
    test_df,
    augment=False
)


# =============================================================================
# DATA LOADERS
# =============================================================================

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

test_loader = DataLoader(
    test_dataset,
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
print("Class weights:")
print(class_weights.cpu().numpy())


# =============================================================================
# MODEL
# =============================================================================

model = resnet18(
    spatial_dims=3,
    n_input_channels=4,
    num_classes=3,
)

model = model.to(DEVICE)


# =============================================================================
# LOSS
# =============================================================================

criterion = nn.CrossEntropyLoss(
    weight=class_weights
)


# =============================================================================
# OPTIMIZER
# =============================================================================

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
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
    subject_ids = []

    for batch in loader:

        images = batch["image"].to(
            DEVICE,
            non_blocking=True
        )

        labels = batch["label"].to(
            DEVICE,
            non_blocking=True
        )

        with torch.amp.autocast(
            device_type="cuda",
            enabled=torch.cuda.is_available()
        ):

            logits = model(images)

            loss = criterion(
                logits,
                labels
            )

        probabilities = torch.softmax(
            logits,
            dim=1
        )

        predictions = torch.argmax(
            probabilities,
            dim=1
        )

        total_loss += loss.item()

        y_true.extend(
            labels.cpu().numpy()
        )

        y_pred.extend(
            predictions.cpu().numpy()
        )

        y_prob.extend(
            probabilities.cpu().numpy()
        )

        subject_ids.extend(
            batch["subject_id"]
        )

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    y_prob = np.asarray(y_prob)

    metrics = {

        "loss":
            total_loss / len(loader),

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

        metrics["macro_auc"] = (
            roc_auc_score(
                y_true,
                y_prob,
                multi_class="ovr",
                average="macro"
            )
        )

    except ValueError:

        metrics["macro_auc"] = np.nan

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

history = []

best_val_macro_f1 = -1.0
best_epoch = -1

print()
print("=" * 80)
print("TRAINING")
print("=" * 80)

for epoch in range(
    1,
    EPOCHS + 1
):

    epoch_start = time.time()

    model.train()

    running_loss = 0.0

    for batch in train_loader:

        images = batch["image"].to(
            DEVICE,
            non_blocking=True
        )

        labels = batch["label"].to(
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

            logits = model(images)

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

        running_loss += loss.item()

    train_loss = (
        running_loss
        / len(train_loader)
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

    epoch_time = (
        time.time()
        - epoch_start
    )

    history.append({

        "epoch":
            epoch,

        "train_loss":
            train_loss,

        "val_loss":
            val_metrics["loss"],

        "val_accuracy":
            val_metrics["accuracy"],

        "val_balanced_accuracy":
            val_metrics[
                "balanced_accuracy"
            ],

        "val_macro_f1":
            val_metrics["macro_f1"],

        "val_weighted_f1":
            val_metrics[
                "weighted_f1"
            ],

        "val_macro_auc":
            val_metrics["macro_auc"],

        "epoch_seconds":
            epoch_time,
    })

    print()
    print(
        f"Epoch {epoch:02d}/{EPOCHS}"
    )

    print(
        f"Train Loss: {train_loss:.4f}"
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
        f"{epoch_time:.1f}s"
    )

    # -------------------------------------------------------------
    # SELECT MODEL USING VALIDATION MACRO-F1
    # -------------------------------------------------------------

    if (
        val_metrics["macro_f1"]
        > best_val_macro_f1
    ):

        best_val_macro_f1 = (
            val_metrics["macro_f1"]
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
                    best_val_macro_f1,

                "target_shape":
                    TARGET_SHAPE,

                "grade_to_class":
                    GRADE_TO_CLASS,
            },
            BEST_MODEL_FILE
        )

        print(
            "*** NEW BEST MODEL SAVED ***"
        )

    # Save history every epoch
    pd.DataFrame(
        history
    ).to_csv(
        HISTORY_FILE,
        index=False
    )


# =============================================================================
# LOAD BEST MODEL
# =============================================================================

print()
print("=" * 80)
print("BEST VALIDATION MODEL")
print("=" * 80)

checkpoint = torch.load(
    BEST_MODEL_FILE,
    map_location=DEVICE,
    weights_only=False
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

print(
    f"Best epoch: "
    f"{checkpoint['epoch']}"
)

print(
    f"Best validation Macro-F1: "
    f"{checkpoint['val_macro_f1']:.4f}"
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
print("=" * 80)
print("FINAL VALIDATION RESULTS")
print("=" * 80)

for key, value in val_metrics.items():

    print(
        f"{key:20s}: "
        f"{value:.4f}"
    )

val_cm = confusion_matrix(
    val_true,
    val_pred
)

print()
print("Confusion Matrix")
print("Rows = true")
print("Columns = predicted")
print("Grades = [2, 3, 4]")
print(val_cm)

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

"""
# =============================================================================
# TEST — ONLY AFTER MODEL SELECTION
# =============================================================================

print()
print("=" * 80)
print("HELD-OUT TEST EVALUATION")
print("=" * 80)

(
    test_metrics,
    test_true,
    test_pred,
    test_prob,
    test_subjects,
) = evaluate(
    model,
    test_loader,
    criterion
)

for key, value in test_metrics.items():

    print(
        f"{key:20s}: "
        f"{value:.4f}"
    )


# =============================================================================
# TEST CONFUSION MATRIX
# =============================================================================

test_cm = confusion_matrix(
    test_true,
    test_pred
)

print()
print("Confusion Matrix")
print("Rows = true")
print("Columns = predicted")
print("Grades = [2, 3, 4]")
print(test_cm)

print()
print(
    classification_report(
        test_true,
        test_pred,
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
# SAVE TEST METRICS
# =============================================================================

pd.DataFrame(
    [test_metrics]
).to_csv(
    TEST_RESULTS_FILE,
    index=False
)


# =============================================================================
# SAVE TEST PREDICTIONS
# =============================================================================

prediction_df = pd.DataFrame({

    "subject_id":
        test_subjects,

    "true_grade":
        [
            CLASS_TO_GRADE[x]
            for x in test_true
        ],

    "predicted_grade":
        [
            CLASS_TO_GRADE[x]
            for x in test_pred
        ],

    "prob_grade_2":
        test_prob[:, 0],

    "prob_grade_3":
        test_prob[:, 1],

    "prob_grade_4":
        test_prob[:, 2],
})

prediction_df.to_csv(
    TEST_PREDICTIONS_FILE,
    index=False
)
"""

# =============================================================================
# FINAL SUMMARY
# =============================================================================

print()
print("=" * 80)
print("MRI-ONLY GRADE BASELINE COMPLETE")
print("=" * 80)

print(
    f"Best epoch: "
    f"{best_epoch}"
)

print(
    f"Validation Macro-F1: "
    f"{best_val_macro_f1:.4f}"
)

print()
print("TEST RESULTS")

print(
    f"Accuracy: "
    f"{test_metrics['accuracy']:.4f}"
)

print(
    f"Balanced Accuracy: "
    f"{test_metrics['balanced_accuracy']:.4f}"
)

print(
    f"Macro F1: "
    f"{test_metrics['macro_f1']:.4f}"
)

print(
    f"Weighted F1: "
    f"{test_metrics['weighted_f1']:.4f}"
)

print(
    f"Macro AUROC: "
    f"{test_metrics['macro_auc']:.4f}"
)

print()
print("Files:")

print(BEST_MODEL_FILE)
print(HISTORY_FILE)
print(VAL_RESULTS_FILE)
print(TEST_RESULTS_FILE)
print(TEST_PREDICTIONS_FILE)

print("=" * 80)
