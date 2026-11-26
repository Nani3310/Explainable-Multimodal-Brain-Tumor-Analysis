from pathlib import Path
import random

import joblib
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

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

MRI_INDEX_FILE = (
    PROJECT_ROOT
    / "clinical_processed"
    / "mri_grade_index.csv"
)

MASTER_FILE = (
    PROJECT_ROOT
    / "clinical"
    / "UCSF_PDGM_Clean_495_Patient_Master.xlsx"
)

MASTER_SHEET = "Patient_Master_495"

TRAIN_MRI_FEATURE_FILE = (
    PROJECT_ROOT
    / "results"
    / "mri_clinical_grade_train_mri_features.npz"
)

VAL_MRI_FEATURE_FILE = (
    PROJECT_ROOT
    / "results"
    / "mri_clinical_grade_validation_mri_features.npz"
)

SIMPLE_FUSION_BUNDLE_FILE = (
    PROJECT_ROOT
    / "models"
    / "mri_clinical_grade_simple_fusion_best.pkl"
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
    parents=True,
    exist_ok=True
)

RESULT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# =============================================================================
# OUTPUTS
# =============================================================================

BEST_MODEL_FILE = (
    MODEL_DIR
    / "mri_clinical_grade_common_embedding_best.pth"
)

TRAINING_HISTORY_FILE = (
    RESULT_DIR
    / "mri_clinical_grade_common_embedding_history.csv"
)

VALIDATION_RESULTS_FILE = (
    RESULT_DIR
    / "mri_clinical_grade_common_embedding_validation.csv"
)

VALIDATION_PREDICTIONS_FILE = (
    RESULT_DIR
    / "mri_clinical_grade_common_embedding_validation_predictions.csv"
)

VALIDATION_CONFUSION_FILE = (
    RESULT_DIR
    / "mri_clinical_grade_common_embedding_validation_confusion_matrix.csv"
)


# =============================================================================
# HYPERPARAMETERS
# =============================================================================

SEED = 42

BATCH_SIZE = 32

MAX_EPOCHS = 100

EARLY_STOPPING_PATIENCE = 15

LEARNING_RATE = 3e-4

WEIGHT_DECAY = 1e-4

MRI_EMBED_DIM = 64

CLINICAL_EMBED_DIM = 64

DROPOUT_MRI = 0.25

DROPOUT_CLINICAL = 0.20

DROPOUT_FUSION = 0.30


DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


GRADES = np.array(
    [
        2,
        3,
        4,
    ],
    dtype=np.int64
)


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
# HELPERS
# =============================================================================

def normalize_name(
    name
):

    return (
        str(name)
        .strip()
        .lower()
        .replace(" ", "_")
        .replace("-", "_")
        .replace("/", "_")
        .replace("(", "")
        .replace(")", "")
        .replace(".", "")
    )


def find_column(
    dataframe,
    candidate_names,
):

    normalized_map = {

        normalize_name(column):
            column

        for column
        in dataframe.columns
    }


    for candidate in candidate_names:

        normalized_candidate = (
            normalize_name(
                candidate
            )
        )


        if normalized_candidate in normalized_map:

            return normalized_map[
                normalized_candidate
            ]


    raise RuntimeError(

        "Could not find required column.\n"

        f"Tried: {candidate_names}\n\n"

        f"Available columns:\n"
        f"{list(dataframe.columns)}"
    )


# =============================================================================
# HEADER
# =============================================================================

print(
    "=" * 80
)

print(
    "NOTEBOOK 34 — LEARNED MRI + CLINICAL COMMON EMBEDDING FOR GRADE"
)

print(
    "=" * 80
)


print()

print(
    "Goal:"
)

print(
    "Learn separate MRI and clinical embeddings before fusion."
)

print()

print(
    "NO reliability weighting."
)

print(
    "NO cross-attention."
)

print(
    "NO test-set evaluation."
)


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


# =============================================================================
# LOAD FROZEN SPLITS
# =============================================================================

mri_index = pd.read_csv(
    MRI_INDEX_FILE
)


mri_index[
    "subject_id"
] = (
    mri_index[
        "subject_id"
    ]
    .astype(str)
    .str.strip()
)


train_df = mri_index[
    mri_index[
        "split"
    ]
    ==
    "train"
].copy()


val_df = mri_index[
    mri_index[
        "split"
    ]
    ==
    "validation"
].copy()


test_df = mri_index[
    mri_index[
        "split"
    ]
    ==
    "test"
].copy()


print()

print(
    "=" * 80
)

print(
    "FROZEN SPLITS"
)

print(
    "=" * 80
)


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


assert not (
    train_ids
    &
    val_ids
)

assert not (
    train_ids
    &
    test_ids
)

assert not (
    val_ids
    &
    test_ids
)


print()

print(
    "Split overlap check: PASSED"
)


# =============================================================================
# LOAD LOCKED NOTEBOOK-32 TRANSFORMS
#
# We reuse preprocessing only.
# We do NOT reuse its Random Forest classifier.
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "LOADING LOCKED NOTEBOOK-32 PREPROCESSING"
)

print(
    "=" * 80
)


simple_bundle = joblib.load(
    SIMPLE_FUSION_BUNDLE_FILE
)


mri_scaler = simple_bundle[
    "mri_scaler"
]


mri_pca = simple_bundle[
    "mri_pca"
]


clinical_preprocessor = simple_bundle[
    "clinical_preprocessor"
]


fusion_scaler = simple_bundle[
    "fusion_scaler"
]


NUMERIC_FEATURES = simple_bundle[
    "clinical_numeric_features"
]


CATEGORICAL_FEATURES = simple_bundle[
    "clinical_categorical_features"
]


print(
    "MRI scaler: reused"
)

print(
    "MRI PCA: reused"
)

print(
    "Clinical preprocessor: reused"
)

print(
    "Fusion scaler: reused"
)

print()

print(
    "Notebook-32 classifier reused: NO"
)


# =============================================================================
# LOAD CLINICAL MASTER
# =============================================================================

master_df = pd.read_excel(

    MASTER_FILE,

    sheet_name=MASTER_SHEET
)


subject_column = find_column(

    master_df,

    [
        "subject_id",
        "subject id",
        "patient_id",
    ],
)


age_column = find_column(

    master_df,

    [
        "age",
        "age_at_mri",
        "age at mri",
        "age_at_diagnosis",
    ],
)


sex_column = find_column(

    master_df,

    [
        "sex",
        "gender",
    ],
)


mgmt_column = find_column(

    master_df,

    [
        "mgmt",
        "mgmt_status",
        "mgmt status",
    ],
)


idh_column = find_column(

    master_df,

    [
        "idh",
        "idh_status",
        "idh status",
    ],
)


one_p_19q_column = find_column(

    master_df,

    [
        "one_p_19q",
        "1p_19q",
        "1p/19q",
        "1p19q",
        "1p_19q_status",
    ],
)


eor_column = find_column(

    master_df,

    [
        "eor",
        "extent_of_resection",
        "extent of resection",
    ],
)


biopsy_column = find_column(

    master_df,

    [
        "biopsy_prior_to_imaging",
        "biopsy prior to imaging",
        "prior_biopsy",
        "biopsy_prior",
    ],
)


clinical_df = master_df[
    [
        subject_column,
        age_column,
        sex_column,
        mgmt_column,
        idh_column,
        one_p_19q_column,
        eor_column,
        biopsy_column,
    ]
].copy()


clinical_df.columns = [
    "subject_id",
    "age",
    "sex",
    "mgmt",
    "idh",
    "one_p_19q",
    "eor",
    "biopsy_prior_to_imaging",
]


clinical_df[
    "subject_id"
] = (
    clinical_df[
        "subject_id"
    ]
    .astype(str)
    .str.strip()
)


clinical_df[
    "age"
] = pd.to_numeric(

    clinical_df[
        "age"
    ],

    errors="coerce"
)


for column in [
    "sex",
    "mgmt",
    "idh",
    "one_p_19q",
    "eor",
    "biopsy_prior_to_imaging",
]:

    clinical_df[
        column
    ] = clinical_df[
        column
    ].apply(

        lambda value:
            str(value).strip()

        if pd.notna(
            value
        )

        else np.nan
    )


# =============================================================================
# MERGE CLINICAL
# =============================================================================

train_df = train_df.merge(

    clinical_df,

    on="subject_id",

    how="left",

    validate="one_to_one",
)


val_df = val_df.merge(

    clinical_df,

    on="subject_id",

    how="left",

    validate="one_to_one",
)


if len(
    train_df
) != 346:

    raise RuntimeError(
        "Unexpected training row count."
    )


if len(
    val_df
) != 74:

    raise RuntimeError(
        "Unexpected validation row count."
    )


# =============================================================================
# LOAD MRI FEATURE CACHES
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "LOADING MRI FEATURE CACHES"
)

print(
    "=" * 80
)


train_cache = np.load(

    TRAIN_MRI_FEATURE_FILE,

    allow_pickle=True
)


val_cache = np.load(

    VAL_MRI_FEATURE_FILE,

    allow_pickle=True
)


X_mri_train_raw = train_cache[
    "features"
]


X_mri_val_raw = val_cache[
    "features"
]


train_subjects = (
    train_cache[
        "subject_id"
    ]
    .astype(str)
)


val_subjects = (
    val_cache[
        "subject_id"
    ]
    .astype(str)
)


train_grades_cache = train_cache[
    "grade"
].astype(
    np.int64
)


val_grades_cache = val_cache[
    "grade"
].astype(
    np.int64
)


print(
    "Raw train MRI features:",
    X_mri_train_raw.shape
)


print(
    "Raw validation MRI features:",
    X_mri_val_raw.shape
)


# =============================================================================
# VERIFY CACHE ORDER
# =============================================================================

expected_train_subjects = (
    train_df[
        "subject_id"
    ]
    .astype(str)
    .to_numpy()
)


expected_val_subjects = (
    val_df[
        "subject_id"
    ]
    .astype(str)
    .to_numpy()
)


expected_train_grades = (
    train_df[
        "grade"
    ]
    .astype(int)
    .to_numpy()
)


expected_val_grades = (
    val_df[
        "grade"
    ]
    .astype(int)
    .to_numpy()
)


if not np.array_equal(

    train_subjects,

    expected_train_subjects
):

    raise RuntimeError(
        "Train cache subject mismatch."
    )


if not np.array_equal(

    val_subjects,

    expected_val_subjects
):

    raise RuntimeError(
        "Validation cache subject mismatch."
    )


if not np.array_equal(

    train_grades_cache,

    expected_train_grades
):

    raise RuntimeError(
        "Train labels mismatch."
    )


if not np.array_equal(

    val_grades_cache,

    expected_val_grades
):

    raise RuntimeError(
        "Validation labels mismatch."
    )


print()

print(
    "MRI cache verification: PASSED"
)


# =============================================================================
# APPLY LOCKED MRI PREPROCESSING
# =============================================================================

X_mri_train_pca = mri_pca.transform(

    mri_scaler.transform(
        X_mri_train_raw
    )
)


X_mri_val_pca = mri_pca.transform(

    mri_scaler.transform(
        X_mri_val_raw
    )
)


print()

print(
    "MRI PCA train shape:",
    X_mri_train_pca.shape
)


print(
    "MRI PCA validation shape:",
    X_mri_val_pca.shape
)


# =============================================================================
# APPLY LOCKED CLINICAL PREPROCESSING
# =============================================================================

X_clinical_train = (
    clinical_preprocessor.transform(

        train_df[
            NUMERIC_FEATURES
            +
            CATEGORICAL_FEATURES
        ]
    )
)


X_clinical_val = (
    clinical_preprocessor.transform(

        val_df[
            NUMERIC_FEATURES
            +
            CATEGORICAL_FEATURES
        ]
    )
)


X_clinical_train = np.asarray(
    X_clinical_train,
    dtype=np.float64
)


X_clinical_val = np.asarray(
    X_clinical_val,
    dtype=np.float64
)


print()

print(
    "Clinical train shape:",
    X_clinical_train.shape
)


print(
    "Clinical validation shape:",
    X_clinical_val.shape
)


# =============================================================================
# APPLY SAME TRAIN-FITTED ELEMENTWISE SCALING AS NOTEBOOK 32
#
# This makes Notebook 34 directly comparable to simple fusion:
#
# identical 56-dimensional processed input,
# different fusion architecture only.
# =============================================================================

X_train_combined = np.concatenate(

    [
        X_mri_train_pca,
        X_clinical_train,
    ],

    axis=1
)


X_val_combined = np.concatenate(

    [
        X_mri_val_pca,
        X_clinical_val,
    ],

    axis=1
)


X_train_combined = (
    fusion_scaler.transform(
        X_train_combined
    )
)


X_val_combined = (
    fusion_scaler.transform(
        X_val_combined
    )
)


MRI_INPUT_DIM = (
    X_mri_train_pca.shape[
        1
    ]
)


CLINICAL_INPUT_DIM = (
    X_clinical_train.shape[
        1
    ]
)


X_mri_train = X_train_combined[
    :,
    :MRI_INPUT_DIM
]


X_clinical_train = X_train_combined[
    :,
    MRI_INPUT_DIM:
]


X_mri_val = X_val_combined[
    :,
    :MRI_INPUT_DIM
]


X_clinical_val = X_val_combined[
    :,
    MRI_INPUT_DIM:
]


print()

print(
    "=" * 80
)

print(
    "FINAL MODEL INPUTS"
)

print(
    "=" * 80
)


print(
    "MRI input dimension:",
    MRI_INPUT_DIM
)


print(
    "Clinical input dimension:",
    CLINICAL_INPUT_DIM
)


print(
    "MRI train shape:",
    X_mri_train.shape
)


print(
    "Clinical train shape:",
    X_clinical_train.shape
)


print(
    "Input preprocessing identical to Notebook 32: YES"
)


# =============================================================================
# LABELS
# =============================================================================

y_train_grade = expected_train_grades

y_val_grade = expected_val_grades


y_train = np.asarray(
    [
        GRADE_TO_CLASS[
            int(grade)
        ]
        for grade in y_train_grade
    ],
    dtype=np.int64
)


y_val = np.asarray(
    [
        GRADE_TO_CLASS[
            int(grade)
        ]
        for grade in y_val_grade
    ],
    dtype=np.int64
)


# =============================================================================
# CLASS WEIGHTS
#
# Moderate inverse-sqrt weighting.
#
# w_c ∝ 1 / sqrt(n_c)
#
# Then normalized so mean(w) = 1.
# =============================================================================

class_counts = np.bincount(

    y_train,

    minlength=3
).astype(
    np.float64
)


class_weights = (
    1.0
    /
    np.sqrt(
        class_counts
    )
)


class_weights = (

    class_weights

    /

    class_weights.mean()
)


print()

print(
    "=" * 80
)

print(
    "CLASS DISTRIBUTION / LOSS WEIGHTS"
)

print(
    "=" * 80
)


for index, grade in enumerate(
    GRADES
):

    print(
        f"Grade {grade}: "
        f"N={int(class_counts[index])}, "
        f"weight={class_weights[index]:.4f}"
    )


class_weights_tensor = torch.tensor(

    class_weights,

    dtype=torch.float32,

    device=DEVICE
)


# =============================================================================
# DATASET
# =============================================================================

class MultimodalGradeDataset(
    Dataset
):

    def __init__(
        self,
        mri_features,
        clinical_features,
        labels,
    ):

        self.mri = torch.tensor(

            mri_features,

            dtype=torch.float32
        )


        self.clinical = torch.tensor(

            clinical_features,

            dtype=torch.float32
        )


        self.labels = torch.tensor(

            labels,

            dtype=torch.long
        )


    def __len__(
        self
    ):

        return len(
            self.labels
        )


    def __getitem__(
        self,
        index,
    ):

        return (
            self.mri[
                index
            ],

            self.clinical[
                index
            ],

            self.labels[
                index
            ],
        )


train_dataset = MultimodalGradeDataset(

    X_mri_train,

    X_clinical_train,

    y_train
)


val_dataset = MultimodalGradeDataset(

    X_mri_val,

    X_clinical_val,

    y_val
)


train_loader = DataLoader(

    train_dataset,

    batch_size=BATCH_SIZE,

    shuffle=True,

    num_workers=0,
)


val_loader = DataLoader(

    val_dataset,

    batch_size=BATCH_SIZE,

    shuffle=False,

    num_workers=0,
)


# =============================================================================
# MODEL
#
# Separate modality-specific representation learning:
#
# MRI 32D -> 64D latent representation
# Clinical 24D -> 64D latent representation
#
# Then concatenate both learned representations.
#
# NO adaptive weighting yet.
# NO cross-attention yet.
# =============================================================================

class CommonEmbeddingGradeNet(
    nn.Module
):

    def __init__(
        self,
        mri_input_dim,
        clinical_input_dim,
    ):

        super().__init__()


        self.mri_branch = nn.Sequential(

            nn.Linear(
                mri_input_dim,
                128
            ),

            nn.LayerNorm(
                128
            ),

            nn.GELU(),

            nn.Dropout(
                DROPOUT_MRI
            ),

            nn.Linear(
                128,
                MRI_EMBED_DIM
            ),

            nn.LayerNorm(
                MRI_EMBED_DIM
            ),

            nn.GELU(),
        )


        self.clinical_branch = nn.Sequential(

            nn.Linear(
                clinical_input_dim,
                64
            ),

            nn.LayerNorm(
                64
            ),

            nn.GELU(),

            nn.Dropout(
                DROPOUT_CLINICAL
            ),

            nn.Linear(
                64,
                CLINICAL_EMBED_DIM
            ),

            nn.LayerNorm(
                CLINICAL_EMBED_DIM
            ),

            nn.GELU(),
        )


        fused_dim = (
            MRI_EMBED_DIM
            +
            CLINICAL_EMBED_DIM
        )


        self.fusion_head = nn.Sequential(

            nn.Linear(
                fused_dim,
                64
            ),

            nn.LayerNorm(
                64
            ),

            nn.GELU(),

            nn.Dropout(
                DROPOUT_FUSION
            ),

            nn.Linear(
                64,
                3
            ),
        )


    def forward(
        self,
        mri,
        clinical,
    ):

        mri_embedding = self.mri_branch(
            mri
        )


        clinical_embedding = self.clinical_branch(
            clinical
        )


        fused = torch.cat(

            [
                mri_embedding,
                clinical_embedding,
            ],

            dim=1
        )


        logits = self.fusion_head(
            fused
        )


        return (
            logits,
            mri_embedding,
            clinical_embedding,
        )


model = CommonEmbeddingGradeNet(

    mri_input_dim=
        MRI_INPUT_DIM,

    clinical_input_dim=
        CLINICAL_INPUT_DIM,
)


model = model.to(
    DEVICE
)


# =============================================================================
# MODEL SUMMARY
# =============================================================================

total_parameters = sum(

    parameter.numel()

    for parameter in model.parameters()
)


trainable_parameters = sum(

    parameter.numel()

    for parameter in model.parameters()

    if parameter.requires_grad
)


print()

print(
    "=" * 80
)

print(
    "COMMON EMBEDDING MODEL"
)

print(
    "=" * 80
)


print(
    f"Total parameters: "
    f"{total_parameters:,}"
)


print(
    f"Trainable parameters: "
    f"{trainable_parameters:,}"
)


print()

print(
    "MRI:"
)

print(
    f"{MRI_INPUT_DIM} -> 128 -> {MRI_EMBED_DIM}"
)


print(
    "Clinical:"
)

print(
    f"{CLINICAL_INPUT_DIM} -> 64 -> {CLINICAL_EMBED_DIM}"
)


print(
    "Fusion:"
)

print(
    f"{MRI_EMBED_DIM + CLINICAL_EMBED_DIM} -> 64 -> 3"
)


# =============================================================================
# LOSS / OPTIMIZER
# =============================================================================

criterion = nn.CrossEntropyLoss(

    weight=
        class_weights_tensor
)


optimizer = torch.optim.AdamW(

    model.parameters(),

    lr=LEARNING_RATE,

    weight_decay=WEIGHT_DECAY,
)


# =============================================================================
# VALIDATION FUNCTION
# =============================================================================

def evaluate(
    model,
    loader,
):

    model.eval()


    losses = []

    true_labels = []

    predicted_labels = []

    probability_rows = []


    with torch.no_grad():

        for (
            mri,
            clinical,
            labels
        ) in loader:

            mri = mri.to(
                DEVICE
            )


            clinical = clinical.to(
                DEVICE
            )


            labels = labels.to(
                DEVICE
            )


            logits, _, _ = model(

                mri,

                clinical
            )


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


            losses.append(
                float(
                    loss.item()
                )
            )


            true_labels.extend(

                labels
                .cpu()
                .numpy()
                .tolist()
            )


            predicted_labels.extend(

                predictions
                .cpu()
                .numpy()
                .tolist()
            )


            probability_rows.extend(

                probabilities
                .cpu()
                .numpy()
                .tolist()
            )


    y_true = np.asarray(
        true_labels,
        dtype=np.int64
    )


    y_pred = np.asarray(
        predicted_labels,
        dtype=np.int64
    )


    y_prob = np.asarray(
        probability_rows,
        dtype=np.float64
    )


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

        labels=[
            0,
            1,
            2,
        ],

        average="macro",

        zero_division=0
    )


    weighted_f1 = f1_score(

        y_true,

        y_pred,

        labels=[
            0,
            1,
            2,
        ],

        average="weighted",

        zero_division=0
    )


    macro_precision = precision_score(

        y_true,

        y_pred,

        labels=[
            0,
            1,
            2,
        ],

        average="macro",

        zero_division=0
    )


    macro_recall = recall_score(

        y_true,

        y_pred,

        labels=[
            0,
            1,
            2,
        ],

        average="macro",

        zero_division=0
    )


    recalls = recall_score(

        y_true,

        y_pred,

        labels=[
            0,
            1,
            2,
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
            2,
        ],

        average=None,

        zero_division=0
    )


    try:

        macro_auc = roc_auc_score(

            y_true,

            y_prob,

            labels=[
                0,
                1,
                2,
            ],

            multi_class="ovr",

            average="macro"
        )

    except ValueError:

        macro_auc = np.nan


    return {

        "loss":
            float(
                np.mean(
                    losses
                )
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

        "recalls":
            recalls,

        "class_f1s":
            class_f1s,

        "y_true":
            y_true,

        "y_pred":
            y_pred,

        "y_prob":
            y_prob,
    }


# =============================================================================
# TRAINING
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "TRAINING COMMON-EMBEDDING GRADE MODEL"
)

print(
    "=" * 80
)


history = []


best_macro_f1 = -np.inf

best_balanced_accuracy = -np.inf

best_epoch = None

epochs_without_improvement = 0


for epoch in range(
    1,
    MAX_EPOCHS + 1
):

    model.train()


    train_losses = []


    for (
        mri,
        clinical,
        labels
    ) in train_loader:

        mri = mri.to(
            DEVICE
        )


        clinical = clinical.to(
            DEVICE
        )


        labels = labels.to(
            DEVICE
        )


        optimizer.zero_grad(
            set_to_none=True
        )


        logits, _, _ = model(

            mri,

            clinical
        )


        loss = criterion(

            logits,

            labels
        )


        loss.backward()


        torch.nn.utils.clip_grad_norm_(

            model.parameters(),

            max_norm=5.0
        )


        optimizer.step()


        train_losses.append(
            float(
                loss.item()
            )
        )


    validation = evaluate(

        model,

        val_loader
    )


    train_loss = float(
        np.mean(
            train_losses
        )
    )


    history.append(
        {

            "epoch":
                epoch,

            "train_loss":
                train_loss,

            "validation_loss":
                validation[
                    "loss"
                ],

            "validation_accuracy":
                validation[
                    "accuracy"
                ],

            "validation_balanced_accuracy":
                validation[
                    "balanced_accuracy"
                ],

            "validation_macro_f1":
                validation[
                    "macro_f1"
                ],

            "validation_weighted_f1":
                validation[
                    "weighted_f1"
                ],

            "validation_macro_auc":
                validation[
                    "macro_auc"
                ],

            "grade2_recall":
                validation[
                    "recalls"
                ][
                    0
                ],

            "grade3_recall":
                validation[
                    "recalls"
                ][
                    1
                ],

            "grade4_recall":
                validation[
                    "recalls"
                ][
                    2
                ],

            "grade2_f1":
                validation[
                    "class_f1s"
                ][
                    0
                ],

            "grade3_f1":
                validation[
                    "class_f1s"
                ][
                    1
                ],

            "grade4_f1":
                validation[
                    "class_f1s"
                ][
                    2
                ],
        }
    )


    print()

    print(
        f"Epoch {epoch:03d}/{MAX_EPOCHS}"
    )


    print(
        f"Train Loss:  "
        f"{train_loss:.4f}"
    )


    print(
        f"Val Loss:    "
        f"{validation['loss']:.4f}"
    )


    print(
        f"Val Acc:     "
        f"{validation['accuracy']:.4f}"
    )


    print(
        f"Val BalAcc:  "
        f"{validation['balanced_accuracy']:.4f}"
    )


    print(
        f"Val MacroF1: "
        f"{validation['macro_f1']:.4f}"
    )


    print(
        f"Val AUROC:   "
        f"{validation['macro_auc']:.4f}"
    )


    print(
        f"G2 Recall:   "
        f"{validation['recalls'][0]:.4f}"
    )


    print(
        f"G3 Recall:   "
        f"{validation['recalls'][1]:.4f}"
    )


    print(
        f"G4 Recall:   "
        f"{validation['recalls'][2]:.4f}"
    )


    # =========================================================================
    # MODEL SELECTION
    #
    # Primary:
    # Macro-F1
    #
    # Tie:
    # Balanced Accuracy
    # =========================================================================

    improved = False


    if (
        validation[
            "macro_f1"
        ]
        >
        best_macro_f1
        +
        1e-8
    ):

        improved = True


    elif (
        abs(
            validation[
                "macro_f1"
            ]
            -
            best_macro_f1
        )
        <=
        1e-8
        and
        validation[
            "balanced_accuracy"
        ]
        >
        best_balanced_accuracy
    ):

        improved = True


    if improved:

        best_macro_f1 = (
            validation[
                "macro_f1"
            ]
        )


        best_balanced_accuracy = (
            validation[
                "balanced_accuracy"
            ]
        )


        best_epoch = epoch


        epochs_without_improvement = 0


        torch.save(
            {

                "epoch":
                    epoch,

                "model_state_dict":
                    model.state_dict(),

                "optimizer_state_dict":
                    optimizer.state_dict(),

                "validation_macro_f1":
                    validation[
                        "macro_f1"
                    ],

                "validation_balanced_accuracy":
                    validation[
                        "balanced_accuracy"
                    ],

                "validation_accuracy":
                    validation[
                        "accuracy"
                    ],

                "validation_macro_auc":
                    validation[
                        "macro_auc"
                    ],

                "grade2_recall":
                    validation[
                        "recalls"
                    ][
                        0
                    ],

                "grade3_recall":
                    validation[
                        "recalls"
                    ][
                        1
                    ],

                "grade4_recall":
                    validation[
                        "recalls"
                    ][
                        2
                    ],

                "mri_input_dim":
                    MRI_INPUT_DIM,

                "clinical_input_dim":
                    CLINICAL_INPUT_DIM,

                "mri_embed_dim":
                    MRI_EMBED_DIM,

                "clinical_embed_dim":
                    CLINICAL_EMBED_DIM,

                "class_weights":
                    class_weights,

                "seed":
                    SEED,

                "architecture":
                    "separate_embeddings_then_concatenation",

                "reliability_weighting":
                    False,

                "cross_attention":
                    False,

                "test_used":
                    False,
            },

            BEST_MODEL_FILE
        )


        print(
            "*** NEW BEST MODEL SAVED ***"
        )


    else:

        epochs_without_improvement += 1


    if (
        epochs_without_improvement
        >=
        EARLY_STOPPING_PATIENCE
    ):

        print()

        print(
            "Early stopping triggered."
        )

        break


# =============================================================================
# SAVE HISTORY
# =============================================================================

history_df = pd.DataFrame(
    history
)


history_df.to_csv(

    TRAINING_HISTORY_FILE,

    index=False
)


# =============================================================================
# LOAD BEST MODEL
# =============================================================================

checkpoint = torch.load(

    BEST_MODEL_FILE,

    map_location=DEVICE,

    weights_only=False
)


model.load_state_dict(

    checkpoint[
        "model_state_dict"
    ]
)


model.eval()


best_validation = evaluate(

    model,

    val_loader
)


# =============================================================================
# CONVERT CLASS INDICES BACK TO GRADES
# =============================================================================

true_grades = np.asarray(
    [
        CLASS_TO_GRADE[
            int(value)
        ]
        for value in best_validation[
            "y_true"
        ]
    ]
)


predicted_grades = np.asarray(
    [
        CLASS_TO_GRADE[
            int(value)
        ]
        for value in best_validation[
            "y_pred"
        ]
    ]
)


probabilities = best_validation[
    "y_prob"
]


# =============================================================================
# CONFUSION MATRIX
# =============================================================================

cm = confusion_matrix(

    true_grades,

    predicted_grades,

    labels=[
        2,
        3,
        4,
    ]
)


# =============================================================================
# FINAL OUTPUT
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "BEST COMMON-EMBEDDING VALIDATION MODEL"
)

print(
    "=" * 80
)


print(
    f"Best epoch: "
    f"{checkpoint['epoch']}"
)


print()

print(
    f"Validation Accuracy: "
    f"{best_validation['accuracy']:.4f}"
)


print(
    f"Validation Balanced Accuracy: "
    f"{best_validation['balanced_accuracy']:.4f}"
)


print(
    f"Validation Macro-F1: "
    f"{best_validation['macro_f1']:.4f}"
)


print(
    f"Validation Weighted-F1: "
    f"{best_validation['weighted_f1']:.4f}"
)


print(
    f"Validation Macro-AUROC: "
    f"{best_validation['macro_auc']:.4f}"
)


print()

print(
    f"G2 Recall: "
    f"{best_validation['recalls'][0]:.4f}"
)


print(
    f"G3 Recall: "
    f"{best_validation['recalls'][1]:.4f}"
)


print(
    f"G4 Recall: "
    f"{best_validation['recalls'][2]:.4f}"
)


print()

print(
    f"G2 F1: "
    f"{best_validation['class_f1s'][0]:.4f}"
)


print(
    f"G3 F1: "
    f"{best_validation['class_f1s'][1]:.4f}"
)


print(
    f"G4 F1: "
    f"{best_validation['class_f1s'][2]:.4f}"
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

        true_grades,

        predicted_grades,

        labels=[
            2,
            3,
            4,
        ],

        target_names=[
            "Grade 2",
            "Grade 3",
            "Grade 4",
        ],

        zero_division=0
    )
)


# =============================================================================
# SAVE VALIDATION PREDICTIONS
# =============================================================================

prediction_df = pd.DataFrame(
    {

        "subject_id":
            expected_val_subjects,

        "true_grade":
            true_grades,

        "predicted_grade":
            predicted_grades,

        "prob_grade_2":
            probabilities[
                :,
                0
            ],

        "prob_grade_3":
            probabilities[
                :,
                1
            ],

        "prob_grade_4":
            probabilities[
                :,
                2
            ],

        "correct":
            (
                true_grades
                ==
                predicted_grades
            ).astype(
                int
            ),
    }
)


prediction_df.to_csv(

    VALIDATION_PREDICTIONS_FILE,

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
    VALIDATION_CONFUSION_FILE
)


# =============================================================================
# SAVE SUMMARY
# =============================================================================

summary_df = pd.DataFrame(
    [
        {

            "model":
                "Learned_Common_Embedding",

            "best_epoch":
                checkpoint[
                    "epoch"
                ],

            "train_n":
                len(
                    train_df
                ),

            "validation_n":
                len(
                    val_df
                ),

            "mri_input_dim":
                MRI_INPUT_DIM,

            "clinical_input_dim":
                CLINICAL_INPUT_DIM,

            "mri_embedding_dim":
                MRI_EMBED_DIM,

            "clinical_embedding_dim":
                CLINICAL_EMBED_DIM,

            "validation_accuracy":
                best_validation[
                    "accuracy"
                ],

            "validation_balanced_accuracy":
                best_validation[
                    "balanced_accuracy"
                ],

            "validation_macro_f1":
                best_validation[
                    "macro_f1"
                ],

            "validation_weighted_f1":
                best_validation[
                    "weighted_f1"
                ],

            "validation_macro_auc":
                best_validation[
                    "macro_auc"
                ],

            "grade2_recall":
                best_validation[
                    "recalls"
                ][
                    0
                ],

            "grade3_recall":
                best_validation[
                    "recalls"
                ][
                    1
                ],

            "grade4_recall":
                best_validation[
                    "recalls"
                ][
                    2
                ],

            "grade2_f1":
                best_validation[
                    "class_f1s"
                ][
                    0
                ],

            "grade3_f1":
                best_validation[
                    "class_f1s"
                ][
                    1
                ],

            "grade4_f1":
                best_validation[
                    "class_f1s"
                ][
                    2
                ],

            "reliability_weighting":
                False,

            "cross_attention":
                False,

            "test_used":
                False,
        }
    ]
)


summary_df.to_csv(

    VALIDATION_RESULTS_FILE,

    index=False
)


# =============================================================================
# BASELINE COMPARISON
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "VALIDATION BASELINE COMPARISON"
)

print(
    "=" * 80
)


print(
    "Clinical-only:"
)

print(
    "Macro-F1       = 0.6782"
)

print(
    "Balanced Acc.  = 0.7039"
)


print()

print(
    "MRI-only 29H:"
)

print(
    "Macro-F1       = 0.6270"
)

print(
    "Balanced Acc.  = 0.6310"
)


print()

print(
    "Simple concatenation:"
)

print(
    "Macro-F1       = 0.5917"
)

print(
    "Balanced Acc.  = 0.6250"
)


print()

print(
    "Learned common embedding:"
)

print(
    f"Macro-F1       = "
    f"{best_validation['macro_f1']:.4f}"
)

print(
    f"Balanced Acc.  = "
    f"{best_validation['balanced_accuracy']:.4f}"
)


print()

print(
    "HELD-OUT TEST SET HAS NOT BEEN USED."
)


print()

print(
    "=" * 80
)

print(
    "NOTEBOOK 34 COMPLETE"
)

print(
    "=" * 80
)


print()

print(
    "Saved:"
)


print(
    BEST_MODEL_FILE
)

print(
    TRAINING_HISTORY_FILE
)

print(
    VALIDATION_RESULTS_FILE
)

print(
    VALIDATION_PREDICTIONS_FILE
)

print(
    VALIDATION_CONFUSION_FILE
)


print(
    "=" * 80
)
