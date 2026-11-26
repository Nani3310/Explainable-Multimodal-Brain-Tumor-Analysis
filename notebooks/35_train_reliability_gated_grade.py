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

PREPROCESSING_BUNDLE_FILE = (
    PROJECT_ROOT
    / "models"
    / "mri_clinical_grade_simple_fusion_best.pkl"
)

COMMON_EMBEDDING_CHECKPOINT = (
    PROJECT_ROOT
    / "models"
    / "mri_clinical_grade_common_embedding_best.pth"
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
    / "mri_clinical_grade_reliability_gate_best.pth"
)

HISTORY_FILE = (
    RESULT_DIR
    / "mri_clinical_grade_reliability_gate_history.csv"
)

VALIDATION_SUMMARY_FILE = (
    RESULT_DIR
    / "mri_clinical_grade_reliability_gate_validation.csv"
)

VALIDATION_PREDICTIONS_FILE = (
    RESULT_DIR
    / "mri_clinical_grade_reliability_gate_validation_predictions.csv"
)

CONFUSION_FILE = (
    RESULT_DIR
    / "mri_clinical_grade_reliability_gate_validation_confusion_matrix.csv"
)

RELIABILITY_SUMMARY_FILE = (
    RESULT_DIR
    / "mri_clinical_grade_reliability_gate_weights_summary.csv"
)


# =============================================================================
# HYPERPARAMETERS
# =============================================================================

SEED = 42

BATCH_SIZE = 32

MAX_EPOCHS = 80

EARLY_STOPPING_PATIENCE = 15

GATE_LEARNING_RATE = 5e-4

WEIGHT_DECAY = 1e-4

MRI_EMBED_DIM = 64

CLINICAL_EMBED_DIM = 64

DROPOUT_MRI = 0.25

DROPOUT_CLINICAL = 0.20

DROPOUT_FUSION = 0.30

GATE_HIDDEN_DIM = 64

GATE_DROPOUT = 0.10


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

def normalize_name(name):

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

        for column in dataframe.columns
    }


    for candidate in candidate_names:

        candidate_normalized = normalize_name(
            candidate
        )


        if candidate_normalized in normalized_map:

            return normalized_map[
                candidate_normalized
            ]


    raise RuntimeError(
        f"Could not find column from "
        f"{candidate_names}\n\n"
        f"Available:\n{list(dataframe.columns)}"
    )


# =============================================================================
# HEADER
# =============================================================================

print(
    "=" * 80
)

print(
    "NOTEBOOK 35 — ADAPTIVE RELIABILITY-GATED MULTIMODAL GRADE MODEL"
)

print(
    "=" * 80
)

print()

print(
    "Notebook 34 common embeddings are LOCKED."
)

print(
    "MRI branch: FROZEN."
)

print(
    "Clinical branch: FROZEN."
)

print(
    "Fusion head: FROZEN."
)

print(
    "ONLY modality reliability gate is trained."
)

print()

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


# =============================================================================
# LOAD GRADE SPLITS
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


# =============================================================================
# SPLIT SAFETY
# =============================================================================

train_ids = set(
    train_df["subject_id"]
)

val_ids = set(
    val_df["subject_id"]
)

test_ids = set(
    test_df["subject_id"]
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
# LOAD PREPROCESSING FROM NOTEBOOK 32
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "LOADING LOCKED PREPROCESSING"
)

print(
    "=" * 80
)


preprocessing_bundle = joblib.load(
    PREPROCESSING_BUNDLE_FILE
)


mri_scaler = preprocessing_bundle[
    "mri_scaler"
]

mri_pca = preprocessing_bundle[
    "mri_pca"
]

clinical_preprocessor = preprocessing_bundle[
    "clinical_preprocessor"
]

fusion_scaler = preprocessing_bundle[
    "fusion_scaler"
]


NUMERIC_FEATURES = preprocessing_bundle[
    "clinical_numeric_features"
]


CATEGORICAL_FEATURES = preprocessing_bundle[
    "clinical_categorical_features"
]


print(
    "MRI scaler: LOCKED"
)

print(
    "MRI PCA: LOCKED"
)

print(
    "Clinical preprocessing: LOCKED"
)

print(
    "Elementwise fusion scaler: LOCKED"
)


# =============================================================================
# CLINICAL MASTER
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
    clinical_df["age"],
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
        if pd.notna(value)
        else np.nan
    )


# =============================================================================
# MERGE CLINICAL DATA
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


if len(train_df) != 346:

    raise RuntimeError(
        "Unexpected training row count."
    )


if len(val_df) != 74:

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
    "LOADING MRI FEATURES"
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


train_subjects = train_cache[
    "subject_id"
].astype(str)


val_subjects = val_cache[
    "subject_id"
].astype(str)


train_cache_grade = train_cache[
    "grade"
].astype(np.int64)


val_cache_grade = val_cache[
    "grade"
].astype(np.int64)


expected_train_subjects = train_df[
    "subject_id"
].astype(str).to_numpy()


expected_val_subjects = val_df[
    "subject_id"
].astype(str).to_numpy()


expected_train_grade = train_df[
    "grade"
].astype(int).to_numpy()


expected_val_grade = val_df[
    "grade"
].astype(int).to_numpy()


if not np.array_equal(
    train_subjects,
    expected_train_subjects
):

    raise RuntimeError(
        "Train MRI subject mismatch."
    )


if not np.array_equal(
    val_subjects,
    expected_val_subjects
):

    raise RuntimeError(
        "Validation MRI subject mismatch."
    )


if not np.array_equal(
    train_cache_grade,
    expected_train_grade
):

    raise RuntimeError(
        "Train grade mismatch."
    )


if not np.array_equal(
    val_cache_grade,
    expected_val_grade
):

    raise RuntimeError(
        "Validation grade mismatch."
    )


print(
    "MRI feature cache verification: PASSED"
)


# =============================================================================
# LOCKED MRI PROCESSING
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


# =============================================================================
# LOCKED CLINICAL PROCESSING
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


# =============================================================================
# SAME ELEMENTWISE SCALING USED BY NOTEBOOK 34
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


X_train_combined = fusion_scaler.transform(
    X_train_combined
)


X_val_combined = fusion_scaler.transform(
    X_val_combined
)


MRI_INPUT_DIM = (
    X_mri_train_pca.shape[1]
)


CLINICAL_INPUT_DIM = (
    X_clinical_train.shape[1]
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
    "MRI input dimension:",
    MRI_INPUT_DIM
)


print(
    "Clinical input dimension:",
    CLINICAL_INPUT_DIM
)


# =============================================================================
# LABELS
# =============================================================================

y_train = np.asarray(
    [
        GRADE_TO_CLASS[
            int(grade)
        ]
        for grade in expected_train_grade
    ],
    dtype=np.int64
)


y_val = np.asarray(
    [
        GRADE_TO_CLASS[
            int(grade)
        ]
        for grade in expected_val_grade
    ],
    dtype=np.int64
)


# =============================================================================
# CLASS WEIGHTS — IDENTICAL TO NOTEBOOK 34
# =============================================================================

class_counts = np.bincount(

    y_train,

    minlength=3
).astype(np.float64)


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


class_weights_tensor = torch.tensor(

    class_weights,

    dtype=torch.float32,

    device=DEVICE
)


print()

print(
    "Class weights:"
)


for index, grade in enumerate(
    GRADES
):

    print(
        f"G{grade}: "
        f"{class_weights[index]:.4f}"
    )


# =============================================================================
# DATASET
# =============================================================================

class MultimodalDataset(
    Dataset
):

    def __init__(
        self,
        mri,
        clinical,
        labels,
    ):

        self.mri = torch.tensor(
            mri,
            dtype=torch.float32
        )


        self.clinical = torch.tensor(
            clinical,
            dtype=torch.float32
        )


        self.labels = torch.tensor(
            labels,
            dtype=torch.long
        )


    def __len__(self):

        return len(
            self.labels
        )


    def __getitem__(
        self,
        index,
    ):

        return (
            self.mri[index],
            self.clinical[index],
            self.labels[index],
        )


train_dataset = MultimodalDataset(

    X_mri_train,

    X_clinical_train,

    y_train
)


val_dataset = MultimodalDataset(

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
# RELIABILITY-GATED MODEL
# =============================================================================

class ReliabilityGatedGradeNet(
    nn.Module
):

    def __init__(
        self,
        mri_input_dim,
        clinical_input_dim,
    ):

        super().__init__()


        # ---------------------------------------------------------------------
        # IDENTICAL TO NOTEBOOK 34
        # ---------------------------------------------------------------------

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


        self.fusion_head = nn.Sequential(

            nn.Linear(
                MRI_EMBED_DIM
                +
                CLINICAL_EMBED_DIM,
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


        # ---------------------------------------------------------------------
        # NEW IN NOTEBOOK 35
        # ---------------------------------------------------------------------

        self.reliability_gate = nn.Sequential(

            nn.Linear(
                MRI_EMBED_DIM
                +
                CLINICAL_EMBED_DIM,
                GATE_HIDDEN_DIM
            ),

            nn.LayerNorm(
                GATE_HIDDEN_DIM
            ),

            nn.GELU(),

            nn.Dropout(
                GATE_DROPOUT
            ),

            nn.Linear(
                GATE_HIDDEN_DIM,
                2
            ),
        )


        # ---------------------------------------------------------------------
        # Force initial alpha = [0.5, 0.5]
        # ---------------------------------------------------------------------

        final_gate_layer = (
            self.reliability_gate[
                -1
            ]
        )


        nn.init.zeros_(
            final_gate_layer.weight
        )


        nn.init.zeros_(
            final_gate_layer.bias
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


        gate_input = torch.cat(

            [
                mri_embedding,
                clinical_embedding,
            ],

            dim=1
        )


        reliability_logits = (
            self.reliability_gate(
                gate_input
            )
        )


        alpha = torch.softmax(

            reliability_logits,

            dim=1
        )


        alpha_mri = alpha[
            :,
            0:1
        ]


        alpha_clinical = alpha[
            :,
            1:2
        ]


        # ---------------------------------------------------------------------
        # Factor 2 preserves Notebook-34 representation when alpha=.5/.5
        # ---------------------------------------------------------------------

        weighted_mri = (
            2.0
            *
            alpha_mri
            *
            mri_embedding
        )


        weighted_clinical = (
            2.0
            *
            alpha_clinical
            *
            clinical_embedding
        )


        fused = torch.cat(

            [
                weighted_mri,
                weighted_clinical,
            ],

            dim=1
        )


        logits = self.fusion_head(
            fused
        )


        return (
            logits,
            alpha,
            mri_embedding,
            clinical_embedding,
        )


# =============================================================================
# INITIALIZE MODEL
# =============================================================================

model = ReliabilityGatedGradeNet(

    MRI_INPUT_DIM,

    CLINICAL_INPUT_DIM,
)


# =============================================================================
# LOAD NOTEBOOK-34 WEIGHTS
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "LOADING NOTEBOOK-34 COMMON EMBEDDING"
)

print(
    "=" * 80
)


common_checkpoint = torch.load(

    COMMON_EMBEDDING_CHECKPOINT,

    map_location="cpu",

    weights_only=False
)


common_state = common_checkpoint[
    "model_state_dict"
]


current_state = model.state_dict()


loaded_keys = []


for key, value in common_state.items():

    if (
        key in current_state
        and
        current_state[
            key
        ].shape
        ==
        value.shape
    ):

        current_state[
            key
        ] = value

        loaded_keys.append(
            key
        )


model.load_state_dict(
    current_state
)


print(
    f"Loaded Notebook-34 tensors: "
    f"{len(loaded_keys)}"
)


print(
    "Notebook-34 best epoch:",
    common_checkpoint[
        "epoch"
    ]
)


print(
    "Notebook-34 Macro-F1:",
    f"{common_checkpoint['validation_macro_f1']:.4f}"
)


# =============================================================================
# FREEZE BASE MODEL
# =============================================================================

for parameter in model.mri_branch.parameters():

    parameter.requires_grad = False


for parameter in model.clinical_branch.parameters():

    parameter.requires_grad = False


for parameter in model.fusion_head.parameters():

    parameter.requires_grad = False


for parameter in model.reliability_gate.parameters():

    parameter.requires_grad = True


model = model.to(
    DEVICE
)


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
    "TRAINABLE PARAMETER CHECK"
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
    "Only reliability gate trainable: YES"
)


# =============================================================================
# LOSS
# =============================================================================

criterion = nn.CrossEntropyLoss(

    weight=
        class_weights_tensor
)


# =============================================================================
# OPTIMIZER — GATE ONLY
# =============================================================================

optimizer = torch.optim.AdamW(

    model.reliability_gate.parameters(),

    lr=GATE_LEARNING_RATE,

    weight_decay=WEIGHT_DECAY,
)


# =============================================================================
# EVALUATION
# =============================================================================

def evaluate(
    model,
    loader,
):

    model.eval()


    losses = []

    y_true_list = []

    y_pred_list = []

    probability_list = []

    alpha_list = []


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


            (
                logits,
                alpha,
                _,
                _
            ) = model(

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


            y_true_list.extend(

                labels
                .cpu()
                .numpy()
                .tolist()
            )


            y_pred_list.extend(

                predictions
                .cpu()
                .numpy()
                .tolist()
            )


            probability_list.extend(

                probabilities
                .cpu()
                .numpy()
                .tolist()
            )


            alpha_list.extend(

                alpha
                .cpu()
                .numpy()
                .tolist()
            )


    y_true = np.asarray(
        y_true_list,
        dtype=np.int64
    )


    y_pred = np.asarray(
        y_pred_list,
        dtype=np.int64
    )


    y_prob = np.asarray(
        probability_list,
        dtype=np.float64
    )


    alpha = np.asarray(
        alpha_list,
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

        "alpha":
            alpha,
    }


# =============================================================================
# EPOCH ZERO — MUST REPRODUCE NOTEBOOK 34
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "EPOCH 0 — EQUAL-WEIGHT INITIALIZATION CHECK"
)

print(
    "=" * 80
)


initial_validation = evaluate(

    model,

    val_loader
)


print(
    f"Macro-F1: "
    f"{initial_validation['macro_f1']:.4f}"
)


print(
    f"Balanced Accuracy: "
    f"{initial_validation['balanced_accuracy']:.4f}"
)


print(
    f"Macro-AUROC: "
    f"{initial_validation['macro_auc']:.4f}"
)


print(
    "Mean MRI weight:",
    f"{initial_validation['alpha'][:, 0].mean():.4f}"
)


print(
    "Mean Clinical weight:",
    f"{initial_validation['alpha'][:, 1].mean():.4f}"
)


if (
    abs(
        initial_validation[
            "macro_f1"
        ]
        -
        common_checkpoint[
            "validation_macro_f1"
        ]
    )
    >
    1e-6
):

    raise RuntimeError(
        "Epoch-0 reliability model does not "
        "reproduce Notebook 34."
    )


print()

print(
    "Notebook-34 reproduction: PASSED"
)


# =============================================================================
# INITIAL BEST = EPOCH ZERO
# =============================================================================

best_macro_f1 = initial_validation[
    "macro_f1"
]


best_balanced_accuracy = initial_validation[
    "balanced_accuracy"
]


best_epoch = 0


torch.save(
    {

        "epoch":
            0,

        "model_state_dict":
            model.state_dict(),

        "validation_macro_f1":
            initial_validation[
                "macro_f1"
            ],

        "validation_balanced_accuracy":
            initial_validation[
                "balanced_accuracy"
            ],

        "validation_accuracy":
            initial_validation[
                "accuracy"
            ],

        "validation_macro_auc":
            initial_validation[
                "macro_auc"
            ],

        "grade2_recall":
            initial_validation[
                "recalls"
            ][0],

        "grade3_recall":
            initial_validation[
                "recalls"
            ][1],

        "grade4_recall":
            initial_validation[
                "recalls"
            ][2],

        "mean_alpha_mri":
            initial_validation[
                "alpha"
            ][:, 0].mean(),

        "mean_alpha_clinical":
            initial_validation[
                "alpha"
            ][:, 1].mean(),

        "architecture":
            "frozen_common_embedding_plus_adaptive_reliability_gate",

        "base_model":
            "Notebook_34",

        "cross_attention":
            False,

        "test_used":
            False,
    },

    BEST_MODEL_FILE
)


# =============================================================================
# TRAIN RELIABILITY GATE
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "TRAINING RELIABILITY GATE"
)

print(
    "=" * 80
)


history = []


history.append(
    {

        "epoch":
            0,

        "train_loss":
            np.nan,

        "validation_loss":
            initial_validation[
                "loss"
            ],

        "validation_accuracy":
            initial_validation[
                "accuracy"
            ],

        "validation_balanced_accuracy":
            initial_validation[
                "balanced_accuracy"
            ],

        "validation_macro_f1":
            initial_validation[
                "macro_f1"
            ],

        "validation_macro_auc":
            initial_validation[
                "macro_auc"
            ],

        "grade2_recall":
            initial_validation[
                "recalls"
            ][0],

        "grade3_recall":
            initial_validation[
                "recalls"
            ][1],

        "grade4_recall":
            initial_validation[
                "recalls"
            ][2],

        "mean_alpha_mri":
            initial_validation[
                "alpha"
            ][:, 0].mean(),

        "mean_alpha_clinical":
            initial_validation[
                "alpha"
            ][:, 1].mean(),

        "std_alpha_mri":
            initial_validation[
                "alpha"
            ][:, 0].std(),

        "std_alpha_clinical":
            initial_validation[
                "alpha"
            ][:, 1].std(),
    }
)


epochs_without_improvement = 0


for epoch in range(
    1,
    MAX_EPOCHS + 1
):

    # =========================================================================
    # IMPORTANT:
    # keep frozen base model deterministic.
    # =========================================================================

    model.eval()

    model.reliability_gate.train()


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


        (
            logits,
            _,
            _,
            _
        ) = model(

            mri,

            clinical
        )


        loss = criterion(

            logits,

            labels
        )


        loss.backward()


        torch.nn.utils.clip_grad_norm_(

            model.reliability_gate.parameters(),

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


    mean_mri_weight = float(
        validation[
            "alpha"
        ][:, 0].mean()
    )


    mean_clinical_weight = float(
        validation[
            "alpha"
        ][:, 1].mean()
    )


    std_mri_weight = float(
        validation[
            "alpha"
        ][:, 0].std()
    )


    std_clinical_weight = float(
        validation[
            "alpha"
        ][:, 1].std()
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

            "validation_macro_auc":
                validation[
                    "macro_auc"
                ],

            "grade2_recall":
                validation[
                    "recalls"
                ][0],

            "grade3_recall":
                validation[
                    "recalls"
                ][1],

            "grade4_recall":
                validation[
                    "recalls"
                ][2],

            "mean_alpha_mri":
                mean_mri_weight,

            "mean_alpha_clinical":
                mean_clinical_weight,

            "std_alpha_mri":
                std_mri_weight,

            "std_alpha_clinical":
                std_clinical_weight,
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


    print(
        f"Mean α MRI:      "
        f"{mean_mri_weight:.4f}"
    )


    print(
        f"Mean α Clinical: "
        f"{mean_clinical_weight:.4f}"
    )


    # =========================================================================
    # SAME MODEL-SELECTION RULE AS NOTEBOOK 34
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

        best_macro_f1 = validation[
            "macro_f1"
        ]


        best_balanced_accuracy = validation[
            "balanced_accuracy"
        ]


        best_epoch = epoch


        epochs_without_improvement = 0


        torch.save(
            {

                "epoch":
                    epoch,

                "model_state_dict":
                    model.state_dict(),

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
                    ][0],

                "grade3_recall":
                    validation[
                        "recalls"
                    ][1],

                "grade4_recall":
                    validation[
                        "recalls"
                    ][2],

                "mean_alpha_mri":
                    mean_mri_weight,

                "mean_alpha_clinical":
                    mean_clinical_weight,

                "architecture":
                    "frozen_common_embedding_plus_adaptive_reliability_gate",

                "base_model":
                    "Notebook_34",

                "cross_attention":
                    False,

                "test_used":
                    False,
            },

            BEST_MODEL_FILE
        )


        print(
            "*** NEW BEST RELIABILITY MODEL SAVED ***"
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

    HISTORY_FILE,

    index=False
)


# =============================================================================
# LOAD BEST CHECKPOINT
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


best_validation = evaluate(

    model,

    val_loader
)


# =============================================================================
# CONVERT LABELS BACK TO GRADE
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


alpha = best_validation[
    "alpha"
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
# FINAL RESULTS
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "BEST RELIABILITY-GATED VALIDATION MODEL"
)

print(
    "=" * 80
)


print(
    "Best epoch:",
    best_checkpoint[
        "epoch"
    ]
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
    "Mean MRI weight:",
    f"{alpha[:, 0].mean():.4f}"
)


print(
    "Mean Clinical weight:",
    f"{alpha[:, 1].mean():.4f}"
)


print(
    "MRI weight std:",
    f"{alpha[:, 0].std():.4f}"
)


print(
    "Clinical weight std:",
    f"{alpha[:, 1].std():.4f}"
)


print(
    "MRI weight range:",
    f"{alpha[:, 0].min():.4f}",
    "to",
    f"{alpha[:, 0].max():.4f}"
)


print(
    "Clinical weight range:",
    f"{alpha[:, 1].min():.4f}",
    "to",
    f"{alpha[:, 1].max():.4f}"
)


print()

print(
    "Confusion Matrix:"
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
# SAVE PATIENT-LEVEL OUTPUT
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

        "alpha_mri":
            alpha[
                :,
                0
            ],

        "alpha_clinical":
            alpha[
                :,
                1
            ],

        "correct":
            (
                true_grades
                ==
                predicted_grades
            ).astype(int),
    }
)


prediction_df.to_csv(

    VALIDATION_PREDICTIONS_FILE,

    index=False
)


# =============================================================================
# RELIABILITY WEIGHT SUMMARY BY TRUE GRADE
# =============================================================================

weight_rows = []


for grade in [
    2,
    3,
    4,
]:

    mask = (
        true_grades
        ==
        grade
    )


    weight_rows.append(
        {

            "group":
                f"Grade_{grade}",

            "n":
                int(
                    mask.sum()
                ),

            "mean_alpha_mri":
                float(
                    alpha[
                        mask,
                        0
                    ].mean()
                ),

            "std_alpha_mri":
                float(
                    alpha[
                        mask,
                        0
                    ].std()
                ),

            "mean_alpha_clinical":
                float(
                    alpha[
                        mask,
                        1
                    ].mean()
                ),

            "std_alpha_clinical":
                float(
                    alpha[
                        mask,
                        1
                    ].std()
                ),
        }
    )


weight_rows.append(
    {

        "group":
            "Overall",

        "n":
            len(
                true_grades
            ),

        "mean_alpha_mri":
            float(
                alpha[
                    :,
                    0
                ].mean()
            ),

        "std_alpha_mri":
            float(
                alpha[
                    :,
                    0
                ].std()
            ),

        "mean_alpha_clinical":
            float(
                alpha[
                    :,
                    1
                ].mean()
            ),

        "std_alpha_clinical":
            float(
                alpha[
                    :,
                    1
                ].std()
            ),
    }
)


weight_summary_df = pd.DataFrame(
    weight_rows
)


weight_summary_df.to_csv(

    RELIABILITY_SUMMARY_FILE,

    index=False
)


# =============================================================================
# CONFUSION MATRIX SAVE
# =============================================================================

pd.DataFrame(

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
).to_csv(
    CONFUSION_FILE
)


# =============================================================================
# SUMMARY SAVE
# =============================================================================

summary_df = pd.DataFrame(
    [
        {

            "model":
                "Adaptive_Reliability_Gated_Common_Embedding",

            "best_epoch":
                best_checkpoint[
                    "epoch"
                ],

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
                ][0],

            "grade3_recall":
                best_validation[
                    "recalls"
                ][1],

            "grade4_recall":
                best_validation[
                    "recalls"
                ][2],

            "grade2_f1":
                best_validation[
                    "class_f1s"
                ][0],

            "grade3_f1":
                best_validation[
                    "class_f1s"
                ][1],

            "grade4_f1":
                best_validation[
                    "class_f1s"
                ][2],

            "mean_alpha_mri":
                alpha[
                    :,
                    0
                ].mean(),

            "mean_alpha_clinical":
                alpha[
                    :,
                    1
                ].mean(),

            "base_branches_frozen":
                True,

            "fusion_head_frozen":
                True,

            "reliability_gate_trained":
                True,

            "cross_attention":
                False,

            "test_used":
                False,
        }
    ]
)


summary_df.to_csv(

    VALIDATION_SUMMARY_FILE,

    index=False
)


# =============================================================================
# COMPARISON
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "NOVELTY PROGRESSION"
)

print(
    "=" * 80
)


print(
    "Simple concatenation:"
)

print(
    "Macro-F1      = 0.5917"
)

print(
    "Balanced Acc. = 0.6250"
)


print()

print(
    "Common embedding — Notebook 34:"
)

print(
    "Macro-F1      = 0.7329"
)

print(
    "Balanced Acc. = 0.7202"
)


print()

print(
    "Reliability gated — Notebook 35:"
)

print(
    f"Macro-F1      = "
    f"{best_validation['macro_f1']:.4f}"
)

print(
    f"Balanced Acc. = "
    f"{best_validation['balanced_accuracy']:.4f}"
)


print()

print(
    "Held-out test set used: NO"
)


print()

print(
    "=" * 80
)

print(
    "NOTEBOOK 35 COMPLETE"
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
    HISTORY_FILE
)

print(
    VALIDATION_SUMMARY_FILE
)

print(
    VALIDATION_PREDICTIONS_FILE
)

print(
    CONFUSION_FILE
)

print(
    RELIABILITY_SUMMARY_FILE
)
