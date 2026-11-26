from pathlib import Path
import random

import joblib
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    confusion_matrix,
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
    / "mri_clinical_grade_degradation_aware_reliability_best.pth"
)

HISTORY_FILE = (
    RESULT_DIR
    / "mri_clinical_grade_degradation_aware_history.csv"
)

SUMMARY_FILE = (
    RESULT_DIR
    / "mri_clinical_grade_degradation_aware_validation_summary.csv"
)

CONDITION_SUMMARY_FILE = (
    RESULT_DIR
    / "mri_clinical_grade_degradation_aware_condition_summary.csv"
)

PREDICTIONS_FILE = (
    RESULT_DIR
    / "mri_clinical_grade_degradation_aware_validation_predictions.csv"
)

CLEAN_CONFUSION_FILE = (
    RESULT_DIR
    / "mri_clinical_grade_degradation_aware_clean_confusion_matrix.csv"
)


# =============================================================================
# HYPERPARAMETERS
# =============================================================================

SEED = 42

BATCH_SIZE = 32

MAX_EPOCHS = 100

EARLY_STOPPING_PATIENCE = 20

GATE_LEARNING_RATE = 5e-4

FUSION_LEARNING_RATE = 1e-4

WEIGHT_DECAY = 1e-4

RELIABILITY_LOSS_WEIGHT = 0.50

CLEAN_F1_TOLERANCE = 0.03


# =============================================================================
# EMBEDDING ARCHITECTURE — IDENTICAL TO NOTEBOOK 34
# =============================================================================

MRI_EMBED_DIM = 64

CLINICAL_EMBED_DIM = 64

DROPOUT_MRI = 0.25

DROPOUT_CLINICAL = 0.20

DROPOUT_FUSION = 0.30

GATE_HIDDEN_DIM = 64

GATE_DROPOUT = 0.10


# =============================================================================
# CONTROLLED DEGRADATION SETTINGS
#
# Inputs have already been standardized.
#
# Zero therefore corresponds approximately to a neutral / mean-like value.
# =============================================================================

MRI_MASK_RATE = 0.35

MRI_NOISE_STD = 0.75

CLINICAL_MASK_RATE = 0.30

CLINICAL_NOISE_STD = 0.50


# =============================================================================
# CONDITIONS
# =============================================================================

CLEAN = 0

MRI_DEGRADED = 1

CLINICAL_DEGRADED = 2

MRI_MISSING = 3

CLINICAL_MISSING = 4


CONDITION_NAMES = {

    CLEAN:
        "clean",

    MRI_DEGRADED:
        "mri_degraded",

    CLINICAL_DEGRADED:
        "clinical_degraded",

    MRI_MISSING:
        "mri_missing",

    CLINICAL_MISSING:
        "clinical_missing",
}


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

        candidate_normalized = normalize_name(
            candidate
        )


        if candidate_normalized in normalized_map:

            return normalized_map[
                candidate_normalized
            ]


    raise RuntimeError(

        "Could not find required column.\n"

        f"Tried: {candidate_names}\n\n"

        f"Available:\n"
        f"{list(dataframe.columns)}"
    )


# =============================================================================
# HEADER
# =============================================================================

print(
    "=" * 80
)

print(
    "NOTEBOOK 35B — DEGRADATION-AWARE RELIABILITY FUSION FOR GRADE"
)

print(
    "=" * 80
)


print()

print(
    "Frozen:"
)

print(
    "  MRI embedding branch"
)

print(
    "  Clinical embedding branch"
)


print()

print(
    "Trainable:"
)

print(
    "  Reliability gate"
)

print(
    "  Fusion classification head"
)


print()

print(
    "Training conditions:"
)

print(
    "  1. Clean MRI + Clean Clinical"
)

print(
    "  2. Degraded MRI + Clean Clinical"
)

print(
    "  3. Clean MRI + Degraded Clinical"
)

print(
    "  4. Missing MRI + Clean Clinical"
)

print(
    "  5. Clean MRI + Missing Clinical"
)


print()

print(
    "HELD-OUT TEST SET WILL NOT BE EVALUATED."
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
# LOAD LOCKED PREPROCESSING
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
    "Clinical preprocessor: LOCKED"
)

print(
    "Input feature scaler: LOCKED"
)


# =============================================================================
# LOAD CLINICAL DATA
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


train_cache_grade = train_cache[
    "grade"
].astype(
    np.int64
)


val_cache_grade = val_cache[
    "grade"
].astype(
    np.int64
)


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


expected_train_grade = (
    train_df[
        "grade"
    ]
    .astype(int)
    .to_numpy()
)


expected_val_grade = (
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
    "MRI cache verification: PASSED"
)


# =============================================================================
# LOCKED MRI PREPROCESSING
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
# LOCKED CLINICAL PREPROCESSING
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
# SAME FINAL INPUT SCALING USED BY NOTEBOOK 34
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
].astype(
    np.float32
)


X_clinical_train = X_train_combined[
    :,
    MRI_INPUT_DIM:
].astype(
    np.float32
)


X_mri_val = X_val_combined[
    :,
    :MRI_INPUT_DIM
].astype(
    np.float32
)


X_clinical_val = X_val_combined[
    :,
    MRI_INPUT_DIM:
].astype(
    np.float32
)


print()

print(
    "MRI input shape:",
    X_mri_train.shape
)


print(
    "Clinical input shape:",
    X_clinical_train.shape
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
# CLASS WEIGHTS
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
    "CLASS WEIGHTS"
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


train_dataset = MultimodalDataset(

    X_mri_train,

    X_clinical_train,

    y_train
)


train_loader = DataLoader(

    train_dataset,

    batch_size=BATCH_SIZE,

    shuffle=True,

    num_workers=0,
)


# =============================================================================
# MODEL
# =============================================================================

class DegradationAwareReliabilityNet(
    nn.Module
):

    def __init__(
        self,
        mri_input_dim,
        clinical_input_dim,
    ):

        super().__init__()


        # ---------------------------------------------------------------------
        # NOTEBOOK 34 MRI BRANCH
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


        # ---------------------------------------------------------------------
        # NOTEBOOK 34 CLINICAL BRANCH
        # ---------------------------------------------------------------------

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


        # ---------------------------------------------------------------------
        # NOTEBOOK 34 FUSION HEAD
        # ---------------------------------------------------------------------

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
        # RELIABILITY GATE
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
        # Start at 50 / 50
        # ---------------------------------------------------------------------

        nn.init.zeros_(
            self.reliability_gate[
                -1
            ].weight
        )


        nn.init.zeros_(
            self.reliability_gate[
                -1
            ].bias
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
        # 2x keeps equal weighting identical to Notebook 34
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

model = DegradationAwareReliabilityNet(

    MRI_INPUT_DIM,

    CLINICAL_INPUT_DIM,
)


# =============================================================================
# LOAD NOTEBOOK 34 WEIGHTS
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "LOADING NOTEBOOK 34 COMMON-EMBEDDING MODEL"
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
    "Notebook-34 validation Macro-F1:",
    f"{common_checkpoint['validation_macro_f1']:.4f}"
)


# =============================================================================
# FREEZE ENCODERS
#
# Unlike Notebook 35:
#
#   encoder branches = frozen
#   gate             = trainable
#   fusion head      = trainable
# =============================================================================

for parameter in model.mri_branch.parameters():

    parameter.requires_grad = False


for parameter in model.clinical_branch.parameters():

    parameter.requires_grad = False


for parameter in model.reliability_gate.parameters():

    parameter.requires_grad = True


for parameter in model.fusion_head.parameters():

    parameter.requires_grad = True


model = model.to(
    DEVICE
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


total_parameters = sum(

    parameter.numel()

    for parameter in model.parameters()
)


trainable_parameters = sum(

    parameter.numel()

    for parameter in model.parameters()

    if parameter.requires_grad
)


print(
    f"Total parameters:     "
    f"{total_parameters:,}"
)


print(
    f"Trainable parameters: "
    f"{trainable_parameters:,}"
)


print()

print(
    "MRI branch frozen: YES"
)

print(
    "Clinical branch frozen: YES"
)

print(
    "Reliability gate trainable: YES"
)

print(
    "Fusion head trainable: YES"
)


# =============================================================================
# LOSS + OPTIMIZER
# =============================================================================

classification_criterion = nn.CrossEntropyLoss(

    weight=
        class_weights_tensor
)


optimizer = torch.optim.AdamW(
    [

        {
            "params":
                model.reliability_gate.parameters(),

            "lr":
                GATE_LEARNING_RATE,
        },

        {
            "params":
                model.fusion_head.parameters(),

            "lr":
                FUSION_LEARNING_RATE,
        },
    ],

    weight_decay=
        WEIGHT_DECAY,
)


# =============================================================================
# TRAINING CORRUPTION
# =============================================================================

def degrade_tensor(
    tensor,
    mask_rate,
    noise_std,
):

    corrupted = tensor.clone()


    mask = (

        torch.rand_like(
            corrupted
        )

        <

        mask_rate
    )


    noise = (

        torch.randn_like(
            corrupted
        )

        *

        noise_std
    )


    corrupted = torch.where(

        mask,

        torch.zeros_like(
            corrupted
        ),

        corrupted
        +
        noise
    )


    return corrupted


# =============================================================================
# EXPAND EACH TRAINING BATCH TO ALL FIVE CONDITIONS
# =============================================================================

def build_augmented_training_batch(
    mri,
    clinical,
    labels,
):

    batch_size = mri.shape[
        0
    ]


    # -------------------------------------------------------------------------
    # Degraded versions
    # -------------------------------------------------------------------------

    mri_degraded = degrade_tensor(

        mri,

        MRI_MASK_RATE,

        MRI_NOISE_STD
    )


    clinical_degraded = degrade_tensor(

        clinical,

        CLINICAL_MASK_RATE,

        CLINICAL_NOISE_STD
    )


    # -------------------------------------------------------------------------
    # Five conditions
    # -------------------------------------------------------------------------

    augmented_mri = torch.cat(
        [

            # Clean
            mri,

            # MRI degraded
            mri_degraded,

            # Clinical degraded
            mri,

            # MRI missing
            torch.zeros_like(
                mri
            ),

            # Clinical missing
            mri,
        ],

        dim=0
    )


    augmented_clinical = torch.cat(
        [

            # Clean
            clinical,

            # MRI degraded
            clinical,

            # Clinical degraded
            clinical_degraded,

            # MRI missing
            clinical,

            # Clinical missing
            torch.zeros_like(
                clinical
            ),
        ],

        dim=0
    )


    augmented_labels = labels.repeat(
        5
    )


    condition = torch.cat(
        [

            torch.full(
                (batch_size,),
                CLEAN,
                device=DEVICE,
                dtype=torch.long
            ),

            torch.full(
                (batch_size,),
                MRI_DEGRADED,
                device=DEVICE,
                dtype=torch.long
            ),

            torch.full(
                (batch_size,),
                CLINICAL_DEGRADED,
                device=DEVICE,
                dtype=torch.long
            ),

            torch.full(
                (batch_size,),
                MRI_MISSING,
                device=DEVICE,
                dtype=torch.long
            ),

            torch.full(
                (batch_size,),
                CLINICAL_MISSING,
                device=DEVICE,
                dtype=torch.long
            ),
        ],

        dim=0
    )


    return (

        augmented_mri,

        augmented_clinical,

        augmented_labels,

        condition,
    )


# =============================================================================
# RELIABILITY TARGETS
#
# Clean samples do NOT receive direct reliability supervision.
#
# Only synthetically degraded / missing modalities have known reliability
# targets.
# =============================================================================

def reliability_supervision_loss(
    alpha,
    condition,
):

    target = torch.zeros_like(
        alpha
    )


    supervision_mask = (
        condition
        !=
        CLEAN
    )


    # -------------------------------------------------------------------------
    # MRI degraded -> trust clinical more
    # -------------------------------------------------------------------------

    mask = (
        condition
        ==
        MRI_DEGRADED
    )


    target[
        mask,
        0
    ] = 0.25


    target[
        mask,
        1
    ] = 0.75


    # -------------------------------------------------------------------------
    # Clinical degraded -> trust MRI more
    # -------------------------------------------------------------------------

    mask = (
        condition
        ==
        CLINICAL_DEGRADED
    )


    target[
        mask,
        0
    ] = 0.75


    target[
        mask,
        1
    ] = 0.25


    # -------------------------------------------------------------------------
    # MRI missing
    # -------------------------------------------------------------------------

    mask = (
        condition
        ==
        MRI_MISSING
    )


    target[
        mask,
        0
    ] = 0.05


    target[
        mask,
        1
    ] = 0.95


    # -------------------------------------------------------------------------
    # Clinical missing
    # -------------------------------------------------------------------------

    mask = (
        condition
        ==
        CLINICAL_MISSING
    )


    target[
        mask,
        0
    ] = 0.95


    target[
        mask,
        1
    ] = 0.05


    reliability_loss = F.mse_loss(

        alpha[
            supervision_mask
        ],

        target[
            supervision_mask
        ]
    )


    return reliability_loss


# =============================================================================
# DETERMINISTIC VALIDATION CORRUPTION
# =============================================================================

def deterministic_degrade(
    array,
    mask_rate,
    noise_std,
    seed,
):

    rng = np.random.default_rng(
        seed
    )


    output = array.copy().astype(
        np.float32
    )


    mask = (

        rng.random(
            output.shape
        )

        <

        mask_rate
    )


    noise = rng.normal(

        loc=0.0,

        scale=noise_std,

        size=output.shape
    ).astype(
        np.float32
    )


    output = np.where(

        mask,

        0.0,

        output
        +
        noise
    )


    return output.astype(
        np.float32
    )


# =============================================================================
# FIXED VALIDATION CONDITIONS
# =============================================================================

X_mri_val_degraded = deterministic_degrade(

    X_mri_val,

    MRI_MASK_RATE,

    MRI_NOISE_STD,

    SEED + 101
)


X_clinical_val_degraded = deterministic_degrade(

    X_clinical_val,

    CLINICAL_MASK_RATE,

    CLINICAL_NOISE_STD,

    SEED + 202
)


VALIDATION_CONDITIONS = {

    "clean":
        (
            X_mri_val,
            X_clinical_val
        ),

    "mri_degraded":
        (
            X_mri_val_degraded,
            X_clinical_val
        ),

    "clinical_degraded":
        (
            X_mri_val,
            X_clinical_val_degraded
        ),

    "mri_missing":
        (
            np.zeros_like(
                X_mri_val
            ),
            X_clinical_val
        ),

    "clinical_missing":
        (
            X_mri_val,
            np.zeros_like(
                X_clinical_val
            )
        ),
}


# =============================================================================
# VALIDATION FUNCTION
# =============================================================================

def evaluate_condition(
    model,
    mri_array,
    clinical_array,
    labels,
):

    dataset = MultimodalDataset(

        mri_array,

        clinical_array,

        labels
    )


    loader = DataLoader(

        dataset,

        batch_size=BATCH_SIZE,

        shuffle=False,

        num_workers=0,
    )


    model.eval()


    true_list = []

    pred_list = []

    probability_list = []

    alpha_list = []


    with torch.no_grad():

        for (
            mri,
            clinical,
            target
        ) in loader:

            mri = mri.to(
                DEVICE
            )


            clinical = clinical.to(
                DEVICE
            )


            target = target.to(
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


            probability = torch.softmax(

                logits,

                dim=1
            )


            prediction = torch.argmax(

                probability,

                dim=1
            )


            true_list.extend(

                target
                .cpu()
                .numpy()
                .tolist()
            )


            pred_list.extend(

                prediction
                .cpu()
                .numpy()
                .tolist()
            )


            probability_list.extend(

                probability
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
        true_list,
        dtype=np.int64
    )


    y_pred = np.asarray(
        pred_list,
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


    class_f1 = f1_score(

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

        "class_f1":
            class_f1,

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
# ALL VALIDATION CONDITIONS
# =============================================================================

def evaluate_all_conditions(
    model
):

    output = {}


    for (
        condition_name,
        (
            mri_array,
            clinical_array
        )
    ) in VALIDATION_CONDITIONS.items():

        output[
            condition_name
        ] = evaluate_condition(

            model,

            mri_array,

            clinical_array,

            y_val
        )


    return output


# =============================================================================
# EPOCH ZERO SANITY CHECK
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "EPOCH 0 — NOTEBOOK 34 REPRODUCTION + ROBUSTNESS BASELINE"
)

print(
    "=" * 80
)


model.eval()


epoch0 = evaluate_all_conditions(
    model
)


clean0 = epoch0[
    "clean"
]


print()

print(
    "CLEAN CONDITION"
)


print(
    f"Macro-F1:      "
    f"{clean0['macro_f1']:.4f}"
)


print(
    f"Balanced Acc.: "
    f"{clean0['balanced_accuracy']:.4f}"
)


print(
    f"Macro-AUROC:   "
    f"{clean0['macro_auc']:.4f}"
)


print(
    f"Mean α MRI:      "
    f"{clean0['alpha'][:, 0].mean():.4f}"
)


print(
    f"Mean α Clinical: "
    f"{clean0['alpha'][:, 1].mean():.4f}"
)


if (
    abs(
        clean0[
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

        "Epoch-0 model does not reproduce "
        "Notebook 34."
    )


print()

print(
    "Notebook-34 reproduction: PASSED"
)


print()

print(
    "Initial robustness:"
)


for condition_name, metrics in epoch0.items():

    print(

        f"{condition_name:20s} "
        f"Macro-F1={metrics['macro_f1']:.4f}  "
        f"BalAcc={metrics['balanced_accuracy']:.4f}  "
        f"αMRI={metrics['alpha'][:, 0].mean():.4f}  "
        f"αClin={metrics['alpha'][:, 1].mean():.4f}"
    )


# =============================================================================
# MODEL SELECTION RULE
#
# Purpose of Notebook 35B = robustness/reliability.
#
# Requirement:
#   Clean Macro-F1 must remain within 0.03 of Notebook 34.
#
# Among eligible models:
#   maximize mean Macro-F1 across the FOUR degraded/missing conditions.
#
# Tie-break:
#   higher clean Macro-F1.
# =============================================================================

BASE_CLEAN_F1 = float(

    common_checkpoint[
        "validation_macro_f1"
    ]
)


MIN_ACCEPTABLE_CLEAN_F1 = (

    BASE_CLEAN_F1

    -

    CLEAN_F1_TOLERANCE
)


def robustness_macro_f1(
    results
):

    values = [

        results[
            "mri_degraded"
        ][
            "macro_f1"
        ],

        results[
            "clinical_degraded"
        ][
            "macro_f1"
        ],

        results[
            "mri_missing"
        ][
            "macro_f1"
        ],

        results[
            "clinical_missing"
        ][
            "macro_f1"
        ],
    ]


    return float(
        np.mean(
            values
        )
    )


best_robustness_f1 = robustness_macro_f1(
    epoch0
)


best_clean_f1 = clean0[
    "macro_f1"
]


best_epoch = 0


print()

print(
    "Minimum acceptable clean Macro-F1:",
    f"{MIN_ACCEPTABLE_CLEAN_F1:.4f}"
)


print(
    "Epoch-0 degraded/missing mean Macro-F1:",
    f"{best_robustness_f1:.4f}"
)


# =============================================================================
# SAVE EPOCH ZERO AS INITIAL BEST
# =============================================================================

torch.save(
    {

        "epoch":
            0,

        "model_state_dict":
            model.state_dict(),

        "clean_macro_f1":
            best_clean_f1,

        "robustness_macro_f1":
            best_robustness_f1,

        "selection_rule":
            "maximize_degraded_mean_macro_f1_with_clean_f1_constraint",

        "minimum_clean_macro_f1":
            MIN_ACCEPTABLE_CLEAN_F1,

        "base_notebook34_macro_f1":
            BASE_CLEAN_F1,

        "mri_mask_rate":
            MRI_MASK_RATE,

        "mri_noise_std":
            MRI_NOISE_STD,

        "clinical_mask_rate":
            CLINICAL_MASK_RATE,

        "clinical_noise_std":
            CLINICAL_NOISE_STD,

        "test_used":
            False,
    },

    BEST_MODEL_FILE
)


# =============================================================================
# HISTORY
# =============================================================================

history_rows = []


def append_history(
    epoch,
    classification_loss,
    reliability_loss,
    total_loss,
    results,
):

    row = {

        "epoch":
            epoch,

        "classification_loss":
            classification_loss,

        "reliability_loss":
            reliability_loss,

        "total_loss":
            total_loss,

        "clean_macro_f1":
            results[
                "clean"
            ][
                "macro_f1"
            ],

        "clean_balanced_accuracy":
            results[
                "clean"
            ][
                "balanced_accuracy"
            ],

        "clean_macro_auc":
            results[
                "clean"
            ][
                "macro_auc"
            ],

        "robustness_mean_macro_f1":
            robustness_macro_f1(
                results
            ),
    }


    for condition_name, metrics in results.items():

        row[
            f"{condition_name}_macro_f1"
        ] = metrics[
            "macro_f1"
        ]


        row[
            f"{condition_name}_balanced_accuracy"
        ] = metrics[
            "balanced_accuracy"
        ]


        row[
            f"{condition_name}_alpha_mri"
        ] = float(
            metrics[
                "alpha"
            ][
                :,
                0
            ].mean()
        )


        row[
            f"{condition_name}_alpha_clinical"
        ] = float(
            metrics[
                "alpha"
            ][
                :,
                1
            ].mean()
        )


    history_rows.append(
        row
    )


append_history(

    epoch=0,

    classification_loss=np.nan,

    reliability_loss=np.nan,

    total_loss=np.nan,

    results=epoch0
)


# =============================================================================
# TRAINING
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "TRAINING DEGRADATION-AWARE RELIABILITY MODEL"
)

print(
    "=" * 80
)


epochs_without_improvement = 0


for epoch in range(
    1,
    MAX_EPOCHS + 1
):

    # -------------------------------------------------------------------------
    # Frozen encoders stay deterministic
    # -------------------------------------------------------------------------

    model.eval()

    model.mri_branch.eval()

    model.clinical_branch.eval()

    model.reliability_gate.train()

    model.fusion_head.train()


    classification_losses = []

    reliability_losses = []

    total_losses = []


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


        (
            augmented_mri,
            augmented_clinical,
            augmented_labels,
            condition
        ) = build_augmented_training_batch(

            mri,

            clinical,

            labels
        )


        optimizer.zero_grad(
            set_to_none=True
        )


        (
            logits,
            alpha,
            _,
            _
        ) = model(

            augmented_mri,

            augmented_clinical
        )


        classification_loss = (
            classification_criterion(

                logits,

                augmented_labels
            )
        )


        reliability_loss = (
            reliability_supervision_loss(

                alpha,

                condition
            )
        )


        total_loss = (

            classification_loss

            +

            RELIABILITY_LOSS_WEIGHT

            *

            reliability_loss
        )


        total_loss.backward()


        torch.nn.utils.clip_grad_norm_(

            [
                parameter

                for parameter
                in model.parameters()

                if parameter.requires_grad
            ],

            max_norm=5.0
        )


        optimizer.step()


        classification_losses.append(
            float(
                classification_loss.item()
            )
        )


        reliability_losses.append(
            float(
                reliability_loss.item()
            )
        )


        total_losses.append(
            float(
                total_loss.item()
            )
        )


    # =========================================================================
    # VALIDATION
    # =========================================================================

    results = evaluate_all_conditions(
        model
    )


    clean_metrics = results[
        "clean"
    ]


    robust_mean = robustness_macro_f1(
        results
    )


    mean_classification_loss = float(
        np.mean(
            classification_losses
        )
    )


    mean_reliability_loss = float(
        np.mean(
            reliability_losses
        )
    )


    mean_total_loss = float(
        np.mean(
            total_losses
        )
    )


    append_history(

        epoch=epoch,

        classification_loss=
            mean_classification_loss,

        reliability_loss=
            mean_reliability_loss,

        total_loss=
            mean_total_loss,

        results=
            results
    )


    print()

    print(
        f"Epoch {epoch:03d}/{MAX_EPOCHS}"
    )


    print(
        f"Classification Loss: "
        f"{mean_classification_loss:.4f}"
    )


    print(
        f"Reliability Loss:    "
        f"{mean_reliability_loss:.4f}"
    )


    print(
        f"Total Loss:          "
        f"{mean_total_loss:.4f}"
    )


    print()

    print(
        f"CLEAN Macro-F1: "
        f"{clean_metrics['macro_f1']:.4f}"
    )


    print(
        f"CLEAN BalAcc:   "
        f"{clean_metrics['balanced_accuracy']:.4f}"
    )


    print(
        f"CLEAN AUROC:    "
        f"{clean_metrics['macro_auc']:.4f}"
    )


    print()

    print(
        f"Robustness mean Macro-F1: "
        f"{robust_mean:.4f}"
    )


    print()

    for condition_name in [
        "mri_degraded",
        "clinical_degraded",
        "mri_missing",
        "clinical_missing",
    ]:

        metrics = results[
            condition_name
        ]


        print(

            f"{condition_name:20s} "
            f"F1={metrics['macro_f1']:.4f}  "
            f"αMRI={metrics['alpha'][:,0].mean():.4f}  "
            f"αClin={metrics['alpha'][:,1].mean():.4f}"
        )


    # =========================================================================
    # MODEL SELECTION
    # =========================================================================

    eligible = (

        clean_metrics[
            "macro_f1"
        ]

        >=

        MIN_ACCEPTABLE_CLEAN_F1
    )


    improved = False


    if eligible:

        if (
            robust_mean
            >
            best_robustness_f1
            +
            1e-8
        ):

            improved = True


        elif (
            abs(
                robust_mean
                -
                best_robustness_f1
            )
            <=
            1e-8

            and

            clean_metrics[
                "macro_f1"
            ]
            >
            best_clean_f1
        ):

            improved = True


    if improved:

        best_robustness_f1 = (
            robust_mean
        )


        best_clean_f1 = (
            clean_metrics[
                "macro_f1"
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

                "clean_macro_f1":
                    best_clean_f1,

                "clean_balanced_accuracy":
                    clean_metrics[
                        "balanced_accuracy"
                    ],

                "clean_macro_auc":
                    clean_metrics[
                        "macro_auc"
                    ],

                "robustness_macro_f1":
                    best_robustness_f1,

                "selection_rule":
                    "maximize_degraded_mean_macro_f1_with_clean_f1_constraint",

                "minimum_clean_macro_f1":
                    MIN_ACCEPTABLE_CLEAN_F1,

                "base_notebook34_macro_f1":
                    BASE_CLEAN_F1,

                "mri_mask_rate":
                    MRI_MASK_RATE,

                "mri_noise_std":
                    MRI_NOISE_STD,

                "clinical_mask_rate":
                    CLINICAL_MASK_RATE,

                "clinical_noise_std":
                    CLINICAL_NOISE_STD,

                "reliability_loss_weight":
                    RELIABILITY_LOSS_WEIGHT,

                "mri_input_dim":
                    MRI_INPUT_DIM,

                "clinical_input_dim":
                    CLINICAL_INPUT_DIM,

                "test_used":
                    False,
            },

            BEST_MODEL_FILE
        )


        print()

        print(
            "*** NEW BEST ROBUSTNESS MODEL SAVED ***"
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
    history_rows
)


history_df.to_csv(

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


best_results = evaluate_all_conditions(
    model
)


best_clean = best_results[
    "clean"
]


best_robust_mean = robustness_macro_f1(
    best_results
)


# =============================================================================
# FINAL CONDITION SUMMARY
# =============================================================================

condition_rows = []


for condition_name, metrics in best_results.items():

    condition_rows.append(
        {

            "condition":
                condition_name,

            "accuracy":
                metrics[
                    "accuracy"
                ],

            "balanced_accuracy":
                metrics[
                    "balanced_accuracy"
                ],

            "macro_f1":
                metrics[
                    "macro_f1"
                ],

            "weighted_f1":
                metrics[
                    "weighted_f1"
                ],

            "macro_auc":
                metrics[
                    "macro_auc"
                ],

            "grade2_recall":
                metrics[
                    "recalls"
                ][0],

            "grade3_recall":
                metrics[
                    "recalls"
                ][1],

            "grade4_recall":
                metrics[
                    "recalls"
                ][2],

            "mean_alpha_mri":
                metrics[
                    "alpha"
                ][
                    :,
                    0
                ].mean(),

            "std_alpha_mri":
                metrics[
                    "alpha"
                ][
                    :,
                    0
                ].std(),

            "mean_alpha_clinical":
                metrics[
                    "alpha"
                ][
                    :,
                    1
                ].mean(),

            "std_alpha_clinical":
                metrics[
                    "alpha"
                ][
                    :,
                    1
                ].std(),
        }
    )


condition_summary_df = pd.DataFrame(
    condition_rows
)


condition_summary_df.to_csv(

    CONDITION_SUMMARY_FILE,

    index=False
)


# =============================================================================
# SAVE LONG-FORM PATIENT PREDICTIONS FOR ALL CONDITIONS
# =============================================================================

prediction_rows = []


for condition_name, metrics in best_results.items():

    true_grades = np.asarray(
        [
            CLASS_TO_GRADE[
                int(value)
            ]

            for value in metrics[
                "y_true"
            ]
        ]
    )


    predicted_grades = np.asarray(
        [
            CLASS_TO_GRADE[
                int(value)
            ]

            for value in metrics[
                "y_pred"
            ]
        ]
    )


    for index in range(
        len(
            true_grades
        )
    ):

        prediction_rows.append(
            {

                "condition":
                    condition_name,

                "subject_id":
                    expected_val_subjects[
                        index
                    ],

                "true_grade":
                    true_grades[
                        index
                    ],

                "predicted_grade":
                    predicted_grades[
                        index
                    ],

                "prob_grade_2":
                    metrics[
                        "y_prob"
                    ][
                        index,
                        0
                    ],

                "prob_grade_3":
                    metrics[
                        "y_prob"
                    ][
                        index,
                        1
                    ],

                "prob_grade_4":
                    metrics[
                        "y_prob"
                    ][
                        index,
                        2
                    ],

                "alpha_mri":
                    metrics[
                        "alpha"
                    ][
                        index,
                        0
                    ],

                "alpha_clinical":
                    metrics[
                        "alpha"
                    ][
                        index,
                        1
                    ],

                "correct":
                    int(
                        true_grades[
                            index
                        ]
                        ==
                        predicted_grades[
                            index
                        ]
                    ),
            }
        )


pd.DataFrame(
    prediction_rows
).to_csv(

    PREDICTIONS_FILE,

    index=False
)


# =============================================================================
# CLEAN CONFUSION MATRIX
# =============================================================================

clean_true_grade = np.asarray(
    [
        CLASS_TO_GRADE[
            int(value)
        ]

        for value in best_clean[
            "y_true"
        ]
    ]
)


clean_pred_grade = np.asarray(
    [
        CLASS_TO_GRADE[
            int(value)
        ]

        for value in best_clean[
            "y_pred"
        ]
    ]
)


clean_cm = confusion_matrix(

    clean_true_grade,

    clean_pred_grade,

    labels=[
        2,
        3,
        4,
    ]
)


pd.DataFrame(

    clean_cm,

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
    CLEAN_CONFUSION_FILE
)


# =============================================================================
# RELIABILITY BEHAVIOR
# =============================================================================

clean_alpha_mri = float(

    best_results[
        "clean"
    ][
        "alpha"
    ][
        :,
        0
    ].mean()
)


clean_alpha_clinical = float(

    best_results[
        "clean"
    ][
        "alpha"
    ][
        :,
        1
    ].mean()
)


mri_degraded_alpha_mri = float(

    best_results[
        "mri_degraded"
    ][
        "alpha"
    ][
        :,
        0
    ].mean()
)


clinical_degraded_alpha_clinical = float(

    best_results[
        "clinical_degraded"
    ][
        "alpha"
    ][
        :,
        1
    ].mean()
)


mri_missing_alpha_mri = float(

    best_results[
        "mri_missing"
    ][
        "alpha"
    ][
        :,
        0
    ].mean()
)


clinical_missing_alpha_clinical = float(

    best_results[
        "clinical_missing"
    ][
        "alpha"
    ][
        :,
        1
    ].mean()
)


mri_degradation_shift_correct = (

    mri_degraded_alpha_mri

    <

    clean_alpha_mri
)


clinical_degradation_shift_correct = (

    clinical_degraded_alpha_clinical

    <

    clean_alpha_clinical
)


mri_missing_shift_correct = (

    mri_missing_alpha_mri

    <

    clean_alpha_mri
)


clinical_missing_shift_correct = (

    clinical_missing_alpha_clinical

    <

    clean_alpha_clinical
)


# =============================================================================
# SAVE FINAL SUMMARY
# =============================================================================

summary_df = pd.DataFrame(
    [
        {

            "model":
                "Degradation_Aware_Reliability_Fusion",

            "best_epoch":
                best_checkpoint[
                    "epoch"
                ],

            "notebook34_clean_macro_f1":
                BASE_CLEAN_F1,

            "clean_validation_macro_f1":
                best_clean[
                    "macro_f1"
                ],

            "clean_validation_balanced_accuracy":
                best_clean[
                    "balanced_accuracy"
                ],

            "clean_validation_macro_auc":
                best_clean[
                    "macro_auc"
                ],

            "robustness_mean_macro_f1":
                best_robust_mean,

            "clean_mean_alpha_mri":
                clean_alpha_mri,

            "clean_mean_alpha_clinical":
                clean_alpha_clinical,

            "mri_degraded_alpha_mri":
                mri_degraded_alpha_mri,

            "clinical_degraded_alpha_clinical":
                clinical_degraded_alpha_clinical,

            "mri_missing_alpha_mri":
                mri_missing_alpha_mri,

            "clinical_missing_alpha_clinical":
                clinical_missing_alpha_clinical,

            "mri_degradation_shift_correct":
                mri_degradation_shift_correct,

            "clinical_degradation_shift_correct":
                clinical_degradation_shift_correct,

            "mri_missing_shift_correct":
                mri_missing_shift_correct,

            "clinical_missing_shift_correct":
                clinical_missing_shift_correct,

            "mri_branch_frozen":
                True,

            "clinical_branch_frozen":
                True,

            "fusion_head_trainable":
                True,

            "reliability_gate_trainable":
                True,

            "cross_attention":
                False,

            "test_used":
                False,
        }
    ]
)


summary_df.to_csv(

    SUMMARY_FILE,

    index=False
)


# =============================================================================
# FINAL PRINT
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "BEST DEGRADATION-AWARE RELIABILITY MODEL"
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
    "CLEAN:"
)


print(
    f"Macro-F1:      "
    f"{best_clean['macro_f1']:.4f}"
)


print(
    f"Balanced Acc.: "
    f"{best_clean['balanced_accuracy']:.4f}"
)


print(
    f"Macro-AUROC:   "
    f"{best_clean['macro_auc']:.4f}"
)


print(
    f"G2 Recall:     "
    f"{best_clean['recalls'][0]:.4f}"
)


print(
    f"G3 Recall:     "
    f"{best_clean['recalls'][1]:.4f}"
)


print(
    f"G4 Recall:     "
    f"{best_clean['recalls'][2]:.4f}"
)


print()

print(
    f"Mean degraded/missing Macro-F1: "
    f"{best_robust_mean:.4f}"
)


print()

print(
    "=" * 80
)

print(
    "CONDITION-WISE PERFORMANCE + RELIABILITY WEIGHTS"
)

print(
    "=" * 80
)


for condition_name, metrics in best_results.items():

    print()

    print(
        condition_name
    )


    print(
        f"Macro-F1: "
        f"{metrics['macro_f1']:.4f}"
    )


    print(
        f"Balanced Acc: "
        f"{metrics['balanced_accuracy']:.4f}"
    )


    print(
        f"Mean α MRI: "
        f"{metrics['alpha'][:,0].mean():.4f}"
    )


    print(
        f"Mean α Clinical: "
        f"{metrics['alpha'][:,1].mean():.4f}"
    )


# =============================================================================
# RELIABILITY SHIFT CHECKS
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "RELIABILITY SHIFT CHECK"
)

print(
    "=" * 80
)


print(
    f"Clean MRI weight:       "
    f"{clean_alpha_mri:.4f}"
)


print(
    f"Degraded MRI weight:    "
    f"{mri_degraded_alpha_mri:.4f}"
)


print(
    f"Missing MRI weight:     "
    f"{mri_missing_alpha_mri:.4f}"
)


print()

print(
    f"Clean Clinical weight:    "
    f"{clean_alpha_clinical:.4f}"
)


print(
    f"Degraded Clinical weight: "
    f"{clinical_degraded_alpha_clinical:.4f}"
)


print(
    f"Missing Clinical weight:  "
    f"{clinical_missing_alpha_clinical:.4f}"
)


print()

print(
    "MRI degradation shift correct:",
    mri_degradation_shift_correct
)


print(
    "Clinical degradation shift correct:",
    clinical_degradation_shift_correct
)


print(
    "MRI missing shift correct:",
    mri_missing_shift_correct
)


print(
    "Clinical missing shift correct:",
    clinical_missing_shift_correct
)


# =============================================================================
# PROGRESSION
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "GRADE NOVELTY PROGRESSION"
)

print(
    "=" * 80
)


print(
    "Simple concatenation:"
)

print(
    "Macro-F1 = 0.5917"
)


print()

print(
    "Notebook 34 — Common embedding:"
)

print(
    "Clean Macro-F1 = 0.7329"
)


print()

print(
    "Notebook 35 — Clean-data gate:"
)

print(
    "Clean Macro-F1 = 0.7329"
)

print(
    "Best gate = equal 50/50 weighting"
)


print()

print(
    "Notebook 35B — Degradation-aware gate:"
)


print(
    f"Clean Macro-F1 = "
    f"{best_clean['macro_f1']:.4f}"
)


print(
    f"Robustness mean Macro-F1 = "
    f"{best_robust_mean:.4f}"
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
    "NOTEBOOK 35B COMPLETE"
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
    SUMMARY_FILE
)

print(
    CONDITION_SUMMARY_FILE
)

print(
    PREDICTIONS_FILE
)

print(
    CLEAN_CONFUSION_FILE
)
