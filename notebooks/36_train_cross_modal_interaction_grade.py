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

RELIABILITY_CHECKPOINT = (
    PROJECT_ROOT
    / "models"
    / "mri_clinical_grade_degradation_aware_reliability_best.pth"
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
# OUTPUT FILES
# =============================================================================

BEST_MODEL_FILE = (
    MODEL_DIR
    / "mri_clinical_grade_cross_modal_interaction_best.pth"
)

HISTORY_FILE = (
    RESULT_DIR
    / "mri_clinical_grade_cross_modal_interaction_history.csv"
)

SUMMARY_FILE = (
    RESULT_DIR
    / "mri_clinical_grade_cross_modal_interaction_validation_summary.csv"
)

CONDITION_FILE = (
    RESULT_DIR
    / "mri_clinical_grade_cross_modal_interaction_condition_summary.csv"
)

PREDICTIONS_FILE = (
    RESULT_DIR
    / "mri_clinical_grade_cross_modal_interaction_validation_predictions.csv"
)

CONFUSION_FILE = (
    RESULT_DIR
    / "mri_clinical_grade_cross_modal_interaction_clean_confusion_matrix.csv"
)


# =============================================================================
# SETTINGS
# =============================================================================

SEED = 42

BATCH_SIZE = 32

MAX_EPOCHS = 100

EARLY_STOPPING_PATIENCE = 20

INTERACTION_LR = 3e-4

WEIGHT_DECAY = 1e-4

INTERACTION_L2_WEIGHT = 1e-3

INTERACTION_MAX_SCALE = 0.50


# =============================================================================
# MODEL DIMENSIONS
# =============================================================================

MRI_EMBED_DIM = 64

CLINICAL_EMBED_DIM = 64

DROPOUT_MRI = 0.25

DROPOUT_CLINICAL = 0.20

DROPOUT_FUSION = 0.30

GATE_HIDDEN_DIM = 64

GATE_DROPOUT = 0.10

INTERACTION_HIDDEN_DIM = 64

INTERACTION_DROPOUT = 0.10


# =============================================================================
# SAME DEGRADATION SETTINGS AS NOTEBOOK 35B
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


# =============================================================================
# MODEL SELECTION CONSTRAINTS
#
# Notebook 36 asks:
#
# Can cross-modal interaction improve clean performance WITHOUT destroying
# the robustness/reliability behavior established by Notebook 35B?
# =============================================================================

CLEAN_F1_TOLERANCE = 0.02

ROBUSTNESS_F1_TOLERANCE = 0.03


DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


GRADES = np.asarray(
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

        "Required column not found.\n"

        f"Tried: {candidate_names}\n"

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
    "NOTEBOOK 36 — BIDIRECTIONAL CROSS-MODAL INTERACTION FOR GRADE"
)

print(
    "=" * 80
)


print()

print(
    "Base model:"
)

print(
    "Notebook 35B degradation-aware reliability model"
)


print()

print(
    "Frozen:"
)

print(
    "  MRI branch"
)

print(
    "  Clinical branch"
)

print(
    "  Reliability gate"
)

print(
    "  Fusion classification head"
)


print()

print(
    "Trainable:"
)

print(
    "  Clinical -> MRI interaction"
)

print(
    "  MRI -> Clinical interaction"
)


print()

print(
    "Test set evaluation: NO"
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
# LOAD SPLITS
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
# LOAD PREPROCESSING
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
    "Input scaler: LOCKED"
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
# MERGE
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
        "Unexpected train row count."
    )


if len(
    val_df
) != 74:

    raise RuntimeError(
        "Unexpected validation row count."
    )


# =============================================================================
# MRI FEATURE CACHES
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
        "Train subject mismatch."
    )


if not np.array_equal(
    val_subjects,
    expected_val_subjects
):

    raise RuntimeError(
        "Validation subject mismatch."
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
# SAME FINAL SCALING AS NOTEBOOKS 34/35B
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
    "MRI input:",
    X_mri_train.shape
)


print(
    "Clinical input:",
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
# CLASS WEIGHTS — SAME AS PRIOR EXPERIMENTS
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

class CrossModalReliabilityGradeNet(
    nn.Module
):

    def __init__(
        self,
        mri_input_dim,
        clinical_input_dim,
    ):

        super().__init__()


        # ---------------------------------------------------------------------
        # BASE MRI BRANCH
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
        # BASE CLINICAL BRANCH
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
        # RELIABILITY GATE FROM NOTEBOOK 35B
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
        # FUSION HEAD FROM NOTEBOOK 35B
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
        # NEW: CLINICAL -> MRI RESIDUAL INTERACTION
        # ---------------------------------------------------------------------

        self.clinical_to_mri = nn.Sequential(

            nn.Linear(
                CLINICAL_EMBED_DIM,
                INTERACTION_HIDDEN_DIM
            ),

            nn.GELU(),

            nn.Dropout(
                INTERACTION_DROPOUT
            ),

            nn.Linear(
                INTERACTION_HIDDEN_DIM,
                MRI_EMBED_DIM
            ),
        )


        # ---------------------------------------------------------------------
        # NEW: MRI -> CLINICAL RESIDUAL INTERACTION
        # ---------------------------------------------------------------------

        self.mri_to_clinical = nn.Sequential(

            nn.Linear(
                MRI_EMBED_DIM,
                INTERACTION_HIDDEN_DIM
            ),

            nn.GELU(),

            nn.Dropout(
                INTERACTION_DROPOUT
            ),

            nn.Linear(
                INTERACTION_HIDDEN_DIM,
                CLINICAL_EMBED_DIM
            ),
        )


        # ---------------------------------------------------------------------
        # IMPORTANT:
        # Zero-init final cross-modal projections.
        #
        # Therefore Epoch 0 is EXACTLY Notebook 35B.
        # ---------------------------------------------------------------------

        nn.init.zeros_(
            self.clinical_to_mri[
                -1
            ].weight
        )


        nn.init.zeros_(
            self.clinical_to_mri[
                -1
            ].bias
        )


        nn.init.zeros_(
            self.mri_to_clinical[
                -1
            ].weight
        )


        nn.init.zeros_(
            self.mri_to_clinical[
                -1
            ].bias
        )


    def forward(
        self,
        mri,
        clinical,
    ):

        # ---------------------------------------------------------------------
        # Base modality embeddings
        # ---------------------------------------------------------------------

        mri_embedding = self.mri_branch(
            mri
        )


        clinical_embedding = self.clinical_branch(
            clinical
        )


        # ---------------------------------------------------------------------
        # Bidirectional cross-modal residuals
        # ---------------------------------------------------------------------

        raw_mri_delta = self.clinical_to_mri(
            clinical_embedding
        )


        raw_clinical_delta = self.mri_to_clinical(
            mri_embedding
        )


        # ---------------------------------------------------------------------
        # Bounded residual interaction
        # ---------------------------------------------------------------------

        mri_delta = (

            INTERACTION_MAX_SCALE

            *

            torch.tanh(
                raw_mri_delta
            )
        )


        clinical_delta = (

            INTERACTION_MAX_SCALE

            *

            torch.tanh(
                raw_clinical_delta
            )
        )


        interacted_mri = (

            mri_embedding

            +

            mri_delta
        )


        interacted_clinical = (

            clinical_embedding

            +

            clinical_delta
        )


        # ---------------------------------------------------------------------
        # Reliability gate now sees interacted representations
        # ---------------------------------------------------------------------

        gate_input = torch.cat(
            [
                interacted_mri,
                interacted_clinical,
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


        weighted_mri = (

            2.0

            *

            alpha_mri

            *

            interacted_mri
        )


        weighted_clinical = (

            2.0

            *

            alpha_clinical

            *

            interacted_clinical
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
            mri_delta,
            clinical_delta,
        )


# =============================================================================
# INITIALIZE
# =============================================================================

model = CrossModalReliabilityGradeNet(

    MRI_INPUT_DIM,

    CLINICAL_INPUT_DIM,
)


# =============================================================================
# LOAD NOTEBOOK 35B BASE MODEL
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "LOADING NOTEBOOK 35B RELIABILITY MODEL"
)

print(
    "=" * 80
)


base_checkpoint = torch.load(

    RELIABILITY_CHECKPOINT,

    map_location="cpu",

    weights_only=False
)


base_state = base_checkpoint[
    "model_state_dict"
]


current_state = model.state_dict()


loaded_keys = []


for key, value in base_state.items():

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
    f"Loaded Notebook-35B tensors: "
    f"{len(loaded_keys)}"
)


print(
    "Notebook-35B best epoch:",
    base_checkpoint[
        "epoch"
    ]
)


print(
    "Notebook-35B clean Macro-F1:",
    f"{base_checkpoint['clean_macro_f1']:.4f}"
)


print(
    "Notebook-35B robustness Macro-F1:",
    f"{base_checkpoint['robustness_macro_f1']:.4f}"
)


# =============================================================================
# FREEZE BASE MODEL
# =============================================================================

for module in [
    model.mri_branch,
    model.clinical_branch,
    model.reliability_gate,
    model.fusion_head,
]:

    for parameter in module.parameters():

        parameter.requires_grad = False


for module in [
    model.clinical_to_mri,
    model.mri_to_clinical,
]:

    for parameter in module.parameters():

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
    f"Total parameters:     "
    f"{total_parameters:,}"
)


print(
    f"Trainable parameters: "
    f"{trainable_parameters:,}"
)


print()

print(
    "Only cross-modal interaction modules trainable: YES"
)


# =============================================================================
# LOSS
# =============================================================================

classification_criterion = nn.CrossEntropyLoss(

    weight=
        class_weights_tensor
)


optimizer = torch.optim.AdamW(

    [
        {
            "params":
                model.clinical_to_mri.parameters()
        },

        {
            "params":
                model.mri_to_clinical.parameters()
        },
    ],

    lr=
        INTERACTION_LR,

    weight_decay=
        WEIGHT_DECAY,
)


# =============================================================================
# TRAINING DEGRADATION
# =============================================================================

def degrade_tensor(
    tensor,
    mask_rate,
    noise_std,
):

    output = tensor.clone()


    mask = (

        torch.rand_like(
            output
        )

        <

        mask_rate
    )


    noise = (

        torch.randn_like(
            output
        )

        *

        noise_std
    )


    output = torch.where(

        mask,

        torch.zeros_like(
            output
        ),

        output
        +
        noise
    )


    return output


# =============================================================================
# TRAINING BATCH — SAME FIVE CONDITIONS AS 35B
# =============================================================================

def build_augmented_batch(
    mri,
    clinical,
    labels,
):

    batch_size = mri.shape[
        0
    ]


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


    augmented_mri = torch.cat(
        [
            mri,
            mri_degraded,
            mri,
            torch.zeros_like(
                mri
            ),
            mri,
        ],
        dim=0
    )


    augmented_clinical = torch.cat(
        [
            clinical,
            clinical,
            clinical_degraded,
            clinical,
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
# DETERMINISTIC VALIDATION DEGRADATION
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

        0.0,

        noise_std,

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
# EVALUATE ONE CONDITION
# =============================================================================

def evaluate_condition(
    model,
    mri_array,
    clinical_array,
):

    dataset = MultimodalDataset(

        mri_array,

        clinical_array,

        y_val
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

    mri_delta_norm_list = []

    clinical_delta_norm_list = []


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
                mri_delta,
                clinical_delta
            ) = model(

                mri,

                clinical
            )


            probabilities = torch.softmax(

                logits,

                dim=1
            )


            predictions = torch.argmax(

                probabilities,

                dim=1
            )


            true_list.extend(

                labels
                .cpu()
                .numpy()
                .tolist()
            )


            pred_list.extend(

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


            mri_delta_norm_list.extend(

                torch.linalg.vector_norm(
                    mri_delta,
                    dim=1
                )
                .cpu()
                .numpy()
                .tolist()
            )


            clinical_delta_norm_list.extend(

                torch.linalg.vector_norm(
                    clinical_delta,
                    dim=1
                )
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

        "mri_delta_norm":
            np.asarray(
                mri_delta_norm_list
            ),

        "clinical_delta_norm":
            np.asarray(
                clinical_delta_norm_list
            ),
    }


# =============================================================================
# ALL CONDITIONS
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

            clinical_array
        )


    return output


# =============================================================================
# ROBUSTNESS SCORE
# =============================================================================

def robustness_macro_f1(
    results
):

    return float(
        np.mean(
            [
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
        )
    )


# =============================================================================
# RELIABILITY SHIFT CHECK
# =============================================================================

def reliability_shift_checks(
    results
):

    clean_mri = float(
        results[
            "clean"
        ][
            "alpha"
        ][:, 0].mean()
    )


    clean_clinical = float(
        results[
            "clean"
        ][
            "alpha"
        ][:, 1].mean()
    )


    mri_degraded = float(
        results[
            "mri_degraded"
        ][
            "alpha"
        ][:, 0].mean()
    )


    clinical_degraded = float(
        results[
            "clinical_degraded"
        ][
            "alpha"
        ][:, 1].mean()
    )


    mri_missing = float(
        results[
            "mri_missing"
        ][
            "alpha"
        ][:, 0].mean()
    )


    clinical_missing = float(
        results[
            "clinical_missing"
        ][
            "alpha"
        ][:, 1].mean()
    )


    return {

        "mri_degraded":
            (
                mri_degraded
                <
                clean_mri
            ),

        "clinical_degraded":
            (
                clinical_degraded
                <
                clean_clinical
            ),

        "mri_missing":
            (
                mri_missing
                <
                clean_mri
            ),

        "clinical_missing":
            (
                clinical_missing
                <
                clean_clinical
            ),
    }


# =============================================================================
# EPOCH ZERO
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "EPOCH 0 — NOTEBOOK 35B REPRODUCTION"
)

print(
    "=" * 80
)


epoch0_results = evaluate_all_conditions(
    model
)


epoch0_clean = epoch0_results[
    "clean"
]


epoch0_robustness = robustness_macro_f1(
    epoch0_results
)


epoch0_shift_checks = reliability_shift_checks(
    epoch0_results
)


print(
    f"Clean Macro-F1: "
    f"{epoch0_clean['macro_f1']:.4f}"
)


print(
    f"Clean Balanced Accuracy: "
    f"{epoch0_clean['balanced_accuracy']:.4f}"
)


print(
    f"Clean AUROC: "
    f"{epoch0_clean['macro_auc']:.4f}"
)


print(
    f"Robustness Macro-F1: "
    f"{epoch0_robustness:.4f}"
)


print()

print(
    "Mean MRI residual norm:",
    f"{epoch0_clean['mri_delta_norm'].mean():.6f}"
)


print(
    "Mean Clinical residual norm:",
    f"{epoch0_clean['clinical_delta_norm'].mean():.6f}"
)


# =============================================================================
# EXACT BASE REPRODUCTION CHECK
# =============================================================================

BASE_CLEAN_F1 = float(
    base_checkpoint[
        "clean_macro_f1"
    ]
)


BASE_ROBUSTNESS_F1 = float(
    base_checkpoint[
        "robustness_macro_f1"
    ]
)


if (
    abs(
        epoch0_clean[
            "macro_f1"
        ]
        -
        BASE_CLEAN_F1
    )
    >
    1e-6
):

    raise RuntimeError(
        "Epoch-0 clean model does not "
        "reproduce Notebook 35B."
    )


if (
    abs(
        epoch0_robustness
        -
        BASE_ROBUSTNESS_F1
    )
    >
    1e-6
):

    raise RuntimeError(
        "Epoch-0 robustness does not "
        "reproduce Notebook 35B."
    )


if not all(
    epoch0_shift_checks.values()
):

    raise RuntimeError(
        "Epoch-0 reliability-shift behavior "
        "does not reproduce Notebook 35B."
    )


print()

print(
    "Notebook-35B reproduction: PASSED"
)


print(
    "All reliability-shift checks: PASSED"
)


# =============================================================================
# SELECTION THRESHOLDS
# =============================================================================

MIN_CLEAN_F1 = (

    BASE_CLEAN_F1

    -

    CLEAN_F1_TOLERANCE
)


MIN_ROBUSTNESS_F1 = (

    BASE_ROBUSTNESS_F1

    -

    ROBUSTNESS_F1_TOLERANCE
)


print()

print(
    "Base clean Macro-F1:",
    f"{BASE_CLEAN_F1:.4f}"
)


print(
    "Minimum allowed clean Macro-F1:",
    f"{MIN_CLEAN_F1:.4f}"
)


print(
    "Base robustness Macro-F1:",
    f"{BASE_ROBUSTNESS_F1:.4f}"
)


print(
    "Minimum allowed robustness Macro-F1:",
    f"{MIN_ROBUSTNESS_F1:.4f}"
)


# =============================================================================
# INITIAL BEST = EPOCH ZERO
# =============================================================================

best_clean_f1 = epoch0_clean[
    "macro_f1"
]


best_robustness_f1 = epoch0_robustness


best_epoch = 0


torch.save(
    {

        "epoch":
            0,

        "model_state_dict":
            model.state_dict(),

        "clean_macro_f1":
            best_clean_f1,

        "clean_balanced_accuracy":
            epoch0_clean[
                "balanced_accuracy"
            ],

        "clean_macro_auc":
            epoch0_clean[
                "macro_auc"
            ],

        "robustness_macro_f1":
            best_robustness_f1,

        "base_model":
            "Notebook_35B",

        "interaction":
            "bidirectional_residual",

        "mri_to_clinical":
            True,

        "clinical_to_mri":
            True,

        "test_used":
            False,
    },

    BEST_MODEL_FILE
)


# =============================================================================
# HISTORY
# =============================================================================

history_rows = []


def add_history(
    epoch,
    classification_loss,
    interaction_penalty,
    total_loss,
    results,
):

    clean = results[
        "clean"
    ]


    row = {

        "epoch":
            epoch,

        "classification_loss":
            classification_loss,

        "interaction_penalty":
            interaction_penalty,

        "total_loss":
            total_loss,

        "clean_macro_f1":
            clean[
                "macro_f1"
            ],

        "clean_balanced_accuracy":
            clean[
                "balanced_accuracy"
            ],

        "clean_macro_auc":
            clean[
                "macro_auc"
            ],

        "robustness_macro_f1":
            robustness_macro_f1(
                results
            ),

        "clean_mean_alpha_mri":
            clean[
                "alpha"
            ][:, 0].mean(),

        "clean_mean_alpha_clinical":
            clean[
                "alpha"
            ][:, 1].mean(),

        "clean_mri_delta_norm":
            clean[
                "mri_delta_norm"
            ].mean(),

        "clean_clinical_delta_norm":
            clean[
                "clinical_delta_norm"
            ].mean(),
    }


    for condition_name, metrics in results.items():

        row[
            f"{condition_name}_macro_f1"
        ] = metrics[
            "macro_f1"
        ]


        row[
            f"{condition_name}_alpha_mri"
        ] = metrics[
            "alpha"
        ][:, 0].mean()


        row[
            f"{condition_name}_alpha_clinical"
        ] = metrics[
            "alpha"
        ][:, 1].mean()


    history_rows.append(
        row
    )


add_history(

    epoch=0,

    classification_loss=np.nan,

    interaction_penalty=np.nan,

    total_loss=np.nan,

    results=epoch0_results
)


# =============================================================================
# TRAIN
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "TRAINING BIDIRECTIONAL CROSS-MODAL INTERACTION"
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
    # Entire base model deterministic
    # -------------------------------------------------------------------------

    model.eval()

    model.clinical_to_mri.train()

    model.mri_to_clinical.train()


    classification_losses = []

    penalty_losses = []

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
            _
        ) = build_augmented_batch(

            mri,

            clinical,

            labels
        )


        optimizer.zero_grad(
            set_to_none=True
        )


        (
            logits,
            _,
            mri_delta,
            clinical_delta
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


        interaction_penalty = (

            mri_delta
            .pow(2)
            .mean()

            +

            clinical_delta
            .pow(2)
            .mean()
        )


        total_loss = (

            classification_loss

            +

            INTERACTION_L2_WEIGHT

            *

            interaction_penalty
        )


        total_loss.backward()


        torch.nn.utils.clip_grad_norm_(

            [
                parameter

                for parameter in model.parameters()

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


        penalty_losses.append(
            float(
                interaction_penalty.item()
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


    clean = results[
        "clean"
    ]


    robustness = robustness_macro_f1(
        results
    )


    shifts = reliability_shift_checks(
        results
    )


    mean_classification_loss = float(
        np.mean(
            classification_losses
        )
    )


    mean_penalty = float(
        np.mean(
            penalty_losses
        )
    )


    mean_total_loss = float(
        np.mean(
            total_losses
        )
    )


    add_history(

        epoch=epoch,

        classification_loss=
            mean_classification_loss,

        interaction_penalty=
            mean_penalty,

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
        f"Interaction Penalty:  "
        f"{mean_penalty:.6f}"
    )


    print(
        f"Total Loss:           "
        f"{mean_total_loss:.4f}"
    )


    print()

    print(
        f"CLEAN Macro-F1: "
        f"{clean['macro_f1']:.4f}"
    )


    print(
        f"CLEAN BalAcc:   "
        f"{clean['balanced_accuracy']:.4f}"
    )


    print(
        f"CLEAN AUROC:    "
        f"{clean['macro_auc']:.4f}"
    )


    print(
        f"G2 Recall:      "
        f"{clean['recalls'][0]:.4f}"
    )


    print(
        f"G3 Recall:      "
        f"{clean['recalls'][1]:.4f}"
    )


    print(
        f"G4 Recall:      "
        f"{clean['recalls'][2]:.4f}"
    )


    print()

    print(
        f"Robustness Macro-F1: "
        f"{robustness:.4f}"
    )


    print()

    print(
        "Clean residual norms:"
    )


    print(
        f"Clinical -> MRI: "
        f"{clean['mri_delta_norm'].mean():.4f}"
    )


    print(
        f"MRI -> Clinical: "
        f"{clean['clinical_delta_norm'].mean():.4f}"
    )


    print()

    print(
        "Reliability shifts:"
    )


    for key, value in shifts.items():

        print(
            f"{key:20s}: "
            f"{value}"
        )


    # =========================================================================
    # MODEL SELECTION
    #
    # Primary:
    #   Clean Macro-F1
    #
    # Constraints:
    #   Clean F1 not worse than allowed threshold
    #   Robustness not worse than allowed threshold
    #   All reliability shifts remain directionally correct
    #
    # Tie:
    #   Higher robustness Macro-F1
    # =========================================================================

    eligible = (

        clean[
            "macro_f1"
        ]
        >=
        MIN_CLEAN_F1

        and

        robustness
        >=
        MIN_ROBUSTNESS_F1

        and

        all(
            shifts.values()
        )
    )


    improved = False


    if eligible:

        if (
            clean[
                "macro_f1"
            ]
            >
            best_clean_f1
            +
            1e-8
        ):

            improved = True


        elif (
            abs(
                clean[
                    "macro_f1"
                ]
                -
                best_clean_f1
            )
            <=
            1e-8

            and

            robustness
            >
            best_robustness_f1
        ):

            improved = True


    if improved:

        best_clean_f1 = clean[
            "macro_f1"
        ]


        best_robustness_f1 = robustness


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
                    clean[
                        "balanced_accuracy"
                    ],

                "clean_macro_auc":
                    clean[
                        "macro_auc"
                    ],

                "grade2_recall":
                    clean[
                        "recalls"
                    ][0],

                "grade3_recall":
                    clean[
                        "recalls"
                    ][1],

                "grade4_recall":
                    clean[
                        "recalls"
                    ][2],

                "robustness_macro_f1":
                    best_robustness_f1,

                "base_model":
                    "Notebook_35B",

                "interaction":
                    "bidirectional_residual",

                "interaction_max_scale":
                    INTERACTION_MAX_SCALE,

                "interaction_l2_weight":
                    INTERACTION_L2_WEIGHT,

                "test_used":
                    False,
            },

            BEST_MODEL_FILE
        )


        print()

        print(
            "*** NEW BEST CROSS-MODAL MODEL SAVED ***"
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
# LOAD BEST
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


best_robustness = robustness_macro_f1(
    best_results
)


best_shifts = reliability_shift_checks(
    best_results
)


# =============================================================================
# CONDITION SUMMARY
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
                ][:, 0].mean(),

            "mean_alpha_clinical":
                metrics[
                    "alpha"
                ][:, 1].mean(),

            "mean_clinical_to_mri_norm":
                metrics[
                    "mri_delta_norm"
                ].mean(),

            "mean_mri_to_clinical_norm":
                metrics[
                    "clinical_delta_norm"
                ].mean(),
        }
    )


condition_df = pd.DataFrame(
    condition_rows
)


condition_df.to_csv(

    CONDITION_FILE,

    index=False
)


# =============================================================================
# LONG-FORM PREDICTIONS
# =============================================================================

prediction_rows = []


for condition_name, metrics in best_results.items():

    true_grade = np.asarray(
        [
            CLASS_TO_GRADE[
                int(value)
            ]

            for value in metrics[
                "y_true"
            ]
        ]
    )


    predicted_grade = np.asarray(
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
            true_grade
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
                    true_grade[
                        index
                    ],

                "predicted_grade":
                    predicted_grade[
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

                "clinical_to_mri_norm":
                    metrics[
                        "mri_delta_norm"
                    ][
                        index
                    ],

                "mri_to_clinical_norm":
                    metrics[
                        "clinical_delta_norm"
                    ][
                        index
                    ],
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
    CONFUSION_FILE
)


# =============================================================================
# SUMMARY
# =============================================================================

summary_df = pd.DataFrame(
    [
        {

            "model":
                "Reliability_Aware_Bidirectional_Cross_Modal_Interaction",

            "best_epoch":
                best_checkpoint[
                    "epoch"
                ],

            "base_clean_macro_f1":
                BASE_CLEAN_F1,

            "final_clean_macro_f1":
                best_clean[
                    "macro_f1"
                ],

            "final_clean_balanced_accuracy":
                best_clean[
                    "balanced_accuracy"
                ],

            "final_clean_macro_auc":
                best_clean[
                    "macro_auc"
                ],

            "grade2_recall":
                best_clean[
                    "recalls"
                ][0],

            "grade3_recall":
                best_clean[
                    "recalls"
                ][1],

            "grade4_recall":
                best_clean[
                    "recalls"
                ][2],

            "base_robustness_macro_f1":
                BASE_ROBUSTNESS_F1,

            "final_robustness_macro_f1":
                best_robustness,

            "clean_mean_alpha_mri":
                best_clean[
                    "alpha"
                ][:, 0].mean(),

            "clean_mean_alpha_clinical":
                best_clean[
                    "alpha"
                ][:, 1].mean(),

            "mean_clinical_to_mri_norm":
                best_clean[
                    "mri_delta_norm"
                ].mean(),

            "mean_mri_to_clinical_norm":
                best_clean[
                    "clinical_delta_norm"
                ].mean(),

            "mri_degradation_shift_correct":
                best_shifts[
                    "mri_degraded"
                ],

            "clinical_degradation_shift_correct":
                best_shifts[
                    "clinical_degraded"
                ],

            "mri_missing_shift_correct":
                best_shifts[
                    "mri_missing"
                ],

            "clinical_missing_shift_correct":
                best_shifts[
                    "clinical_missing"
                ],

            "base_model_frozen":
                True,

            "cross_modal_interaction_trained":
                True,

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
# FINAL OUTPUT
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "BEST CROSS-MODAL INTERACTION MODEL"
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
    "ROBUSTNESS:"
)


print(
    f"Mean degraded/missing Macro-F1: "
    f"{best_robustness:.4f}"
)


print()

print(
    "CROSS-MODAL RESIDUALS:"
)


print(
    f"Clinical -> MRI mean norm: "
    f"{best_clean['mri_delta_norm'].mean():.4f}"
)


print(
    f"MRI -> Clinical mean norm: "
    f"{best_clean['clinical_delta_norm'].mean():.4f}"
)


print()

print(
    "RELIABILITY SHIFTS:"
)


for key, value in best_shifts.items():

    print(
        f"{key:20s}: "
        f"{value}"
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
    "Macro-F1 = 0.7329"
)


print()

print(
    "Notebook 35 — Clean gate:"
)

print(
    "Macro-F1 = 0.7329"
)


print()

print(
    "Notebook 35B — Degradation-aware reliability:"
)

print(
    f"Clean Macro-F1 = "
    f"{BASE_CLEAN_F1:.4f}"
)

print(
    f"Robustness Macro-F1 = "
    f"{BASE_ROBUSTNESS_F1:.4f}"
)


print()

print(
    "Notebook 36 — + Cross-modal interaction:"
)

print(
    f"Clean Macro-F1 = "
    f"{best_clean['macro_f1']:.4f}"
)

print(
    f"Robustness Macro-F1 = "
    f"{best_robustness:.4f}"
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
    "NOTEBOOK 36 COMPLETE"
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
    CONDITION_FILE
)

print(
    PREDICTIONS_FILE
)

print(
    CONFUSION_FILE
)
