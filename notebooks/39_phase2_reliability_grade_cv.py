from pathlib import Path
import copy
import random
import warnings

import joblib
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# =============================================================================
# NOTEBOOK 39
# MATCHED 5-FOLD DEVELOPMENT CV FOR THE LOCKED DEGRADATION-AWARE
# RELIABILITY-GATED MRI + CLINICAL GRADE MODEL
#
# IMPORTANT:
# - Uses ONLY the original frozen TRAIN + VALIDATION subjects (420 total).
# - NEVER loads the original frozen test split.
# - Reuses fixed MRI feature vectors extracted by the frozen
#   segmentation-pretrained Swin encoder in Notebook 32.
# - Fits MRI scaler, PCA, clinical preprocessing, and final input scaler
#   separately inside each fold.
# - Uses the EXACT outer-fold assignments saved by Notebook 38B.
# - To match Notebook 38B's development protocol, checkpoint selection is
#   performed on each outer validation fold. Therefore these are
#   EXPLORATORY / DEVELOPMENT CV results, NOT unbiased nested-CV estimates.
# =============================================================================


# =============================================================================
# CONFIG
# =============================================================================

ROOT = (
    Path.home()
    / "Desktop"
    / "Project_Brain_Tumor"
)

TRAIN_SPLIT_FILE = (
    ROOT
    / "splits"
    / "train_FROZEN.csv"
)

VAL_SPLIT_FILE = (
    ROOT
    / "splits"
    / "validation_FROZEN.csv"
)

MASTER_FILE = (
    ROOT
    / "clinical"
    / "UCSF_PDGM_Clean_495_Patient_Master.xlsx"
)

MASTER_SHEET = "Patient_Master_495"

TRAIN_MRI_FEATURE_FILE = (
    ROOT
    / "results"
    / "mri_clinical_grade_train_mri_features.npz"
)

VAL_MRI_FEATURE_FILE = (
    ROOT
    / "results"
    / "mri_clinical_grade_validation_mri_features.npz"
)

HIERARCHICAL_OOF_FILE = (
    ROOT
    / "results"
    / "phase2_grade_hierarchical_cv"
    / "phase2_grade_oof_predictions.csv"
)

MODEL_DIR = (
    ROOT
    / "models"
    / "phase2_grade_reliability_cv"
)

RESULT_DIR = (
    ROOT
    / "results"
    / "phase2_grade_reliability_cv"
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
# REPRODUCIBILITY
# =============================================================================

SEED = 42

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed(SEED)

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


# =============================================================================
# ORIGINAL NOTEBOOK-34 SETTINGS
# =============================================================================

COMMON_BATCH_SIZE = 32

COMMON_MAX_EPOCHS = 100

COMMON_PATIENCE = 15

COMMON_LR = 3e-4

COMMON_WEIGHT_DECAY = 1e-4

MRI_PCA_DIM = 32

MRI_EMBED_DIM = 64

CLINICAL_EMBED_DIM = 64

DROPOUT_MRI = 0.25

DROPOUT_CLINICAL = 0.20

DROPOUT_FUSION = 0.30


# =============================================================================
# ORIGINAL NOTEBOOK-35B SETTINGS
# =============================================================================

RELIABILITY_BATCH_SIZE = 32

RELIABILITY_MAX_EPOCHS = 100

RELIABILITY_PATIENCE = 20

GATE_LEARNING_RATE = 5e-4

FUSION_LEARNING_RATE = 1e-4

RELIABILITY_WEIGHT_DECAY = 1e-4

RELIABILITY_LOSS_WEIGHT = 0.50

CLEAN_F1_TOLERANCE = 0.03

GATE_HIDDEN_DIM = 64

GATE_DROPOUT = 0.10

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


# =============================================================================
# LABELS
# =============================================================================

GRADES = np.array(
    [2, 3, 4],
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
# CLINICAL FEATURES
# =============================================================================

NUMERIC_FEATURES = [
    "age",
]

CATEGORICAL_FEATURES = [
    "sex",
    "mgmt",
    "idh",
    "one_p_19q",
    "eor",
    "biopsy_prior_to_imaging",
]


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
    candidates
):

    mapping = {
        normalize_name(column): column
        for column
        in dataframe.columns
    }

    for candidate in candidates:

        key = normalize_name(
            candidate
        )

        if key in mapping:

            return mapping[
                key
            ]

    raise RuntimeError(
        f"Could not find column from {candidates}\n"
        f"Available columns: {list(dataframe.columns)}"
    )


def get_split_subjects(
    file_path
):

    dataframe = pd.read_csv(
        file_path
    )

    subject_column = find_column(
        dataframe,
        [
            "subject_id",
            "subject",
            "patient_id",
        ]
    )

    return (
        dataframe[
            subject_column
        ]
        .astype(str)
        .str.strip()
        .tolist()
    )


def make_onehot():

    try:

        return OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False,
        )

    except TypeError:

        # Compatibility with older scikit-learn.
        return OneHotEncoder(
            handle_unknown="ignore",
            sparse=False,
        )


def build_clinical_preprocessor():

    numeric_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="median"
                )
            ),
            (
                "scaler",
                StandardScaler()
            ),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="most_frequent"
                )
            ),
            (
                "onehot",
                make_onehot()
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_pipeline,
                NUMERIC_FEATURES,
            ),
            (
                "categorical",
                categorical_pipeline,
                CATEGORICAL_FEATURES,
            ),
        ]
    )


def inverse_sqrt_class_weights(
    labels
):

    counts = np.bincount(
        labels,
        minlength=3
    ).astype(
        np.float64
    )

    if np.any(
        counts == 0
    ):

        raise RuntimeError(
            f"Missing class in training fold: "
            f"{counts.tolist()}"
        )

    weights = (
        1.0
        /
        np.sqrt(
            counts
        )
    )

    weights = (
        weights
        /
        weights.mean()
    )

    return (
        counts,
        weights
    )


def normalized_multiclass_auc(
    y_true,
    probabilities
):

    y_true = np.asarray(
        y_true,
        dtype=np.int64
    )

    probabilities = np.asarray(
        probabilities,
        dtype=np.float64
    )

    probabilities = np.clip(
        probabilities,
        1e-12,
        None
    )

    row_sum = probabilities.sum(
        axis=1,
        keepdims=True
    )

    probabilities = (
        probabilities
        /
        row_sum
    )

    try:

        return float(
            roc_auc_score(
                y_true,
                probabilities,
                labels=[0, 1, 2],
                multi_class="ovr",
                average="macro",
            )
        )

    except ValueError:

        return np.nan


def calculate_metrics(
    y_true,
    probabilities
):

    y_true = np.asarray(
        y_true,
        dtype=np.int64
    )

    probabilities = np.asarray(
        probabilities,
        dtype=np.float64
    )

    probabilities = np.clip(
        probabilities,
        1e-12,
        None
    )

    probabilities = (
        probabilities
        /
        probabilities.sum(
            axis=1,
            keepdims=True
        )
    )

    predictions = np.argmax(
        probabilities,
        axis=1
    )

    class_f1 = f1_score(
        y_true,
        predictions,
        labels=[0, 1, 2],
        average=None,
        zero_division=0,
    )

    return {
        "accuracy":
            accuracy_score(
                y_true,
                predictions
            ),

        "balanced_accuracy":
            balanced_accuracy_score(
                y_true,
                predictions
            ),

        "macro_f1":
            f1_score(
                y_true,
                predictions,
                labels=[0, 1, 2],
                average="macro",
                zero_division=0,
            ),

        "weighted_f1":
            f1_score(
                y_true,
                predictions,
                labels=[0, 1, 2],
                average="weighted",
                zero_division=0,
            ),

        "macro_auc":
            normalized_multiclass_auc(
                y_true,
                probabilities
            ),

        "g2_f1":
            class_f1[0],

        "g3_f1":
            class_f1[1],

        "g4_f1":
            class_f1[2],

        "confusion_matrix":
            confusion_matrix(
                y_true,
                predictions,
                labels=[0, 1, 2],
            ),

        "predictions":
            predictions,

        "probabilities":
            probabilities,
    }


# =============================================================================
# HEADER
# =============================================================================

print("=" * 90)
print(
    "NOTEBOOK 39 — DEGRADATION-AWARE RELIABILITY GRADE "
    "MATCHED 5-FOLD DEVELOPMENT CV"
)
print("=" * 90)

print()
print(
    "Original test set loaded: NO"
)

print(
    "Development cohort: original TRAIN + VALIDATION only"
)

print(
    "Outer folds: exact Notebook-38B assignments"
)

print(
    "MRI raw features: frozen segmentation-pretrained Swin features"
)

print(
    "Grade-trained MRI checkpoint used for feature extraction: NO"
)

print()
print(
    "IMPORTANT:"
)

print(
    "Checkpoint selection uses the outer validation fold to MATCH Notebook 38B."
)

print(
    "Therefore results are exploratory/development CV, not unbiased nested CV."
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


# =============================================================================
# DEVELOPMENT SUBJECTS — NO TEST FILE IS LOADED
# =============================================================================

train_subjects = get_split_subjects(
    TRAIN_SPLIT_FILE
)

validation_subjects = get_split_subjects(
    VAL_SPLIT_FILE
)

development_subjects = (
    train_subjects
    +
    validation_subjects
)

if len(
    development_subjects
) != 420:

    raise RuntimeError(
        f"Expected 420 development subjects, "
        f"found {len(development_subjects)}"
    )

if len(
    set(
        development_subjects
    )
) != 420:

    raise RuntimeError(
        "Duplicate development subjects."
    )


# =============================================================================
# LOAD EXACT 38B OUTER FOLD ASSIGNMENTS
# =============================================================================

if not HIERARCHICAL_OOF_FILE.exists():

    raise RuntimeError(
        "Notebook-38B OOF file not found:\n"
        f"{HIERARCHICAL_OOF_FILE}"
    )

hierarchical_oof = pd.read_csv(
    HIERARCHICAL_OOF_FILE
)

required_oof_columns = {
    "fold",
    "subject_id",
}

if not required_oof_columns.issubset(
    hierarchical_oof.columns
):

    raise RuntimeError(
        "38B OOF file must contain fold and subject_id."
    )

hierarchical_oof[
    "subject_id"
] = (
    hierarchical_oof[
        "subject_id"
    ]
    .astype(str)
    .str.strip()
)

if len(
    hierarchical_oof
) != 420:

    raise RuntimeError(
        "38B OOF file does not contain 420 rows."
    )

if hierarchical_oof[
    "subject_id"
].duplicated().any():

    raise RuntimeError(
        "Duplicate subjects in 38B OOF file."
    )

if set(
    hierarchical_oof[
        "subject_id"
    ]
) != set(
    development_subjects
):

    missing_in_oof = (
        set(
            development_subjects
        )
        -
        set(
            hierarchical_oof[
                "subject_id"
            ]
        )
    )

    extra_in_oof = (
        set(
            hierarchical_oof[
                "subject_id"
            ]
        )
        -
        set(
            development_subjects
        )
    )

    raise RuntimeError(
        "38B fold subjects do not match development cohort.\n"
        f"Missing: {sorted(missing_in_oof)[:20]}\n"
        f"Extra: {sorted(extra_in_oof)[:20]}"
    )

fold_map = dict(
    zip(
        hierarchical_oof[
            "subject_id"
        ],
        hierarchical_oof[
            "fold"
        ].astype(int)
    )
)

print()
print("=" * 90)
print("DEVELOPMENT COHORT / FOLD SAFETY")
print("=" * 90)

print(
    "Development subjects:",
    len(
        development_subjects
    )
)

print(
    "38B OOF subjects:",
    len(
        hierarchical_oof
    )
)

print(
    "Fold IDs:",
    sorted(
        set(
            fold_map.values()
        )
    )
)

print(
    "Subject/fold match: PASSED"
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
    ]
)

grade_column = find_column(
    master_df,
    [
        "grade",
        "tumor_grade",
        "tumour_grade",
    ]
)

age_column = find_column(
    master_df,
    [
        "age",
        "age_at_mri",
        "age at mri",
        "age_at_diagnosis",
    ]
)

sex_column = find_column(
    master_df,
    [
        "sex",
        "gender",
    ]
)

mgmt_column = find_column(
    master_df,
    [
        "mgmt",
        "mgmt_status",
        "mgmt status",
    ]
)

idh_column = find_column(
    master_df,
    [
        "idh",
        "idh_status",
        "idh status",
    ]
)

one_p_19q_column = find_column(
    master_df,
    [
        "one_p_19q",
        "1p_19q",
        "1p/19q",
        "1p19q",
        "1p_19q_status",
    ]
)

eor_column = find_column(
    master_df,
    [
        "eor",
        "extent_of_resection",
        "extent of resection",
    ]
)

biopsy_column = find_column(
    master_df,
    [
        "biopsy_prior_to_imaging",
        "biopsy prior to imaging",
        "prior_biopsy",
        "biopsy_prior",
    ]
)

clinical_df = master_df[
    [
        subject_column,
        grade_column,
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
    "grade",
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
    "grade"
] = pd.to_numeric(
    clinical_df[
        "grade"
    ],
    errors="coerce"
)

clinical_df[
    "age"
] = pd.to_numeric(
    clinical_df[
        "age"
    ],
    errors="coerce"
)

for column in CATEGORICAL_FEATURES:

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

clinical_df = clinical_df[
    clinical_df[
        "subject_id"
    ].isin(
        development_subjects
    )
].copy()

clinical_df = (
    clinical_df
    .set_index(
        "subject_id"
    )
    .loc[
        development_subjects
    ]
    .reset_index()
)

if len(
    clinical_df
) != 420:

    raise RuntimeError(
        "Master clinical table does not contain "
        "all 420 development subjects."
    )

clinical_df[
    "label"
] = clinical_df[
    "grade"
].map(
    GRADE_TO_CLASS
)

if clinical_df[
    "label"
].isna().any():

    raise RuntimeError(
        "Invalid/missing grade labels."
    )

clinical_df[
    "label"
] = clinical_df[
    "label"
].astype(int)

clinical_df[
    "fold"
] = clinical_df[
    "subject_id"
].map(
    fold_map
)

if clinical_df[
    "fold"
].isna().any():

    raise RuntimeError(
        "Missing fold assignment."
    )

clinical_df[
    "fold"
] = clinical_df[
    "fold"
].astype(int)


# =============================================================================
# LOAD RAW MRI FEATURE CACHES
# =============================================================================

def load_feature_cache(
    file_path
):

    cache = np.load(
        file_path,
        allow_pickle=True
    )

    required = {
        "features",
        "subject_id",
        "grade",
    }

    if not required.issubset(
        cache.files
    ):

        raise RuntimeError(
            f"Missing keys in {file_path}\n"
            f"Available: {cache.files}"
        )

    features = np.asarray(
        cache[
            "features"
        ]
    )

    subject_ids = (
        cache[
            "subject_id"
        ]
        .astype(str)
    )

    grades = (
        cache[
            "grade"
        ]
        .astype(np.int64)
    )

    return (
        features,
        subject_ids,
        grades
    )


(
    train_mri_features,
    train_mri_subjects,
    train_mri_grades,
) = load_feature_cache(
    TRAIN_MRI_FEATURE_FILE
)

(
    val_mri_features,
    val_mri_subjects,
    val_mri_grades,
) = load_feature_cache(
    VAL_MRI_FEATURE_FILE
)

all_mri_features = np.concatenate(
    [
        train_mri_features,
        val_mri_features,
    ],
    axis=0
)

all_mri_subjects = np.concatenate(
    [
        train_mri_subjects,
        val_mri_subjects,
    ],
    axis=0
)

all_mri_grades = np.concatenate(
    [
        train_mri_grades,
        val_mri_grades,
    ],
    axis=0
)

if len(
    all_mri_subjects
) != 420:

    raise RuntimeError(
        f"Expected 420 MRI feature rows, "
        f"found {len(all_mri_subjects)}"
    )

if len(
    set(
        all_mri_subjects.tolist()
    )
) != 420:

    raise RuntimeError(
        "Duplicate MRI feature subject IDs."
    )

mri_feature_map = {
    str(subject_id):
        np.asarray(
            feature,
            dtype=np.float64
        )

    for subject_id, feature
    in zip(
        all_mri_subjects,
        all_mri_features
    )
}

mri_grade_map = {
    str(subject_id):
        int(grade)

    for subject_id, grade
    in zip(
        all_mri_subjects,
        all_mri_grades
    )
}

missing_mri_features = [
    subject_id

    for subject_id
    in development_subjects

    if subject_id
    not in mri_feature_map
]

if missing_mri_features:

    raise RuntimeError(
        f"Missing MRI features for "
        f"{len(missing_mri_features)} subjects:\n"
        f"{missing_mri_features[:20]}"
    )

for row in clinical_df.itertuples():

    cached_grade = (
        mri_grade_map[
            row.subject_id
        ]
    )

    if cached_grade != int(
        row.grade
    ):

        raise RuntimeError(
            f"MRI-cache grade mismatch for "
            f"{row.subject_id}: "
            f"cache={cached_grade}, "
            f"master={row.grade}"
        )

raw_feature_dim = (
    np.asarray(
        next(
            iter(
                mri_feature_map.values()
            )
        )
    )
    .reshape(-1)
    .shape[0]
)

print()
print("=" * 90)
print("MRI FEATURE CACHE SAFETY")
print("=" * 90)

print(
    "Total feature rows:",
    len(
        mri_feature_map
    )
)

print(
    "Raw MRI feature dimension:",
    raw_feature_dim
)

print(
    "Feature provenance:"
)

print(
    "  Notebook 32 frozen segmentation-pretrained Swin"
)

print(
    "  No grade-trained MRI checkpoint used for feature extraction"
)

print(
    "Cache grade/subject verification: PASSED"
)


# =============================================================================
# PREPROCESSING — FIT SEPARATELY INSIDE EACH OUTER FOLD
# =============================================================================

def build_fold_inputs(
    train_df,
    val_df
):

    X_mri_train_raw = np.stack(
        [
            mri_feature_map[
                subject_id
            ].reshape(-1)

            for subject_id
            in train_df[
                "subject_id"
            ]
        ],
        axis=0
    ).astype(
        np.float64
    )

    X_mri_val_raw = np.stack(
        [
            mri_feature_map[
                subject_id
            ].reshape(-1)

            for subject_id
            in val_df[
                "subject_id"
            ]
        ],
        axis=0
    ).astype(
        np.float64
    )

    # -------------------------------------------------------------------------
    # MRI scaler
    # -------------------------------------------------------------------------

    mri_scaler = StandardScaler()

    X_mri_train_scaled = (
        mri_scaler
        .fit_transform(
            X_mri_train_raw
        )
    )

    X_mri_val_scaled = (
        mri_scaler
        .transform(
            X_mri_val_raw
        )
    )

    # -------------------------------------------------------------------------
    # MRI PCA — Notebook 34 expects 32 MRI dimensions
    # -------------------------------------------------------------------------

    n_components = min(
        MRI_PCA_DIM,
        X_mri_train_scaled.shape[1],
        X_mri_train_scaled.shape[0] - 1,
    )

    if n_components != MRI_PCA_DIM:

        raise RuntimeError(
            f"Could not create {MRI_PCA_DIM}-D PCA. "
            f"Available n_components={n_components}"
        )

    mri_pca = PCA(
        n_components=MRI_PCA_DIM,
        random_state=SEED,
    )

    X_mri_train_pca = (
        mri_pca
        .fit_transform(
            X_mri_train_scaled
        )
    )

    X_mri_val_pca = (
        mri_pca
        .transform(
            X_mri_val_scaled
        )
    )

    # -------------------------------------------------------------------------
    # Clinical preprocessing
    # -------------------------------------------------------------------------

    clinical_preprocessor = (
        build_clinical_preprocessor()
    )

    X_clinical_train = (
        clinical_preprocessor
        .fit_transform(
            train_df[
                NUMERIC_FEATURES
                +
                CATEGORICAL_FEATURES
            ]
        )
    )

    X_clinical_val = (
        clinical_preprocessor
        .transform(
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

    # -------------------------------------------------------------------------
    # Final combined scaler, matching the Notebook-32/34 design
    # -------------------------------------------------------------------------

    combined_train = np.concatenate(
        [
            X_mri_train_pca,
            X_clinical_train,
        ],
        axis=1
    )

    combined_val = np.concatenate(
        [
            X_mri_val_pca,
            X_clinical_val,
        ],
        axis=1
    )

    fusion_scaler = StandardScaler()

    combined_train = (
        fusion_scaler
        .fit_transform(
            combined_train
        )
    )

    combined_val = (
        fusion_scaler
        .transform(
            combined_val
        )
    )

    mri_dim = (
        X_mri_train_pca.shape[
            1
        ]
    )

    X_mri_train = combined_train[
        :,
        :mri_dim
    ].astype(
        np.float32
    )

    X_mri_val = combined_val[
        :,
        :mri_dim
    ].astype(
        np.float32
    )

    X_clinical_train = combined_train[
        :,
        mri_dim:
    ].astype(
        np.float32
    )

    X_clinical_val = combined_val[
        :,
        mri_dim:
    ].astype(
        np.float32
    )

    bundle = {
        "mri_scaler":
            mri_scaler,

        "mri_pca":
            mri_pca,

        "clinical_preprocessor":
            clinical_preprocessor,

        "fusion_scaler":
            fusion_scaler,

        "mri_input_dim":
            int(
                X_mri_train.shape[1]
            ),

        "clinical_input_dim":
            int(
                X_clinical_train.shape[1]
            ),

        "numeric_features":
            NUMERIC_FEATURES,

        "categorical_features":
            CATEGORICAL_FEATURES,

        "test_used":
            False,
    }

    return (
        X_mri_train,
        X_clinical_train,
        X_mri_val,
        X_clinical_val,
        bundle,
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
        index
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


# =============================================================================
# NOTEBOOK-34 COMMON EMBEDDING MODEL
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

    def forward(
        self,
        mri,
        clinical
    ):

        mri_embedding = self.mri_branch(
            mri
        )

        clinical_embedding = (
            self.clinical_branch(
                clinical
            )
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


@torch.no_grad()
def evaluate_common(
    model,
    loader,
    criterion
):

    model.eval()

    losses = []

    y_true = []

    probabilities = []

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

        probs = torch.softmax(
            logits,
            dim=1
        )

        losses.append(
            float(
                loss.item()
            )
        )

        y_true.extend(
            labels
            .cpu()
            .numpy()
            .tolist()
        )

        probabilities.extend(
            probs
            .cpu()
            .numpy()
            .tolist()
        )

    metrics = calculate_metrics(
        y_true,
        probabilities
    )

    metrics[
        "loss"
    ] = float(
        np.mean(
            losses
        )
    )

    return metrics


def train_common_embedding(
    fold,
    X_mri_train,
    X_clinical_train,
    y_train,
    X_mri_val,
    X_clinical_val,
    y_val,
    class_weights_tensor,
):

    set_seed(
        SEED
        +
        fold
        *
        100
        +
        1
    )

    train_dataset = MultimodalDataset(
        X_mri_train,
        X_clinical_train,
        y_train,
    )

    val_dataset = MultimodalDataset(
        X_mri_val,
        X_clinical_val,
        y_val,
    )

    generator = torch.Generator()

    generator.manual_seed(
        SEED
        +
        fold
        *
        100
        +
        2
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=COMMON_BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        generator=generator,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=COMMON_BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    model = CommonEmbeddingGradeNet(
        mri_input_dim=
            X_mri_train.shape[1],

        clinical_input_dim=
            X_clinical_train.shape[1],
    ).to(
        DEVICE
    )

    criterion = nn.CrossEntropyLoss(
        weight=
            class_weights_tensor
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=COMMON_LR,
        weight_decay=COMMON_WEIGHT_DECAY,
    )

    best_macro_f1 = -np.inf

    best_balanced_accuracy = -np.inf

    best_epoch = 0

    best_state = None

    best_metrics = None

    epochs_without_improvement = 0

    history = []

    for epoch in range(
        1,
        COMMON_MAX_EPOCHS + 1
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

        validation = evaluate_common(
            model,
            val_loader,
            criterion,
        )

        train_loss = float(
            np.mean(
                train_losses
            )
        )

        history.append(
            {
                "fold":
                    fold,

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

                "g2_f1":
                    validation[
                        "g2_f1"
                    ],

                "g3_f1":
                    validation[
                        "g3_f1"
                    ],

                "g4_f1":
                    validation[
                        "g4_f1"
                    ],
            }
        )

        print()

        print(
            f"Fold {fold} | COMMON "
            f"Epoch {epoch:03d}/{COMMON_MAX_EPOCHS}"
        )

        print(
            f"Train Loss={train_loss:.4f} | "
            f"Val Macro-F1={validation['macro_f1']:.4f} | "
            f"BalAcc={validation['balanced_accuracy']:.4f} | "
            f"AUC={validation['macro_auc']:.4f}"
        )

        print(
            f"G2 F1={validation['g2_f1']:.4f} | "
            f"G3 F1={validation['g3_f1']:.4f} | "
            f"G4 F1={validation['g4_f1']:.4f}"
        )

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

            best_state = copy.deepcopy(
                model.state_dict()
            )

            best_metrics = copy.deepcopy(
                validation
            )

            epochs_without_improvement = 0

            print(
                "*** NEW BEST COMMON-EMBEDDING MODEL ***"
            )

        else:

            epochs_without_improvement += 1

        if (
            epochs_without_improvement
            >=
            COMMON_PATIENCE
        ):

            print(
                "Common-embedding early stopping."
            )

            break

    if best_state is None:

        raise RuntimeError(
            f"Fold {fold}: no common-embedding "
            "checkpoint selected."
        )

    pd.DataFrame(
        history
    ).to_csv(
        RESULT_DIR
        /
        f"fold_{fold}_common_history.csv",
        index=False
    )

    return (
        best_state,
        best_epoch,
        best_metrics,
    )


# =============================================================================
# NOTEBOOK-35B DEGRADATION-AWARE RELIABILITY MODEL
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

        # Original 35B starts reliability at equal 50/50 weighting.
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
        clinical
    ):

        mri_embedding = self.mri_branch(
            mri
        )

        clinical_embedding = (
            self.clinical_branch(
                clinical
            )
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

        # 2x makes alpha=(0.5,0.5) identical to Notebook 34.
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


def load_common_weights_into_reliability(
    model,
    common_state
):

    current_state = model.state_dict()

    loaded_keys = []

    for (
        key,
        value
    ) in common_state.items():

        if (
            key
            in current_state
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

    return loaded_keys


def freeze_reliability_encoders(
    model
):

    for parameter in (
        model
        .mri_branch
        .parameters()
    ):

        parameter.requires_grad = False

    for parameter in (
        model
        .clinical_branch
        .parameters()
    ):

        parameter.requires_grad = False

    for parameter in (
        model
        .reliability_gate
        .parameters()
    ):

        parameter.requires_grad = True

    for parameter in (
        model
        .fusion_head
        .parameters()
    ):

        parameter.requires_grad = True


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


def build_augmented_training_batch(
    mri,
    clinical,
    labels,
):

    batch_size = (
        mri.shape[
            0
        ]
    )

    mri_degraded = degrade_tensor(
        mri,
        MRI_MASK_RATE,
        MRI_NOISE_STD,
    )

    clinical_degraded = degrade_tensor(
        clinical,
        CLINICAL_MASK_RATE,
        CLINICAL_NOISE_STD,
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
                dtype=torch.long,
            ),
            torch.full(
                (batch_size,),
                MRI_DEGRADED,
                device=DEVICE,
                dtype=torch.long,
            ),
            torch.full(
                (batch_size,),
                CLINICAL_DEGRADED,
                device=DEVICE,
                dtype=torch.long,
            ),
            torch.full(
                (batch_size,),
                MRI_MISSING,
                device=DEVICE,
                dtype=torch.long,
            ),
            torch.full(
                (batch_size,),
                CLINICAL_MISSING,
                device=DEVICE,
                dtype=torch.long,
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

    return F.mse_loss(
        alpha[
            supervision_mask
        ],
        target[
            supervision_mask
        ],
    )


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
        size=output.shape,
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


@torch.no_grad()
def evaluate_reliability_condition(
    model,
    mri_array,
    clinical_array,
    labels,
):

    dataset = MultimodalDataset(
        mri_array,
        clinical_array,
        labels,
    )

    loader = DataLoader(
        dataset,
        batch_size=RELIABILITY_BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    model.eval()

    y_true = []

    probabilities = []

    alpha_rows = []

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

        probs = torch.softmax(
            logits,
            dim=1
        )

        y_true.extend(
            target
            .cpu()
            .numpy()
            .tolist()
        )

        probabilities.extend(
            probs
            .cpu()
            .numpy()
            .tolist()
        )

        alpha_rows.extend(
            alpha
            .cpu()
            .numpy()
            .tolist()
        )

    metrics = calculate_metrics(
        y_true,
        probabilities
    )

    metrics[
        "alpha"
    ] = np.asarray(
        alpha_rows,
        dtype=np.float64
    )

    return metrics


def build_validation_conditions(
    fold,
    X_mri_val,
    X_clinical_val,
):

    # Fold-specific seeds keep conditions deterministic while preventing
    # accidental reuse of the exact same random corruption pattern.
    mri_degraded = deterministic_degrade(
        X_mri_val,
        MRI_MASK_RATE,
        MRI_NOISE_STD,
        SEED
        +
        fold
        *
        1000
        +
        101,
    )

    clinical_degraded = deterministic_degrade(
        X_clinical_val,
        CLINICAL_MASK_RATE,
        CLINICAL_NOISE_STD,
        SEED
        +
        fold
        *
        1000
        +
        202,
    )

    return {
        "clean":
            (
                X_mri_val,
                X_clinical_val,
            ),

        "mri_degraded":
            (
                mri_degraded,
                X_clinical_val,
            ),

        "clinical_degraded":
            (
                X_mri_val,
                clinical_degraded,
            ),

        "mri_missing":
            (
                np.zeros_like(
                    X_mri_val
                ),
                X_clinical_val,
            ),

        "clinical_missing":
            (
                X_mri_val,
                np.zeros_like(
                    X_clinical_val
                ),
            ),
    }


def evaluate_all_conditions(
    model,
    validation_conditions,
    labels,
):

    output = {}

    for (
        condition_name,
        (
            mri_array,
            clinical_array,
        )
    ) in validation_conditions.items():

        output[
            condition_name
        ] = evaluate_reliability_condition(
            model,
            mri_array,
            clinical_array,
            labels,
        )

    return output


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


def train_reliability_model(
    fold,
    common_state,
    common_best_macro_f1,
    X_mri_train,
    X_clinical_train,
    y_train,
    X_mri_val,
    X_clinical_val,
    y_val,
    class_weights_tensor,
):

    set_seed(
        SEED
        +
        fold
        *
        100
        +
        20
    )

    model = DegradationAwareReliabilityNet(
        mri_input_dim=
            X_mri_train.shape[1],

        clinical_input_dim=
            X_clinical_train.shape[1],
    )

    loaded_keys = (
        load_common_weights_into_reliability(
            model,
            common_state
        )
    )

    freeze_reliability_encoders(
        model
    )

    model = model.to(
        DEVICE
    )

    train_dataset = MultimodalDataset(
        X_mri_train,
        X_clinical_train,
        y_train,
    )

    generator = torch.Generator()

    generator.manual_seed(
        SEED
        +
        fold
        *
        100
        +
        21
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=RELIABILITY_BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        generator=generator,
    )

    criterion = nn.CrossEntropyLoss(
        weight=
            class_weights_tensor
    )

    optimizer = torch.optim.AdamW(
        [
            {
                "params":
                    model
                    .reliability_gate
                    .parameters(),

                "lr":
                    GATE_LEARNING_RATE,
            },

            {
                "params":
                    model
                    .fusion_head
                    .parameters(),

                "lr":
                    FUSION_LEARNING_RATE,
            },
        ],
        weight_decay=
            RELIABILITY_WEIGHT_DECAY,
    )

    validation_conditions = (
        build_validation_conditions(
            fold,
            X_mri_val,
            X_clinical_val,
        )
    )

    # -------------------------------------------------------------------------
    # Epoch 0 = exact common-embedding model because alpha starts at 0.5/0.5
    # -------------------------------------------------------------------------

    epoch0 = evaluate_all_conditions(
        model,
        validation_conditions,
        y_val,
    )

    clean0 = epoch0[
        "clean"
    ]

    if (
        abs(
            clean0[
                "macro_f1"
            ]
            -
            common_best_macro_f1
        )
        >
        1e-6
    ):

        raise RuntimeError(
            f"Fold {fold}: epoch-0 reliability model "
            "does not reproduce common-embedding model.\n"
            f"Common F1={common_best_macro_f1:.8f}\n"
            f"Epoch0 F1={clean0['macro_f1']:.8f}"
        )

    minimum_clean_f1 = (
        common_best_macro_f1
        -
        CLEAN_F1_TOLERANCE
    )

    best_robustness_f1 = (
        robustness_macro_f1(
            epoch0
        )
    )

    best_clean_f1 = (
        clean0[
            "macro_f1"
        ]
    )

    best_epoch = 0

    best_state = copy.deepcopy(
        model.state_dict()
    )

    best_results = copy.deepcopy(
        epoch0
    )

    epochs_without_improvement = 0

    history = [
        {
            "fold":
                fold,

            "epoch":
                0,

            "classification_loss":
                np.nan,

            "reliability_loss":
                np.nan,

            "total_loss":
                np.nan,

            "clean_macro_f1":
                clean0[
                    "macro_f1"
                ],

            "clean_balanced_accuracy":
                clean0[
                    "balanced_accuracy"
                ],

            "clean_macro_auc":
                clean0[
                    "macro_auc"
                ],

            "robustness_mean_macro_f1":
                best_robustness_f1,

            "mean_alpha_mri_clean":
                float(
                    clean0[
                        "alpha"
                    ][
                        :,
                        0
                    ].mean()
                ),

            "mean_alpha_clinical_clean":
                float(
                    clean0[
                        "alpha"
                    ][
                        :,
                        1
                    ].mean()
                ),
        }
    ]

    print()
    print(
        f"Fold {fold} RELIABILITY epoch 0"
    )

    print(
        f"Clean Macro-F1={best_clean_f1:.4f} | "
        f"Robust mean Macro-F1={best_robustness_f1:.4f} | "
        f"minimum clean F1={minimum_clean_f1:.4f}"
    )

    print(
        f"Loaded common-model tensors: "
        f"{len(loaded_keys)}"
    )

    for epoch in range(
        1,
        RELIABILITY_MAX_EPOCHS + 1
    ):

        # Match original Notebook 35B:
        # frozen encoders stay in eval mode;
        # train only reliability gate and fusion head.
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
                condition,
            ) = build_augmented_training_batch(
                mri,
                clinical,
                labels,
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
                augmented_clinical,
            )

            classification_loss = (
                criterion(
                    logits,
                    augmented_labels,
                )
            )

            reliability_loss = (
                reliability_supervision_loss(
                    alpha,
                    condition,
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
                max_norm=5.0,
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

        results = evaluate_all_conditions(
            model,
            validation_conditions,
            y_val,
        )

        clean_metrics = results[
            "clean"
        ]

        robust_mean = (
            robustness_macro_f1(
                results
            )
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

        history.append(
            {
                "fold":
                    fold,

                "epoch":
                    epoch,

                "classification_loss":
                    mean_classification_loss,

                "reliability_loss":
                    mean_reliability_loss,

                "total_loss":
                    mean_total_loss,

                "clean_macro_f1":
                    clean_metrics[
                        "macro_f1"
                    ],

                "clean_balanced_accuracy":
                    clean_metrics[
                        "balanced_accuracy"
                    ],

                "clean_macro_auc":
                    clean_metrics[
                        "macro_auc"
                    ],

                "robustness_mean_macro_f1":
                    robust_mean,

                "mean_alpha_mri_clean":
                    float(
                        clean_metrics[
                            "alpha"
                        ][
                            :,
                            0
                        ].mean()
                    ),

                "mean_alpha_clinical_clean":
                    float(
                        clean_metrics[
                            "alpha"
                        ][
                            :,
                            1
                        ].mean()
                    ),
            }
        )

        print()

        print(
            f"Fold {fold} | RELIABILITY "
            f"Epoch {epoch:03d}/{RELIABILITY_MAX_EPOCHS}"
        )

        print(
            f"Loss={mean_total_loss:.4f} | "
            f"Clean F1={clean_metrics['macro_f1']:.4f} | "
            f"Clean BalAcc={clean_metrics['balanced_accuracy']:.4f} | "
            f"Clean AUC={clean_metrics['macro_auc']:.4f}"
        )

        print(
            f"Robust mean F1={robust_mean:.4f} | "
            f"alpha MRI={clean_metrics['alpha'][:,0].mean():.4f} | "
            f"alpha Clinical={clean_metrics['alpha'][:,1].mean():.4f}"
        )

        eligible = (
            clean_metrics[
                "macro_f1"
            ]
            >=
            minimum_clean_f1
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

            best_state = copy.deepcopy(
                model.state_dict()
            )

            best_results = copy.deepcopy(
                results
            )

            epochs_without_improvement = 0

            print(
                "*** NEW BEST RELIABILITY MODEL ***"
            )

        else:

            epochs_without_improvement += 1

        if (
            epochs_without_improvement
            >=
            RELIABILITY_PATIENCE
        ):

            print(
                "Reliability-model early stopping."
            )

            break

    pd.DataFrame(
        history
    ).to_csv(
        RESULT_DIR
        /
        f"fold_{fold}_reliability_history.csv",
        index=False,
    )

    model.load_state_dict(
        best_state
    )

    final_results = evaluate_all_conditions(
        model,
        validation_conditions,
        y_val,
    )

    return {
        "model":
            model,

        "best_state":
            best_state,

        "best_epoch":
            best_epoch,

        "best_clean_f1":
            best_clean_f1,

        "best_robustness_f1":
            best_robustness_f1,

        "minimum_clean_f1":
            minimum_clean_f1,

        "final_results":
            final_results,
    }


# =============================================================================
# 5-FOLD MATCHED DEVELOPMENT CV
# =============================================================================

fold_rows = []

oof_rows = []


for fold in [
    1,
    2,
    3,
    4,
    5,
]:

    print()
    print()
    print("=" * 90)
    print(
        f"FOLD {fold}/5"
    )
    print("=" * 90)

    fold_train_df = (
        clinical_df[
            clinical_df[
                "fold"
            ]
            !=
            fold
        ]
        .copy()
        .reset_index(
            drop=True
        )
    )

    fold_val_df = (
        clinical_df[
            clinical_df[
                "fold"
            ]
            ==
            fold
        ]
        .copy()
        .reset_index(
            drop=True
        )
    )

    if len(
        fold_train_df
    ) != 336:

        raise RuntimeError(
            f"Fold {fold}: expected 336 train, "
            f"got {len(fold_train_df)}"
        )

    if len(
        fold_val_df
    ) != 84:

        raise RuntimeError(
            f"Fold {fold}: expected 84 validation, "
            f"got {len(fold_val_df)}"
        )

    print(
        "Train:",
        len(
            fold_train_df
        )
    )

    print(
        "Validation:",
        len(
            fold_val_df
        )
    )

    print()

    print(
        "Train grade distribution:"
    )

    print(
        fold_train_df[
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
        fold_val_df[
            "grade"
        ]
        .value_counts()
        .sort_index()
    )

    # -------------------------------------------------------------------------
    # Fold-specific preprocessing
    # -------------------------------------------------------------------------

    (
        X_mri_train,
        X_clinical_train,
        X_mri_val,
        X_clinical_val,
        preprocessing_bundle,
    ) = build_fold_inputs(
        fold_train_df,
        fold_val_df,
    )

    print()

    print(
        "Fold-specific MRI dimension:",
        X_mri_train.shape[1]
    )

    print(
        "Fold-specific clinical dimension:",
        X_clinical_train.shape[1]
    )

    joblib.dump(
        preprocessing_bundle,
        MODEL_DIR
        /
        f"fold_{fold}_preprocessing.pkl"
    )

    # -------------------------------------------------------------------------
    # Labels / class weights
    # -------------------------------------------------------------------------

    y_train = (
        fold_train_df[
            "label"
        ]
        .to_numpy(
            dtype=np.int64
        )
    )

    y_val = (
        fold_val_df[
            "label"
        ]
        .to_numpy(
            dtype=np.int64
        )
    )

    (
        class_counts,
        class_weights,
    ) = inverse_sqrt_class_weights(
        y_train
    )

    class_weights_tensor = torch.tensor(
        class_weights,
        dtype=torch.float32,
        device=DEVICE,
    )

    print()

    print(
        "Class counts:",
        class_counts.tolist()
    )

    print(
        "Inverse-sqrt class weights:",
        class_weights.tolist()
    )

    # -------------------------------------------------------------------------
    # Stage A — common embedding
    # -------------------------------------------------------------------------

    (
        common_state,
        common_best_epoch,
        common_best_metrics,
    ) = train_common_embedding(
        fold,
        X_mri_train,
        X_clinical_train,
        y_train,
        X_mri_val,
        X_clinical_val,
        y_val,
        class_weights_tensor,
    )

    common_checkpoint_file = (
        MODEL_DIR
        /
        f"fold_{fold}_common_best.pth"
    )

    torch.save(
        {
            "fold":
                fold,

            "epoch":
                common_best_epoch,

            "model_state_dict":
                common_state,

            "validation_macro_f1":
                common_best_metrics[
                    "macro_f1"
                ],

            "validation_balanced_accuracy":
                common_best_metrics[
                    "balanced_accuracy"
                ],

            "validation_macro_auc":
                common_best_metrics[
                    "macro_auc"
                ],

            "mri_input_dim":
                X_mri_train.shape[1],

            "clinical_input_dim":
                X_clinical_train.shape[1],

            "class_weights":
                class_weights,

            "phase":
                "phase2_matched_development_cv",

            "original_test_used":
                False,
        },
        common_checkpoint_file
    )

    print()
    print(
        f"Fold {fold} best COMMON epoch: "
        f"{common_best_epoch}"
    )

    print(
        f"Fold {fold} best COMMON Macro-F1: "
        f"{common_best_metrics['macro_f1']:.4f}"
    )

    # -------------------------------------------------------------------------
    # Stage B — degradation-aware reliability gate
    # -------------------------------------------------------------------------

    reliability = train_reliability_model(
        fold,
        common_state,
        common_best_metrics[
            "macro_f1"
        ],
        X_mri_train,
        X_clinical_train,
        y_train,
        X_mri_val,
        X_clinical_val,
        y_val,
        class_weights_tensor,
    )

    final_clean = (
        reliability[
            "final_results"
        ][
            "clean"
        ]
    )

    final_robustness = (
        robustness_macro_f1(
            reliability[
                "final_results"
            ]
        )
    )

    reliability_checkpoint_file = (
        MODEL_DIR
        /
        f"fold_{fold}_reliability_best.pth"
    )

    torch.save(
        {
            "fold":
                fold,

            "epoch":
                reliability[
                    "best_epoch"
                ],

            "common_best_epoch":
                common_best_epoch,

            "model_state_dict":
                reliability[
                    "best_state"
                ],

            "clean_macro_f1":
                final_clean[
                    "macro_f1"
                ],

            "clean_balanced_accuracy":
                final_clean[
                    "balanced_accuracy"
                ],

            "clean_macro_auc":
                final_clean[
                    "macro_auc"
                ],

            "robustness_macro_f1":
                final_robustness,

            "mri_input_dim":
                X_mri_train.shape[1],

            "clinical_input_dim":
                X_clinical_train.shape[1],

            "class_weights":
                class_weights,

            "selection_rule":
                "maximize_degraded_mean_macro_f1_with_clean_f1_constraint",

            "minimum_clean_macro_f1":
                reliability[
                    "minimum_clean_f1"
                ],

            "phase":
                "phase2_matched_development_cv",

            "original_test_used":
                False,

            "note":
                "Outer validation fold used for checkpoint selection to match Notebook 38B protocol.",
        },
        reliability_checkpoint_file
    )

    print()
    print("=" * 70)
    print(
        f"FOLD {fold} FINAL RELIABILITY RESULT"
    )
    print("=" * 70)

    print(
        "Best common epoch:",
        common_best_epoch
    )

    print(
        "Best reliability epoch:",
        reliability[
            "best_epoch"
        ]
    )

    print(
        f"Clean Accuracy: "
        f"{final_clean['accuracy']:.4f}"
    )

    print(
        f"Clean Balanced Accuracy: "
        f"{final_clean['balanced_accuracy']:.4f}"
    )

    print(
        f"Clean Macro-F1: "
        f"{final_clean['macro_f1']:.4f}"
    )

    print(
        f"Clean Macro-AUC: "
        f"{final_clean['macro_auc']:.4f}"
    )

    print(
        f"G2 F1={final_clean['g2_f1']:.4f} | "
        f"G3 F1={final_clean['g3_f1']:.4f} | "
        f"G4 F1={final_clean['g4_f1']:.4f}"
    )

    print(
        f"Robustness mean Macro-F1: "
        f"{final_robustness:.4f}"
    )

    print(
        "Confusion matrix:"
    )

    print(
        final_clean[
            "confusion_matrix"
        ]
    )

    fold_rows.append(
        {
            "fold":
                fold,

            "common_best_epoch":
                common_best_epoch,

            "reliability_best_epoch":
                reliability[
                    "best_epoch"
                ],

            "accuracy":
                final_clean[
                    "accuracy"
                ],

            "balanced_accuracy":
                final_clean[
                    "balanced_accuracy"
                ],

            "macro_f1":
                final_clean[
                    "macro_f1"
                ],

            "weighted_f1":
                final_clean[
                    "weighted_f1"
                ],

            "macro_auc":
                final_clean[
                    "macro_auc"
                ],

            "g2_f1":
                final_clean[
                    "g2_f1"
                ],

            "g3_f1":
                final_clean[
                    "g3_f1"
                ],

            "g4_f1":
                final_clean[
                    "g4_f1"
                ],

            "robustness_mean_macro_f1":
                final_robustness,
        }
    )

    final_probabilities = (
        final_clean[
            "probabilities"
        ]
    )

    final_predictions = (
        final_clean[
            "predictions"
        ]
    )

    final_alpha = (
        final_clean[
            "alpha"
        ]
    )

    for index in range(
        len(
            fold_val_df
        )
    ):

        oof_rows.append(
            {
                "fold":
                    fold,

                "subject_id":
                    fold_val_df.iloc[
                        index
                    ][
                        "subject_id"
                    ],

                "true_label":
                    int(
                        y_val[
                            index
                        ]
                    ),

                "true_grade":
                    int(
                        CLASS_TO_GRADE[
                            int(
                                y_val[
                                    index
                                ]
                            )
                        ]
                    ),

                "predicted_label":
                    int(
                        final_predictions[
                            index
                        ]
                    ),

                "predicted_grade":
                    int(
                        CLASS_TO_GRADE[
                            int(
                                final_predictions[
                                    index
                                ]
                            )
                        ]
                    ),

                "p_g2":
                    float(
                        final_probabilities[
                            index,
                            0
                        ]
                    ),

                "p_g3":
                    float(
                        final_probabilities[
                            index,
                            1
                        ]
                    ),

                "p_g4":
                    float(
                        final_probabilities[
                            index,
                            2
                        ]
                    ),

                "alpha_mri":
                    float(
                        final_alpha[
                            index,
                            0
                        ]
                    ),

                "alpha_clinical":
                    float(
                        final_alpha[
                            index,
                            1
                        ]
                    ),
            }
        )

    if torch.cuda.is_available():

        torch.cuda.empty_cache()


# =============================================================================
# SAVE FOLD RESULTS / OOF
# =============================================================================

fold_results_df = pd.DataFrame(
    fold_rows
)

fold_results_file = (
    RESULT_DIR
    /
    "phase2_reliability_5fold_results.csv"
)

fold_results_df.to_csv(
    fold_results_file,
    index=False
)

oof_df = pd.DataFrame(
    oof_rows
)

oof_df = (
    oof_df
    .sort_values(
        [
            "fold",
            "subject_id",
        ]
    )
    .reset_index(
        drop=True
    )
)

if len(
    oof_df
) != 420:

    raise RuntimeError(
        f"Expected 420 OOF rows, "
        f"found {len(oof_df)}"
    )

if oof_df[
    "subject_id"
].duplicated().any():

    raise RuntimeError(
        "Duplicate subjects in reliability OOF."
    )

oof_file = (
    RESULT_DIR
    /
    "phase2_reliability_oof_predictions.csv"
)

oof_df.to_csv(
    oof_file,
    index=False
)


# =============================================================================
# AGGREGATED RELIABILITY OOF METRICS
# =============================================================================

reliability_probabilities = (
    oof_df[
        [
            "p_g2",
            "p_g3",
            "p_g4",
        ]
    ]
    .to_numpy(
        dtype=np.float64
    )
)

reliability_true = (
    oof_df[
        "true_label"
    ]
    .to_numpy(
        dtype=np.int64
    )
)

reliability_metrics = calculate_metrics(
    reliability_true,
    reliability_probabilities,
)


# =============================================================================
# AUDIT / COMPARE WITH NOTEBOOK 38B ON THE SAME 420 SUBJECTS
# =============================================================================

hierarchical_compare = hierarchical_oof.copy()

hierarchical_compare[
    "subject_id"
] = (
    hierarchical_compare[
        "subject_id"
    ]
    .astype(str)
    .str.strip()
)

for required_column in [
    "true_label",
    "p_g2",
    "p_g3",
    "p_g4",
]:

    if required_column not in hierarchical_compare.columns:

        raise RuntimeError(
            f"38B OOF file missing "
            f"required column: {required_column}"
        )

hierarchical_probabilities = (
    hierarchical_compare[
        [
            "p_g2",
            "p_g3",
            "p_g4",
        ]
    ]
    .to_numpy(
        dtype=np.float64
    )
)

hierarchical_true = (
    hierarchical_compare[
        "true_label"
    ]
    .to_numpy(
        dtype=np.int64
    )
)

hierarchical_metrics = calculate_metrics(
    hierarchical_true,
    hierarchical_probabilities,
)

comparison_df = pd.DataFrame(
    [
        {
            "model":
                "Degradation_Aware_Reliability",

            "accuracy":
                reliability_metrics[
                    "accuracy"
                ],

            "balanced_accuracy":
                reliability_metrics[
                    "balanced_accuracy"
                ],

            "macro_f1":
                reliability_metrics[
                    "macro_f1"
                ],

            "weighted_f1":
                reliability_metrics[
                    "weighted_f1"
                ],

            "macro_auc":
                reliability_metrics[
                    "macro_auc"
                ],

            "g2_f1":
                reliability_metrics[
                    "g2_f1"
                ],

            "g3_f1":
                reliability_metrics[
                    "g3_f1"
                ],

            "g4_f1":
                reliability_metrics[
                    "g4_f1"
                ],
        },

        {
            "model":
                "Hierarchical_38B",

            "accuracy":
                hierarchical_metrics[
                    "accuracy"
                ],

            "balanced_accuracy":
                hierarchical_metrics[
                    "balanced_accuracy"
                ],

            "macro_f1":
                hierarchical_metrics[
                    "macro_f1"
                ],

            "weighted_f1":
                hierarchical_metrics[
                    "weighted_f1"
                ],

            "macro_auc":
                hierarchical_metrics[
                    "macro_auc"
                ],

            "g2_f1":
                hierarchical_metrics[
                    "g2_f1"
                ],

            "g3_f1":
                hierarchical_metrics[
                    "g3_f1"
                ],

            "g4_f1":
                hierarchical_metrics[
                    "g4_f1"
                ],
        },
    ]
)

comparison_file = (
    RESULT_DIR
    /
    "phase2_reliability_vs_hierarchical_summary.csv"
)

comparison_df.to_csv(
    comparison_file,
    index=False
)


# =============================================================================
# SUBJECT-LEVEL MATCH SAFETY
# =============================================================================

matched = (
    oof_df[
        [
            "subject_id",
            "fold",
            "true_label",
            "predicted_label",
            "p_g2",
            "p_g3",
            "p_g4",
        ]
    ]
    .rename(
        columns={
            "predicted_label":
                "reliability_predicted_label",

            "p_g2":
                "reliability_p_g2",

            "p_g3":
                "reliability_p_g3",

            "p_g4":
                "reliability_p_g4",
        }
    )
    .merge(
        hierarchical_compare[
            [
                "subject_id",
                "fold",
                "true_label",
                "predicted_label",
                "p_g2",
                "p_g3",
                "p_g4",
            ]
        ].rename(
            columns={
                "fold":
                    "hierarchical_fold",

                "true_label":
                    "hierarchical_true_label",

                "predicted_label":
                    "hierarchical_predicted_label",

                "p_g2":
                    "hierarchical_p_g2",

                "p_g3":
                    "hierarchical_p_g3",

                "p_g4":
                    "hierarchical_p_g4",
            }
        ),
        on="subject_id",
        how="inner",
        validate="one_to_one",
    )
)

if len(
    matched
) != 420:

    raise RuntimeError(
        "Could not pair all 420 OOF subjects."
    )

if not np.array_equal(
    matched[
        "fold"
    ].to_numpy(
        dtype=int
    ),
    matched[
        "hierarchical_fold"
    ].to_numpy(
        dtype=int
    ),
):

    raise RuntimeError(
        "Fold mismatch between Notebook 39 and 38B."
    )

if not np.array_equal(
    matched[
        "true_label"
    ].to_numpy(
        dtype=int
    ),
    matched[
        "hierarchical_true_label"
    ].to_numpy(
        dtype=int
    ),
):

    raise RuntimeError(
        "True-label mismatch between Notebook 39 and 38B."
    )

matched[
    "reliability_correct"
] = (
    matched[
        "reliability_predicted_label"
    ]
    ==
    matched[
        "true_label"
    ]
).astype(int)

matched[
    "hierarchical_correct"
] = (
    matched[
        "hierarchical_predicted_label"
    ]
    ==
    matched[
        "true_label"
    ]
).astype(int)

matched_file = (
    RESULT_DIR
    /
    "phase2_subject_level_model_comparison.csv"
)

matched.to_csv(
    matched_file,
    index=False
)


# =============================================================================
# SUMMARY
# =============================================================================

summary_rows = []

for metric_name in [
    "accuracy",
    "balanced_accuracy",
    "macro_f1",
    "weighted_f1",
    "macro_auc",
    "g2_f1",
    "g3_f1",
    "g4_f1",
    "robustness_mean_macro_f1",
]:

    if metric_name not in fold_results_df.columns:

        continue

    values = fold_results_df[
        metric_name
    ].to_numpy(
        dtype=np.float64
    )

    summary_rows.append(
        {
            "metric":
                metric_name,

            "mean":
                float(
                    np.nanmean(
                        values
                    )
                ),

            "std":
                float(
                    np.nanstd(
                        values,
                        ddof=1
                    )
                ),
        }
    )

summary_df = pd.DataFrame(
    summary_rows
)

summary_file = (
    RESULT_DIR
    /
    "phase2_reliability_5fold_summary.csv"
)

summary_df.to_csv(
    summary_file,
    index=False
)


# =============================================================================
# FINAL TERMINAL OUTPUT
# =============================================================================

print()
print()
print("=" * 90)
print("NOTEBOOK 39 COMPLETE")
print("=" * 90)

print()
print(
    "5-fold reliability results:"
)

print(
    fold_results_df.to_string(
        index=False
    )
)

print()
print(
    "Mean ± SD across reliability folds:"
)

for row in summary_rows:

    print(
        f"{row['metric']:28s}: "
        f"{row['mean']:.4f} ± "
        f"{row['std']:.4f}"
    )

print()
print("=" * 90)
print("AGGREGATED OOF — DEGRADATION-AWARE RELIABILITY")
print("=" * 90)

print(
    f"Accuracy:          "
    f"{reliability_metrics['accuracy']:.4f}"
)

print(
    f"Balanced Accuracy: "
    f"{reliability_metrics['balanced_accuracy']:.4f}"
)

print(
    f"Macro-F1:          "
    f"{reliability_metrics['macro_f1']:.4f}"
)

print(
    f"Weighted F1:       "
    f"{reliability_metrics['weighted_f1']:.4f}"
)

print(
    f"Macro-AUC:         "
    f"{reliability_metrics['macro_auc']:.4f}"
)

print(
    f"G2 F1:             "
    f"{reliability_metrics['g2_f1']:.4f}"
)

print(
    f"G3 F1:             "
    f"{reliability_metrics['g3_f1']:.4f}"
)

print(
    f"G4 F1:             "
    f"{reliability_metrics['g4_f1']:.4f}"
)

print()

print(
    "Confusion matrix "
    "(rows true G2/G3/G4; columns predicted G2/G3/G4):"
)

print(
    reliability_metrics[
        "confusion_matrix"
    ]
)

print()

print(
    classification_report(
        reliability_true,
        reliability_metrics[
            "predictions"
        ],
        labels=[0, 1, 2],
        target_names=[
            "G2",
            "G3",
            "G4",
        ],
        digits=4,
        zero_division=0,
    )
)

print()
print("=" * 90)
print("MATCHED DEVELOPMENT COMPARISON")
print("=" * 90)

print(
    comparison_df.to_string(
        index=False
    )
)

print()

reliability_only_correct = int(
    (
        (
            matched[
                "reliability_correct"
            ]
            ==
            1
        )
        &
        (
            matched[
                "hierarchical_correct"
            ]
            ==
            0
        )
    ).sum()
)

hierarchical_only_correct = int(
    (
        (
            matched[
                "reliability_correct"
            ]
            ==
            0
        )
        &
        (
            matched[
                "hierarchical_correct"
            ]
            ==
            1
        )
    ).sum()
)

both_correct = int(
    (
        (
            matched[
                "reliability_correct"
            ]
            ==
            1
        )
        &
        (
            matched[
                "hierarchical_correct"
            ]
            ==
            1
        )
    ).sum()
)

both_wrong = int(
    (
        (
            matched[
                "reliability_correct"
            ]
            ==
            0
        )
        &
        (
            matched[
                "hierarchical_correct"
            ]
            ==
            0
        )
    ).sum()
)

print(
    "Subject-level correctness comparison:"
)

print(
    "Both correct:",
    both_correct
)

print(
    "Reliability only correct:",
    reliability_only_correct
)

print(
    "Hierarchical only correct:",
    hierarchical_only_correct
)

print(
    "Both wrong:",
    both_wrong
)

print()
print(
    "IMPORTANT INTERPRETATION:"
)

print(
    "These are matched exploratory development-CV results."
)

print(
    "Both model-development pipelines used outer validation folds for "
    "checkpoint/model selection."
)

print(
    "Do NOT describe these scores as unbiased external/test performance."
)

print(
    "Do NOT use the original held-out 75-patient test set for further tuning."
)

print()
print(
    "Saved:"
)

print(
    fold_results_file
)

print(
    summary_file
)

print(
    oof_file
)

print(
    comparison_file
)

print(
    matched_file
)

print()

print(
    "Original held-out test set accessed: NO"
)

print("=" * 90)
