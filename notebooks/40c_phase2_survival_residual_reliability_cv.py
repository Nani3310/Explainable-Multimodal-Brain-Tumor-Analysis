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

from lifelines import CoxPHFitter
from lifelines.utils import concordance_index

from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# =============================================================================
# NOTEBOOK 40C
# PHASE-2 SURVIVAL CHALLENGER
# RESIDUAL RELIABILITY DEEP COX + PAIRWISE RANKING
#
# PURPOSE
# -------
# 40B showed that the original fixed-Cox reliability gate adds essentially no
# clean development OOF discrimination over the fold-specific simple Cox model.
#
# 40C therefore keeps the stable fold-specific Cox model as an EXACT epoch-0
# backbone, but adds small trainable nonlinear residual experts:
#
#   MRI residual expert
#   Clinical residual expert
#   Cross-modal residual interaction
#   Reliability gate
#
# Training objective:
#   robust Cox loss
# + pairwise ranking loss
# + reliability supervision
# + residual regularization
#
# SAFETY
# ------
# - Development cohort only: 419 patients from Notebook 40A.
# - Exact same 5 folds as 40A / 40B.
# - No frozen test cache or test split is loaded.
# - All preprocessing and Cox fitting are fold-specific.
# - Outer validation folds are used for checkpoint selection, matching the
#   exploratory development protocol used in 40B.
# =============================================================================


# =============================================================================
# PATHS
# =============================================================================

ROOT = Path.home() / "Desktop" / "Project_Brain_Tumor"

TRAIN_MRI_FEATURE_FILE = (
    ROOT / "results" / "mri_survival_train_swin_roi_features.npz"
)

VAL_MRI_FEATURE_FILE = (
    ROOT / "results" / "mri_survival_validation_swin_roi_features.npz"
)

MASTER_FILE = (
    ROOT / "clinical" / "UCSF_PDGM_Clean_495_Patient_Master.xlsx"
)

MASTER_SHEET = "Patient_Master_495"

FOLD_FILE = (
    ROOT
    / "results"
    / "phase2_survival_audit"
    / "survival_development_5fold_assignments.csv"
)

BASELINE_OOF_FILE = (
    ROOT
    / "results"
    / "phase2_survival_reliability_cv"
    / "phase2_survival_reliability_oof_predictions.csv"
)

RESULT_DIR = (
    ROOT
    / "results"
    / "phase2_survival_residual_reliability_cv"
)

MODEL_DIR = (
    ROOT
    / "models"
    / "phase2_survival_residual_reliability_cv"
)

RESULT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)


# =============================================================================
# SETTINGS
# =============================================================================

SEED = 42
N_FOLDS = 5

MRI_PCA_DIM = 32
COX_PENALIZER = 10.0

MAX_EPOCHS = 300
EARLY_STOPPING_PATIENCE = 50

LEARNING_RATE = 3e-4
WEIGHT_DECAY = 5e-4

QUALITY_HIDDEN = 16
RESIDUAL_HIDDEN = 16
INTERACTION_HIDDEN = 16

GATE_DROPOUT = 0.10
RESIDUAL_DROPOUT = 0.15

# Residual correction is bounded so the model starts from and stays anchored
# to the strong linear Cox backbone.
RESIDUAL_SCALE = 0.50

PAIRWISE_RANKING_WEIGHT = 0.20
RELIABILITY_LOSS_WEIGHT = 0.25
RESIDUAL_PENALTY_WEIGHT = 0.01

RANKING_TEMPERATURE = 1.0

# Model selection:
# - never select a candidate with worse clean C-index than epoch 0
# - require robustness not to collapse by more than 0.02
# - require all four reliability shifts to move in the correct direction
ROBUSTNESS_TOLERANCE = 0.02


# =============================================================================
# DEGRADATION — MATCH PREVIOUS RELIABILITY EXPERIMENTS
# =============================================================================

MRI_MASK_RATE = 0.35
MRI_NOISE_STD = 0.75

CLINICAL_MASK_RATE = 0.30
CLINICAL_NOISE_STD = 0.50


# =============================================================================
# CLINICAL PREDICTORS
# =============================================================================

NUMERIC_FEATURES = [
    "age",
    "grade",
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
# DEVICE / SEED
# =============================================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed(SEED)


# =============================================================================
# GENERAL HELPERS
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


def find_column(dataframe, candidates):
    mapping = {
        normalize_name(column): column
        for column in dataframe.columns
    }

    for candidate in candidates:
        key = normalize_name(candidate)

        if key in mapping:
            return mapping[key]

    raise RuntimeError(
        f"Could not find column from {candidates}\n"
        f"Available columns: {list(dataframe.columns)}"
    )


def make_onehot():
    try:
        return OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False,
        )

    except TypeError:
        return OneHotEncoder(
            handle_unknown="ignore",
            sparse=False,
        )


def build_clinical_preprocessor():
    numeric_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median"),
            ),
            (
                "scaler",
                StandardScaler(),
            ),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="most_frequent"),
            ),
            (
                "onehot",
                make_onehot(),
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


def calculate_cindex(duration, event, log_risk):
    duration = np.asarray(duration, dtype=np.float64).reshape(-1)
    event = np.asarray(event, dtype=np.int64).reshape(-1)
    log_risk = np.asarray(log_risk, dtype=np.float64).reshape(-1)

    return float(
        concordance_index(
            duration,
            -log_risk,
            event,
        )
    )


# =============================================================================
# COX LOSS — BRESLOW TIES
# =============================================================================

def cox_breslow_loss(log_risk, duration, event):
    log_risk = log_risk.reshape(-1)
    duration = duration.reshape(-1)
    event = event.reshape(-1)

    event_mask = event > 0.5

    event_times = torch.unique(
        duration[event_mask]
    )

    log_likelihood = torch.zeros(
        (),
        dtype=log_risk.dtype,
        device=log_risk.device,
    )

    total_events = torch.clamp(
        event.sum(),
        min=1.0,
    )

    for event_time in event_times:
        events_at_time = (
            (duration == event_time)
            &
            event_mask
        )

        number_events = events_at_time.sum()

        risk_set = (
            duration >= event_time
        )

        event_risk_sum = (
            log_risk[events_at_time]
            .sum()
        )

        risk_logsumexp = torch.logsumexp(
            log_risk[risk_set],
            dim=0,
        )

        log_likelihood = (
            log_likelihood
            +
            event_risk_sum
            -
            number_events
            *
            risk_logsumexp
        )

    return (
        -log_likelihood
        /
        total_events
    )


# =============================================================================
# CENSORING-AWARE PAIRWISE RANKING LOSS
#
# Pair (i,j) is comparable when:
#   subject i experienced an event
#   AND time_i < time_j
#
# Then i should have higher predicted risk than j.
# =============================================================================

def pairwise_ranking_loss(
    log_risk,
    duration,
    event,
    temperature=1.0,
):
    risk_i = log_risk[:, None]
    risk_j = log_risk[None, :]

    time_i = duration[:, None]
    time_j = duration[None, :]

    event_i = event[:, None] > 0.5

    comparable = (
        event_i
        &
        (time_i < time_j)
    )

    if comparable.sum() == 0:
        return torch.zeros(
            (),
            dtype=log_risk.dtype,
            device=log_risk.device,
        )

    difference = (
        risk_i
        -
        risk_j
    ) / temperature

    # Want risk_i > risk_j.
    loss_matrix = F.softplus(
        -difference
    )

    return loss_matrix[
        comparable
    ].mean()


# =============================================================================
# LOAD MRI FEATURE CACHES
# =============================================================================

def load_feature_cache(file_path):
    cache = np.load(
        file_path,
        allow_pickle=True,
    )

    required = {
        "features",
        "subject_id",
        "os",
        "event",
    }

    if not required.issubset(set(cache.files)):
        raise RuntimeError(
            f"Missing keys in {file_path}\n"
            f"Available: {list(cache.files)}"
        )

    return (
        np.asarray(cache["features"]),
        cache["subject_id"].astype(str),
        cache["os"].astype(np.float64),
        cache["event"].astype(np.int64),
    )


# =============================================================================
# HEADER
# =============================================================================

print("=" * 96)
print(
    "NOTEBOOK 40C — RESIDUAL RELIABILITY DEEP COX "
    "+ PAIRWISE RANKING"
)
print("=" * 96)

print()
print("Development cohort only: YES")
print("Frozen test split/cache accessed: NO")
print("Exact Notebook 40A folds: YES")
print("Fold-specific preprocessing: YES")
print("Fold-specific Cox backbone: YES")
print("Epoch-0 exact simple-Cox reproduction: REQUIRED")
print("Outer fold checkpoint selection: YES")
print("Interpretation: exploratory development CV")
print()
print(f"Device: {DEVICE}")

if torch.cuda.is_available():
    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )


# =============================================================================
# LOAD DEVELOPMENT FOLDS
# =============================================================================

if not FOLD_FILE.exists():
    raise FileNotFoundError(
        "Notebook 40A fold file not found:\n"
        f"{FOLD_FILE}"
    )

development_df = pd.read_csv(
    FOLD_FILE
)

required_fold_columns = {
    "subject_id",
    "os",
    "event",
    "grade",
    "original_split",
    "fold",
}

missing_fold_columns = (
    required_fold_columns
    -
    set(development_df.columns)
)

if missing_fold_columns:
    raise RuntimeError(
        "40A fold file missing columns:\n"
        f"{sorted(missing_fold_columns)}"
    )

development_df["subject_id"] = (
    development_df["subject_id"]
    .astype(str)
    .str.strip()
)

development_df["os"] = pd.to_numeric(
    development_df["os"],
    errors="raise",
)

development_df["event"] = pd.to_numeric(
    development_df["event"],
    errors="raise",
).astype(int)

development_df["grade"] = pd.to_numeric(
    development_df["grade"],
    errors="raise",
)

development_df["fold"] = pd.to_numeric(
    development_df["fold"],
    errors="raise",
).astype(int)

if len(development_df) != 419:
    raise RuntimeError(
        f"Expected 419 patients, found {len(development_df)}"
    )

if development_df["subject_id"].duplicated().any():
    raise RuntimeError(
        "Duplicate development subject IDs."
    )

if set(development_df["fold"]) != {1, 2, 3, 4, 5}:
    raise RuntimeError(
        "Unexpected fold IDs."
    )

print()
print("=" * 96)
print("DEVELOPMENT COHORT")
print("=" * 96)
print("Subjects:", len(development_df))
print("Events:", int(development_df["event"].sum()))
print(
    "Censored:",
    int(
        len(development_df)
        -
        development_df["event"].sum()
    )
)


# =============================================================================
# MRI FEATURE MAP
# =============================================================================

(
    train_features,
    train_subjects,
    train_os_cache,
    train_event_cache,
) = load_feature_cache(
    TRAIN_MRI_FEATURE_FILE
)

(
    val_features,
    val_subjects,
    val_os_cache,
    val_event_cache,
) = load_feature_cache(
    VAL_MRI_FEATURE_FILE
)

all_features = np.concatenate(
    [train_features, val_features],
    axis=0,
)

all_subjects = np.concatenate(
    [train_subjects, val_subjects],
    axis=0,
)

all_os_cache = np.concatenate(
    [train_os_cache, val_os_cache],
    axis=0,
)

all_event_cache = np.concatenate(
    [train_event_cache, val_event_cache],
    axis=0,
)

if len(all_subjects) != 419:
    raise RuntimeError(
        "Expected 419 MRI cache rows."
    )

if len(set(all_subjects.tolist())) != 419:
    raise RuntimeError(
        "Duplicate MRI cache subject IDs."
    )

mri_feature_map = {
    str(subject_id):
        np.asarray(
            feature,
            dtype=np.float64,
        ).reshape(-1)

    for subject_id, feature
    in zip(
        all_subjects,
        all_features,
    )
}

cache_os_map = {
    str(subject_id): float(os_value)
    for subject_id, os_value
    in zip(all_subjects, all_os_cache)
}

cache_event_map = {
    str(subject_id): int(event_value)
    for subject_id, event_value
    in zip(all_subjects, all_event_cache)
}

for row in development_df.itertuples():
    if row.subject_id not in mri_feature_map:
        raise RuntimeError(
            f"Missing MRI feature for {row.subject_id}"
        )

    if not np.isclose(
        cache_os_map[row.subject_id],
        float(row.os),
    ):
        raise RuntimeError(
            f"OS mismatch for {row.subject_id}"
        )

    if (
        cache_event_map[row.subject_id]
        !=
        int(row.event)
    ):
        raise RuntimeError(
            f"Event mismatch for {row.subject_id}"
        )

raw_mri_dim = len(
    next(iter(mri_feature_map.values()))
)

print()
print("MRI cache verification: PASSED")
print("Raw MRI feature dimension:", raw_mri_dim)


# =============================================================================
# LOAD CLINICAL DATA
# =============================================================================

master_df = pd.read_excel(
    MASTER_FILE,
    sheet_name=MASTER_SHEET,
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

grade_column = find_column(
    master_df,
    [
        "grade",
        "tumor_grade",
        "tumour_grade",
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
        grade_column,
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
    "grade_master",
    "sex",
    "mgmt",
    "idh",
    "one_p_19q",
    "eor",
    "biopsy_prior_to_imaging",
]

clinical_df["subject_id"] = (
    clinical_df["subject_id"]
    .astype(str)
    .str.strip()
)

clinical_df["age"] = pd.to_numeric(
    clinical_df["age"],
    errors="coerce",
)

clinical_df["grade_master"] = pd.to_numeric(
    clinical_df["grade_master"],
    errors="coerce",
)

for column in CATEGORICAL_FEATURES:
    clinical_df[column] = clinical_df[column].apply(
        lambda value:
            str(value).strip()
            if pd.notna(value)
            else np.nan
    )

clinical_df = clinical_df[
    clinical_df["subject_id"].isin(
        development_df["subject_id"]
    )
].copy()

development_df = development_df.merge(
    clinical_df,
    on="subject_id",
    how="left",
    validate="one_to_one",
)

if len(development_df) != 419:
    raise RuntimeError(
        "Clinical merge changed row count."
    )

if development_df["age"].isna().any():
    raise RuntimeError(
        "Missing development age."
    )

if development_df["grade_master"].isna().any():
    raise RuntimeError(
        "Missing master grade."
    )

if not np.allclose(
    development_df["grade"].to_numpy(
        dtype=np.float64
    ),
    development_df["grade_master"].to_numpy(
        dtype=np.float64
    ),
):
    raise RuntimeError(
        "Grade mismatch between 40A and master workbook."
    )

development_df["grade"] = (
    development_df["grade_master"]
    .astype(np.float64)
)

development_df = development_df.drop(
    columns=["grade_master"]
)

print()
print(
    "Clinical predictors:",
    NUMERIC_FEATURES
    +
    CATEGORICAL_FEATURES
)
print("OS/event included as predictors: NO")


# =============================================================================
# FOLD PREPROCESSING
# =============================================================================

def build_fold_inputs(train_df, val_df):
    X_mri_train_raw = np.stack(
        [
            mri_feature_map[subject_id]
            for subject_id
            in train_df["subject_id"]
        ],
        axis=0,
    ).astype(np.float64)

    X_mri_val_raw = np.stack(
        [
            mri_feature_map[subject_id]
            for subject_id
            in val_df["subject_id"]
        ],
        axis=0,
    ).astype(np.float64)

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

    clinical_preprocessor = (
        build_clinical_preprocessor()
    )

    X_clinical_train_raw = (
        clinical_preprocessor
        .fit_transform(
            train_df[
                NUMERIC_FEATURES
                +
                CATEGORICAL_FEATURES
            ]
        )
    )

    X_clinical_val_raw = (
        clinical_preprocessor
        .transform(
            val_df[
                NUMERIC_FEATURES
                +
                CATEGORICAL_FEATURES
            ]
        )
    )

    X_clinical_train_raw = np.asarray(
        X_clinical_train_raw,
        dtype=np.float64,
    )

    X_clinical_val_raw = np.asarray(
        X_clinical_val_raw,
        dtype=np.float64,
    )

    X_train_raw = np.concatenate(
        [
            X_mri_train_pca,
            X_clinical_train_raw,
        ],
        axis=1,
    )

    X_val_raw = np.concatenate(
        [
            X_mri_val_pca,
            X_clinical_val_raw,
        ],
        axis=1,
    )

    fusion_scaler = StandardScaler()

    X_train = (
        fusion_scaler
        .fit_transform(
            X_train_raw
        )
        .astype(np.float32)
    )

    X_val = (
        fusion_scaler
        .transform(
            X_val_raw
        )
        .astype(np.float32)
    )

    mri_dim = MRI_PCA_DIM
    clinical_dim = (
        X_train.shape[1]
        -
        mri_dim
    )

    X_mri_train = X_train[:, :mri_dim]
    X_clinical_train = X_train[:, mri_dim:]

    X_mri_val = X_val[:, :mri_dim]
    X_clinical_val = X_val[:, mri_dim:]

    try:
        clinical_feature_names = (
            clinical_preprocessor
            .get_feature_names_out()
            .tolist()
        )

    except Exception:
        clinical_feature_names = [
            f"clinical_{index:02d}"
            for index in range(
                clinical_dim
            )
        ]

    feature_columns = (
        [
            f"mri_pc_{index:02d}"
            for index in range(
                mri_dim
            )
        ]
        +
        clinical_feature_names
    )

    if len(feature_columns) != X_train.shape[1]:
        raise RuntimeError(
            "Feature-name dimension mismatch."
        )

    preprocessing_bundle = {
        "mri_scaler": mri_scaler,
        "mri_pca": mri_pca,
        "clinical_preprocessor":
            clinical_preprocessor,
        "fusion_scaler": fusion_scaler,
        "clinical_numeric_features":
            NUMERIC_FEATURES,
        "clinical_categorical_features":
            CATEGORICAL_FEATURES,
        "feature_columns":
            feature_columns,
        "mri_feature_dim":
            mri_dim,
        "clinical_feature_dim":
            clinical_dim,
        "fused_feature_dim":
            int(X_train.shape[1]),
        "test_used":
            False,
    }

    return (
        X_train,
        X_val,
        X_mri_train,
        X_clinical_train,
        X_mri_val,
        X_clinical_val,
        feature_columns,
        preprocessing_bundle,
    )


# =============================================================================
# FOLD-SPECIFIC RIDGE COX BACKBONE
# =============================================================================

def fit_fold_cox(
    X_train,
    duration,
    event,
    feature_columns,
):
    frame = pd.DataFrame(
        X_train,
        columns=feature_columns,
    )

    frame["os"] = np.asarray(
        duration,
        dtype=np.float64,
    )

    frame["event"] = np.asarray(
        event,
        dtype=np.int64,
    )

    model = CoxPHFitter(
        penalizer=COX_PENALIZER,
        l1_ratio=0.0,
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        model.fit(
            frame,
            duration_col="os",
            event_col="event",
            show_progress=False,
        )

    return model


def predict_cox_risk(
    model,
    X,
    feature_columns,
):
    frame = pd.DataFrame(
        X,
        columns=feature_columns,
    )

    return (
        model
        .predict_log_partial_hazard(
            frame
        )
        .to_numpy()
        .reshape(-1)
        .astype(np.float64)
    )


# =============================================================================
# CHALLENGER MODEL
# =============================================================================

class ResidualReliabilityDeepCox(
    nn.Module
):
    def __init__(
        self,
        mri_dim,
        clinical_dim,
        beta_mri,
        beta_clinical,
    ):
        super().__init__()

        # Quality encoders used by the reliability gate.
        self.mri_quality = nn.Sequential(
            nn.Linear(
                mri_dim,
                QUALITY_HIDDEN,
            ),
            nn.LayerNorm(
                QUALITY_HIDDEN
            ),
            nn.GELU(),
        )

        self.clinical_quality = nn.Sequential(
            nn.Linear(
                clinical_dim,
                QUALITY_HIDDEN,
            ),
            nn.LayerNorm(
                QUALITY_HIDDEN
            ),
            nn.GELU(),
        )

        self.gate = nn.Sequential(
            nn.Linear(
                2 * QUALITY_HIDDEN,
                QUALITY_HIDDEN,
            ),
            nn.LayerNorm(
                QUALITY_HIDDEN
            ),
            nn.GELU(),
            nn.Dropout(
                GATE_DROPOUT
            ),
            nn.Linear(
                QUALITY_HIDDEN,
                2,
            ),
        )

        # 50/50 at epoch 0.
        nn.init.zeros_(
            self.gate[-1].weight
        )
        nn.init.zeros_(
            self.gate[-1].bias
        )

        # Small nonlinear residual experts.
        self.mri_residual = nn.Sequential(
            nn.Linear(
                mri_dim,
                RESIDUAL_HIDDEN,
            ),
            nn.LayerNorm(
                RESIDUAL_HIDDEN
            ),
            nn.GELU(),
            nn.Dropout(
                RESIDUAL_DROPOUT
            ),
            nn.Linear(
                RESIDUAL_HIDDEN,
                1,
            ),
        )

        self.clinical_residual = nn.Sequential(
            nn.Linear(
                clinical_dim,
                RESIDUAL_HIDDEN,
            ),
            nn.LayerNorm(
                RESIDUAL_HIDDEN
            ),
            nn.GELU(),
            nn.Dropout(
                RESIDUAL_DROPOUT
            ),
            nn.Linear(
                RESIDUAL_HIDDEN,
                1,
            ),
        )

        # Cross-modal residual interaction works on quality embeddings to keep
        # capacity small.
        self.interaction_residual = nn.Sequential(
            nn.Linear(
                2 * QUALITY_HIDDEN,
                INTERACTION_HIDDEN,
            ),
            nn.LayerNorm(
                INTERACTION_HIDDEN
            ),
            nn.GELU(),
            nn.Dropout(
                RESIDUAL_DROPOUT
            ),
            nn.Linear(
                INTERACTION_HIDDEN,
                1,
            ),
        )

        # Exact zero residual at epoch 0.
        nn.init.zeros_(
            self.mri_residual[-1].weight
        )
        nn.init.zeros_(
            self.mri_residual[-1].bias
        )

        nn.init.zeros_(
            self.clinical_residual[-1].weight
        )
        nn.init.zeros_(
            self.clinical_residual[-1].bias
        )

        nn.init.zeros_(
            self.interaction_residual[-1].weight
        )
        nn.init.zeros_(
            self.interaction_residual[-1].bias
        )

        self.register_buffer(
            "beta_mri",
            torch.tensor(
                beta_mri,
                dtype=torch.float32,
            )
        )

        self.register_buffer(
            "beta_clinical",
            torch.tensor(
                beta_clinical,
                dtype=torch.float32,
            )
        )

    def forward(
        self,
        mri,
        clinical,
    ):
        q_mri = self.mri_quality(
            mri
        )

        q_clinical = (
            self.clinical_quality(
                clinical
            )
        )

        quality_pair = torch.cat(
            [
                q_mri,
                q_clinical,
            ],
            dim=1,
        )

        alpha = torch.softmax(
            self.gate(
                quality_pair
            ),
            dim=1,
        )

        alpha_mri = alpha[:, 0]
        alpha_clinical = alpha[:, 1]

        base_mri = (
            mri
            *
            self.beta_mri
        ).sum(
            dim=1
        )

        base_clinical = (
            clinical
            *
            self.beta_clinical
        ).sum(
            dim=1
        )

        weighted_base = (
            2.0
            *
            alpha_mri
            *
            base_mri
            +
            2.0
            *
            alpha_clinical
            *
            base_clinical
        )

        residual_mri = (
            self.mri_residual(
                mri
            )
            .squeeze(1)
        )

        residual_clinical = (
            self.clinical_residual(
                clinical
            )
            .squeeze(1)
        )

        residual_interaction = (
            self.interaction_residual(
                quality_pair
            )
            .squeeze(1)
        )

        residual_raw = (
            2.0
            *
            alpha_mri
            *
            residual_mri
            +
            2.0
            *
            alpha_clinical
            *
            residual_clinical
            +
            residual_interaction
        )

        residual_correction = (
            RESIDUAL_SCALE
            *
            torch.tanh(
                residual_raw
            )
        )

        final_risk = (
            weighted_base
            +
            residual_correction
        )

        return {
            "risk":
                final_risk,

            "alpha":
                alpha,

            "base_mri":
                base_mri,

            "base_clinical":
                base_clinical,

            "weighted_base":
                weighted_base,

            "residual_mri":
                residual_mri,

            "residual_clinical":
                residual_clinical,

            "residual_interaction":
                residual_interaction,

            "residual_correction":
                residual_correction,
        }


# =============================================================================
# DEGRADATION / RELIABILITY
# =============================================================================

def degrade_tensor(
    tensor,
    mask_rate,
    noise_std,
):
    output = tensor.clone()

    mask = (
        torch.rand_like(output)
        <
        mask_rate
    )

    noise = (
        torch.randn_like(output)
        *
        noise_std
    )

    return torch.where(
        mask,
        torch.zeros_like(output),
        output + noise,
    )


def reliability_loss_for_condition(
    alpha,
    target_mri,
    target_clinical,
):
    target = torch.tensor(
        [
            target_mri,
            target_clinical,
        ],
        dtype=torch.float32,
        device=alpha.device,
    )

    target = (
        target
        .unsqueeze(0)
        .expand_as(alpha)
    )

    return F.mse_loss(
        alpha,
        target,
    )


def deterministic_degrade(
    array,
    mask_rate,
    noise_std,
    seed,
):
    rng = np.random.default_rng(seed)

    output = array.copy().astype(
        np.float32
    )

    mask = (
        rng.random(output.shape)
        <
        mask_rate
    )

    noise = rng.normal(
        loc=0.0,
        scale=noise_std,
        size=output.shape,
    ).astype(np.float32)

    return np.where(
        mask,
        0.0,
        output + noise,
    ).astype(np.float32)


def build_validation_conditions(
    fold,
    X_mri_val,
    X_clinical_val,
):
    return {
        "clean":
            (
                X_mri_val,
                X_clinical_val,
            ),

        "mri_degraded":
            (
                deterministic_degrade(
                    X_mri_val,
                    MRI_MASK_RATE,
                    MRI_NOISE_STD,
                    SEED
                    +
                    fold * 1000
                    +
                    401,
                ),
                X_clinical_val,
            ),

        "clinical_degraded":
            (
                X_mri_val,
                deterministic_degrade(
                    X_clinical_val,
                    CLINICAL_MASK_RATE,
                    CLINICAL_NOISE_STD,
                    SEED
                    +
                    fold * 1000
                    +
                    402,
                ),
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


@torch.no_grad()
def evaluate_condition(
    model,
    mri_array,
    clinical_array,
    duration,
    event,
):
    model.eval()

    mri_t = torch.tensor(
        mri_array,
        dtype=torch.float32,
        device=DEVICE,
    )

    clinical_t = torch.tensor(
        clinical_array,
        dtype=torch.float32,
        device=DEVICE,
    )

    output = model(
        mri_t,
        clinical_t,
    )

    risk = (
        output["risk"]
        .cpu()
        .numpy()
        .astype(np.float64)
    )

    alpha = (
        output["alpha"]
        .cpu()
        .numpy()
        .astype(np.float64)
    )

    residual = (
        output[
            "residual_correction"
        ]
        .cpu()
        .numpy()
        .astype(np.float64)
    )

    return {
        "cindex":
            calculate_cindex(
                duration,
                event,
                risk,
            ),

        "risk":
            risk,

        "alpha":
            alpha,

        "residual_correction":
            residual,
    }


def evaluate_all_conditions(
    model,
    conditions,
    duration,
    event,
):
    return {
        condition_name:
            evaluate_condition(
                model,
                mri_array,
                clinical_array,
                duration,
                event,
            )

        for (
            condition_name,
            (
                mri_array,
                clinical_array,
            )
        )
        in conditions.items()
    }


def robustness_cindex(results):
    return float(
        np.mean(
            [
                results["mri_degraded"]["cindex"],
                results["clinical_degraded"]["cindex"],
                results["mri_missing"]["cindex"],
                results["clinical_missing"]["cindex"],
            ]
        )
    )


def reliability_shift_checks(results):
    clean_mri = float(
        results["clean"]["alpha"][:, 0].mean()
    )

    clean_clinical = float(
        results["clean"]["alpha"][:, 1].mean()
    )

    return {
        "mri_degraded":
            float(
                results[
                    "mri_degraded"
                ][
                    "alpha"
                ][:, 0].mean()
            )
            <
            clean_mri,

        "clinical_degraded":
            float(
                results[
                    "clinical_degraded"
                ][
                    "alpha"
                ][:, 1].mean()
            )
            <
            clean_clinical,

        "mri_missing":
            float(
                results[
                    "mri_missing"
                ][
                    "alpha"
                ][:, 0].mean()
            )
            <
            clean_mri,

        "clinical_missing":
            float(
                results[
                    "clinical_missing"
                ][
                    "alpha"
                ][:, 1].mean()
            )
            <
            clean_clinical,
    }


# =============================================================================
# TRAIN CHALLENGER
# =============================================================================

def train_challenger(
    fold,
    X_mri_train,
    X_clinical_train,
    train_os,
    train_event,
    X_mri_val,
    X_clinical_val,
    val_os,
    val_event,
    beta_mri,
    beta_clinical,
):
    set_seed(
        SEED
        +
        fold * 100
        +
        31
    )

    model = ResidualReliabilityDeepCox(
        mri_dim=X_mri_train.shape[1],
        clinical_dim=
            X_clinical_train.shape[1],
        beta_mri=beta_mri,
        beta_clinical=beta_clinical,
    ).to(DEVICE)

    X_mri_train_t = torch.tensor(
        X_mri_train,
        dtype=torch.float32,
        device=DEVICE,
    )

    X_clinical_train_t = torch.tensor(
        X_clinical_train,
        dtype=torch.float32,
        device=DEVICE,
    )

    train_os_t = torch.tensor(
        train_os,
        dtype=torch.float32,
        device=DEVICE,
    )

    train_event_t = torch.tensor(
        train_event,
        dtype=torch.float32,
        device=DEVICE,
    )

    conditions = build_validation_conditions(
        fold,
        X_mri_val,
        X_clinical_val,
    )

    # -------------------------------------------------------------------------
    # Epoch 0: exact simple Cox reproduction
    # -------------------------------------------------------------------------

    epoch0 = evaluate_all_conditions(
        model,
        conditions,
        val_os,
        val_event,
    )

    base_clean = epoch0["clean"]["cindex"]

    base_robust = robustness_cindex(
        epoch0
    )

    if abs(
        epoch0["clean"]["alpha"][:, 0].mean()
        -
        0.5
    ) > 1e-6:
        raise RuntimeError(
            f"Fold {fold}: epoch-0 alpha MRI != 0.5"
        )

    if np.max(
        np.abs(
            epoch0[
                "clean"
            ][
                "residual_correction"
            ]
        )
    ) > 1e-8:
        raise RuntimeError(
            f"Fold {fold}: epoch-0 residual is not zero."
        )

    minimum_robust = (
        base_robust
        -
        ROBUSTNESS_TOLERANCE
    )

    best_epoch = 0
    best_clean = base_clean
    best_robust = base_robust
    best_state = copy.deepcopy(
        model.state_dict()
    )
    best_results = copy.deepcopy(
        epoch0
    )

    epochs_without_improvement = 0

    history_rows = [
        {
            "fold": fold,
            "epoch": 0,
            "mean_cox_loss": np.nan,
            "mean_ranking_loss": np.nan,
            "mean_reliability_loss": np.nan,
            "residual_penalty": np.nan,
            "total_loss": np.nan,
            "clean_cindex": base_clean,
            "robustness_mean_cindex":
                base_robust,
            "mean_abs_residual":
                0.0,
            "selected_best":
                True,
        }
    ]

    print()
    print(
        f"Fold {fold} CHALLENGER epoch 0"
    )
    print(
        f"Clean C-index={base_clean:.4f} | "
        f"Robust mean={base_robust:.4f} | "
        f"minimum robust={minimum_robust:.4f}"
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    for epoch in range(
        1,
        MAX_EPOCHS + 1,
    ):
        model.train()

        optimizer.zero_grad(
            set_to_none=True
        )

        # ---------------------------------------------------------------------
        # Build five complete risk sets
        # ---------------------------------------------------------------------

        clean = model(
            X_mri_train_t,
            X_clinical_train_t,
        )

        mri_degraded_input = degrade_tensor(
            X_mri_train_t,
            MRI_MASK_RATE,
            MRI_NOISE_STD,
        )

        mri_degraded = model(
            mri_degraded_input,
            X_clinical_train_t,
        )

        clinical_degraded_input = (
            degrade_tensor(
                X_clinical_train_t,
                CLINICAL_MASK_RATE,
                CLINICAL_NOISE_STD,
            )
        )

        clinical_degraded = model(
            X_mri_train_t,
            clinical_degraded_input,
        )

        zero_mri = torch.zeros_like(
            X_mri_train_t
        )

        mri_missing = model(
            zero_mri,
            X_clinical_train_t,
        )

        zero_clinical = torch.zeros_like(
            X_clinical_train_t
        )

        clinical_missing = model(
            X_mri_train_t,
            zero_clinical,
        )

        outputs = [
            clean,
            mri_degraded,
            clinical_degraded,
            mri_missing,
            clinical_missing,
        ]

        cox_losses = [
            cox_breslow_loss(
                output["risk"],
                train_os_t,
                train_event_t,
            )
            for output in outputs
        ]

        ranking_losses = [
            pairwise_ranking_loss(
                output["risk"],
                train_os_t,
                train_event_t,
                temperature=
                    RANKING_TEMPERATURE,
            )
            for output in outputs
        ]

        mean_cox_loss = torch.stack(
            cox_losses
        ).mean()

        mean_ranking_loss = torch.stack(
            ranking_losses
        ).mean()

        reliability_losses = [
            reliability_loss_for_condition(
                mri_degraded["alpha"],
                0.25,
                0.75,
            ),
            reliability_loss_for_condition(
                clinical_degraded["alpha"],
                0.75,
                0.25,
            ),
            reliability_loss_for_condition(
                mri_missing["alpha"],
                0.05,
                0.95,
            ),
            reliability_loss_for_condition(
                clinical_missing["alpha"],
                0.95,
                0.05,
            ),
        ]

        mean_reliability_loss = (
            torch.stack(
                reliability_losses
            )
            .mean()
        )

        residual_penalty = torch.stack(
            [
                output[
                    "residual_correction"
                ]
                .pow(2)
                .mean()

                for output in outputs
            ]
        ).mean()

        total_loss = (
            mean_cox_loss
            +
            PAIRWISE_RANKING_WEIGHT
            *
            mean_ranking_loss
            +
            RELIABILITY_LOSS_WEIGHT
            *
            mean_reliability_loss
            +
            RESIDUAL_PENALTY_WEIGHT
            *
            residual_penalty
        )

        total_loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=5.0,
        )

        optimizer.step()

        # ---------------------------------------------------------------------
        # Validation
        # ---------------------------------------------------------------------

        results = evaluate_all_conditions(
            model,
            conditions,
            val_os,
            val_event,
        )

        clean_cindex = (
            results["clean"]["cindex"]
        )

        robust_cindex = robustness_cindex(
            results
        )

        shifts = reliability_shift_checks(
            results
        )

        mean_abs_residual = float(
            np.mean(
                np.abs(
                    results[
                        "clean"
                    ][
                        "residual_correction"
                    ]
                )
            )
        )

        eligible = (
            robust_cindex
            >=
            minimum_robust
            and
            all(shifts.values())
        )

        improved = False

        # Primary objective: clean C-index.
        # The challenger is not allowed to replace baseline with worse clean
        # discrimination.
        if eligible:
            if (
                clean_cindex
                >
                best_clean
                +
                1e-8
            ):
                improved = True

            elif (
                abs(
                    clean_cindex
                    -
                    best_clean
                )
                <=
                1e-8
                and
                robust_cindex
                >
                best_robust
                +
                1e-8
            ):
                improved = True

        history_rows.append(
            {
                "fold":
                    fold,

                "epoch":
                    epoch,

                "mean_cox_loss":
                    float(
                        mean_cox_loss.item()
                    ),

                "mean_ranking_loss":
                    float(
                        mean_ranking_loss.item()
                    ),

                "mean_reliability_loss":
                    float(
                        mean_reliability_loss.item()
                    ),

                "residual_penalty":
                    float(
                        residual_penalty.item()
                    ),

                "total_loss":
                    float(
                        total_loss.item()
                    ),

                "clean_cindex":
                    clean_cindex,

                "robustness_mean_cindex":
                    robust_cindex,

                "mean_abs_residual":
                    mean_abs_residual,

                "selected_best":
                    improved,
            }
        )

        print()
        print(
            f"Fold {fold} | CHALLENGER "
            f"Epoch {epoch:03d}/{MAX_EPOCHS}"
        )
        print(
            f"Cox={mean_cox_loss.item():.4f} | "
            f"Rank={mean_ranking_loss.item():.4f} | "
            f"Rel={mean_reliability_loss.item():.4f} | "
            f"Total={total_loss.item():.4f}"
        )
        print(
            f"Clean C-index={clean_cindex:.4f} | "
            f"Robust mean={robust_cindex:.4f} | "
            f"|residual|={mean_abs_residual:.4f}"
        )
        print(
            "Shifts:",
            shifts
        )

        if improved:
            best_epoch = epoch
            best_clean = clean_cindex
            best_robust = robust_cindex
            best_state = copy.deepcopy(
                model.state_dict()
            )
            best_results = copy.deepcopy(
                results
            )
            epochs_without_improvement = 0

            print(
                "*** NEW BEST RESIDUAL-RELIABILITY MODEL ***"
            )

        else:
            epochs_without_improvement += 1

        if (
            epochs_without_improvement
            >=
            EARLY_STOPPING_PATIENCE
        ):
            print(
                "Challenger early stopping."
            )
            break

    pd.DataFrame(
        history_rows
    ).to_csv(
        RESULT_DIR
        /
        f"fold_{fold}_challenger_history.csv",
        index=False,
    )

    model.load_state_dict(
        best_state
    )

    final_results = evaluate_all_conditions(
        model,
        conditions,
        val_os,
        val_event,
    )

    return {
        "model":
            model,

        "best_state":
            best_state,

        "best_epoch":
            best_epoch,

        "base_clean_cindex":
            base_clean,

        "base_robustness_cindex":
            base_robust,

        "minimum_robustness_cindex":
            minimum_robust,

        "final_results":
            final_results,
    }


# =============================================================================
# RUN 5 FOLDS
# =============================================================================

fold_rows = []
condition_rows = []
oof_rows = []


for fold in range(
    1,
    N_FOLDS + 1,
):
    print()
    print()
    print("=" * 96)
    print(f"FOLD {fold}/{N_FOLDS}")
    print("=" * 96)

    fold_train_df = (
        development_df[
            development_df["fold"]
            !=
            fold
        ]
        .copy()
        .reset_index(drop=True)
    )

    fold_val_df = (
        development_df[
            development_df["fold"]
            ==
            fold
        ]
        .copy()
        .reset_index(drop=True)
    )

    print("Train:", len(fold_train_df))
    print("Validation:", len(fold_val_df))
    print(
        "Train events:",
        int(
            fold_train_df[
                "event"
            ].sum()
        ),
    )
    print(
        "Validation events:",
        int(
            fold_val_df[
                "event"
            ].sum()
        ),
    )

    (
        X_train,
        X_val,
        X_mri_train,
        X_clinical_train,
        X_mri_val,
        X_clinical_val,
        feature_columns,
        preprocessing_bundle,
    ) = build_fold_inputs(
        fold_train_df,
        fold_val_df,
    )

    print()
    print(
        "MRI dimension:",
        X_mri_train.shape[1]
    )
    print(
        "Clinical dimension:",
        X_clinical_train.shape[1]
    )
    print(
        "Fused dimension:",
        X_train.shape[1]
    )

    joblib.dump(
        preprocessing_bundle,
        MODEL_DIR
        /
        f"fold_{fold}_preprocessing.pkl",
    )

    train_os = (
        fold_train_df["os"]
        .to_numpy(
            dtype=np.float64
        )
    )

    train_event = (
        fold_train_df["event"]
        .to_numpy(
            dtype=np.int64
        )
    )

    val_os = (
        fold_val_df["os"]
        .to_numpy(
            dtype=np.float64
        )
    )

    val_event = (
        fold_val_df["event"]
        .to_numpy(
            dtype=np.int64
        )
    )

    # -------------------------------------------------------------------------
    # Fold-specific ridge Cox backbone
    # -------------------------------------------------------------------------

    cox_model = fit_fold_cox(
        X_train,
        train_os,
        train_event,
        feature_columns,
    )

    train_cox_risk = predict_cox_risk(
        cox_model,
        X_train,
        feature_columns,
    )

    val_cox_risk = predict_cox_risk(
        cox_model,
        X_val,
        feature_columns,
    )

    baseline_train_cindex = (
        calculate_cindex(
            train_os,
            train_event,
            train_cox_risk,
        )
    )

    baseline_val_cindex = (
        calculate_cindex(
            val_os,
            val_event,
            val_cox_risk,
        )
    )

    coefficients = (
        cox_model
        .params_
        .to_numpy(
            dtype=np.float64
        )
    )

    mri_dim = X_mri_train.shape[1]

    beta_mri = coefficients[
        :mri_dim
    ]

    beta_clinical = coefficients[
        mri_dim:
    ]

    decomposed_val_risk = (
        X_mri_val
        @
        beta_mri
        +
        X_clinical_val
        @
        beta_clinical
    )

    decomposed_cindex = calculate_cindex(
        val_os,
        val_event,
        decomposed_val_risk,
    )

    if abs(
        baseline_val_cindex
        -
        decomposed_cindex
    ) > 1e-8:
        raise RuntimeError(
            f"Fold {fold}: Cox decomposition failed."
        )

    print()
    print(
        f"Simple Cox Train C-index: "
        f"{baseline_train_cindex:.4f}"
    )
    print(
        f"Simple Cox Val C-index:   "
        f"{baseline_val_cindex:.4f}"
    )

    # -------------------------------------------------------------------------
    # Train challenger
    # -------------------------------------------------------------------------

    challenger = train_challenger(
        fold,
        X_mri_train,
        X_clinical_train,
        train_os,
        train_event,
        X_mri_val,
        X_clinical_val,
        val_os,
        val_event,
        beta_mri,
        beta_clinical,
    )

    final_results = (
        challenger["final_results"]
    )

    final_clean = (
        final_results["clean"]
    )

    final_robust = robustness_cindex(
        final_results
    )

    final_shifts = reliability_shift_checks(
        final_results
    )

    if abs(
        challenger[
            "base_clean_cindex"
        ]
        -
        baseline_val_cindex
    ) > 1e-8:
        raise RuntimeError(
            f"Fold {fold}: epoch-0 challenger "
            "did not reproduce simple Cox."
        )

    checkpoint_file = (
        MODEL_DIR
        /
        f"fold_{fold}_challenger_best.pth"
    )

    torch.save(
        {
            "fold":
                fold,

            "epoch":
                challenger[
                    "best_epoch"
                ],

            "model_state_dict":
                challenger[
                    "best_state"
                ],

            "cox_coefficients":
                coefficients,

            "feature_columns":
                feature_columns,

            "mri_input_dim":
                int(
                    X_mri_train.shape[1]
                ),

            "clinical_input_dim":
                int(
                    X_clinical_train.shape[1]
                ),

            "baseline_clean_cindex":
                baseline_val_cindex,

            "challenger_clean_cindex":
                final_clean["cindex"],

            "challenger_robustness_cindex":
                final_robust,

            "all_reliability_shifts_correct":
                bool(
                    all(
                        final_shifts.values()
                    )
                ),

            "architecture":
                "residual_reliability_deep_cox_pairwise_ranking",

            "original_test_used":
                False,
        },
        checkpoint_file,
    )

    print()
    print("=" * 76)
    print(
        f"FOLD {fold} FINAL CHALLENGER RESULT"
    )
    print("=" * 76)

    print(
        "Best epoch:",
        challenger["best_epoch"]
    )
    print(
        f"Baseline C-index: "
        f"{baseline_val_cindex:.4f}"
    )
    print(
        f"Challenger clean C-index: "
        f"{final_clean['cindex']:.4f}"
    )
    print(
        f"Challenger robust mean: "
        f"{final_robust:.4f}"
    )
    print(
        f"Delta clean: "
        f"{final_clean['cindex'] - baseline_val_cindex:+.4f}"
    )
    print(
        "Reliability shifts:",
        final_shifts
    )

    fold_rows.append(
        {
            "fold":
                fold,

            "n_validation":
                len(fold_val_df),

            "validation_events":
                int(val_event.sum()),

            "baseline_train_cindex":
                baseline_train_cindex,

            "baseline_clean_cindex":
                baseline_val_cindex,

            "challenger_best_epoch":
                challenger[
                    "best_epoch"
                ],

            "challenger_selected":
                bool(
                    challenger[
                        "best_epoch"
                    ]
                    >
                    0
                ),

            "challenger_clean_cindex":
                final_clean["cindex"],

            "challenger_robustness_mean_cindex":
                final_robust,

            "delta_clean_cindex":
                final_clean["cindex"]
                -
                baseline_val_cindex,

            "clean_alpha_mri":
                float(
                    final_clean[
                        "alpha"
                    ][:, 0].mean()
                ),

            "clean_alpha_clinical":
                float(
                    final_clean[
                        "alpha"
                    ][:, 1].mean()
                ),

            "mean_abs_residual":
                float(
                    np.mean(
                        np.abs(
                            final_clean[
                                "residual_correction"
                            ]
                        )
                    )
                ),

            "all_reliability_shifts_correct":
                bool(
                    all(
                        final_shifts.values()
                    )
                ),
        }
    )

    for condition_name, metrics in (
        final_results.items()
    ):
        condition_rows.append(
            {
                "fold":
                    fold,

                "condition":
                    condition_name,

                "cindex":
                    metrics["cindex"],

                "mean_alpha_mri":
                    float(
                        metrics[
                            "alpha"
                        ][:, 0].mean()
                    ),

                "mean_alpha_clinical":
                    float(
                        metrics[
                            "alpha"
                        ][:, 1].mean()
                    ),

                "mean_abs_residual":
                    float(
                        np.mean(
                            np.abs(
                                metrics[
                                    "residual_correction"
                                ]
                            )
                        )
                    ),
            }
        )

    clean_risk = final_clean["risk"]
    clean_alpha = final_clean["alpha"]
    clean_residual = (
        final_clean[
            "residual_correction"
        ]
    )

    for index in range(
        len(fold_val_df)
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

                "os":
                    float(
                        val_os[index]
                    ),

                "event":
                    int(
                        val_event[index]
                    ),

                "grade":
                    float(
                        fold_val_df.iloc[
                            index
                        ][
                            "grade"
                        ]
                    ),

                "baseline_log_risk":
                    float(
                        val_cox_risk[index]
                    ),

                "challenger_log_risk":
                    float(
                        clean_risk[index]
                    ),

                "alpha_mri":
                    float(
                        clean_alpha[
                            index,
                            0
                        ]
                    ),

                "alpha_clinical":
                    float(
                        clean_alpha[
                            index,
                            1
                        ]
                    ),

                "residual_correction":
                    float(
                        clean_residual[
                            index
                        ]
                    ),
            }
        )

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# =============================================================================
# SAVE RESULTS
# =============================================================================

fold_results_df = pd.DataFrame(
    fold_rows
)

fold_results_file = (
    RESULT_DIR
    /
    "phase2_survival_residual_reliability_5fold_results.csv"
)

fold_results_df.to_csv(
    fold_results_file,
    index=False,
)

condition_df = pd.DataFrame(
    condition_rows
)

condition_file = (
    RESULT_DIR
    /
    "phase2_survival_residual_reliability_condition_results.csv"
)

condition_df.to_csv(
    condition_file,
    index=False,
)

oof_df = pd.DataFrame(
    oof_rows
)

if len(oof_df) != 419:
    raise RuntimeError(
        f"Expected 419 OOF rows, found {len(oof_df)}"
    )

if oof_df["subject_id"].duplicated().any():
    raise RuntimeError(
        "Duplicate challenger OOF subjects."
    )

oof_df = (
    oof_df
    .sort_values(
        [
            "fold",
            "subject_id",
        ]
    )
    .reset_index(drop=True)
)

oof_file = (
    RESULT_DIR
    /
    "phase2_survival_residual_reliability_oof_predictions.csv"
)

oof_df.to_csv(
    oof_file,
    index=False,
)


# =============================================================================
# AGGREGATED OOF METRICS
# =============================================================================

oof_os = oof_df[
    "os"
].to_numpy(
    dtype=np.float64
)

oof_event = oof_df[
    "event"
].to_numpy(
    dtype=np.int64
)

baseline_oof_cindex = calculate_cindex(
    oof_os,
    oof_event,
    oof_df[
        "baseline_log_risk"
    ].to_numpy(
        dtype=np.float64
    ),
)

challenger_oof_cindex = calculate_cindex(
    oof_os,
    oof_event,
    oof_df[
        "challenger_log_risk"
    ].to_numpy(
        dtype=np.float64
    ),
)


# =============================================================================
# COMPARE AGAINST NOTEBOOK 40B OOF
# =============================================================================

comparison_rows = [
    {
        "model":
            "Fold_Specific_Simple_Cox_40C",

        "oof_cindex":
            baseline_oof_cindex,
    },

    {
        "model":
            "Residual_Reliability_Deep_Cox_40C",

        "oof_cindex":
            challenger_oof_cindex,
    },
]

if BASELINE_OOF_FILE.exists():
    previous_oof = pd.read_csv(
        BASELINE_OOF_FILE
    )

    previous_oof["subject_id"] = (
        previous_oof["subject_id"]
        .astype(str)
        .str.strip()
    )

    if (
        len(previous_oof) == 419
        and
        not previous_oof[
            "subject_id"
        ].duplicated().any()
    ):
        previous_reliability_cindex = (
            calculate_cindex(
                previous_oof[
                    "os"
                ].to_numpy(
                    dtype=np.float64
                ),
                previous_oof[
                    "event"
                ].to_numpy(
                    dtype=np.int64
                ),
                previous_oof[
                    "reliability_log_risk"
                ].to_numpy(
                    dtype=np.float64
                ),
            )
        )

        comparison_rows.append(
            {
                "model":
                    "Reliability_Gated_Cox_40B",

                "oof_cindex":
                    previous_reliability_cindex,
            }
        )


comparison_df = pd.DataFrame(
    comparison_rows
)

comparison_file = (
    RESULT_DIR
    /
    "phase2_survival_model_comparison.csv"
)

comparison_df.to_csv(
    comparison_file,
    index=False,
)


# =============================================================================
# SUMMARY
# =============================================================================

summary_rows = []

for metric_name in [
    "baseline_clean_cindex",
    "challenger_clean_cindex",
    "challenger_robustness_mean_cindex",
    "delta_clean_cindex",
    "clean_alpha_mri",
    "clean_alpha_clinical",
    "mean_abs_residual",
]:
    values = (
        fold_results_df[
            metric_name
        ]
        .to_numpy(
            dtype=np.float64
        )
    )

    summary_rows.append(
        {
            "metric":
                metric_name,

            "mean":
                float(
                    np.mean(values)
                ),

            "std":
                float(
                    np.std(
                        values,
                        ddof=1,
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
    "phase2_survival_residual_reliability_5fold_summary.csv"
)

summary_df.to_csv(
    summary_file,
    index=False,
)


# =============================================================================
# FINAL TERMINAL OUTPUT
# =============================================================================

print()
print()
print("=" * 96)
print("NOTEBOOK 40C COMPLETE")
print("=" * 96)

print()
print("5-fold challenger results:")
print(
    fold_results_df.to_string(
        index=False
    )
)

print()
print("Mean ± SD across folds:")

for row in summary_rows:
    print(
        f"{row['metric']:40s}: "
        f"{row['mean']:.4f} ± "
        f"{row['std']:.4f}"
    )

print()
print("=" * 96)
print("AGGREGATED DEVELOPMENT OOF")
print("=" * 96)

print(
    f"Simple Cox OOF C-index:       "
    f"{baseline_oof_cindex:.4f}"
)

print(
    f"40C challenger OOF C-index:   "
    f"{challenger_oof_cindex:.4f}"
)

print(
    f"40C delta vs simple Cox:      "
    f"{challenger_oof_cindex - baseline_oof_cindex:+.4f}"
)

if BASELINE_OOF_FILE.exists():
    matching = comparison_df[
        comparison_df["model"]
        ==
        "Reliability_Gated_Cox_40B"
    ]

    if len(matching) == 1:
        previous_value = float(
            matching.iloc[0][
                "oof_cindex"
            ]
        )

        print(
            f"40B reliability OOF C-index: "
            f"{previous_value:.4f}"
        )

        print(
            f"40C delta vs 40B:            "
            f"{challenger_oof_cindex - previous_value:+.4f}"
        )

print()
print(
    "Folds selecting a non-zero residual model:",
    int(
        fold_results_df[
            "challenger_selected"
        ].sum()
    ),
    "/ 5"
)

print(
    "All selected folds have correct reliability shifts:",
    bool(
        fold_results_df.loc[
            fold_results_df[
                "challenger_selected"
            ],
            "all_reliability_shifts_correct",
        ].all()
    )
    if fold_results_df[
        "challenger_selected"
    ].any()
    else
    "No non-zero challenger selected"
)

print()
print("Saved:")
print(fold_results_file)
print(summary_file)
print(condition_file)
print(oof_file)
print(comparison_file)

print()
print("Frozen test split/cache accessed: NO")
print(
    "IMPORTANT: Development-CV only. "
    "Do not report this as held-out test performance."
)
print("=" * 96)
