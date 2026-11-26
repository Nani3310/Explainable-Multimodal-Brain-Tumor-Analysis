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
# NOTEBOOK 40B
# PHASE-2 MATCHED 5-FOLD DEVELOPMENT CV
# LOCKED-STYLE DEGRADATION-AWARE RELIABILITY-GATED COX SURVIVAL MODEL
#
# SCIENTIFIC RULES
# ----------------
# 1. Uses ONLY the 419 development subjects defined by Notebook 40A.
# 2. NEVER loads the frozen test cache or test_FROZEN.csv.
# 3. Uses the exact 5-fold assignments created by Notebook 40A.
# 4. Refits ALL preprocessing separately inside each outer fold.
# 5. Fits a fold-specific simple multimodal ridge Cox baseline.
# 6. Keeps that fold's Cox coefficients fixed and trains ONLY the
#    patient-specific reliability gate, matching Notebook 37B.
# 7. Uses the outer fold for checkpoint selection to reproduce the original
#    development protocol. Therefore results are EXPLORATORY DEVELOPMENT CV,
#    not unbiased external/test estimates.
# =============================================================================


# =============================================================================
# PATHS
# =============================================================================

ROOT = (
    Path.home()
    / "Desktop"
    / "Project_Brain_Tumor"
)

TRAIN_MRI_FEATURE_FILE = (
    ROOT
    / "results"
    / "mri_survival_train_swin_roi_features.npz"
)

VAL_MRI_FEATURE_FILE = (
    ROOT
    / "results"
    / "mri_survival_validation_swin_roi_features.npz"
)

MASTER_FILE = (
    ROOT
    / "clinical"
    / "UCSF_PDGM_Clean_495_Patient_Master.xlsx"
)

MASTER_SHEET = "Patient_Master_495"

FOLD_FILE = (
    ROOT
    / "results"
    / "phase2_survival_audit"
    / "survival_development_5fold_assignments.csv"
)

RESULT_DIR = (
    ROOT
    / "results"
    / "phase2_survival_reliability_cv"
)

MODEL_DIR = (
    ROOT
    / "models"
    / "phase2_survival_reliability_cv"
)

RESULT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# =============================================================================
# SETTINGS — MATCH NOTEBOOK 37B
# =============================================================================

SEED = 42

N_FOLDS = 5

MRI_PCA_DIM = 32

# Notebook 33 locked simple-fusion Cox penalizer.
COX_PENALIZER = 10.0

MAX_EPOCHS = 250

EARLY_STOPPING_PATIENCE = 40

LEARNING_RATE = 5e-4

WEIGHT_DECAY = 1e-4

RELIABILITY_LOSS_WEIGHT = 0.50

CLEAN_CINDEX_TOLERANCE = 0.02

MRI_GATE_HIDDEN = 16

CLINICAL_GATE_HIDDEN = 16

GATE_HIDDEN = 16

GATE_DROPOUT = 0.10

MRI_MASK_RATE = 0.35

MRI_NOISE_STD = 0.75

CLINICAL_MASK_RATE = 0.30

CLINICAL_NOISE_STD = 0.50


# =============================================================================
# CLINICAL FEATURES — SAME SURVIVAL PREDICTORS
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
# DEVICE / REPRODUCIBILITY
# =============================================================================

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


def set_seed(seed):

    random.seed(
        seed
    )

    np.random.seed(
        seed
    )

    torch.manual_seed(
        seed
    )

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(
            seed
        )


set_seed(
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
    candidates,
):

    mapping = {

        normalize_name(column):
            column

        for column in dataframe.columns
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


def calculate_cindex(
    duration,
    event,
    log_risk,
):

    duration = np.asarray(
        duration,
        dtype=np.float64
    ).reshape(-1)

    event = np.asarray(
        event,
        dtype=np.int64
    ).reshape(-1)

    log_risk = np.asarray(
        log_risk,
        dtype=np.float64
    ).reshape(-1)

    return float(
        concordance_index(
            duration,
            -log_risk,
            event,
        )
    )


def cox_breslow_loss(
    log_risk,
    duration,
    event,
):

    log_risk = log_risk.reshape(-1)

    duration = duration.reshape(-1)

    event = event.reshape(-1)

    event_mask = (
        event
        >
        0.5
    )

    event_times = torch.unique(
        duration[
            event_mask
        ]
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
            (
                duration
                ==
                event_time
            )
            &
            event_mask
        )

        number_events = (
            events_at_time
            .sum()
        )

        risk_set = (
            duration
            >=
            event_time
        )

        event_risk_sum = (
            log_risk[
                events_at_time
            ]
            .sum()
        )

        risk_logsumexp = torch.logsumexp(
            log_risk[
                risk_set
            ],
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


def load_feature_cache(
    file_path,
):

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

    if not required.issubset(
        set(
            cache.files
        )
    ):

        raise RuntimeError(
            f"Missing keys in {file_path}\n"
            f"Available keys: {list(cache.files)}"
        )

    return (
        np.asarray(
            cache[
                "features"
            ]
        ),

        cache[
            "subject_id"
        ]
        .astype(str),

        cache[
            "os"
        ]
        .astype(
            np.float64
        ),

        cache[
            "event"
        ]
        .astype(
            np.int64
        ),
    )


# =============================================================================
# HEADER
# =============================================================================

print("=" * 94)

print(
    "NOTEBOOK 40B — MATCHED 5-FOLD "
    "DEGRADATION-AWARE RELIABILITY COX"
)

print("=" * 94)

print()

print(
    "Development patients only: YES"
)

print(
    "Frozen test split/cache accessed: NO"
)

print(
    "Outer folds: Notebook 40A fixed assignments"
)

print(
    "Fold-specific preprocessing: YES"
)

print(
    "Fold-specific Cox baseline: YES"
)

print(
    "Reliability architecture: Notebook 37B style"
)

print(
    "Outer fold used for checkpoint selection: YES"
)

print(
    "Interpretation: exploratory development CV"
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
# LOAD FIXED DEVELOPMENT FOLDS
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
    set(
        development_df.columns
    )
)

if missing_fold_columns:

    raise RuntimeError(
        "40A fold file is missing columns:\n"
        f"{sorted(missing_fold_columns)}"
    )

development_df[
    "subject_id"
] = (
    development_df[
        "subject_id"
    ]
    .astype(str)
    .str.strip()
)

development_df[
    "os"
] = pd.to_numeric(
    development_df[
        "os"
    ],
    errors="raise",
)

development_df[
    "event"
] = pd.to_numeric(
    development_df[
        "event"
    ],
    errors="raise",
).astype(int)

development_df[
    "grade"
] = pd.to_numeric(
    development_df[
        "grade"
    ],
    errors="raise",
)

development_df[
    "fold"
] = pd.to_numeric(
    development_df[
        "fold"
    ],
    errors="raise",
).astype(int)

if len(
    development_df
) != 419:

    raise RuntimeError(
        f"Expected 419 development patients, "
        f"found {len(development_df)}"
    )

if development_df[
    "subject_id"
].duplicated().any():

    raise RuntimeError(
        "Duplicate subjects in Notebook 40A fold file."
    )

if set(
    development_df[
        "fold"
    ]
) != {
    1,
    2,
    3,
    4,
    5,
}:

    raise RuntimeError(
        "Unexpected fold IDs."
    )

print()

print("=" * 94)

print(
    "DEVELOPMENT COHORT / FOLD SAFETY"
)

print("=" * 94)

print(
    "Subjects:",
    len(
        development_df
    )
)

print(
    "Events:",
    int(
        development_df[
            "event"
        ].sum()
    )
)

print(
    "Censored:",
    int(
        len(
            development_df
        )
        -
        development_df[
            "event"
        ].sum()
    )
)

print(
    "Fold IDs:",
    sorted(
        development_df[
            "fold"
        ]
        .unique()
        .tolist()
    )
)


# =============================================================================
# LOAD MRI DEVELOPMENT FEATURES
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
    [
        train_features,
        val_features,
    ],
    axis=0,
)

all_subjects = np.concatenate(
    [
        train_subjects,
        val_subjects,
    ],
    axis=0,
)

all_os_cache = np.concatenate(
    [
        train_os_cache,
        val_os_cache,
    ],
    axis=0,
)

all_event_cache = np.concatenate(
    [
        train_event_cache,
        val_event_cache,
    ],
    axis=0,
)

if len(
    all_subjects
) != 419:

    raise RuntimeError(
        "Expected 419 combined MRI cache rows."
    )

if len(
    set(
        all_subjects.tolist()
    )
) != 419:

    raise RuntimeError(
        "Duplicate subject IDs in MRI caches."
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

    str(subject_id):
        float(os_value)

    for subject_id, os_value
    in zip(
        all_subjects,
        all_os_cache,
    )
}

cache_event_map = {

    str(subject_id):
        int(event_value)

    for subject_id, event_value
    in zip(
        all_subjects,
        all_event_cache,
    )
}

missing_features = [

    subject_id

    for subject_id
    in development_df[
        "subject_id"
    ]

    if subject_id
    not in mri_feature_map
]

if missing_features:

    raise RuntimeError(
        "MRI features missing for development subjects:\n"
        f"{missing_features[:20]}"
    )

for row in development_df.itertuples():

    if not np.isclose(
        cache_os_map[
            row.subject_id
        ],
        float(
            row.os
        ),
    ):

        raise RuntimeError(
            f"OS mismatch for {row.subject_id}"
        )

    if (
        cache_event_map[
            row.subject_id
        ]
        !=
        int(
            row.event
        )
    ):

        raise RuntimeError(
            f"Event mismatch for {row.subject_id}"
        )

raw_mri_dim = len(
    next(
        iter(
            mri_feature_map.values()
        )
    )
)

print()

print("=" * 94)

print(
    "MRI CACHE SAFETY"
)

print("=" * 94)

print(
    "Combined MRI cache rows:",
    len(
        mri_feature_map
    )
)

print(
    "Raw MRI feature dimension:",
    raw_mri_dim
)

print(
    "Subject/OS/event verification: PASSED"
)


# =============================================================================
# LOAD CLINICAL MASTER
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
    errors="coerce",
)

clinical_df[
    "grade_master"
] = pd.to_numeric(
    clinical_df[
        "grade_master"
    ],
    errors="coerce",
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
        development_df[
            "subject_id"
        ]
    )
].copy()

development_df = development_df.merge(
    clinical_df,
    on="subject_id",
    how="left",
    validate="one_to_one",
)

if len(
    development_df
) != 419:

    raise RuntimeError(
        "Clinical merge changed development row count."
    )

if development_df[
    "age"
].isna().any():

    raise RuntimeError(
        "Missing development age."
    )

if development_df[
    "grade_master"
].isna().any():

    raise RuntimeError(
        "Missing master grade."
    )

if not np.allclose(
    development_df[
        "grade"
    ].to_numpy(
        dtype=np.float64
    ),
    development_df[
        "grade_master"
    ].to_numpy(
        dtype=np.float64
    ),
):

    raise RuntimeError(
        "Grade mismatch between 40A and master workbook."
    )

development_df[
    "grade"
] = development_df[
    "grade_master"
].astype(
    np.float64
)

development_df = development_df.drop(
    columns=[
        "grade_master",
    ]
)

print()

print(
    "Clinical predictors:",
    NUMERIC_FEATURES
    +
    CATEGORICAL_FEATURES
)

print(
    "OS/event included as predictors: NO"
)


# =============================================================================
# FOLD PREPROCESSING
# =============================================================================

def build_fold_inputs(
    train_df,
    val_df,
):

    X_mri_train_raw = np.stack(
        [
            mri_feature_map[
                subject_id
            ]

            for subject_id
            in train_df[
                "subject_id"
            ]
        ],
        axis=0,
    ).astype(
        np.float64
    )

    X_mri_val_raw = np.stack(
        [
            mri_feature_map[
                subject_id
            ]

            for subject_id
            in val_df[
                "subject_id"
            ]
        ],
        axis=0,
    ).astype(
        np.float64
    )

    # -------------------------------------------------------------------------
    # MRI scaler -> PCA(32), fitted ONLY on fold train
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
    # Clinical preprocessing, fitted ONLY on fold train
    # -------------------------------------------------------------------------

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

    # -------------------------------------------------------------------------
    # Combined standardization, fitted ONLY on fold train
    # -------------------------------------------------------------------------

    X_train_combined_raw = np.concatenate(
        [
            X_mri_train_pca,
            X_clinical_train_raw,
        ],
        axis=1,
    )

    X_val_combined_raw = np.concatenate(
        [
            X_mri_val_pca,
            X_clinical_val_raw,
        ],
        axis=1,
    )

    fusion_scaler = StandardScaler()

    X_train_combined = (
        fusion_scaler
        .fit_transform(
            X_train_combined_raw
        )
    )

    X_val_combined = (
        fusion_scaler
        .transform(
            X_val_combined_raw
        )
    )

    X_train_combined = np.asarray(
        X_train_combined,
        dtype=np.float32,
    )

    X_val_combined = np.asarray(
        X_val_combined,
        dtype=np.float32,
    )

    mri_dim = MRI_PCA_DIM

    clinical_dim = (
        X_train_combined.shape[
            1
        ]
        -
        mri_dim
    )

    X_mri_train = X_train_combined[
        :,
        :mri_dim
    ]

    X_clinical_train = X_train_combined[
        :,
        mri_dim:
    ]

    X_mri_val = X_val_combined[
        :,
        :mri_dim
    ]

    X_clinical_val = X_val_combined[
        :,
        mri_dim:
    ]

    # -------------------------------------------------------------------------
    # Feature names
    # -------------------------------------------------------------------------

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

    if len(
        feature_columns
    ) != X_train_combined.shape[1]:

        raise RuntimeError(
            "Feature-name dimension mismatch."
        )

    preprocessing_bundle = {
        "mri_scaler":
            mri_scaler,

        "mri_pca":
            mri_pca,

        "clinical_preprocessor":
            clinical_preprocessor,

        "fusion_scaler":
            fusion_scaler,

        "clinical_numeric_features":
            NUMERIC_FEATURES,

        "clinical_categorical_features":
            CATEGORICAL_FEATURES,

        "clinical_feature_names":
            clinical_feature_names,

        "feature_columns":
            feature_columns,

        "mri_feature_dim":
            mri_dim,

        "clinical_feature_dim":
            clinical_dim,

        "fused_feature_dim":
            int(
                X_train_combined.shape[
                    1
                ]
            ),

        "test_used":
            False,
    }

    return (
        X_train_combined,
        X_val_combined,
        X_mri_train,
        X_clinical_train,
        X_mri_val,
        X_clinical_val,
        feature_columns,
        preprocessing_bundle,
    )


# =============================================================================
# SIMPLE MULTIMODAL COX
# =============================================================================

def fit_fold_cox(
    X_train_combined,
    train_os,
    train_event,
    feature_columns,
):

    cox_train_df = pd.DataFrame(
        X_train_combined,
        columns=feature_columns,
    )

    cox_train_df[
        "os"
    ] = np.asarray(
        train_os,
        dtype=np.float64,
    )

    cox_train_df[
        "event"
    ] = np.asarray(
        train_event,
        dtype=np.int64,
    )

    model = CoxPHFitter(
        penalizer=COX_PENALIZER,
        l1_ratio=0.0,
    )

    with warnings.catch_warnings():

        warnings.simplefilter(
            "ignore"
        )

        model.fit(
            cox_train_df,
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
        .astype(
            np.float64
        )
    )


# =============================================================================
# NOTEBOOK 37B RELIABILITY MODEL
# =============================================================================

class ReliabilityCoxFusion(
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

        self.mri_quality = nn.Sequential(

            nn.Linear(
                mri_dim,
                MRI_GATE_HIDDEN,
            ),

            nn.LayerNorm(
                MRI_GATE_HIDDEN
            ),

            nn.GELU(),
        )

        self.clinical_quality = nn.Sequential(

            nn.Linear(
                clinical_dim,
                CLINICAL_GATE_HIDDEN,
            ),

            nn.LayerNorm(
                CLINICAL_GATE_HIDDEN
            ),

            nn.GELU(),
        )

        self.gate = nn.Sequential(

            nn.Linear(
                MRI_GATE_HIDDEN
                +
                CLINICAL_GATE_HIDDEN,
                GATE_HIDDEN,
            ),

            nn.LayerNorm(
                GATE_HIDDEN
            ),

            nn.GELU(),

            nn.Dropout(
                GATE_DROPOUT
            ),

            nn.Linear(
                GATE_HIDDEN,
                2,
            ),
        )

        # Exact 50/50 initialization.
        nn.init.zeros_(
            self.gate[
                -1
            ].weight
        )

        nn.init.zeros_(
            self.gate[
                -1
            ].bias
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

        q_clinical = self.clinical_quality(
            clinical
        )

        gate_input = torch.cat(
            [
                q_mri,
                q_clinical,
            ],
            dim=1,
        )

        gate_logits = self.gate(
            gate_input
        )

        alpha = torch.softmax(
            gate_logits,
            dim=1,
        )

        risk_mri = (
            mri
            *
            self.beta_mri
        ).sum(
            dim=1
        )

        risk_clinical = (
            clinical
            *
            self.beta_clinical
        ).sum(
            dim=1
        )

        alpha_mri = alpha[
            :,
            0
        ]

        alpha_clinical = alpha[
            :,
            1
        ]

        fused_risk = (
            2.0
            *
            alpha_mri
            *
            risk_mri
            +
            2.0
            *
            alpha_clinical
            *
            risk_clinical
        )

        return (
            fused_risk,
            alpha,
            risk_mri,
            risk_clinical,
        )


# =============================================================================
# DEGRADATION / RELIABILITY LOSS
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

    return torch.where(
        mask,
        torch.zeros_like(
            output
        ),
        output
        +
        noise,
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
        .unsqueeze(
            0
        )
        .expand_as(
            alpha
        )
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

    return np.where(
        mask,
        0.0,
        output
        +
        noise,
    ).astype(
        np.float32
    )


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
                    fold
                    *
                    1000
                    +
                    301,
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
                    fold
                    *
                    1000
                    +
                    302,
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

    (
        risk,
        alpha,
        risk_mri,
        risk_clinical,
    ) = model(
        mri_t,
        clinical_t,
    )

    risk_np = (
        risk
        .cpu()
        .numpy()
        .astype(
            np.float64
        )
    )

    alpha_np = (
        alpha
        .cpu()
        .numpy()
        .astype(
            np.float64
        )
    )

    risk_mri_np = (
        risk_mri
        .cpu()
        .numpy()
        .astype(
            np.float64
        )
    )

    risk_clinical_np = (
        risk_clinical
        .cpu()
        .numpy()
        .astype(
            np.float64
        )
    )

    return {
        "cindex":
            calculate_cindex(
                duration,
                event,
                risk_np,
            ),

        "risk":
            risk_np,

        "alpha":
            alpha_np,

        "risk_mri":
            risk_mri_np,

        "risk_clinical":
            risk_clinical_np,
    }


def evaluate_all_conditions(
    model,
    validation_conditions,
    duration,
    event,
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
        ] = evaluate_condition(
            model,
            mri_array,
            clinical_array,
            duration,
            event,
        )

    return output


def robustness_cindex(
    results,
):

    return float(
        np.mean(
            [
                results[
                    "mri_degraded"
                ][
                    "cindex"
                ],

                results[
                    "clinical_degraded"
                ][
                    "cindex"
                ],

                results[
                    "mri_missing"
                ][
                    "cindex"
                ],

                results[
                    "clinical_missing"
                ][
                    "cindex"
                ],
            ]
        )
    )


def reliability_shift_checks(
    results,
):

    clean_mri = float(
        results[
            "clean"
        ][
            "alpha"
        ][
            :,
            0
        ].mean()
    )

    clean_clinical = float(
        results[
            "clean"
        ][
            "alpha"
        ][
            :,
            1
        ].mean()
    )

    mri_degraded = float(
        results[
            "mri_degraded"
        ][
            "alpha"
        ][
            :,
            0
        ].mean()
    )

    clinical_degraded = float(
        results[
            "clinical_degraded"
        ][
            "alpha"
        ][
            :,
            1
        ].mean()
    )

    mri_missing = float(
        results[
            "mri_missing"
        ][
            "alpha"
        ][
            :,
            0
        ].mean()
    )

    clinical_missing = float(
        results[
            "clinical_missing"
        ][
            "alpha"
        ][
            :,
            1
        ].mean()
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
# TRAIN RELIABILITY MODEL
# =============================================================================

def train_reliability_fold(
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
        fold
        *
        100
        +
        17
    )

    model = ReliabilityCoxFusion(
        mri_dim=
            X_mri_train.shape[
                1
            ],

        clinical_dim=
            X_clinical_train.shape[
                1
            ],

        beta_mri=
            beta_mri,

        beta_clinical=
            beta_clinical,
    ).to(
        DEVICE
    )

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

    validation_conditions = (
        build_validation_conditions(
            fold,
            X_mri_val,
            X_clinical_val,
        )
    )

    # -------------------------------------------------------------------------
    # Epoch 0 — exact fold-specific simple Cox reproduction
    # -------------------------------------------------------------------------

    epoch0_results = evaluate_all_conditions(
        model,
        validation_conditions,
        val_os,
        val_event,
    )

    epoch0_clean = (
        epoch0_results[
            "clean"
        ]
    )

    epoch0_robustness = (
        robustness_cindex(
            epoch0_results
        )
    )

    if abs(
        float(
            epoch0_clean[
                "alpha"
            ][
                :,
                0
            ].mean()
        )
        -
        0.5
    ) > 1e-6:

        raise RuntimeError(
            f"Fold {fold}: epoch-0 MRI alpha is not 0.5."
        )

    if abs(
        float(
            epoch0_clean[
                "alpha"
            ][
                :,
                1
            ].mean()
        )
        -
        0.5
    ) > 1e-6:

        raise RuntimeError(
            f"Fold {fold}: epoch-0 clinical alpha is not 0.5."
        )

    base_clean_cindex = (
        epoch0_clean[
            "cindex"
        ]
    )

    base_robustness_cindex = (
        epoch0_robustness
    )

    minimum_clean_cindex = (
        base_clean_cindex
        -
        CLEAN_CINDEX_TOLERANCE
    )

    best_epoch = 0

    best_robustness = (
        base_robustness_cindex
    )

    best_clean = (
        base_clean_cindex
    )

    best_state = copy.deepcopy(
        model.state_dict()
    )

    best_results = copy.deepcopy(
        epoch0_results
    )

    epochs_without_improvement = 0

    history_rows = [
        {
            "fold":
                fold,

            "epoch":
                0,

            "cox_loss":
                np.nan,

            "reliability_loss":
                np.nan,

            "total_loss":
                np.nan,

            "clean_cindex":
                base_clean_cindex,

            "robustness_mean_cindex":
                base_robustness_cindex,

            "clean_alpha_mri":
                float(
                    epoch0_clean[
                        "alpha"
                    ][
                        :,
                        0
                    ].mean()
                ),

            "clean_alpha_clinical":
                float(
                    epoch0_clean[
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
        f"Clean C-index={base_clean_cindex:.4f} | "
        f"Robust mean C-index={base_robustness_cindex:.4f} | "
        f"minimum clean={minimum_clean_cindex:.4f}"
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

        # =====================================================================
        # CLEAN
        # =====================================================================

        (
            risk_clean,
            alpha_clean,
            _,
            _,
        ) = model(
            X_mri_train_t,
            X_clinical_train_t,
        )

        clean_cox_loss = cox_breslow_loss(
            risk_clean,
            train_os_t,
            train_event_t,
        )

        # =====================================================================
        # MRI DEGRADED
        # =====================================================================

        mri_degraded = degrade_tensor(
            X_mri_train_t,
            MRI_MASK_RATE,
            MRI_NOISE_STD,
        )

        (
            risk_mri_degraded,
            alpha_mri_degraded,
            _,
            _,
        ) = model(
            mri_degraded,
            X_clinical_train_t,
        )

        mri_degraded_cox_loss = (
            cox_breslow_loss(
                risk_mri_degraded,
                train_os_t,
                train_event_t,
            )
        )

        rel_mri_degraded = (
            reliability_loss_for_condition(
                alpha_mri_degraded,
                0.25,
                0.75,
            )
        )

        # =====================================================================
        # CLINICAL DEGRADED
        # =====================================================================

        clinical_degraded = degrade_tensor(
            X_clinical_train_t,
            CLINICAL_MASK_RATE,
            CLINICAL_NOISE_STD,
        )

        (
            risk_clinical_degraded,
            alpha_clinical_degraded,
            _,
            _,
        ) = model(
            X_mri_train_t,
            clinical_degraded,
        )

        clinical_degraded_cox_loss = (
            cox_breslow_loss(
                risk_clinical_degraded,
                train_os_t,
                train_event_t,
            )
        )

        rel_clinical_degraded = (
            reliability_loss_for_condition(
                alpha_clinical_degraded,
                0.75,
                0.25,
            )
        )

        # =====================================================================
        # MRI MISSING
        # =====================================================================

        zero_mri = torch.zeros_like(
            X_mri_train_t
        )

        (
            risk_mri_missing,
            alpha_mri_missing,
            _,
            _,
        ) = model(
            zero_mri,
            X_clinical_train_t,
        )

        mri_missing_cox_loss = (
            cox_breslow_loss(
                risk_mri_missing,
                train_os_t,
                train_event_t,
            )
        )

        rel_mri_missing = (
            reliability_loss_for_condition(
                alpha_mri_missing,
                0.05,
                0.95,
            )
        )

        # =====================================================================
        # CLINICAL MISSING
        # =====================================================================

        zero_clinical = torch.zeros_like(
            X_clinical_train_t
        )

        (
            risk_clinical_missing,
            alpha_clinical_missing,
            _,
            _,
        ) = model(
            X_mri_train_t,
            zero_clinical,
        )

        clinical_missing_cox_loss = (
            cox_breslow_loss(
                risk_clinical_missing,
                train_os_t,
                train_event_t,
            )
        )

        rel_clinical_missing = (
            reliability_loss_for_condition(
                alpha_clinical_missing,
                0.95,
                0.05,
            )
        )

        # =====================================================================
        # COMBINE LOSSES — SAME STRUCTURE AS NOTEBOOK 37B
        # =====================================================================

        mean_cox_loss = (
            clean_cox_loss
            +
            mri_degraded_cox_loss
            +
            clinical_degraded_cox_loss
            +
            mri_missing_cox_loss
            +
            clinical_missing_cox_loss
        ) / 5.0

        mean_reliability_loss = (
            rel_mri_degraded
            +
            rel_clinical_degraded
            +
            rel_mri_missing
            +
            rel_clinical_missing
        ) / 4.0

        total_loss = (
            mean_cox_loss
            +
            RELIABILITY_LOSS_WEIGHT
            *
            mean_reliability_loss
        )

        total_loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=5.0,
        )

        optimizer.step()

        # =====================================================================
        # VALIDATION / MODEL SELECTION
        # =====================================================================

        results = evaluate_all_conditions(
            model,
            validation_conditions,
            val_os,
            val_event,
        )

        clean_cindex = (
            results[
                "clean"
            ][
                "cindex"
            ]
        )

        robust_cindex = (
            robustness_cindex(
                results
            )
        )

        shifts = (
            reliability_shift_checks(
                results
            )
        )

        history_rows.append(
            {
                "fold":
                    fold,

                "epoch":
                    epoch,

                "cox_loss":
                    float(
                        mean_cox_loss.item()
                    ),

                "reliability_loss":
                    float(
                        mean_reliability_loss.item()
                    ),

                "total_loss":
                    float(
                        total_loss.item()
                    ),

                "clean_cindex":
                    clean_cindex,

                "robustness_mean_cindex":
                    robust_cindex,

                "clean_alpha_mri":
                    float(
                        results[
                            "clean"
                        ][
                            "alpha"
                        ][
                            :,
                            0
                        ].mean()
                    ),

                "clean_alpha_clinical":
                    float(
                        results[
                            "clean"
                        ][
                            "alpha"
                        ][
                            :,
                            1
                        ].mean()
                    ),

                "mri_degraded_shift_correct":
                    shifts[
                        "mri_degraded"
                    ],

                "clinical_degraded_shift_correct":
                    shifts[
                        "clinical_degraded"
                    ],

                "mri_missing_shift_correct":
                    shifts[
                        "mri_missing"
                    ],

                "clinical_missing_shift_correct":
                    shifts[
                        "clinical_missing"
                    ],
            }
        )

        print()

        print(
            f"Fold {fold} | RELIABILITY "
            f"Epoch {epoch:03d}/{MAX_EPOCHS}"
        )

        print(
            f"Cox Loss={mean_cox_loss.item():.4f} | "
            f"Reliability Loss={mean_reliability_loss.item():.4f} | "
            f"Total={total_loss.item():.4f}"
        )

        print(
            f"Clean C-index={clean_cindex:.4f} | "
            f"Robust mean C-index={robust_cindex:.4f}"
        )

        print(
            "Shifts:",
            shifts
        )

        eligible = (
            clean_cindex
            >=
            minimum_clean_cindex
            and
            all(
                shifts.values()
            )
        )

        improved = False

        if eligible:

            if (
                robust_cindex
                >
                best_robustness
                +
                1e-8
            ):

                improved = True

            elif (
                abs(
                    robust_cindex
                    -
                    best_robustness
                )
                <=
                1e-8
                and
                clean_cindex
                >
                best_clean
            ):

                improved = True

        if improved:

            best_epoch = epoch

            best_robustness = (
                robust_cindex
            )

            best_clean = (
                clean_cindex
            )

            best_state = copy.deepcopy(
                model.state_dict()
            )

            best_results = copy.deepcopy(
                results
            )

            epochs_without_improvement = 0

            print(
                "*** NEW BEST RELIABILITY-COX MODEL ***"
            )

        else:

            epochs_without_improvement += 1

        if (
            epochs_without_improvement
            >=
            EARLY_STOPPING_PATIENCE
        ):

            print(
                "Reliability early stopping."
            )

            break

    pd.DataFrame(
        history_rows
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
            base_clean_cindex,

        "base_robustness_cindex":
            base_robustness_cindex,

        "minimum_clean_cindex":
            minimum_clean_cindex,

        "final_results":
            final_results,
    }


# =============================================================================
# RUN MATCHED 5-FOLD CV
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
    print("=" * 94)

    print(
        f"FOLD {fold}/{N_FOLDS}"
    )

    print("=" * 94)

    fold_train_df = (
        development_df[
            development_df[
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
        development_df[
            development_df[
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

    print(
        "Train events:",
        int(
            fold_train_df[
                "event"
            ].sum()
        ),
        "/",
        len(
            fold_train_df
        )
    )

    print(
        "Validation events:",
        int(
            fold_val_df[
                "event"
            ].sum()
        ),
        "/",
        len(
            fold_val_df
        )
    )

    # -------------------------------------------------------------------------
    # Preprocessing
    # -------------------------------------------------------------------------

    (
        X_train_combined,
        X_val_combined,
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
        X_mri_train.shape[
            1
        ]
    )

    print(
        "Clinical dimension:",
        X_clinical_train.shape[
            1
        ]
    )

    print(
        "Fused dimension:",
        X_train_combined.shape[
            1
        ]
    )

    preprocessing_file = (
        MODEL_DIR
        /
        f"fold_{fold}_preprocessing.pkl"
    )

    joblib.dump(
        preprocessing_bundle,
        preprocessing_file,
    )

    train_os = (
        fold_train_df[
            "os"
        ]
        .to_numpy(
            dtype=np.float64
        )
    )

    train_event = (
        fold_train_df[
            "event"
        ]
        .to_numpy(
            dtype=np.int64
        )
    )

    val_os = (
        fold_val_df[
            "os"
        ]
        .to_numpy(
            dtype=np.float64
        )
    )

    val_event = (
        fold_val_df[
            "event"
        ]
        .to_numpy(
            dtype=np.int64
        )
    )

    # -------------------------------------------------------------------------
    # Fold-specific simple multimodal Cox
    # -------------------------------------------------------------------------

    cox_model = fit_fold_cox(
        X_train_combined,
        train_os,
        train_event,
        feature_columns,
    )

    train_cox_risk = predict_cox_risk(
        cox_model,
        X_train_combined,
        feature_columns,
    )

    val_cox_risk = predict_cox_risk(
        cox_model,
        X_val_combined,
        feature_columns,
    )

    baseline_train_cindex = calculate_cindex(
        train_os,
        train_event,
        train_cox_risk,
    )

    baseline_val_cindex = calculate_cindex(
        val_os,
        val_event,
        val_cox_risk,
    )

    coefficients = (
        cox_model
        .params_
        .to_numpy(
            dtype=np.float64
        )
    )

    mri_dim = (
        X_mri_train.shape[
            1
        ]
    )

    beta_mri = coefficients[
        :mri_dim
    ]

    beta_clinical = coefficients[
        mri_dim:
    ]

    linear_val_risk = (
        X_mri_val
        @
        beta_mri
        +
        X_clinical_val
        @
        beta_clinical
    )

    linear_val_cindex = calculate_cindex(
        val_os,
        val_event,
        linear_val_risk,
    )

    if abs(
        baseline_val_cindex
        -
        linear_val_cindex
    ) > 1e-8:

        raise RuntimeError(
            f"Fold {fold}: Cox decomposition "
            "does not reproduce ranking."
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

    print(
        "Cox decomposition: PASSED"
    )

    cox_bundle = {
        "model_name":
            "fold_specific_simple_multimodal_cox",

        "cox_model":
            cox_model,

        "penalizer":
            COX_PENALIZER,

        "train_cindex":
            baseline_train_cindex,

        "validation_cindex":
            baseline_val_cindex,

        "feature_columns":
            feature_columns,

        "mri_feature_dim":
            int(
                mri_dim
            ),

        "clinical_feature_dim":
            int(
                X_clinical_train.shape[
                    1
                ]
            ),

        "test_used":
            False,
    }

    joblib.dump(
        cox_bundle,
        MODEL_DIR
        /
        f"fold_{fold}_simple_cox.pkl",
    )

    # -------------------------------------------------------------------------
    # Reliability gate
    # -------------------------------------------------------------------------

    reliability = train_reliability_fold(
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
        reliability[
            "final_results"
        ]
    )

    final_clean = final_results[
        "clean"
    ]

    final_robustness = (
        robustness_cindex(
            final_results
        )
    )

    final_shifts = (
        reliability_shift_checks(
            final_results
        )
    )

    # Confirm epoch-0 reproduction numerically by construction.
    if abs(
        reliability[
            "base_clean_cindex"
        ]
        -
        baseline_val_cindex
    ) > 1e-8:

        raise RuntimeError(
            f"Fold {fold}: reliability epoch-0 "
            "did not reproduce simple Cox."
        )

    checkpoint_file = (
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

            "model_state_dict":
                reliability[
                    "best_state"
                ],

            "cox_coefficients":
                coefficients,

            "feature_columns":
                feature_columns,

            "mri_input_dim":
                int(
                    X_mri_train.shape[
                        1
                    ]
                ),

            "clinical_input_dim":
                int(
                    X_clinical_train.shape[
                        1
                    ]
                ),

            "base_clean_cindex":
                reliability[
                    "base_clean_cindex"
                ],

            "base_robustness_cindex":
                reliability[
                    "base_robustness_cindex"
                ],

            "final_clean_cindex":
                final_clean[
                    "cindex"
                ],

            "final_robustness_cindex":
                final_robustness,

            "minimum_clean_cindex":
                reliability[
                    "minimum_clean_cindex"
                ],

            "all_reliability_shifts_correct":
                bool(
                    all(
                        final_shifts.values()
                    )
                ),

            "architecture":
                "fold_specific_reliability_gated_fixed_cox_risk_fusion",

            "original_test_used":
                False,

            "selection_note":
                "Outer validation fold used for checkpoint selection; development CV only.",
        },
        checkpoint_file,
    )

    print()
    print("=" * 74)

    print(
        f"FOLD {fold} FINAL RESULT"
    )

    print("=" * 74)

    print(
        "Best reliability epoch:",
        reliability[
            "best_epoch"
        ]
    )

    print(
        f"Baseline clean C-index: "
        f"{baseline_val_cindex:.4f}"
    )

    print(
        f"Reliability clean C-index: "
        f"{final_clean['cindex']:.4f}"
    )

    print(
        f"Reliability robust mean C-index: "
        f"{final_robustness:.4f}"
    )

    print(
        "Reliability shifts:",
        final_shifts
    )

    print(
        f"Mean clean αMRI="
        f"{final_clean['alpha'][:,0].mean():.4f} | "
        f"αClinical="
        f"{final_clean['alpha'][:,1].mean():.4f}"
    )

    fold_rows.append(
        {
            "fold":
                fold,

            "n_validation":
                len(
                    fold_val_df
                ),

            "validation_events":
                int(
                    val_event.sum()
                ),

            "baseline_train_cindex":
                baseline_train_cindex,

            "baseline_clean_cindex":
                baseline_val_cindex,

            "reliability_best_epoch":
                reliability[
                    "best_epoch"
                ],

            "reliability_clean_cindex":
                final_clean[
                    "cindex"
                ],

            "reliability_robustness_mean_cindex":
                final_robustness,

            "clean_alpha_mri":
                float(
                    final_clean[
                        "alpha"
                    ][
                        :,
                        0
                    ].mean()
                ),

            "clean_alpha_clinical":
                float(
                    final_clean[
                        "alpha"
                    ][
                        :,
                        1
                    ].mean()
                ),

            "all_reliability_shifts_correct":
                bool(
                    all(
                        final_shifts.values()
                    )
                ),
        }
    )

    for (
        condition_name,
        metrics,
    ) in final_results.items():

        condition_rows.append(
            {
                "fold":
                    fold,

                "condition":
                    condition_name,

                "cindex":
                    metrics[
                        "cindex"
                    ],

                "mean_alpha_mri":
                    float(
                        metrics[
                            "alpha"
                        ][
                            :,
                            0
                        ].mean()
                    ),

                "mean_alpha_clinical":
                    float(
                        metrics[
                            "alpha"
                        ][
                            :,
                            1
                        ].mean()
                    ),
            }
        )

    clean_risk = final_clean[
        "risk"
    ]

    clean_alpha = final_clean[
        "alpha"
    ]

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

                "os":
                    float(
                        val_os[
                            index
                        ]
                    ),

                "event":
                    int(
                        val_event[
                            index
                        ]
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
                        val_cox_risk[
                            index
                        ]
                    ),

                "reliability_log_risk":
                    float(
                        clean_risk[
                            index
                        ]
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
            }
        )

    if torch.cuda.is_available():

        torch.cuda.empty_cache()


# =============================================================================
# SAVE FOLD RESULTS
# =============================================================================

fold_results_df = pd.DataFrame(
    fold_rows
)

fold_results_file = (
    RESULT_DIR
    /
    "phase2_survival_reliability_5fold_results.csv"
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
    "phase2_survival_reliability_condition_results.csv"
)

condition_df.to_csv(
    condition_file,
    index=False,
)

oof_df = pd.DataFrame(
    oof_rows
)

if len(
    oof_df
) != 419:

    raise RuntimeError(
        f"Expected 419 OOF rows, "
        f"found {len(oof_df)}"
    )

if oof_df[
    "subject_id"
].duplicated().any():

    raise RuntimeError(
        "Duplicate OOF subject IDs."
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

oof_file = (
    RESULT_DIR
    /
    "phase2_survival_reliability_oof_predictions.csv"
)

oof_df.to_csv(
    oof_file,
    index=False,
)


# =============================================================================
# AGGREGATED OOF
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

oof_baseline_risk = oof_df[
    "baseline_log_risk"
].to_numpy(
    dtype=np.float64
)

oof_reliability_risk = oof_df[
    "reliability_log_risk"
].to_numpy(
    dtype=np.float64
)

baseline_oof_cindex = calculate_cindex(
    oof_os,
    oof_event,
    oof_baseline_risk,
)

reliability_oof_cindex = calculate_cindex(
    oof_os,
    oof_event,
    oof_reliability_risk,
)


# =============================================================================
# SUMMARY
# =============================================================================

summary_rows = []

for metric_name in [
    "baseline_clean_cindex",
    "reliability_clean_cindex",
    "reliability_robustness_mean_cindex",
    "clean_alpha_mri",
    "clean_alpha_clinical",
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
                    np.mean(
                        values
                    )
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
    "phase2_survival_reliability_5fold_summary.csv"
)

summary_df.to_csv(
    summary_file,
    index=False,
)

oof_summary_df = pd.DataFrame(
    [
        {
            "model":
                "Fold_Specific_Simple_Multimodal_Cox",

            "oof_cindex":
                baseline_oof_cindex,

            "development_n":
                419,

            "events":
                int(
                    oof_event.sum()
                ),

            "test_used":
                False,
        },

        {
            "model":
                "Degradation_Aware_Reliability_Gated_Cox",

            "oof_cindex":
                reliability_oof_cindex,

            "development_n":
                419,

            "events":
                int(
                    oof_event.sum()
                ),

            "test_used":
                False,
        },
    ]
)

oof_summary_file = (
    RESULT_DIR
    /
    "phase2_survival_oof_model_comparison.csv"
)

oof_summary_df.to_csv(
    oof_summary_file,
    index=False,
)


# =============================================================================
# FINAL OUTPUT
# =============================================================================

print()
print()

print("=" * 94)

print(
    "NOTEBOOK 40B COMPLETE"
)

print("=" * 94)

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
    "Mean ± SD across folds:"
)

for row in summary_rows:

    print(
        f"{row['metric']:38s}: "
        f"{row['mean']:.4f} ± "
        f"{row['std']:.4f}"
    )

print()

print("=" * 94)

print(
    "AGGREGATED DEVELOPMENT OOF"
)

print("=" * 94)

print(
    f"Simple multimodal Cox OOF C-index: "
    f"{baseline_oof_cindex:.4f}"
)

print(
    f"Reliability-gated Cox OOF C-index:  "
    f"{reliability_oof_cindex:.4f}"
)

print(
    f"Difference: "
    f"{reliability_oof_cindex - baseline_oof_cindex:+.4f}"
)

print()

print(
    "Mean clean reliability weights across all OOF patients:"
)

print(
    f"α MRI:      "
    f"{oof_df['alpha_mri'].mean():.4f}"
)

print(
    f"α Clinical: "
    f"{oof_df['alpha_clinical'].mean():.4f}"
)

print()

print(
    "All fold final reliability shifts correct:",
    bool(
        fold_results_df[
            "all_reliability_shifts_correct"
        ].all()
    )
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
    condition_file
)

print(
    oof_file
)

print(
    oof_summary_file
)

print()

print(
    "Frozen test split/cache accessed: NO"
)

print(
    "IMPORTANT: These are development-CV results; "
    "do not report them as held-out test performance."
)

print("=" * 94)
