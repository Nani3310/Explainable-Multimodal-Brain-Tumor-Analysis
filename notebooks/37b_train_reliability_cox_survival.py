from pathlib import Path
import random

import joblib
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F

from lifelines.utils import concordance_index


# =============================================================================
# CONFIG
# =============================================================================

PROJECT_ROOT = (
    Path.home()
    / "Desktop"
    / "Project_Brain_Tumor"
)

SURVIVAL_INDEX_FILE = (
    PROJECT_ROOT
    / "clinical_processed"
    / "mri_survival_index.csv"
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
    / "mri_survival_train_swin_roi_features.npz"
)

VAL_MRI_FEATURE_FILE = (
    PROJECT_ROOT
    / "results"
    / "mri_survival_validation_swin_roi_features.npz"
)

SIMPLE_FUSION_BUNDLE_FILE = (
    PROJECT_ROOT
    / "models"
    / "mri_clinical_survival_simple_fusion_best.pkl"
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
    / "mri_clinical_survival_reliability_cox_best.pth"
)

HISTORY_FILE = (
    RESULT_DIR
    / "mri_clinical_survival_reliability_cox_history.csv"
)

SUMMARY_FILE = (
    RESULT_DIR
    / "mri_clinical_survival_reliability_cox_validation_summary.csv"
)

CONDITION_FILE = (
    RESULT_DIR
    / "mri_clinical_survival_reliability_cox_condition_summary.csv"
)

PREDICTIONS_FILE = (
    RESULT_DIR
    / "mri_clinical_survival_reliability_cox_validation_predictions.csv"
)


# =============================================================================
# SETTINGS
# =============================================================================

SEED = 42

MAX_EPOCHS = 250

EARLY_STOPPING_PATIENCE = 40

LEARNING_RATE = 5e-4

WEIGHT_DECAY = 1e-4

RELIABILITY_LOSS_WEIGHT = 0.50

CLEAN_CINDEX_TOLERANCE = 0.02


# =============================================================================
# GATE
# =============================================================================

MRI_GATE_HIDDEN = 16

CLINICAL_GATE_HIDDEN = 16

GATE_HIDDEN = 16

GATE_DROPOUT = 0.10


# =============================================================================
# DEGRADATION SETTINGS
#
# Same conceptual corruption strategy used for Grade.
# Inputs here are already standardized.
# =============================================================================

MRI_MASK_RATE = 0.35

MRI_NOISE_STD = 0.75

CLINICAL_MASK_RATE = 0.30

CLINICAL_NOISE_STD = 0.50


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

        key = normalize_name(
            candidate
        )


        if key in normalized_map:

            return normalized_map[
                key
            ]


    raise RuntimeError(
        f"Could not find column from {candidate_names}\n"
        f"Available:\n{list(dataframe.columns)}"
    )


def get_bundle_item(
    bundle,
    candidate_names,
):

    for name in candidate_names:

        if name in bundle:

            return bundle[
                name
            ]


    raise RuntimeError(
        "Could not find required object in bundle.\n"
        f"Tried: {candidate_names}\n"
        f"Available keys: {list(bundle.keys())}"
    )


# =============================================================================
# COX LOSS — BRESLOW PARTIAL LIKELIHOOD
# =============================================================================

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
        device=log_risk.device
    )


    total_events = torch.clamp(
        event.sum(),
        min=1.0
    )


    for event_time in event_times:

        events_at_time = (

            (duration == event_time)

            &

            event_mask
        )


        number_events = events_at_time.sum()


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

            dim=0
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
# C-INDEX
# =============================================================================

def calculate_cindex(
    duration,
    event,
    log_risk,
):

    return float(
        concordance_index(

            duration,

            -np.asarray(
                log_risk
            ),

            event
        )
    )


# =============================================================================
# HEADER
# =============================================================================

print("=" * 80)

print(
    "NOTEBOOK 37B — DEGRADATION-AWARE RELIABILITY-GATED COX SURVIVAL FUSION"
)

print("=" * 80)


print()

print(
    "Base model:"
)

print(
    "Locked simple MRI + Clinical Cox model"
)


print()

print(
    "Fixed:"
)

print(
    "  MRI preprocessing"
)

print(
    "  Clinical preprocessing"
)

print(
    "  Cox coefficients"
)


print()

print(
    "Trainable:"
)

print(
    "  Patient-specific modality reliability gate ONLY"
)


print()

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
# SURVIVAL SPLITS
# =============================================================================

survival_df = pd.read_csv(
    SURVIVAL_INDEX_FILE
)


survival_df[
    "subject_id"
] = (
    survival_df[
        "subject_id"
    ]
    .astype(str)
    .str.strip()
)


survival_df = survival_df[
    [
        "subject_id",
        "os",
        "event",
        "split",
    ]
].copy()


train_df = survival_df[
    survival_df[
        "split"
    ]
    ==
    "train"
].copy()


val_df = survival_df[
    survival_df[
        "split"
    ]
    ==
    "validation"
].copy()


test_df = survival_df[
    survival_df[
        "split"
    ]
    ==
    "test"
].copy()


print()

print("=" * 80)

print(
    "FROZEN SURVIVAL SPLITS"
)

print("=" * 80)


print(
    f"Train:      {len(train_df)}"
)

print(
    f"Validation: {len(val_df)}"
)

print(
    f"Test:       {len(test_df)}"
)


for name, dataframe in [

    (
        "Train",
        train_df
    ),

    (
        "Validation",
        val_df
    ),

    (
        "Test",
        test_df
    ),
]:

    events = int(
        dataframe[
            "event"
        ].sum()
    )


    censored = (
        len(dataframe)
        -
        events
    )


    print(
        f"{name:10s}: "
        f"{events} events / "
        f"{censored} censored"
    )


# =============================================================================
# OVERLAP CHECK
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
# LOAD SIMPLE FUSION BUNDLE
# =============================================================================

print()

print("=" * 80)

print(
    "LOADING LOCKED SIMPLE-FUSION COX MODEL"
)

print("=" * 80)


bundle = joblib.load(
    SIMPLE_FUSION_BUNDLE_FILE
)


print(
    "Bundle keys:"
)

print(
    list(
        bundle.keys()
    )
)


mri_scaler = get_bundle_item(
    bundle,
    [
        "mri_scaler",
    ],
)


mri_pca = get_bundle_item(
    bundle,
    [
        "mri_pca",
    ],
)


clinical_preprocessor = get_bundle_item(
    bundle,
    [
        "clinical_preprocessor",
    ],
)


fusion_scaler = get_bundle_item(
    bundle,
    [
        "fusion_scaler",
    ],
)


cox_model = get_bundle_item(
    bundle,
    [
        "cox_model",
        "model",
        "best_model",
        "coxph_model",
        "coxph",
    ],
)


NUMERIC_FEATURES = get_bundle_item(
    bundle,
    [
        "clinical_numeric_features",
    ],
)


CATEGORICAL_FEATURES = get_bundle_item(
    bundle,
    [
        "clinical_categorical_features",
    ],
)


print()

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
    "Fusion scaler: LOCKED"
)

print(
    "Cox model: LOCKED"
)


print()

print(
    "Cox penalizer:",
    getattr(
        cox_model,
        "penalizer",
        "unknown"
    )
)


# =============================================================================
# MASTER CLINICAL DATA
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
    "grade",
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


clinical_df[
    "grade"
] = pd.to_numeric(
    clinical_df[
        "grade"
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

        if pd.notna(value)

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
) != 345:

    raise RuntimeError(
        "Unexpected train row count."
    )


if len(
    val_df
) != 74:

    raise RuntimeError(
        "Unexpected validation row count."
    )


print()

print(
    "Clinical predictors:"
)

print(
    NUMERIC_FEATURES
    +
    CATEGORICAL_FEATURES
)


print()

print(
    "OS/event included as predictors: NO"
)


# =============================================================================
# MRI FEATURE CACHES
# =============================================================================

print()

print("=" * 80)

print(
    "LOADING MRI FEATURE CACHES"
)

print("=" * 80)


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


train_subjects_cache = (
    train_cache[
        "subject_id"
    ]
    .astype(str)
)


val_subjects_cache = (
    val_cache[
        "subject_id"
    ]
    .astype(str)
)


train_os_cache = (
    train_cache[
        "os"
    ]
    .astype(
        np.float64
    )
)


val_os_cache = (
    val_cache[
        "os"
    ]
    .astype(
        np.float64
    )
)


train_event_cache = (
    train_cache[
        "event"
    ]
    .astype(
        np.int64
    )
)


val_event_cache = (
    val_cache[
        "event"
    ]
    .astype(
        np.int64
    )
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


train_os = (
    train_df[
        "os"
    ]
    .to_numpy(
        dtype=np.float64
    )
)


val_os = (
    val_df[
        "os"
    ]
    .to_numpy(
        dtype=np.float64
    )
)


train_event = (
    train_df[
        "event"
    ]
    .to_numpy(
        dtype=np.int64
    )
)


val_event = (
    val_df[
        "event"
    ]
    .to_numpy(
        dtype=np.int64
    )
)


if not np.array_equal(
    train_subjects_cache,
    expected_train_subjects
):

    raise RuntimeError(
        "Train subject mismatch."
    )


if not np.array_equal(
    val_subjects_cache,
    expected_val_subjects
):

    raise RuntimeError(
        "Validation subject mismatch."
    )


if not np.allclose(
    train_os_cache,
    train_os
):

    raise RuntimeError(
        "Train OS mismatch."
    )


if not np.allclose(
    val_os_cache,
    val_os
):

    raise RuntimeError(
        "Validation OS mismatch."
    )


if not np.array_equal(
    train_event_cache,
    train_event
):

    raise RuntimeError(
        "Train event mismatch."
    )


if not np.array_equal(
    val_event_cache,
    val_event
):

    raise RuntimeError(
        "Validation event mismatch."
    )


print(
    "MRI feature/outcome verification: PASSED"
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
# LOCKED FUSION SCALING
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


X_train_combined = np.asarray(
    X_train_combined,
    dtype=np.float32
)


X_val_combined = np.asarray(
    X_val_combined,
    dtype=np.float32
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


TOTAL_INPUT_DIM = (
    MRI_INPUT_DIM
    +
    CLINICAL_INPUT_DIM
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

print("=" * 80)

print(
    "FINAL MODEL INPUTS"
)

print("=" * 80)


print(
    "MRI dimensions:",
    MRI_INPUT_DIM
)


print(
    "Clinical dimensions:",
    CLINICAL_INPUT_DIM
)


print(
    "Total dimensions:",
    TOTAL_INPUT_DIM
)


print(
    "Train MRI:",
    X_mri_train.shape
)


print(
    "Train Clinical:",
    X_clinical_train.shape
)


print(
    "Validation MRI:",
    X_mri_val.shape
)


print(
    "Validation Clinical:",
    X_clinical_val.shape
)


# =============================================================================
# EXTRACT LOCKED COX COEFFICIENTS
# =============================================================================

cox_coefficients = (
    cox_model
    .params_
    .to_numpy(
        dtype=np.float64
    )
)


cox_columns = list(
    cox_model
    .params_
    .index
)


if len(
    cox_coefficients
) != TOTAL_INPUT_DIM:

    raise RuntimeError(
        "Cox coefficient dimension mismatch.\n"
        f"Expected: {TOTAL_INPUT_DIM}\n"
        f"Found: {len(cox_coefficients)}"
    )


beta_mri = cox_coefficients[
    :MRI_INPUT_DIM
].astype(
    np.float32
)


beta_clinical = cox_coefficients[
    MRI_INPUT_DIM:
].astype(
    np.float32
)


print()

print(
    "=" * 80
)

print(
    "LOCKED COX COEFFICIENT DECOMPOSITION"
)

print(
    "=" * 80
)


print(
    "MRI Cox coefficients:",
    beta_mri.shape
)


print(
    "Clinical Cox coefficients:",
    beta_clinical.shape
)


# =============================================================================
# VERIFY LINEAR RISK REPRODUCES LOCKED COX MODEL
# =============================================================================

train_linear_risk = (
    X_train_combined
    @
    cox_coefficients
)


val_linear_risk = (
    X_val_combined
    @
    cox_coefficients
)


train_linear_cindex = calculate_cindex(

    train_os,

    train_event,

    train_linear_risk
)


val_linear_cindex = calculate_cindex(

    val_os,

    val_event,

    val_linear_risk
)


print()

print(
    "Linear decomposition Train C-index:",
    f"{train_linear_cindex:.4f}"
)


print(
    "Linear decomposition Val C-index:",
    f"{val_linear_cindex:.4f}"
)


# =============================================================================
# ALSO VERIFY AGAINST LIFELINES PREDICTION
# =============================================================================

val_cox_df = pd.DataFrame(

    X_val_combined,

    columns=cox_columns
)


locked_val_risk = (
    cox_model
    .predict_log_partial_hazard(
        val_cox_df
    )
    .to_numpy()
    .reshape(-1)
)


locked_val_cindex = calculate_cindex(

    val_os,

    val_event,

    locked_val_risk
)


print(
    "Locked lifelines Val C-index:",
    f"{locked_val_cindex:.4f}"
)


risk_difference = (

    locked_val_risk

    -

    val_linear_risk
)


print(
    "Std of prediction difference:",
    f"{np.std(risk_difference):.10f}"
)


if abs(
    locked_val_cindex
    -
    val_linear_cindex
) > 1e-8:

    raise RuntimeError(
        "Linear Cox risk does not reproduce "
        "the locked Cox ranking."
    )


if np.std(
    risk_difference
) > 1e-5:

    raise RuntimeError(
        "Cox risk decomposition failed."
    )


print()

print(
    "Locked Cox decomposition: PASSED"
)


# =============================================================================
# TORCH DATA
# =============================================================================

X_mri_train_t = torch.tensor(

    X_mri_train,

    dtype=torch.float32,

    device=DEVICE
)


X_clinical_train_t = torch.tensor(

    X_clinical_train,

    dtype=torch.float32,

    device=DEVICE
)


X_mri_val_t = torch.tensor(

    X_mri_val,

    dtype=torch.float32,

    device=DEVICE
)


X_clinical_val_t = torch.tensor(

    X_clinical_val,

    dtype=torch.float32,

    device=DEVICE
)


train_os_t = torch.tensor(

    train_os,

    dtype=torch.float32,

    device=DEVICE
)


train_event_t = torch.tensor(

    train_event,

    dtype=torch.float32,

    device=DEVICE
)


beta_mri_t = torch.tensor(

    beta_mri,

    dtype=torch.float32,

    device=DEVICE
)


beta_clinical_t = torch.tensor(

    beta_clinical,

    dtype=torch.float32,

    device=DEVICE
)


# =============================================================================
# MODEL
# =============================================================================

class ReliabilityCoxFusion(
    nn.Module
):

    def __init__(
        self,
        mri_dim,
        clinical_dim,
    ):

        super().__init__()


        self.mri_quality = nn.Sequential(

            nn.Linear(
                mri_dim,
                MRI_GATE_HIDDEN
            ),

            nn.LayerNorm(
                MRI_GATE_HIDDEN
            ),

            nn.GELU(),
        )


        self.clinical_quality = nn.Sequential(

            nn.Linear(
                clinical_dim,
                CLINICAL_GATE_HIDDEN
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
                GATE_HIDDEN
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
                2
            ),
        )


        # ---------------------------------------------------------------------
        # Exact 50/50 initialization
        # ---------------------------------------------------------------------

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

            dim=1
        )


        gate_logits = self.gate(
            gate_input
        )


        alpha = torch.softmax(

            gate_logits,

            dim=1
        )


        # ---------------------------------------------------------------------
        # Fixed Cox modality contributions
        # ---------------------------------------------------------------------

        risk_mri = (

            mri

            *
            beta_mri_t
        ).sum(
            dim=1
        )


        risk_clinical = (

            clinical

            *
            beta_clinical_t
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


        # ---------------------------------------------------------------------
        # At alpha=.5/.5:
        #
        # risk =
        #   2*.5*risk_mri
        # + 2*.5*risk_clinical
        #
        # = locked Cox risk.
        # ---------------------------------------------------------------------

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


model = ReliabilityCoxFusion(

    MRI_INPUT_DIM,

    CLINICAL_INPUT_DIM
).to(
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

print("=" * 80)

print(
    "RELIABILITY GATE MODEL"
)

print("=" * 80)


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
    "Cox coefficients trainable: NO"
)


print(
    "Reliability gate trainable: YES"
)


# =============================================================================
# DEGRADATION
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
        noise
    )


# =============================================================================
# RELIABILITY LOSS
# =============================================================================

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

        device=DEVICE
    )


    target = target.unsqueeze(
        0
    ).expand_as(
        alpha
    )


    return F.mse_loss(

        alpha,

        target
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

        loc=0.0,

        scale=noise_std,

        size=output.shape
    ).astype(
        np.float32
    )


    return np.where(

        mask,

        0.0,

        output
        +
        noise
    ).astype(
        np.float32
    )


X_mri_val_degraded = deterministic_degrade(

    X_mri_val,

    MRI_MASK_RATE,

    MRI_NOISE_STD,

    SEED + 301
)


X_clinical_val_degraded = deterministic_degrade(

    X_clinical_val,

    CLINICAL_MASK_RATE,

    CLINICAL_NOISE_STD,

    SEED + 302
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
# EVALUATION
# =============================================================================

def evaluate_condition(
    model,
    mri_array,
    clinical_array,
):

    mri_tensor = torch.tensor(

        mri_array,

        dtype=torch.float32,

        device=DEVICE
    )


    clinical_tensor = torch.tensor(

        clinical_array,

        dtype=torch.float32,

        device=DEVICE
    )


    model.eval()


    with torch.no_grad():

        (
            risk,
            alpha,
            risk_mri,
            risk_clinical
        ) = model(

            mri_tensor,

            clinical_tensor
        )


    risk = (
        risk
        .cpu()
        .numpy()
    )


    alpha = (
        alpha
        .cpu()
        .numpy()
    )


    risk_mri = (
        risk_mri
        .cpu()
        .numpy()
    )


    risk_clinical = (
        risk_clinical
        .cpu()
        .numpy()
    )


    cindex = calculate_cindex(

        val_os,

        val_event,

        risk
    )


    return {

        "cindex":
            cindex,

        "risk":
            risk,

        "alpha":
            alpha,

        "risk_mri":
            risk_mri,

        "risk_clinical":
            risk_clinical,
    }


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


def robustness_cindex(
    results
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
# EPOCH ZERO — MUST REPRODUCE SIMPLE COX
# =============================================================================

print()

print("=" * 80)

print(
    "EPOCH 0 — SIMPLE COX REPRODUCTION"
)

print("=" * 80)


epoch0_results = evaluate_all_conditions(
    model
)


epoch0_clean = epoch0_results[
    "clean"
]


epoch0_robustness = robustness_cindex(
    epoch0_results
)


print(
    f"Clean C-index:      "
    f"{epoch0_clean['cindex']:.4f}"
)


print(
    f"Robustness C-index: "
    f"{epoch0_robustness:.4f}"
)


print()

print(
    f"Mean α MRI:      "
    f"{epoch0_clean['alpha'][:,0].mean():.4f}"
)


print(
    f"Mean α Clinical: "
    f"{epoch0_clean['alpha'][:,1].mean():.4f}"
)


if abs(
    epoch0_clean[
        "cindex"
    ]
    -
    val_linear_cindex
) > 1e-8:

    raise RuntimeError(
        "Epoch-0 gate does not reproduce "
        "simple Cox validation performance."
    )


if abs(
    epoch0_clean[
        "alpha"
    ][:, 0].mean()
    -
    0.5
) > 1e-6:

    raise RuntimeError(
        "Initial MRI weight is not 0.5."
    )


if abs(
    epoch0_clean[
        "alpha"
    ][:, 1].mean()
    -
    0.5
) > 1e-6:

    raise RuntimeError(
        "Initial clinical weight is not 0.5."
    )


print()

print(
    "Simple Cox reproduction: PASSED"
)


print()

print(
    "Initial condition performance:"
)


for condition_name, metrics in epoch0_results.items():

    print(

        f"{condition_name:20s} "
        f"C-index={metrics['cindex']:.4f}  "
        f"αMRI={metrics['alpha'][:,0].mean():.4f}  "
        f"αClin={metrics['alpha'][:,1].mean():.4f}"
    )


# =============================================================================
# SELECTION RULE
# =============================================================================

BASE_CLEAN_CINDEX = epoch0_clean[
    "cindex"
]


BASE_ROBUSTNESS_CINDEX = epoch0_robustness


MIN_CLEAN_CINDEX = (

    BASE_CLEAN_CINDEX

    -

    CLEAN_CINDEX_TOLERANCE
)


print()

print(
    "Base clean C-index:",
    f"{BASE_CLEAN_CINDEX:.4f}"
)


print(
    "Base robustness C-index:",
    f"{BASE_ROBUSTNESS_CINDEX:.4f}"
)


print(
    "Minimum acceptable clean C-index:",
    f"{MIN_CLEAN_CINDEX:.4f}"
)


# =============================================================================
# SAVE INITIAL FALLBACK MODEL
# =============================================================================

best_epoch = 0

best_robustness = BASE_ROBUSTNESS_CINDEX

best_clean = BASE_CLEAN_CINDEX


torch.save(
    {

        "epoch":
            0,

        "model_state_dict":
            model.state_dict(),

        "clean_cindex":
            BASE_CLEAN_CINDEX,

        "robustness_cindex":
            BASE_ROBUSTNESS_CINDEX,

        "base_model":
            "simple_multimodal_cox",

        "cox_coefficients":
            cox_coefficients,

        "mri_input_dim":
            MRI_INPUT_DIM,

        "clinical_input_dim":
            CLINICAL_INPUT_DIM,

        "test_used":
            False,
    },

    BEST_MODEL_FILE
)


# =============================================================================
# OPTIMIZER
# =============================================================================

optimizer = torch.optim.AdamW(

    model.parameters(),

    lr=LEARNING_RATE,

    weight_decay=WEIGHT_DECAY
)


# =============================================================================
# HISTORY
# =============================================================================

history_rows = []


def append_history(
    epoch,
    cox_loss_value,
    reliability_loss_value,
    total_loss_value,
    results,
):

    clean = results[
        "clean"
    ]


    history_rows.append(
        {

            "epoch":
                epoch,

            "cox_loss":
                cox_loss_value,

            "reliability_loss":
                reliability_loss_value,

            "total_loss":
                total_loss_value,

            "clean_cindex":
                clean[
                    "cindex"
                ],

            "robustness_mean_cindex":
                robustness_cindex(
                    results
                ),

            "clean_alpha_mri":
                clean[
                    "alpha"
                ][:, 0].mean(),

            "clean_alpha_clinical":
                clean[
                    "alpha"
                ][:, 1].mean(),

            "mri_degraded_cindex":
                results[
                    "mri_degraded"
                ][
                    "cindex"
                ],

            "clinical_degraded_cindex":
                results[
                    "clinical_degraded"
                ][
                    "cindex"
                ],

            "mri_missing_cindex":
                results[
                    "mri_missing"
                ][
                    "cindex"
                ],

            "clinical_missing_cindex":
                results[
                    "clinical_missing"
                ][
                    "cindex"
                ],

            "mri_degraded_alpha_mri":
                results[
                    "mri_degraded"
                ][
                    "alpha"
                ][:, 0].mean(),

            "clinical_degraded_alpha_clinical":
                results[
                    "clinical_degraded"
                ][
                    "alpha"
                ][:, 1].mean(),

            "mri_missing_alpha_mri":
                results[
                    "mri_missing"
                ][
                    "alpha"
                ][:, 0].mean(),

            "clinical_missing_alpha_clinical":
                results[
                    "clinical_missing"
                ][
                    "alpha"
                ][:, 1].mean(),
        }
    )


append_history(

    epoch=0,

    cox_loss_value=np.nan,

    reliability_loss_value=np.nan,

    total_loss_value=np.nan,

    results=epoch0_results
)


# =============================================================================
# TRAIN
# =============================================================================

print()

print("=" * 80)

print(
    "TRAINING RELIABILITY-GATED COX FUSION"
)

print("=" * 80)


epochs_without_improvement = 0


for epoch in range(
    1,
    MAX_EPOCHS + 1
):

    model.train()


    optimizer.zero_grad(
        set_to_none=True
    )


    # =========================================================================
    # CLEAN
    # =========================================================================

    (
        risk_clean,
        alpha_clean,
        _,
        _
    ) = model(

        X_mri_train_t,

        X_clinical_train_t
    )


    clean_cox_loss = cox_breslow_loss(

        risk_clean,

        train_os_t,

        train_event_t
    )


    # =========================================================================
    # MRI DEGRADED
    # =========================================================================

    mri_degraded = degrade_tensor(

        X_mri_train_t,

        MRI_MASK_RATE,

        MRI_NOISE_STD
    )


    (
        risk_mri_degraded,
        alpha_mri_degraded,
        _,
        _
    ) = model(

        mri_degraded,

        X_clinical_train_t
    )


    mri_degraded_cox_loss = cox_breslow_loss(

        risk_mri_degraded,

        train_os_t,

        train_event_t
    )


    rel_mri_degraded = reliability_loss_for_condition(

        alpha_mri_degraded,

        0.25,

        0.75
    )


    # =========================================================================
    # CLINICAL DEGRADED
    # =========================================================================

    clinical_degraded = degrade_tensor(

        X_clinical_train_t,

        CLINICAL_MASK_RATE,

        CLINICAL_NOISE_STD
    )


    (
        risk_clinical_degraded,
        alpha_clinical_degraded,
        _,
        _
    ) = model(

        X_mri_train_t,

        clinical_degraded
    )


    clinical_degraded_cox_loss = cox_breslow_loss(

        risk_clinical_degraded,

        train_os_t,

        train_event_t
    )


    rel_clinical_degraded = reliability_loss_for_condition(

        alpha_clinical_degraded,

        0.75,

        0.25
    )


    # =========================================================================
    # MRI MISSING
    # =========================================================================

    zero_mri = torch.zeros_like(
        X_mri_train_t
    )


    (
        risk_mri_missing,
        alpha_mri_missing,
        _,
        _
    ) = model(

        zero_mri,

        X_clinical_train_t
    )


    mri_missing_cox_loss = cox_breslow_loss(

        risk_mri_missing,

        train_os_t,

        train_event_t
    )


    rel_mri_missing = reliability_loss_for_condition(

        alpha_mri_missing,

        0.05,

        0.95
    )


    # =========================================================================
    # CLINICAL MISSING
    # =========================================================================

    zero_clinical = torch.zeros_like(
        X_clinical_train_t
    )


    (
        risk_clinical_missing,
        alpha_clinical_missing,
        _,
        _
    ) = model(

        X_mri_train_t,

        zero_clinical
    )


    clinical_missing_cox_loss = cox_breslow_loss(

        risk_clinical_missing,

        train_os_t,

        train_event_t
    )


    rel_clinical_missing = reliability_loss_for_condition(

        alpha_clinical_missing,

        0.95,

        0.05
    )


    # =========================================================================
    # COMBINE COX LOSSES
    #
    # Each perturbation gets its own complete survival risk set.
    # =============================================================================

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

        max_norm=5.0
    )


    optimizer.step()


    # =========================================================================
    # VALIDATION
    # =========================================================================

    results = evaluate_all_conditions(
        model
    )


    clean_cindex = results[
        "clean"
    ][
        "cindex"
    ]


    robust_cindex = robustness_cindex(
        results
    )


    shifts = reliability_shift_checks(
        results
    )


    append_history(

        epoch=epoch,

        cox_loss_value=
            float(
                mean_cox_loss.item()
            ),

        reliability_loss_value=
            float(
                mean_reliability_loss.item()
            ),

        total_loss_value=
            float(
                total_loss.item()
            ),

        results=
            results
    )


    print()

    print(
        f"Epoch {epoch:03d}/{MAX_EPOCHS}"
    )


    print(
        f"Mean Cox Loss:          "
        f"{mean_cox_loss.item():.4f}"
    )


    print(
        f"Reliability Loss:       "
        f"{mean_reliability_loss.item():.4f}"
    )


    print(
        f"Total Loss:             "
        f"{total_loss.item():.4f}"
    )


    print()

    print(
        f"Clean C-index:          "
        f"{clean_cindex:.4f}"
    )


    print(
        f"Robustness Mean C-index:"
        f" {robust_cindex:.4f}"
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
            f"C={metrics['cindex']:.4f}  "
            f"αMRI={metrics['alpha'][:,0].mean():.4f}  "
            f"αClin={metrics['alpha'][:,1].mean():.4f}"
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
    # SELECTION
    #
    # Primary objective:
    #   maximize degraded/missing mean C-index
    #
    # Constraints:
    #   clean C-index >= base - 0.02
    #   all four reliability shifts correct
    #
    # Tie:
    #   higher clean C-index
    # =========================================================================

    eligible = (

        clean_cindex
        >=
        MIN_CLEAN_CINDEX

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

        epochs_without_improvement = 0


        torch.save(
            {

                "epoch":
                    epoch,

                "model_state_dict":
                    model.state_dict(),

                "clean_cindex":
                    clean_cindex,

                "robustness_cindex":
                    robust_cindex,

                "base_clean_cindex":
                    BASE_CLEAN_CINDEX,

                "base_robustness_cindex":
                    BASE_ROBUSTNESS_CINDEX,

                "minimum_clean_cindex":
                    MIN_CLEAN_CINDEX,

                "cox_coefficients":
                    cox_coefficients,

                "mri_input_dim":
                    MRI_INPUT_DIM,

                "clinical_input_dim":
                    CLINICAL_INPUT_DIM,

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

                "architecture":
                    "reliability_gated_fixed_cox_risk_fusion",

                "test_used":
                    False,
            },

            BEST_MODEL_FILE
        )


        print()

        print(
            "*** NEW BEST RELIABILITY-COX MODEL SAVED ***"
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

pd.DataFrame(
    history_rows
).to_csv(

    HISTORY_FILE,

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


best_results = evaluate_all_conditions(
    model
)


best_clean_result = best_results[
    "clean"
]


best_robustness_result = robustness_cindex(
    best_results
)


best_shifts = reliability_shift_checks(
    best_results
)


# =============================================================================
# FINAL CONDITION TABLE
# =============================================================================

condition_rows = []


for condition_name, metrics in best_results.items():

    condition_rows.append(
        {

            "condition":
                condition_name,

            "cindex":
                metrics[
                    "cindex"
                ],

            "mean_alpha_mri":
                metrics[
                    "alpha"
                ][:, 0].mean(),

            "std_alpha_mri":
                metrics[
                    "alpha"
                ][:, 0].std(),

            "mean_alpha_clinical":
                metrics[
                    "alpha"
                ][:, 1].mean(),

            "std_alpha_clinical":
                metrics[
                    "alpha"
                ][:, 1].std(),

            "mean_mri_risk":
                metrics[
                    "risk_mri"
                ].mean(),

            "mean_clinical_risk":
                metrics[
                    "risk_clinical"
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
# LONG-FORM VALIDATION PREDICTIONS
# =============================================================================

prediction_rows = []


for condition_name, metrics in best_results.items():

    for index in range(
        len(
            val_df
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

                "os":
                    val_os[
                        index
                    ],

                "event":
                    val_event[
                        index
                    ],

                "fused_log_risk":
                    metrics[
                        "risk"
                    ][
                        index
                    ],

                "mri_risk_contribution":
                    metrics[
                        "risk_mri"
                    ][
                        index
                    ],

                "clinical_risk_contribution":
                    metrics[
                        "risk_clinical"
                    ][
                        index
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
            }
        )


pd.DataFrame(
    prediction_rows
).to_csv(

    PREDICTIONS_FILE,

    index=False
)


# =============================================================================
# FINAL SUMMARY
# =============================================================================

summary_df = pd.DataFrame(
    [
        {

            "model":
                "Degradation_Aware_Reliability_Gated_Cox",

            "best_epoch":
                checkpoint[
                    "epoch"
                ],

            "base_clean_cindex":
                BASE_CLEAN_CINDEX,

            "final_clean_cindex":
                best_clean_result[
                    "cindex"
                ],

            "base_robustness_cindex":
                BASE_ROBUSTNESS_CINDEX,

            "final_robustness_cindex":
                best_robustness_result,

            "clean_mean_alpha_mri":
                best_clean_result[
                    "alpha"
                ][:, 0].mean(),

            "clean_mean_alpha_clinical":
                best_clean_result[
                    "alpha"
                ][:, 1].mean(),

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

            "cox_coefficients_frozen":
                True,

            "reliability_gate_trainable":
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
# FINAL PRINT
# =============================================================================

print()

print("=" * 80)

print(
    "BEST RELIABILITY-GATED COX SURVIVAL MODEL"
)

print("=" * 80)


print(
    "Best epoch:",
    checkpoint[
        "epoch"
    ]
)


print()

print(
    f"Clean Validation C-index: "
    f"{best_clean_result['cindex']:.4f}"
)


print(
    f"Robustness Mean C-index:  "
    f"{best_robustness_result:.4f}"
)


print()

print(
    "CONDITION-WISE RESULTS"
)


for condition_name, metrics in best_results.items():

    print()

    print(
        condition_name
    )


    print(
        f"C-index: "
        f"{metrics['cindex']:.4f}"
    )


    print(
        f"Mean α MRI: "
        f"{metrics['alpha'][:,0].mean():.4f}"
    )


    print(
        f"Mean α Clinical: "
        f"{metrics['alpha'][:,1].mean():.4f}"
    )


print()

print("=" * 80)

print(
    "RELIABILITY SHIFT CHECK"
)

print("=" * 80)


for key, value in best_shifts.items():

    print(
        f"{key:20s}: "
        f"{value}"
    )


# =============================================================================
# COMPARISON
# =============================================================================

print()

print("=" * 80)

print(
    "SURVIVAL NOVELTY PROGRESSION"
)

print("=" * 80)


print(
    "MRI-only:"
)

print(
    "Validation C-index = 0.6919"
)


print()

print(
    "Clinical-only:"
)

print(
    "Validation C-index ≈ 0.7477"
)


print()

print(
    "Simple MRI + Clinical Cox:"
)

print(
    f"Validation C-index = "
    f"{BASE_CLEAN_CINDEX:.4f}"
)


print()

print(
    "Notebook 37 neural embeddings:"
)

print(
    "Validation C-index = 0.7212"
)


print()

print(
    "Notebook 37B reliability-gated Cox:"
)

print(
    f"Clean C-index = "
    f"{best_clean_result['cindex']:.4f}"
)


print(
    f"Robustness C-index = "
    f"{best_robustness_result:.4f}"
)


print()

print(
    "HELD-OUT SURVIVAL TEST SET HAS NOT BEEN USED."
)


print()

print("=" * 80)

print(
    "NOTEBOOK 37B COMPLETE"
)

print("=" * 80)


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
