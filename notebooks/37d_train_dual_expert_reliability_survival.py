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

ROOT = (
    Path.home()
    / "Desktop"
    / "Project_Brain_Tumor"
)

SURVIVAL_INDEX_FILE = (
    ROOT
    / "clinical_processed"
    / "mri_survival_index.csv"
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
    / "mri_survival_train_swin_roi_features.npz"
)

VAL_MRI_FEATURE_FILE = (
    ROOT
    / "results"
    / "mri_survival_validation_swin_roi_features.npz"
)

MRI_EXPERT_FILE = (
    ROOT
    / "models"
    / "mri_survival_swin_roi_cox_best.pkl"
)

CLINICAL_EXPERT_FILE = (
    ROOT
    / "models"
    / "clinical_survival_elastic_net_cox_best.pkl"
)

SIMPLE_FUSION_FILE = (
    ROOT
    / "models"
    / "mri_clinical_survival_simple_fusion_best.pkl"
)

MODEL_DIR = ROOT / "models"
RESULT_DIR = ROOT / "results"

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
    / "mri_clinical_survival_dual_expert_reliability_best.pth"
)

HISTORY_FILE = (
    RESULT_DIR
    / "mri_clinical_survival_dual_expert_reliability_history.csv"
)

SUMMARY_FILE = (
    RESULT_DIR
    / "mri_clinical_survival_dual_expert_reliability_validation_summary.csv"
)

CONDITION_FILE = (
    RESULT_DIR
    / "mri_clinical_survival_dual_expert_reliability_condition_summary.csv"
)

PREDICTIONS_FILE = (
    RESULT_DIR
    / "mri_clinical_survival_dual_expert_reliability_validation_predictions.csv"
)


# =============================================================================
# REFERENCES
# =============================================================================

MRI_ONLY_REFERENCE = 0.6919

CLINICAL_ELASTIC_NET_REFERENCE = 0.7779

SIMPLE_MULTIMODAL_REFERENCE = 0.7649

RELIABILITY_COX_REFERENCE = 0.7657

MULTIMODAL_ELASTIC_NET_REFERENCE = 0.7817


# =============================================================================
# TRAINING SETTINGS
# =============================================================================

SEED = 42

MAX_EPOCHS = 300

PATIENCE = 60

LEARNING_RATE = 5e-4

WEIGHT_DECAY = 1e-4

RELIABILITY_LOSS_WEIGHT = 0.50


# =============================================================================
# GATE ARCHITECTURE
# =============================================================================

MRI_GATE_HIDDEN = 12

CLINICAL_GATE_HIDDEN = 12

FUSION_GATE_HIDDEN = 12

DROPOUT = 0.10


# =============================================================================
# DEGRADATION
#
# Same conceptual perturbations used in previous robustness experiments.
# Inputs are already standardized.
# =============================================================================

MRI_MASK_RATE = 0.35

MRI_NOISE_STD = 0.75

CLINICAL_MASK_RATE = 0.30

CLINICAL_NOISE_STD = 0.50


# =============================================================================
# MODEL-SELECTION CONSTRAINTS
# =============================================================================

# We do not want the new reliability model to collapse below the strong
# clinical Elastic-Net expert.

MIN_CLEAN_CINDEX = (
    CLINICAL_ELASTIC_NET_REFERENCE
    -
    0.005
)

ROBUSTNESS_TOLERANCE = 0.01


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
    candidates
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
        f"Could not find required column.\n"
        f"Tried: {candidates}\n"
        f"Available: {list(dataframe.columns)}"
    )


def get_item(
    bundle,
    candidates
):

    for key in candidates:

        if key in bundle:

            return bundle[
                key
            ]


    raise RuntimeError(
        f"Could not find any of {candidates}\n"
        f"Available keys: {list(bundle.keys())}"
    )


def calculate_cindex(
    duration,
    event,
    risk
):

    return float(
        concordance_index(
            duration,
            -np.asarray(
                risk
            ).reshape(-1),
            event
        )
    )


# =============================================================================
# COX LOSS
# =============================================================================

def cox_breslow_loss(
    log_risk,
    duration,
    event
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


        d = events_at_time.sum()


        risk_set = (
            duration
            >=
            event_time
        )


        event_sum = (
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
            event_sum
            -
            d
            *
            risk_logsumexp
        )


    return (
        -log_likelihood
        /
        total_events
    )


# =============================================================================
# HEADER
# =============================================================================

print("=" * 80)

print(
    "NOTEBOOK 37D — DUAL-EXPERT RELIABILITY-AWARE SURVIVAL FUSION"
)

print("=" * 80)

print()

print(
    "MRI Expert:"
)

print(
    "Locked MRI-only Cox"
)

print()

print(
    "Clinical Expert:"
)

print(
    "Locked Clinical-only Elastic-Net Cox"
)

print()

print(
    "Trainable:"
)

print(
    "Patient-specific modality reliability gate ONLY"
)

print()

print(
    "Held-out survival test used: NO"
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
# SURVIVAL INDEX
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
    ("Train", train_df),
    ("Validation", val_df),
    ("Test", test_df),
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
# SPLIT SAFETY
# =============================================================================

assert not (
    set(
        train_df[
            "subject_id"
        ]
    )
    &
    set(
        val_df[
            "subject_id"
        ]
    )
)

assert not (
    set(
        train_df[
            "subject_id"
        ]
    )
    &
    set(
        test_df[
            "subject_id"
        ]
    )
)

assert not (
    set(
        val_df[
            "subject_id"
        ]
    )
    &
    set(
        test_df[
            "subject_id"
        ]
    )
)


print()

print(
    "Split overlap check: PASSED"
)


# =============================================================================
# LOAD MODEL BUNDLES
# =============================================================================

print()

print("=" * 80)

print(
    "LOADING LOCKED EXPERTS"
)

print("=" * 80)


mri_bundle = joblib.load(
    MRI_EXPERT_FILE
)


clinical_bundle = joblib.load(
    CLINICAL_EXPERT_FILE
)


simple_bundle = joblib.load(
    SIMPLE_FUSION_FILE
)


print(
    "MRI expert keys:"
)

print(
    list(
        mri_bundle.keys()
    )
)


print()

print(
    "Clinical expert keys:"
)

print(
    list(
        clinical_bundle.keys()
    )
)


# =============================================================================
# MRI PREPROCESSING
# =============================================================================

mri_scaler = get_item(
    mri_bundle,
    [
        "mri_scaler",
	"scaler",
    ]
)


mri_pca = get_item(
    mri_bundle,
    [
        "mri_pca",
	"pca",
    ]
)


mri_cox = get_item(
    mri_bundle,
    [
        "cox_model",
        "model",
        "best_model",
        "coxph_model",
    ]
)


# =============================================================================
# CLINICAL PREPROCESSING
# =============================================================================

clinical_preprocessor = get_item(
    clinical_bundle,
    [
        "clinical_preprocessor",
    ]
)


fusion_scaler = get_item(
    clinical_bundle,
    [
        "fusion_scaler",
    ]
)


NUMERIC_FEATURES = get_item(
    clinical_bundle,
    [
        "clinical_numeric_features",
    ]
)


CATEGORICAL_FEATURES = get_item(
    clinical_bundle,
    [
        "clinical_categorical_features",
    ]
)


clinical_cox = get_item(
    clinical_bundle,
    [
        "cox_model",
    ]
)


MRI_DIM = int(
    get_item(
        clinical_bundle,
        [
            "mri_dim_for_scaler",
        ]
    )
)


CLINICAL_DIM = len(
    clinical_cox.params_
)


if MRI_DIM != 32:

    raise RuntimeError(
        f"Expected MRI dimension 32, found {MRI_DIM}"
    )


if CLINICAL_DIM != 25:

    raise RuntimeError(
        f"Expected clinical dimension 25, found {CLINICAL_DIM}"
    )


print()

print(
    "MRI expert coefficients:",
    len(
        mri_cox.params_
    )
)


print(
    "Clinical expert coefficients:",
    len(
        clinical_cox.params_
    )
)


# =============================================================================
# LOAD MASTER CLINICAL DATA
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


age_column = find_column(
    master_df,
    [
        "age",
        "age_at_mri",
        "age at mri",
        "age_at_diagnosis",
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
    validate="one_to_one"
)


val_df = val_df.merge(
    clinical_df,
    on="subject_id",
    how="left",
    validate="one_to_one"
)


if len(train_df) != 345:

    raise RuntimeError(
        "Unexpected training size."
    )


if len(val_df) != 74:

    raise RuntimeError(
        "Unexpected validation size."
    )


# =============================================================================
# LOAD MRI FEATURE CACHES
# =============================================================================

print()

print("=" * 80)

print(
    "LOADING MRI FEATURES"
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


if not np.array_equal(
    train_subjects_cache,
    expected_train_subjects
):

    raise RuntimeError(
        "Training MRI subject mismatch."
    )


if not np.array_equal(
    val_subjects_cache,
    expected_val_subjects
):

    raise RuntimeError(
        "Validation MRI subject mismatch."
    )


print(
    "MRI subject verification: PASSED"
)


# =============================================================================
# OUTCOMES
# =============================================================================

train_os = train_df[
    "os"
].to_numpy(
    dtype=np.float64
)


train_event = train_df[
    "event"
].to_numpy(
    dtype=np.int64
)


val_os = val_df[
    "os"
].to_numpy(
    dtype=np.float64
)


val_event = val_df[
    "event"
].to_numpy(
    dtype=np.int64
)


# =============================================================================
# MRI EXPERT FEATURES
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
# CLINICAL FEATURES
# =============================================================================

X_clinical_train_raw = (
    clinical_preprocessor.transform(
        train_df[
            NUMERIC_FEATURES
            +
            CATEGORICAL_FEATURES
        ]
    )
)


X_clinical_val_raw = (
    clinical_preprocessor.transform(
        val_df[
            NUMERIC_FEATURES
            +
            CATEGORICAL_FEATURES
        ]
    )
)


X_clinical_train_raw = np.asarray(
    X_clinical_train_raw,
    dtype=np.float64
)


X_clinical_val_raw = np.asarray(
    X_clinical_val_raw,
    dtype=np.float64
)


# =============================================================================
# GATE INPUTS
#
# We use the already train-fitted multimodal StandardScaler.
# =============================================================================

train_combined = np.concatenate(
    [
        X_mri_train_pca,
        X_clinical_train_raw,
    ],
    axis=1
)


val_combined = np.concatenate(
    [
        X_mri_val_pca,
        X_clinical_val_raw,
    ],
    axis=1
)


train_scaled = fusion_scaler.transform(
    train_combined
)


val_scaled = fusion_scaler.transform(
    val_combined
)


X_mri_train_gate = train_scaled[
    :,
    :MRI_DIM
].astype(
    np.float32
)


X_clinical_train_gate = train_scaled[
    :,
    MRI_DIM:
].astype(
    np.float32
)


X_mri_val_gate = val_scaled[
    :,
    :MRI_DIM
].astype(
    np.float32
)


X_clinical_val_gate = val_scaled[
    :,
    MRI_DIM:
].astype(
    np.float32
)


print()

print("=" * 80)

print(
    "DUAL-EXPERT INPUTS"
)

print("=" * 80)


print(
    "MRI expert input:",
    X_mri_train_pca.shape
)


print(
    "Clinical expert input:",
    X_clinical_train_gate.shape
)


print(
    "Gate MRI input:",
    X_mri_train_gate.shape
)


print(
    "Gate Clinical input:",
    X_clinical_train_gate.shape
)


# =============================================================================
# EXPERT COEFFICIENTS
# =============================================================================

beta_mri = (
    mri_cox
    .params_
    .to_numpy(
        dtype=np.float64
    )
)


beta_clinical = (
    clinical_cox
    .params_
    .to_numpy(
        dtype=np.float64
    )
)


if len(
    beta_mri
) != MRI_DIM:

    raise RuntimeError(
        f"MRI Cox coefficient mismatch: "
        f"{len(beta_mri)}"
    )


if len(
    beta_clinical
) != CLINICAL_DIM:

    raise RuntimeError(
        f"Clinical Cox coefficient mismatch: "
        f"{len(beta_clinical)}"
    )


# =============================================================================
# VERIFY MRI EXPERT
# =============================================================================

mri_train_risk = (
    X_mri_train_pca
    @
    beta_mri
)


mri_val_risk = (
    X_mri_val_pca
    @
    beta_mri
)


mri_train_cindex = calculate_cindex(
    train_os,
    train_event,
    mri_train_risk
)


mri_val_cindex = calculate_cindex(
    val_os,
    val_event,
    mri_val_risk
)


print()

print("=" * 80)

print(
    "VERIFYING EXPERTS"
)

print("=" * 80)


print(
    f"MRI Expert Train C-index: "
    f"{mri_train_cindex:.4f}"
)


print(
    f"MRI Expert Val C-index:   "
    f"{mri_val_cindex:.4f}"
)


if abs(
    mri_val_cindex
    -
    MRI_ONLY_REFERENCE
) > 0.002:

    raise RuntimeError(
        "MRI expert did not reproduce "
        "the expected validation result."
    )


# =============================================================================
# VERIFY CLINICAL EXPERT
# =============================================================================

clinical_train_risk = (
    X_clinical_train_gate
    @
    beta_clinical
)


clinical_val_risk = (
    X_clinical_val_gate
    @
    beta_clinical
)


clinical_train_cindex = calculate_cindex(
    train_os,
    train_event,
    clinical_train_risk
)


clinical_val_cindex = calculate_cindex(
    val_os,
    val_event,
    clinical_val_risk
)


print()

print(
    f"Clinical Expert Train C-index: "
    f"{clinical_train_cindex:.4f}"
)


print(
    f"Clinical Expert Val C-index:   "
    f"{clinical_val_cindex:.4f}"
)


if abs(
    clinical_val_cindex
    -
    CLINICAL_ELASTIC_NET_REFERENCE
) > 0.002:

    raise RuntimeError(
        "Clinical expert did not reproduce "
        "the expected validation result."
    )


print()

print(
    "Both locked expert reproductions: PASSED"
)


# =============================================================================
# RISK NORMALIZATION
#
# Fit ONLY on training data.
#
# This prevents the larger-magnitude expert from dominating simply because
# its Cox coefficients have a different numerical scale.
# =============================================================================

MRI_RISK_MEAN = float(
    np.mean(
        mri_train_risk
    )
)


MRI_RISK_STD = float(
    np.std(
        mri_train_risk
    )
)


CLINICAL_RISK_MEAN = float(
    np.mean(
        clinical_train_risk
    )
)


CLINICAL_RISK_STD = float(
    np.std(
        clinical_train_risk
    )
)


if MRI_RISK_STD < 1e-8:

    raise RuntimeError(
        "MRI expert risk has near-zero variance."
    )


if CLINICAL_RISK_STD < 1e-8:

    raise RuntimeError(
        "Clinical expert risk has near-zero variance."
    )


print()

print("=" * 80)

print(
    "TRAIN-FITTED EXPERT RISK NORMALIZATION"
)

print("=" * 80)


print(
    f"MRI risk mean/std: "
    f"{MRI_RISK_MEAN:.6f} / "
    f"{MRI_RISK_STD:.6f}"
)


print(
    f"Clinical risk mean/std: "
    f"{CLINICAL_RISK_MEAN:.6f} / "
    f"{CLINICAL_RISK_STD:.6f}"
)


# =============================================================================
# SCALER CONSTANTS FOR MRI INVERSION
#
# Gate uses standardized MRI PCA values.
#
# MRI Cox expert requires original PCA values.
#
# x_pca = x_scaled * scale + mean
# =============================================================================

fusion_mean = np.asarray(
    fusion_scaler.mean_,
    dtype=np.float32
)


fusion_scale = np.asarray(
    fusion_scaler.scale_,
    dtype=np.float32
)


MRI_FUSION_MEAN = fusion_mean[
    :MRI_DIM
]


MRI_FUSION_SCALE = fusion_scale[
    :MRI_DIM
]


# =============================================================================
# TORCH CONSTANTS
# =============================================================================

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


mri_fusion_mean_t = torch.tensor(
    MRI_FUSION_MEAN,
    dtype=torch.float32,
    device=DEVICE
)


mri_fusion_scale_t = torch.tensor(
    MRI_FUSION_SCALE,
    dtype=torch.float32,
    device=DEVICE
)


MRI_RISK_MEAN_T = torch.tensor(
    MRI_RISK_MEAN,
    dtype=torch.float32,
    device=DEVICE
)


MRI_RISK_STD_T = torch.tensor(
    MRI_RISK_STD,
    dtype=torch.float32,
    device=DEVICE
)


CLINICAL_RISK_MEAN_T = torch.tensor(
    CLINICAL_RISK_MEAN,
    dtype=torch.float32,
    device=DEVICE
)


CLINICAL_RISK_STD_T = torch.tensor(
    CLINICAL_RISK_STD,
    dtype=torch.float32,
    device=DEVICE
)


# =============================================================================
# INPUT TENSORS
# =============================================================================

X_mri_train_t = torch.tensor(
    X_mri_train_gate,
    dtype=torch.float32,
    device=DEVICE
)


X_clinical_train_t = torch.tensor(
    X_clinical_train_gate,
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


# =============================================================================
# MODEL
# =============================================================================

class DualExpertReliabilityFusion(
    nn.Module
):

    def __init__(
        self,
        mri_dim,
        clinical_dim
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
                FUSION_GATE_HIDDEN
            ),

            nn.LayerNorm(
                FUSION_GATE_HIDDEN
            ),

            nn.GELU(),

            nn.Dropout(
                DROPOUT
            ),

            nn.Linear(
                FUSION_GATE_HIDDEN,
                2
            ),
        )


        # -------------------------------------------------------------
        # Start with equal expert weighting.
        # -------------------------------------------------------------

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


    def get_expert_risks(
        self,
        mri_scaled,
        clinical_scaled
    ):

        # -------------------------------------------------------------
        # Recover MRI PCA features from multimodal standardized space
        # -------------------------------------------------------------

        mri_pca = (

            mri_scaled
            *
            mri_fusion_scale_t

            +

            mri_fusion_mean_t
        )


        # -------------------------------------------------------------
        # Fixed MRI Cox expert
        # -------------------------------------------------------------

        mri_raw_risk = (

            mri_pca
            *
            beta_mri_t
        ).sum(
            dim=1
        )


        # -------------------------------------------------------------
        # Fixed Clinical Elastic-Net Cox expert
        # -------------------------------------------------------------

        clinical_raw_risk = (

            clinical_scaled
            *
            beta_clinical_t
        ).sum(
            dim=1
        )


        # -------------------------------------------------------------
        # Train-only risk normalization
        # -------------------------------------------------------------

        mri_risk = (

            mri_raw_risk
            -
            MRI_RISK_MEAN_T

        ) / MRI_RISK_STD_T


        clinical_risk = (

            clinical_raw_risk
            -
            CLINICAL_RISK_MEAN_T

        ) / CLINICAL_RISK_STD_T


        return (
            mri_risk,
            clinical_risk
        )


    def forward(
        self,
        mri_scaled,
        clinical_scaled
    ):

        q_mri = self.mri_quality(
            mri_scaled
        )


        q_clinical = self.clinical_quality(
            clinical_scaled
        )


        gate_input = torch.cat(
            [
                q_mri,
                q_clinical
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


        (
            mri_risk,
            clinical_risk
        ) = self.get_expert_risks(
            mri_scaled,
            clinical_scaled
        )


        # -------------------------------------------------------------
        # Factor 2:
        #
        # at 0.5 / 0.5:
        #
        # fused risk = MRI_z + Clinical_z
        #
        # rather than halving the overall Cox-risk scale.
        # -------------------------------------------------------------

        fused_risk = (

            2.0
            *
            alpha[
                :,
                0
            ]
            *
            mri_risk

            +

            2.0
            *
            alpha[
                :,
                1
            ]
            *
            clinical_risk
        )


        return (
            fused_risk,
            alpha,
            mri_risk,
            clinical_risk
        )


model = DualExpertReliabilityFusion(
    MRI_DIM,
    CLINICAL_DIM
).to(
    DEVICE
)


# =============================================================================
# PARAMETER COUNT
# =============================================================================

total_parameters = sum(
    parameter.numel()
    for parameter in model.parameters()
)


print()

print("=" * 80)

print(
    "DUAL-EXPERT RELIABILITY GATE"
)

print("=" * 80)


print(
    f"Trainable parameters: "
    f"{total_parameters:,}"
)


print()

print(
    "MRI Cox expert trainable: NO"
)

print(
    "Clinical Elastic-Net expert trainable: NO"
)

print(
    "Reliability gate trainable: YES"
)


# =============================================================================
# TRAINING DEGRADATION
# =============================================================================

def degrade_tensor(
    tensor,
    mask_rate,
    noise_std
):

    mask = (
        torch.rand_like(
            tensor
        )
        <
        mask_rate
    )


    noise = (
        torch.randn_like(
            tensor
        )
        *
        noise_std
    )


    return torch.where(
        mask,
        torch.zeros_like(
            tensor
        ),
        tensor
        +
        noise
    )


# =============================================================================
# RELIABILITY TARGET LOSS
# =============================================================================

def reliability_loss(
    alpha,
    target_mri,
    target_clinical
):

    target = torch.tensor(
        [
            target_mri,
            target_clinical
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
# DETERMINISTIC VALIDATION PERTURBATIONS
#
# Same seeds as Notebook 37B for direct robustness comparability.
# =============================================================================

def deterministic_degrade(
    array,
    mask_rate,
    noise_std,
    seed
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
    X_mri_val_gate,
    MRI_MASK_RATE,
    MRI_NOISE_STD,
    SEED + 301
)


X_clinical_val_degraded = deterministic_degrade(
    X_clinical_val_gate,
    CLINICAL_MASK_RATE,
    CLINICAL_NOISE_STD,
    SEED + 302
)


VALIDATION_CONDITIONS = {

    "clean":
        (
            X_mri_val_gate,
            X_clinical_val_gate
        ),

    "mri_degraded":
        (
            X_mri_val_degraded,
            X_clinical_val_gate
        ),

    "clinical_degraded":
        (
            X_mri_val_gate,
            X_clinical_val_degraded
        ),

    "mri_missing":
        (
            np.zeros_like(
                X_mri_val_gate
            ),
            X_clinical_val_gate
        ),

    "clinical_missing":
        (
            X_mri_val_gate,
            np.zeros_like(
                X_clinical_val_gate
            )
        ),
}


# =============================================================================
# EVALUATION
# =============================================================================

def evaluate_condition(
    mri_array,
    clinical_array
):

    mri_t = torch.tensor(
        mri_array,
        dtype=torch.float32,
        device=DEVICE
    )


    clinical_t = torch.tensor(
        clinical_array,
        dtype=torch.float32,
        device=DEVICE
    )


    model.eval()


    with torch.no_grad():

        (
            fused_risk,
            alpha,
            mri_risk,
            clinical_risk
        ) = model(
            mri_t,
            clinical_t
        )


    fused_risk = (
        fused_risk
        .cpu()
        .numpy()
    )


    alpha = (
        alpha
        .cpu()
        .numpy()
    )


    mri_risk = (
        mri_risk
        .cpu()
        .numpy()
    )


    clinical_risk = (
        clinical_risk
        .cpu()
        .numpy()
    )


    cindex = calculate_cindex(
        val_os,
        val_event,
        fused_risk
    )


    return {

        "cindex":
            cindex,

        "risk":
            fused_risk,

        "alpha":
            alpha,

        "mri_risk":
            mri_risk,

        "clinical_risk":
            clinical_risk,
    }


def evaluate_all_conditions():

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
            mri_array,
            clinical_array
        )


    return output


def mean_robustness(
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


def shift_checks(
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


    return {

        "mri_degraded":
            (
                results[
                    "mri_degraded"
                ][
                    "alpha"
                ][:, 0].mean()
                <
                clean_mri
            ),

        "clinical_degraded":
            (
                results[
                    "clinical_degraded"
                ][
                    "alpha"
                ][:, 1].mean()
                <
                clean_clinical
            ),

        "mri_missing":
            (
                results[
                    "mri_missing"
                ][
                    "alpha"
                ][:, 0].mean()
                <
                clean_mri
            ),

        "clinical_missing":
            (
                results[
                    "clinical_missing"
                ][
                    "alpha"
                ][:, 1].mean()
                <
                clean_clinical
            ),
    }


# =============================================================================
# EPOCH 0
# =============================================================================

print()

print("=" * 80)

print(
    "EPOCH 0 — EQUAL-WEIGHT DUAL-EXPERT FUSION"
)

print("=" * 80)


epoch0_results = evaluate_all_conditions()


epoch0_clean = epoch0_results[
    "clean"
][
    "cindex"
]


epoch0_robustness = mean_robustness(
    epoch0_results
)


print(
    f"Clean C-index:      "
    f"{epoch0_clean:.4f}"
)


print(
    f"Robustness C-index: "
    f"{epoch0_robustness:.4f}"
)


print()

print(
    f"Mean α MRI:      "
    f"{epoch0_results['clean']['alpha'][:,0].mean():.4f}"
)


print(
    f"Mean α Clinical: "
    f"{epoch0_results['clean']['alpha'][:,1].mean():.4f}"
)


print()

print(
    "Initial condition performance:"
)


for condition_name, metrics in epoch0_results.items():

    print(
        f"{condition_name:20s} "
        f"C={metrics['cindex']:.4f}  "
        f"αMRI={metrics['alpha'][:,0].mean():.4f}  "
        f"αClin={metrics['alpha'][:,1].mean():.4f}"
    )


MIN_ROBUSTNESS = (
    epoch0_robustness
    -
    ROBUSTNESS_TOLERANCE
)


print()

print(
    f"Minimum acceptable clean C-index: "
    f"{MIN_CLEAN_CINDEX:.4f}"
)


print(
    f"Minimum acceptable robustness: "
    f"{MIN_ROBUSTNESS:.4f}"
)


# =============================================================================
# FALLBACK CHECKPOINT
# =============================================================================

torch.save(
    {

        "epoch":
            0,

        "model_state_dict":
            model.state_dict(),

        "clean_cindex":
            epoch0_clean,

        "robustness_cindex":
            epoch0_robustness,

        "mri_risk_mean":
            MRI_RISK_MEAN,

        "mri_risk_std":
            MRI_RISK_STD,

        "clinical_risk_mean":
            CLINICAL_RISK_MEAN,

        "clinical_risk_std":
            CLINICAL_RISK_STD,

        "mri_input_dim":
            MRI_DIM,

        "clinical_input_dim":
            CLINICAL_DIM,

        "test_used":
            False,
    },

    BEST_MODEL_FILE
)


best_epoch = 0

best_clean_cindex = epoch0_clean

best_robustness = epoch0_robustness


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


def save_history_row(
    epoch,
    mean_cox_loss,
    rel_loss,
    total_loss,
    results
):

    history_rows.append(
        {

            "epoch":
                epoch,

            "mean_cox_loss":
                mean_cox_loss,

            "reliability_loss":
                rel_loss,

            "total_loss":
                total_loss,

            "clean_cindex":
                results[
                    "clean"
                ][
                    "cindex"
                ],

            "robustness_cindex":
                mean_robustness(
                    results
                ),

            "clean_alpha_mri":
                results[
                    "clean"
                ][
                    "alpha"
                ][:, 0].mean(),

            "clean_alpha_clinical":
                results[
                    "clean"
                ][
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


save_history_row(
    0,
    np.nan,
    np.nan,
    np.nan,
    epoch0_results
)


# =============================================================================
# TRAINING
# =============================================================================

print()

print("=" * 80)

print(
    "TRAINING DUAL-EXPERT RELIABILITY FUSION"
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
        clean_risk,
        clean_alpha,
        _,
        _
    ) = model(
        X_mri_train_t,
        X_clinical_train_t
    )


    clean_loss = cox_breslow_loss(
        clean_risk,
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


    loss_mri_degraded = cox_breslow_loss(
        risk_mri_degraded,
        train_os_t,
        train_event_t
    )


    rel_mri_degraded = reliability_loss(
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


    loss_clinical_degraded = cox_breslow_loss(
        risk_clinical_degraded,
        train_os_t,
        train_event_t
    )


    rel_clinical_degraded = reliability_loss(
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


    loss_mri_missing = cox_breslow_loss(
        risk_mri_missing,
        train_os_t,
        train_event_t
    )


    rel_mri_missing = reliability_loss(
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


    loss_clinical_missing = cox_breslow_loss(
        risk_clinical_missing,
        train_os_t,
        train_event_t
    )


    rel_clinical_missing = reliability_loss(
        alpha_clinical_missing,
        0.95,
        0.05
    )


    # =========================================================================
    # TOTAL LOSS
    # =========================================================================

    mean_cox_loss = (

        clean_loss
        +
        loss_mri_degraded
        +
        loss_clinical_degraded
        +
        loss_mri_missing
        +
        loss_clinical_missing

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

    results = evaluate_all_conditions()


    clean_cindex = results[
        "clean"
    ][
        "cindex"
    ]


    robustness = mean_robustness(
        results
    )


    shifts = shift_checks(
        results
    )


    save_history_row(
        epoch,
        float(
            mean_cox_loss.item()
        ),
        float(
            mean_reliability_loss.item()
        ),
        float(
            total_loss.item()
        ),
        results
    )


    print()

    print(
        f"Epoch {epoch:03d}/{MAX_EPOCHS}"
    )


    print(
        f"Mean Cox Loss:           "
        f"{mean_cox_loss.item():.4f}"
    )


    print(
        f"Reliability Loss:        "
        f"{mean_reliability_loss.item():.4f}"
    )


    print(
        f"Total Loss:              "
        f"{total_loss.item():.4f}"
    )


    print()

    print(
        f"Clean C-index:           "
        f"{clean_cindex:.4f}"
    )


    print(
        f"Robustness Mean C-index: "
        f"{robustness:.4f}"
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
    # MODEL SELECTION
    #
    # PRIMARY:
    #   Clean validation C-index
    #
    # CONSTRAINTS:
    #   1. Clean >= 0.7729
    #   2. Robustness not >0.01 below epoch-0 robustness
    #   3. All four reliability shifts correct
    #
    # TIE:
    #   Higher robustness C-index
    # =========================================================================

    eligible = (

        clean_cindex
        >=
        MIN_CLEAN_CINDEX

        and

        robustness
        >=
        MIN_ROBUSTNESS

        and

        all(
            shifts.values()
        )
    )


    improved = False


    if eligible:

        if (
            clean_cindex
            >
            best_clean_cindex
            +
            1e-8
        ):

            improved = True


        elif (
            abs(
                clean_cindex
                -
                best_clean_cindex
            )
            <=
            1e-8

            and

            robustness
            >
            best_robustness
        ):

            improved = True


    if improved:

        best_epoch = epoch

        best_clean_cindex = (
            clean_cindex
        )

        best_robustness = (
            robustness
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
                    robustness,

                "epoch0_clean_cindex":
                    epoch0_clean,

                "epoch0_robustness_cindex":
                    epoch0_robustness,

                "mri_expert_validation_cindex":
                    mri_val_cindex,

                "clinical_expert_validation_cindex":
                    clinical_val_cindex,

                "mri_risk_mean":
                    MRI_RISK_MEAN,

                "mri_risk_std":
                    MRI_RISK_STD,

                "clinical_risk_mean":
                    CLINICAL_RISK_MEAN,

                "clinical_risk_std":
                    CLINICAL_RISK_STD,

                "mri_input_dim":
                    MRI_DIM,

                "clinical_input_dim":
                    CLINICAL_DIM,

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
                    "dual_expert_reliability_survival_fusion",

                "test_used":
                    False,
            },

            BEST_MODEL_FILE
        )


        print()

        print(
            "*** NEW BEST DUAL-EXPERT MODEL SAVED ***"
        )


    else:

        epochs_without_improvement += 1


    if (
        epochs_without_improvement
        >=
        PATIENCE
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
# LOAD BEST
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


best_results = evaluate_all_conditions()


best_clean = best_results[
    "clean"
][
    "cindex"
]


best_robustness = mean_robustness(
    best_results
)


best_shifts = shift_checks(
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
        }
    )


pd.DataFrame(
    condition_rows
).to_csv(
    CONDITION_FILE,
    index=False
)


# =============================================================================
# PREDICTIONS
# =============================================================================

prediction_rows = []


for condition_name, metrics in best_results.items():

    for i in range(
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
                        i
                    ],

                "os":
                    val_os[
                        i
                    ],

                "event":
                    val_event[
                        i
                    ],

                "fused_risk":
                    metrics[
                        "risk"
                    ][
                        i
                    ],

                "mri_expert_risk":
                    metrics[
                        "mri_risk"
                    ][
                        i
                    ],

                "clinical_expert_risk":
                    metrics[
                        "clinical_risk"
                    ][
                        i
                    ],

                "alpha_mri":
                    metrics[
                        "alpha"
                    ][
                        i,
                        0
                    ],

                "alpha_clinical":
                    metrics[
                        "alpha"
                    ][
                        i,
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
# SUMMARY
# =============================================================================

summary_df = pd.DataFrame(
    [
        {

            "model":
                "Dual_Expert_Reliability_Survival_Fusion",

            "best_epoch":
                checkpoint[
                    "epoch"
                ],

            "mri_expert_cindex":
                mri_val_cindex,

            "clinical_expert_cindex":
                clinical_val_cindex,

            "epoch0_clean_cindex":
                epoch0_clean,

            "final_clean_cindex":
                best_clean,

            "epoch0_robustness_cindex":
                epoch0_robustness,

            "final_robustness_cindex":
                best_robustness,

            "multimodal_elastic_net_reference":
                MULTIMODAL_ELASTIC_NET_REFERENCE,

            "improvement_vs_multimodal_en":
                (
                    best_clean
                    -
                    MULTIMODAL_ELASTIC_NET_REFERENCE
                ),

            "mri_degraded_shift_correct":
                best_shifts[
                    "mri_degraded"
                ],

            "clinical_degraded_shift_correct":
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

print("=" * 80)

print(
    "BEST DUAL-EXPERT RELIABILITY SURVIVAL MODEL"
)

print("=" * 80)


print(
    f"Best epoch: "
    f"{checkpoint['epoch']}"
)


print()

print(
    f"Clean Validation C-index: "
    f"{best_clean:.4f}"
)


print(
    f"Robustness Mean C-index:  "
    f"{best_robustness:.4f}"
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
    "FINAL SURVIVAL VALIDATION COMPARISON"
)

print("=" * 80)


print(
    f"MRI-only Cox:                    "
    f"{MRI_ONLY_REFERENCE:.4f}"
)


print(
    f"Simple MRI + Clinical Cox:       "
    f"{SIMPLE_MULTIMODAL_REFERENCE:.4f}"
)


print(
    f"Reliability-gated Cox 37B:       "
    f"{RELIABILITY_COX_REFERENCE:.4f}"
)


print(
    f"Clinical Elastic-Net:            "
    f"{CLINICAL_ELASTIC_NET_REFERENCE:.4f}"
)


print(
    f"MRI + Clinical Elastic-Net:      "
    f"{MULTIMODAL_ELASTIC_NET_REFERENCE:.4f}"
)


print(
    f"Dual-Expert Reliability Fusion:  "
    f"{best_clean:.4f}"
)


print()

print(
    "Change vs current best 0.7817:"
)


print(
    f"{best_clean - MULTIMODAL_ELASTIC_NET_REFERENCE:+.4f}"
)


print()

if (
    best_clean
    >
    MULTIMODAL_ELASTIC_NET_REFERENCE
):

    print(
        "RESULT: Dual-expert reliability fusion "
        "improves the current best survival model."
    )

else:

    print(
        "RESULT: Dual-expert reliability fusion "
        "does NOT beat 0.7817."
    )


print()

print(
    "HELD-OUT SURVIVAL TEST SET HAS NOT BEEN USED."
)


print()

print("=" * 80)

print(
    "NOTEBOOK 37D COMPLETE"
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
