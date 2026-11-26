from pathlib import Path
import random

import joblib
import numpy as np
import pandas as pd

import torch
import torch.nn as nn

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


# =============================================================================
# LOCKED FEATURE CACHES
# =============================================================================

VAL_MRI_FEATURE_FILE = (
    ROOT
    / "results"
    / "mri_survival_validation_swin_roi_features.npz"
)

TEST_MRI_FEATURE_FILE = (
    ROOT
    / "results"
    / "mri_survival_test_swin_roi_features.npz"
)


# =============================================================================
# LOCKED MODELS
# =============================================================================

SIMPLE_FUSION_FILE = (
    ROOT
    / "models"
    / "mri_clinical_survival_simple_fusion_best.pkl"
)

RELIABILITY_MODEL_FILE = (
    ROOT
    / "models"
    / "mri_clinical_survival_reliability_cox_best.pth"
)


# =============================================================================
# OUTPUTS
# =============================================================================

RESULT_DIR = ROOT / "results"

RESULT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

SUMMARY_FILE = (
    RESULT_DIR
    / "final_reliability_cox_survival_test_summary.csv"
)

CONDITION_FILE = (
    RESULT_DIR
    / "final_reliability_cox_survival_test_condition_summary.csv"
)

PREDICTIONS_FILE = (
    RESULT_DIR
    / "final_reliability_cox_survival_test_predictions.csv"
)


# =============================================================================
# LOCKED REFERENCES
# =============================================================================

VAL_CLEAN_REFERENCE = 0.7657

VAL_ROBUSTNESS_REFERENCE = 0.7444

MRI_ONLY_TEST_CINDEX = 0.6667

CLINICAL_COX_TEST_CINDEX = 0.7901

SIMPLE_MULTIMODAL_TEST_CINDEX = 0.7898

ELASTIC_NET_37C_TEST_CINDEX = 0.7498


# =============================================================================
# LOCKED DEGRADATION SETTINGS
#
# THESE MUST NOT BE CHANGED AFTER TEST EVALUATION.
# =============================================================================

SEED = 42

MRI_MASK_RATE = 0.35

MRI_NOISE_STD = 0.75

CLINICAL_MASK_RATE = 0.30

CLINICAL_NOISE_STD = 0.50


# Validation seeds are the exact seeds used in Notebook 37B.

VAL_MRI_DEGRADE_SEED = SEED + 301       # 343

VAL_CLINICAL_DEGRADE_SEED = SEED + 302  # 344


# Test seeds are predeclared now, before observing 37B test results.

TEST_MRI_DEGRADE_SEED = SEED + 401       # 443

TEST_CLINICAL_DEGRADE_SEED = SEED + 402  # 444


# =============================================================================
# MODEL ARCHITECTURE — EXACT NOTEBOOK 37B ARCHITECTURE
# =============================================================================

MRI_DIM = 32

CLINICAL_DIM = 25

MRI_GATE_HIDDEN = 16

CLINICAL_GATE_HIDDEN = 16

GATE_HIDDEN = 16

DROPOUT = 0.10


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


def deterministic_degrade(
    array,
    mask_rate,
    noise_std,
    seed
):

    rng = np.random.default_rng(
        seed
    )


    output = np.asarray(
        array,
        dtype=np.float32
    ).copy()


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


    degraded = np.where(
        mask,
        0.0,
        output + noise
    )


    return degraded.astype(
        np.float32
    )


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


def reliability_shift_checks(
    results
):

    clean_alpha_mri = float(
        results[
            "clean"
        ][
            "alpha"
        ][:, 0].mean()
    )


    clean_alpha_clinical = float(
        results[
            "clean"
        ][
            "alpha"
        ][:, 1].mean()
    )


    return {

        "mri_degraded":
            bool(
                results[
                    "mri_degraded"
                ][
                    "alpha"
                ][:, 0].mean()
                <
                clean_alpha_mri
            ),

        "clinical_degraded":
            bool(
                results[
                    "clinical_degraded"
                ][
                    "alpha"
                ][:, 1].mean()
                <
                clean_alpha_clinical
            ),

        "mri_missing":
            bool(
                results[
                    "mri_missing"
                ][
                    "alpha"
                ][:, 0].mean()
                <
                clean_alpha_mri
            ),

        "clinical_missing":
            bool(
                results[
                    "clinical_missing"
                ][
                    "alpha"
                ][:, 1].mean()
                <
                clean_alpha_clinical
            ),
    }


# =============================================================================
# HEADER
# =============================================================================

print("=" * 80)

print(
    "NOTEBOOK 37F — FINAL LOCKED RELIABILITY-COX SURVIVAL TEST"
)

print("=" * 80)

print()

print(
    "Model:"
)

print(
    "Notebook 37B — Degradation-Aware Reliability-Gated Cox"
)

print()

print(
    "NO training."
)

print(
    "NO hyperparameter tuning."
)

print(
    "NO architecture selection."
)

print(
    "NO degradation tuning."
)

print()

print(
    "Test degradation settings are frozen before evaluation."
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
# LOAD FROZEN SURVIVAL SPLITS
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


val_df = survival_df[
    survival_df[
        "split"
    ]
    ==
    "validation"
][
    [
        "subject_id",
        "os",
        "event",
    ]
].copy()


test_df = survival_df[
    survival_df[
        "split"
    ]
    ==
    "test"
][
    [
        "subject_id",
        "os",
        "event",
    ]
].copy()


print()

print("=" * 80)

print(
    "FROZEN SURVIVAL SETS"
)

print("=" * 80)


print(
    f"Validation: {len(val_df)}"
)

print(
    f"Test:       {len(test_df)}"
)


print(
    f"Validation events: "
    f"{int(val_df['event'].sum())}"
)


print(
    f"Test events:       "
    f"{int(test_df['event'].sum())}"
)


if len(
    val_df
) != 74:

    raise RuntimeError(
        "Expected 74 validation patients."
    )


if len(
    test_df
) != 75:

    raise RuntimeError(
        "Expected 75 test patients."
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


val_df = val_df.merge(
    clinical_df,
    on="subject_id",
    how="left",
    validate="one_to_one"
)


test_df = test_df.merge(
    clinical_df,
    on="subject_id",
    how="left",
    validate="one_to_one"
)


# =============================================================================
# LOAD LOCKED SIMPLE-FUSION PREPROCESSING + COX
# =============================================================================

print()

print("=" * 80)

print(
    "LOADING LOCKED NOTEBOOK 33 PREPROCESSING"
)

print("=" * 80)


bundle = joblib.load(
    SIMPLE_FUSION_FILE
)


mri_scaler = bundle[
    "mri_scaler"
]

mri_pca = bundle[
    "mri_pca"
]

clinical_preprocessor = bundle[
    "clinical_preprocessor"
]

fusion_scaler = bundle[
    "fusion_scaler"
]

cox_model = bundle[
    "cox_model"
]

NUMERIC_FEATURES = bundle[
    "clinical_numeric_features"
]

CATEGORICAL_FEATURES = bundle[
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
    "Fusion scaler: LOCKED"
)

print(
    "Joint Cox coefficients: LOCKED"
)


coefficients = (
    cox_model
    .params_
    .to_numpy(
        dtype=np.float32
    )
)


if len(
    coefficients
) != 57:

    raise RuntimeError(
        f"Expected 57 Cox coefficients, "
        f"found {len(coefficients)}"
    )


beta_mri = coefficients[
    :MRI_DIM
]


beta_clinical = coefficients[
    MRI_DIM:
]


if len(
    beta_mri
) != 32:

    raise RuntimeError(
        "MRI coefficient count mismatch."
    )


if len(
    beta_clinical
) != 25:

    raise RuntimeError(
        "Clinical coefficient count mismatch."
    )


# =============================================================================
# LOAD MRI CACHES
# =============================================================================

val_cache = np.load(
    VAL_MRI_FEATURE_FILE,
    allow_pickle=True
)


test_cache = np.load(
    TEST_MRI_FEATURE_FILE,
    allow_pickle=True
)


def verify_cache(
    cache,
    dataframe,
    name
):

    cache_subjects = (
        cache[
            "subject_id"
        ]
        .astype(str)
    )


    expected_subjects = (
        dataframe[
            "subject_id"
        ]
        .astype(str)
        .to_numpy()
    )


    cache_os = (
        cache[
            "os"
        ]
        .astype(
            np.float64
        )
    )


    expected_os = (
        dataframe[
            "os"
        ]
        .to_numpy(
            dtype=np.float64
        )
    )


    cache_event = (
        cache[
            "event"
        ]
        .astype(
            np.int64
        )
    )


    expected_event = (
        dataframe[
            "event"
        ]
        .to_numpy(
            dtype=np.int64
        )
    )


    if not np.array_equal(
        cache_subjects,
        expected_subjects
    ):

        raise RuntimeError(
            f"{name} subject mismatch."
        )


    if not np.allclose(
        cache_os,
        expected_os
    ):

        raise RuntimeError(
            f"{name} OS mismatch."
        )


    if not np.array_equal(
        cache_event,
        expected_event
    ):

        raise RuntimeError(
            f"{name} event mismatch."
        )


verify_cache(
    val_cache,
    val_df,
    "Validation"
)


verify_cache(
    test_cache,
    test_df,
    "Test"
)


print()

print(
    "Validation MRI feature verification: PASSED"
)

print(
    "Test MRI feature verification: PASSED"
)


# =============================================================================
# PREPROCESSING FUNCTION
# =============================================================================

def prepare_inputs(
    dataframe,
    cache
):

    X_mri_raw = cache[
        "features"
    ]


    X_mri_pca = mri_pca.transform(
        mri_scaler.transform(
            X_mri_raw
        )
    )


    X_clinical = (
        clinical_preprocessor.transform(
            dataframe[
                NUMERIC_FEATURES
                +
                CATEGORICAL_FEATURES
            ]
        )
    )


    X_clinical = np.asarray(
        X_clinical,
        dtype=np.float64
    )


    X_combined = np.concatenate(
        [
            X_mri_pca,
            X_clinical,
        ],
        axis=1
    )


    X_combined = fusion_scaler.transform(
        X_combined
    )


    X_combined = np.asarray(
        X_combined,
        dtype=np.float32
    )


    if X_combined.shape[1] != 57:

        raise RuntimeError(
            f"Expected 57 dimensions, "
            f"found {X_combined.shape[1]}"
        )


    X_mri = X_combined[
        :,
        :MRI_DIM
    ]


    X_clinical = X_combined[
        :,
        MRI_DIM:
    ]


    return (
        X_mri,
        X_clinical
    )


X_mri_val, X_clinical_val = (
    prepare_inputs(
        val_df,
        val_cache
    )
)


X_mri_test, X_clinical_test = (
    prepare_inputs(
        test_df,
        test_cache
    )
)


print()

print(
    "Validation MRI shape:",
    X_mri_val.shape
)

print(
    "Validation Clinical shape:",
    X_clinical_val.shape
)

print(
    "Test MRI shape:",
    X_mri_test.shape
)

print(
    "Test Clinical shape:",
    X_clinical_test.shape
)


# =============================================================================
# MODEL — EXACT 37B
# =============================================================================

class ReliabilityCoxFusion(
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
                GATE_HIDDEN
            ),

            nn.LayerNorm(
                GATE_HIDDEN
            ),

            nn.GELU(),

            nn.Dropout(
                DROPOUT
            ),

            nn.Linear(
                GATE_HIDDEN,
                2
            ),
        )


    def forward(
        self,
        mri,
        clinical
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


        fused_risk = (

            2.0
            *
            alpha[
                :,
                0
            ]
            *
            risk_mri

            +

            2.0
            *
            alpha[
                :,
                1
            ]
            *
            risk_clinical
        )


        return (
            fused_risk,
            alpha,
            risk_mri,
            risk_clinical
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


model = ReliabilityCoxFusion(
    MRI_DIM,
    CLINICAL_DIM
).to(
    DEVICE
)


# =============================================================================
# LOAD FROZEN 37B CHECKPOINT
# =============================================================================

print()

print("=" * 80)

print(
    "LOADING FROZEN NOTEBOOK 37B CHECKPOINT"
)

print("=" * 80)


checkpoint = torch.load(
    RELIABILITY_MODEL_FILE,
    map_location=DEVICE,
    weights_only=False
)


print(
    "Checkpoint keys:",
    list(
        checkpoint.keys()
    )
)


if "model_state_dict" in checkpoint:

    state_dict = checkpoint[
        "model_state_dict"
    ]


elif "state_dict" in checkpoint:

    state_dict = checkpoint[
        "state_dict"
    ]


else:

    raise RuntimeError(
        "No model state dictionary found "
        "inside 37B checkpoint."
    )


model.load_state_dict(
    state_dict,
    strict=True
)


model.eval()


print(
    "Checkpoint loaded: PASSED"
)


if "epoch" in checkpoint:

    print(
        "Locked epoch:",
        checkpoint[
            "epoch"
        ]
    )


# =============================================================================
# CONDITION CONSTRUCTION
# =============================================================================

def build_conditions(
    X_mri,
    X_clinical,
    mri_seed,
    clinical_seed
):

    X_mri_degraded = (
        deterministic_degrade(
            X_mri,
            MRI_MASK_RATE,
            MRI_NOISE_STD,
            mri_seed
        )
    )


    X_clinical_degraded = (
        deterministic_degrade(
            X_clinical,
            CLINICAL_MASK_RATE,
            CLINICAL_NOISE_STD,
            clinical_seed
        )
    )


    return {

        "clean":
            (
                X_mri,
                X_clinical
            ),

        "mri_degraded":
            (
                X_mri_degraded,
                X_clinical
            ),

        "clinical_degraded":
            (
                X_mri,
                X_clinical_degraded
            ),

        "mri_missing":
            (
                np.zeros_like(
                    X_mri
                ),
                X_clinical
            ),

        "clinical_missing":
            (
                X_mri,
                np.zeros_like(
                    X_clinical
                )
            ),
    }


# =============================================================================
# EVALUATION
# =============================================================================

def evaluate_conditions(
    conditions,
    duration,
    event
):

    results = {}


    for (
        condition_name,
        (
            mri_array,
            clinical_array
        )
    ) in conditions.items():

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


        with torch.no_grad():

            (
                risk,
                alpha,
                risk_mri,
                risk_clinical
            ) = model(
                mri_t,
                clinical_t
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
            duration,
            event,
            risk
        )


        results[
            condition_name
        ] = {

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


    return results


# =============================================================================
# VALIDATION REPRODUCTION — SAFETY CHECK BEFORE TEST
# =============================================================================

print()

print("=" * 80)

print(
    "VALIDATION REPRODUCTION CHECK"
)

print("=" * 80)


val_conditions = build_conditions(
    X_mri_val,
    X_clinical_val,
    VAL_MRI_DEGRADE_SEED,
    VAL_CLINICAL_DEGRADE_SEED
)


val_results = evaluate_conditions(
    val_conditions,
    val_df[
        "os"
    ].to_numpy(
        dtype=np.float64
    ),
    val_df[
        "event"
    ].to_numpy(
        dtype=np.int64
    )
)


val_clean = val_results[
    "clean"
][
    "cindex"
]


val_robustness = mean_robustness(
    val_results
)


val_shifts = reliability_shift_checks(
    val_results
)


print(
    f"Expected clean C-index: "
    f"{VAL_CLEAN_REFERENCE:.4f}"
)


print(
    f"Reproduced clean:        "
    f"{val_clean:.4f}"
)


print()

print(
    f"Expected robustness: "
    f"{VAL_ROBUSTNESS_REFERENCE:.4f}"
)


print(
    f"Reproduced robustness: "
    f"{val_robustness:.4f}"
)


print()

for condition_name, metrics in val_results.items():

    print(
        f"{condition_name:20s} "
        f"C={metrics['cindex']:.4f}  "
        f"αMRI={metrics['alpha'][:,0].mean():.4f}  "
        f"αClin={metrics['alpha'][:,1].mean():.4f}"
    )


print()

print(
    "Validation reliability shifts:"
)


for key, value in val_shifts.items():

    print(
        f"{key:20s}: "
        f"{value}"
    )


if abs(
    val_clean
    -
    VAL_CLEAN_REFERENCE
) > 0.002:

    raise RuntimeError(
        "37B clean validation reproduction FAILED. "
        "Do not proceed to test."
    )


if abs(
    val_robustness
    -
    VAL_ROBUSTNESS_REFERENCE
) > 0.003:

    raise RuntimeError(
        "37B robustness validation reproduction FAILED. "
        "Do not proceed to test."
    )


if not all(
    val_shifts.values()
):

    raise RuntimeError(
        "37B validation reliability shifts did not reproduce. "
        "Do not proceed to test."
    )


print()

print(
    "37B validation reproduction: PASSED"
)


# =============================================================================
# FINAL LOCKED TEST
# =============================================================================

print()

print("=" * 80)

print(
    "FINAL LOCKED 37B TEST EVALUATION"
)

print("=" * 80)


print()

print(
    "Test corruption seeds:"
)


print(
    "MRI degradation seed:",
    TEST_MRI_DEGRADE_SEED
)


print(
    "Clinical degradation seed:",
    TEST_CLINICAL_DEGRADE_SEED
)


test_conditions = build_conditions(
    X_mri_test,
    X_clinical_test,
    TEST_MRI_DEGRADE_SEED,
    TEST_CLINICAL_DEGRADE_SEED
)


test_os = test_df[
    "os"
].to_numpy(
    dtype=np.float64
)


test_event = test_df[
    "event"
].to_numpy(
    dtype=np.int64
)


test_results = evaluate_conditions(
    test_conditions,
    test_os,
    test_event
)


test_clean = test_results[
    "clean"
][
    "cindex"
]


test_robustness = mean_robustness(
    test_results
)


test_shifts = reliability_shift_checks(
    test_results
)


# =============================================================================
# PRINT TEST RESULTS
# =============================================================================

print()

print(
    f"Clean Test C-index:      "
    f"{test_clean:.4f}"
)


print(
    f"Robustness Mean C-index: "
    f"{test_robustness:.4f}"
)


print()

print(
    "CONDITION-WISE TEST RESULTS"
)


for condition_name, metrics in test_results.items():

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


# =============================================================================
# RELIABILITY SHIFTS
# =============================================================================

print()

print("=" * 80)

print(
    "TEST RELIABILITY SHIFT CHECK"
)

print("=" * 80)


for key, value in test_shifts.items():

    print(
        f"{key:20s}: "
        f"{value}"
    )


# =============================================================================
# CONDITION SUMMARY
# =============================================================================

condition_rows = []


for condition_name, metrics in test_results.items():

    condition_rows.append(
        {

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
                    ][:, 0].mean()
                ),

            "std_alpha_mri":
                float(
                    metrics[
                        "alpha"
                    ][:, 0].std()
                ),

            "mean_alpha_clinical":
                float(
                    metrics[
                        "alpha"
                    ][:, 1].mean()
                ),

            "std_alpha_clinical":
                float(
                    metrics[
                        "alpha"
                    ][:, 1].std()
                ),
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
# PATIENT-LEVEL PREDICTIONS
# =============================================================================

prediction_rows = []


subject_ids = (
    test_df[
        "subject_id"
    ]
    .astype(str)
    .to_numpy()
)


for condition_name, metrics in test_results.items():

    for index in range(
        len(
            test_df
        )
    ):

        prediction_rows.append(
            {

                "condition":
                    condition_name,

                "subject_id":
                    subject_ids[
                        index
                    ],

                "os":
                    test_os[
                        index
                    ],

                "event":
                    test_event[
                        index
                    ],

                "fused_risk":
                    metrics[
                        "risk"
                    ][
                        index
                    ],

                "mri_contribution":
                    metrics[
                        "risk_mri"
                    ][
                        index
                    ],

                "clinical_contribution":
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


prediction_df = pd.DataFrame(
    prediction_rows
)


prediction_df.to_csv(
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
                "Final_Reliability_Gated_Cox_37B",

            "validation_clean_cindex":
                val_clean,

            "test_clean_cindex":
                test_clean,

            "clean_validation_to_test_delta":
                (
                    test_clean
                    -
                    val_clean
                ),

            "validation_robustness_cindex":
                val_robustness,

            "test_robustness_cindex":
                test_robustness,

            "robustness_validation_to_test_delta":
                (
                    test_robustness
                    -
                    val_robustness
                ),

            "mri_only_test_cindex":
                MRI_ONLY_TEST_CINDEX,

            "clinical_cox_test_cindex":
                CLINICAL_COX_TEST_CINDEX,

            "simple_multimodal_test_cindex":
                SIMPLE_MULTIMODAL_TEST_CINDEX,

            "elastic_net_37c_test_cindex":
                ELASTIC_NET_37C_TEST_CINDEX,

            "delta_clean_vs_mri_only":
                (
                    test_clean
                    -
                    MRI_ONLY_TEST_CINDEX
                ),

            "delta_clean_vs_clinical_cox":
                (
                    test_clean
                    -
                    CLINICAL_COX_TEST_CINDEX
                ),

            "delta_clean_vs_simple_multimodal":
                (
                    test_clean
                    -
                    SIMPLE_MULTIMODAL_TEST_CINDEX
                ),

            "delta_clean_vs_37c":
                (
                    test_clean
                    -
                    ELASTIC_NET_37C_TEST_CINDEX
                ),

            "mri_degraded_shift_correct":
                test_shifts[
                    "mri_degraded"
                ],

            "clinical_degraded_shift_correct":
                test_shifts[
                    "clinical_degraded"
                ],

            "mri_missing_shift_correct":
                test_shifts[
                    "mri_missing"
                ],

            "clinical_missing_shift_correct":
                test_shifts[
                    "clinical_missing"
                ],

            "all_reliability_shifts_correct":
                all(
                    test_shifts.values()
                ),

            "mri_mask_rate":
                MRI_MASK_RATE,

            "mri_noise_std":
                MRI_NOISE_STD,

            "clinical_mask_rate":
                CLINICAL_MASK_RATE,

            "clinical_noise_std":
                CLINICAL_NOISE_STD,

            "test_mri_degradation_seed":
                TEST_MRI_DEGRADE_SEED,

            "test_clinical_degradation_seed":
                TEST_CLINICAL_DEGRADE_SEED,

            "post_test_tuning_allowed":
                False,
        }
    ]
)


summary_df.to_csv(
    SUMMARY_FILE,
    index=False
)


# =============================================================================
# FINAL COMPARISON
# =============================================================================

print()

print("=" * 80)

print(
    "CLEAN TEST COMPARISON — DESCRIPTIVE ONLY"
)

print("=" * 80)


print(
    f"MRI-only Cox:                  "
    f"{MRI_ONLY_TEST_CINDEX:.4f}"
)


print(
    f"Clinical-only Cox:             "
    f"{CLINICAL_COX_TEST_CINDEX:.4f}"
)


print(
    f"Simple MRI + Clinical Cox:     "
    f"{SIMPLE_MULTIMODAL_TEST_CINDEX:.4f}"
)


print(
    f"37C Elastic-Net Cox:           "
    f"{ELASTIC_NET_37C_TEST_CINDEX:.4f}"
)


print(
    f"37B Reliability-Gated Cox:     "
    f"{test_clean:.4f}"
)


print()

print(
    "IMPORTANT:"
)

print(
    "These test results are NOT used for model selection."
)


# =============================================================================
# GENERALIZATION
# =============================================================================

print()

print("=" * 80)

print(
    "37B GENERALIZATION"
)

print("=" * 80)


print(
    f"Clean validation -> test: "
    f"{val_clean:.4f} -> {test_clean:.4f} "
    f"({test_clean - val_clean:+.4f})"
)


print(
    f"Robustness validation -> test: "
    f"{val_robustness:.4f} -> {test_robustness:.4f} "
    f"({test_robustness - val_robustness:+.4f})"
)


print()

print(
    "All test reliability shifts correct:",
    all(
        test_shifts.values()
    )
)


# =============================================================================
# LOCK STATUS
# =============================================================================

print()

print("=" * 80)

print(
    "LOCK STATUS"
)

print("=" * 80)


print(
    "Notebook 37B is now TEST-EVALUATED."
)


print(
    "Notebook 37C is already TEST-EVALUATED."
)


print()

print(
    "NO survival architecture tuning,"
)

print(
    "hyperparameter changes,"
)

print(
    "degradation changes,"
)

print(
    "or model selection may now be performed"
)

print(
    "using the held-out test set."
)


print()

print("=" * 80)

print(
    "NOTEBOOK 37F COMPLETE"
)

print("=" * 80)


print()

print(
    "Saved:"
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
