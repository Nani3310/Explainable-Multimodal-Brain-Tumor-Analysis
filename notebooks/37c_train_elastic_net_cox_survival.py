from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd

from lifelines import CoxPHFitter
from lifelines.utils import concordance_index
from lifelines.exceptions import ConvergenceError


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
    / "mri_clinical_survival_elastic_net_cox_best.pkl"
)

SWEEP_FILE = (
    RESULT_DIR
    / "mri_clinical_survival_elastic_net_cox_validation_sweep.csv"
)

SUMMARY_FILE = (
    RESULT_DIR
    / "mri_clinical_survival_elastic_net_cox_validation_summary.csv"
)

PREDICTIONS_FILE = (
    RESULT_DIR
    / "mri_clinical_survival_elastic_net_cox_validation_predictions.csv"
)

COEFFICIENT_FILE = (
    RESULT_DIR
    / "mri_clinical_survival_elastic_net_cox_coefficients.csv"
)


# =============================================================================
# PREDECLARED SEARCH SPACE
#
# IMPORTANT:
# This grid is fixed before seeing the results.
#
# We are not repeatedly expanding the grid after observing validation output.
# =============================================================================

PENALIZERS = [
    0.01,
    0.05,
    0.10,
    0.50,
    1.00,
    2.00,
    5.00,
    10.00,
]

L1_RATIOS = [
    0.10,
    0.25,
    0.50,
    0.75,
    0.90,
]


# =============================================================================
# CURRENT REFERENCES
# =============================================================================

MRI_ONLY_VAL_CINDEX = 0.6919

CLINICAL_ONLY_VAL_CINDEX = 0.7477

SIMPLE_FUSION_VAL_CINDEX = 0.7649

RELIABILITY_COX_VAL_CINDEX = 0.7657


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
        normalize_name(column): column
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
        f"Could not find column.\n"
        f"Tried: {candidate_names}\n"
        f"Available: {list(dataframe.columns)}"
    )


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
            ).reshape(-1),
            event
        )
    )


# =============================================================================
# HEADER
# =============================================================================

print("=" * 80)

print(
    "NOTEBOOK 37C — ELASTIC-NET COX MULTIMODAL SURVIVAL MODEL"
)

print("=" * 80)

print()

print(
    "Goal:"
)

print(
    "Test whether sparse + L2 Cox regularization improves"
)

print(
    "the MRI + Clinical survival model."
)

print()

print(
    "Selection metric: Validation C-index"
)

print(
    "Test-set evaluation: NO"
)


# =============================================================================
# LOAD SURVIVAL SPLIT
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
# LOAD EXISTING TRAIN-FITTED PREPROCESSING
# =============================================================================

print()

print("=" * 80)

print(
    "LOADING LOCKED PREPROCESSING"
)

print("=" * 80)


bundle = joblib.load(
    SIMPLE_FUSION_BUNDLE_FILE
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

ridge_cox_model = bundle[
    "cox_model"
]

NUMERIC_FEATURES = bundle[
    "clinical_numeric_features"
]

CATEGORICAL_FEATURES = bundle[
    "clinical_categorical_features"
]

FEATURE_COLUMNS = bundle[
    "feature_columns"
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


print()

print(
    "Original Cox penalizer:",
    bundle[
        "best_penalizer"
    ]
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
        "Unexpected train size."
    )


if len(val_df) != 74:

    raise RuntimeError(
        "Unexpected validation size."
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
        "Train MRI subject mismatch."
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

train_os = (
    train_df[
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


val_os = (
    val_df[
        "os"
    ]
    .to_numpy(
        dtype=np.float64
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


# =============================================================================
# MRI PREPROCESSING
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
# CLINICAL PREPROCESSING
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
# SAME FUSION SCALING AS NOTEBOOK 33 / 37B
# =============================================================================

X_train = np.concatenate(
    [
        X_mri_train_pca,
        X_clinical_train,
    ],
    axis=1
)


X_val = np.concatenate(
    [
        X_mri_val_pca,
        X_clinical_val,
    ],
    axis=1
)


X_train = fusion_scaler.transform(
    X_train
)


X_val = fusion_scaler.transform(
    X_val
)


X_train = np.asarray(
    X_train,
    dtype=np.float64
)


X_val = np.asarray(
    X_val,
    dtype=np.float64
)


if X_train.shape[1] != 57:

    raise RuntimeError(
        f"Expected 57 features, found "
        f"{X_train.shape[1]}"
    )


if len(FEATURE_COLUMNS) != 57:

    raise RuntimeError(
        f"Expected 57 feature names, found "
        f"{len(FEATURE_COLUMNS)}"
    )


print()

print(
    "Train fused shape:",
    X_train.shape
)


print(
    "Validation fused shape:",
    X_val.shape
)


# =============================================================================
# DATAFRAMES FOR LIFELINES
# =============================================================================

train_model_df = pd.DataFrame(
    X_train,
    columns=FEATURE_COLUMNS
)


train_model_df[
    "os"
] = train_os


train_model_df[
    "event"
] = train_event


val_feature_df = pd.DataFrame(
    X_val,
    columns=FEATURE_COLUMNS
)


# =============================================================================
# VERIFY EXISTING RIDGE COX
# =============================================================================

print()

print("=" * 80)

print(
    "VERIFYING EXISTING SIMPLE COX BASELINE"
)

print("=" * 80)


ridge_val_risk = (
    ridge_cox_model
    .predict_log_partial_hazard(
        val_feature_df
    )
    .to_numpy()
    .reshape(-1)
)


ridge_val_cindex = calculate_cindex(
    val_os,
    val_event,
    ridge_val_risk
)


print(
    f"Existing simple Cox validation C-index: "
    f"{ridge_val_cindex:.4f}"
)


if abs(
    ridge_val_cindex
    -
    SIMPLE_FUSION_VAL_CINDEX
) > 0.001:

    raise RuntimeError(
        "Could not reproduce simple Cox baseline."
    )


print(
    "Baseline reproduction: PASSED"
)


# =============================================================================
# ELASTIC-NET GRID
# =============================================================================

print()

print("=" * 80)

print(
    "ELASTIC-NET COX VALIDATION SWEEP"
)

print("=" * 80)


print()

print(
    f"Candidates: "
    f"{len(PENALIZERS) * len(L1_RATIOS)}"
)


sweep_rows = []


best_model = None

best_penalizer = None

best_l1_ratio = None

best_val_cindex = -np.inf

best_train_cindex = np.nan

best_nonzero = None


for l1_ratio in L1_RATIOS:

    for penalizer in PENALIZERS:

        print()

        print(
            f"Penalizer={penalizer:<5} "
            f"L1 ratio={l1_ratio:.2f}"
        )


        try:

            with warnings.catch_warnings():

                warnings.simplefilter(
                    "ignore"
                )


                model = CoxPHFitter(
                    penalizer=penalizer,
                    l1_ratio=l1_ratio
                )


                model.fit(
                    train_model_df,
                    duration_col="os",
                    event_col="event",
                    show_progress=False
                )


            train_risk = (
                model
                .predict_log_partial_hazard(
                    train_model_df[
                        FEATURE_COLUMNS
                    ]
                )
                .to_numpy()
                .reshape(-1)
            )


            val_risk = (
                model
                .predict_log_partial_hazard(
                    val_feature_df
                )
                .to_numpy()
                .reshape(-1)
            )


            train_cindex = calculate_cindex(
                train_os,
                train_event,
                train_risk
            )


            val_cindex = calculate_cindex(
                val_os,
                val_event,
                val_risk
            )


            coefficients = (
                model
                .params_
                .to_numpy()
            )


            nonzero = int(
                np.sum(
                    np.abs(
                        coefficients
                    )
                    >
                    1e-6
                )
            )


            max_abs_coef = float(
                np.max(
                    np.abs(
                        coefficients
                    )
                )
            )


            status = "success"


            print(
                f"Train C-index = "
                f"{train_cindex:.4f}"
            )


            print(
                f"Val C-index   = "
                f"{val_cindex:.4f}"
            )


            print(
                f"Non-zero coefficients = "
                f"{nonzero}/57"
            )


            # ================================================================
            # SELECTION
            #
            # Primary:
            #   validation C-index
            #
            # Exact tie:
            #   prefer sparser model
            #
            # Remaining tie:
            #   prefer larger penalizer
            # ================================================================

            improved = False


            if (
                val_cindex
                >
                best_val_cindex
                +
                1e-8
            ):

                improved = True


            elif (
                abs(
                    val_cindex
                    -
                    best_val_cindex
                )
                <=
                1e-8
            ):

                if (
                    best_nonzero is None
                    or
                    nonzero
                    <
                    best_nonzero
                ):

                    improved = True


                elif (
                    nonzero
                    ==
                    best_nonzero
                    and
                    (
                        best_penalizer is None
                        or
                        penalizer
                        >
                        best_penalizer
                    )
                ):

                    improved = True


            if improved:

                best_model = model

                best_penalizer = penalizer

                best_l1_ratio = l1_ratio

                best_val_cindex = val_cindex

                best_train_cindex = train_cindex

                best_nonzero = nonzero


                print(
                    "*** NEW BEST ELASTIC-NET COX ***"
                )


        except Exception as error:

            train_cindex = np.nan

            val_cindex = np.nan

            nonzero = np.nan

            max_abs_coef = np.nan

            status = (
                f"failed: "
                f"{type(error).__name__}: "
                f"{str(error)}"
            )


            print(
                status
            )


        sweep_rows.append(
            {

                "penalizer":
                    penalizer,

                "l1_ratio":
                    l1_ratio,

                "train_cindex":
                    train_cindex,

                "validation_cindex":
                    val_cindex,

                "nonzero_coefficients":
                    nonzero,

                "max_abs_coefficient":
                    max_abs_coef,

                "status":
                    status,
            }
        )


# =============================================================================
# SAVE SWEEP
# =============================================================================

sweep_df = pd.DataFrame(
    sweep_rows
)


sweep_df.to_csv(
    SWEEP_FILE,
    index=False
)


# =============================================================================
# SAFETY
# =============================================================================

if best_model is None:

    raise RuntimeError(
        "All Elastic-Net Cox candidates failed."
    )


# =============================================================================
# BEST MODEL
# =============================================================================

print()

print("=" * 80)

print(
    "BEST ELASTIC-NET COX MODEL"
)

print("=" * 80)


print(
    f"Best penalizer: "
    f"{best_penalizer}"
)


print(
    f"Best L1 ratio: "
    f"{best_l1_ratio}"
)


print(
    f"Train C-index: "
    f"{best_train_cindex:.4f}"
)


print(
    f"Validation C-index: "
    f"{best_val_cindex:.4f}"
)


print(
    f"Non-zero coefficients: "
    f"{best_nonzero}/57"
)


print(
    f"Train -> Val gap: "
    f"{best_train_cindex - best_val_cindex:+.4f}"
)


# =============================================================================
# FINAL VALIDATION PREDICTIONS
# =============================================================================

best_val_risk = (
    best_model
    .predict_log_partial_hazard(
        val_feature_df
    )
    .to_numpy()
    .reshape(-1)
)


prediction_df = pd.DataFrame(
    {

        "subject_id":
            expected_val_subjects,

        "os":
            val_os,

        "event":
            val_event,

        "log_risk":
            best_val_risk,

        "risk_rank":
            pd.Series(
                best_val_risk
            ).rank(
                ascending=False,
                method="average"
            ).to_numpy(),
    }
)


prediction_df.to_csv(
    PREDICTIONS_FILE,
    index=False
)


# =============================================================================
# COEFFICIENTS
# =============================================================================

coefficient_df = pd.DataFrame(
    {

        "feature":
            best_model
            .params_
            .index,

        "coefficient":
            best_model
            .params_
            .to_numpy(),
    }
)


coefficient_df[
    "abs_coefficient"
] = np.abs(
    coefficient_df[
        "coefficient"
    ]
)


coefficient_df[
    "nonzero"
] = (
    coefficient_df[
        "abs_coefficient"
    ]
    >
    1e-6
)


coefficient_df = (
    coefficient_df
    .sort_values(
        "abs_coefficient",
        ascending=False
    )
    .reset_index(
        drop=True
    )
)


coefficient_df.to_csv(
    COEFFICIENT_FILE,
    index=False
)


# =============================================================================
# SAVE MODEL BUNDLE
# =============================================================================

best_bundle = {

    "model_name":
        "elastic_net_cox_survival",

    "cox_model":
        best_model,

    "best_penalizer":
        best_penalizer,

    "best_l1_ratio":
        best_l1_ratio,

    "train_cindex":
        best_train_cindex,

    "validation_cindex":
        best_val_cindex,

    "nonzero_coefficients":
        best_nonzero,

    "feature_columns":
        FEATURE_COLUMNS,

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

    "test_used":
        False,
}


joblib.dump(
    best_bundle,
    BEST_MODEL_FILE
)


# =============================================================================
# SUMMARY
# =============================================================================

summary_df = pd.DataFrame(
    [
        {

            "model":
                "Elastic_Net_Cox",

            "best_penalizer":
                best_penalizer,

            "best_l1_ratio":
                best_l1_ratio,

            "train_cindex":
                best_train_cindex,

            "validation_cindex":
                best_val_cindex,

            "train_validation_gap":
                (
                    best_train_cindex
                    -
                    best_val_cindex
                ),

            "nonzero_coefficients":
                best_nonzero,

            "total_coefficients":
                57,

            "simple_cox_validation_cindex":
                SIMPLE_FUSION_VAL_CINDEX,

            "reliability_cox_validation_cindex":
                RELIABILITY_COX_VAL_CINDEX,

            "improvement_vs_simple_cox":
                (
                    best_val_cindex
                    -
                    SIMPLE_FUSION_VAL_CINDEX
                ),

            "improvement_vs_reliability_cox":
                (
                    best_val_cindex
                    -
                    RELIABILITY_COX_VAL_CINDEX
                ),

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
# FINAL COMPARISON
# =============================================================================

print()

print("=" * 80)

print(
    "SURVIVAL MODEL COMPARISON"
)

print("=" * 80)


print(
    f"MRI-only:                  "
    f"{MRI_ONLY_VAL_CINDEX:.4f}"
)


print(
    f"Clinical-only:             "
    f"{CLINICAL_ONLY_VAL_CINDEX:.4f}"
)


print(
    f"Simple multimodal Cox:     "
    f"{SIMPLE_FUSION_VAL_CINDEX:.4f}"
)


print(
    f"Reliability-gated Cox:     "
    f"{RELIABILITY_COX_VAL_CINDEX:.4f}"
)


print(
    f"Elastic-Net Cox:           "
    f"{best_val_cindex:.4f}"
)


print()

print(
    "Elastic-Net change vs Reliability-Cox:"
)


print(
    f"{best_val_cindex - RELIABILITY_COX_VAL_CINDEX:+.4f}"
)


# =============================================================================
# INTERPRETATION FLAG
# =============================================================================

print()

if (
    best_val_cindex
    >
    RELIABILITY_COX_VAL_CINDEX
):

    print(
        "RESULT: Elastic-Net Cox improves "
        "clean validation discrimination."
    )

else:

    print(
        "RESULT: Elastic-Net Cox does NOT "
        "beat the current 0.7657 model."
    )


print()

print(
    "HELD-OUT SURVIVAL TEST SET HAS NOT BEEN USED."
)


print()

print("=" * 80)

print(
    "NOTEBOOK 37C COMPLETE"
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
    SWEEP_FILE
)

print(
    SUMMARY_FILE
)

print(
    PREDICTIONS_FILE
)

print(
    COEFFICIENT_FILE
)
