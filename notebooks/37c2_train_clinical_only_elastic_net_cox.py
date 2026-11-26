from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd

from lifelines import CoxPHFitter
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

BASE_BUNDLE_FILE = (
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
    / "clinical_survival_elastic_net_cox_best.pkl"
)

SWEEP_FILE = (
    RESULT_DIR
    / "clinical_survival_elastic_net_cox_validation_sweep.csv"
)

SUMMARY_FILE = (
    RESULT_DIR
    / "clinical_survival_elastic_net_cox_validation_summary.csv"
)

COEFFICIENT_FILE = (
    RESULT_DIR
    / "clinical_survival_elastic_net_cox_coefficients.csv"
)

PREDICTIONS_FILE = (
    RESULT_DIR
    / "clinical_survival_elastic_net_cox_validation_predictions.csv"
)


# =============================================================================
# SAME PREDECLARED GRID AS NOTEBOOK 37C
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
# REFERENCE RESULTS
# =============================================================================

ORIGINAL_CLINICAL_COX = 0.7477

SIMPLE_MULTIMODAL_COX = 0.7649

RELIABILITY_COX = 0.7657

MULTIMODAL_ELASTIC_NET = 0.7817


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
        f"Could not find column from {candidates}\n"
        f"Available: {list(dataframe.columns)}"
    )


def calculate_cindex(
    duration,
    event,
    log_risk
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
    "NOTEBOOK 37C2 — CLINICAL-ONLY ELASTIC-NET COX SURVIVAL"
)

print("=" * 80)

print()

print(
    "Purpose:"
)

print(
    "Determine whether Notebook 37C's 0.7817 result"
)

print(
    "was driven entirely by clinical predictors."
)

print()

print(
    "MRI predictors used: NO"
)

print(
    "Test set used: NO"
)


# =============================================================================
# LOAD SURVIVAL INDEX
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
# SPLIT CHECK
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
# LOAD LOCKED PREPROCESSING
# =============================================================================

bundle = joblib.load(
    BASE_BUNDLE_FILE
)


clinical_preprocessor = bundle[
    "clinical_preprocessor"
]

fusion_scaler = bundle[
    "fusion_scaler"
]

NUMERIC_FEATURES = bundle[
    "clinical_numeric_features"
]

CATEGORICAL_FEATURES = bundle[
    "clinical_categorical_features"
]

clinical_feature_names = bundle[
    "clinical_feature_names"
]


MRI_DIM = int(
    bundle[
        "mri_feature_dim"
    ]
)


CLINICAL_DIM = int(
    bundle[
        "clinical_feature_dim"
    ]
)


print()

print("=" * 80)

print(
    "LOCKED PREPROCESSING"
)

print("=" * 80)


print(
    f"MRI feature dimension: "
    f"{MRI_DIM}"
)

print(
    f"Clinical feature dimension: "
    f"{CLINICAL_DIM}"
)


if MRI_DIM != 32:

    raise RuntimeError(
        "Expected MRI dimension 32."
    )


if CLINICAL_DIM != 25:

    raise RuntimeError(
        "Expected clinical dimension 25."
    )


if len(
    clinical_feature_names
) != 25:

    raise RuntimeError(
        "Expected 25 clinical feature names."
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
        "Unexpected train count."
    )


if len(val_df) != 74:

    raise RuntimeError(
        "Unexpected validation count."
    )


# =============================================================================
# CLINICAL PREPROCESSING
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
# APPLY EXACT CLINICAL PORTION OF FUSION SCALER
#
# The fusion StandardScaler was trained on:
#
#   [MRI32 | Clinical25]
#
# StandardScaler acts independently feature-by-feature.
#
# Therefore we insert zero MRI placeholders, transform all 57 features,
# and retain only the clinical 25 columns.
# =============================================================================

dummy_train_mri = np.zeros(
    (
        len(train_df),
        MRI_DIM
    ),
    dtype=np.float64
)


dummy_val_mri = np.zeros(
    (
        len(val_df),
        MRI_DIM
    ),
    dtype=np.float64
)


train_combined = np.concatenate(
    [
        dummy_train_mri,
        X_clinical_train_raw,
    ],
    axis=1
)


val_combined = np.concatenate(
    [
        dummy_val_mri,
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


X_train = train_scaled[
    :,
    MRI_DIM:
]


X_val = val_scaled[
    :,
    MRI_DIM:
]


print()

print("=" * 80)

print(
    "CLINICAL-ONLY MODEL INPUTS"
)

print("=" * 80)


print(
    "Train shape:",
    X_train.shape
)


print(
    "Validation shape:",
    X_val.shape
)


if X_train.shape != (
    345,
    25
):

    raise RuntimeError(
        f"Unexpected train shape: "
        f"{X_train.shape}"
    )


if X_val.shape != (
    74,
    25
):

    raise RuntimeError(
        f"Unexpected validation shape: "
        f"{X_val.shape}"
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
# MODEL DATAFRAMES
# =============================================================================

feature_columns = [

    f"C_{index:02d}"

    for index in range(
        CLINICAL_DIM
    )
]


train_model_df = pd.DataFrame(
    X_train,
    columns=feature_columns
)


train_model_df[
    "os"
] = train_os


train_model_df[
    "event"
] = train_event


val_feature_df = pd.DataFrame(
    X_val,
    columns=feature_columns
)


# =============================================================================
# ELASTIC-NET SWEEP
# =============================================================================

print()

print("=" * 80)

print(
    "CLINICAL-ONLY ELASTIC-NET COX SWEEP"
)

print("=" * 80)


print(
    f"Candidates: "
    f"{len(PENALIZERS) * len(L1_RATIOS)}"
)


sweep_rows = []


best_model = None

best_penalizer = None

best_l1_ratio = None

best_train_cindex = np.nan

best_val_cindex = -np.inf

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
                        feature_columns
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
                f"{nonzero}/25"
            )


            status = "success"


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

                best_train_cindex = train_cindex

                best_val_cindex = val_cindex

                best_nonzero = nonzero


                print(
                    "*** NEW BEST CLINICAL ELASTIC-NET ***"
                )


        except Exception as error:

            train_cindex = np.nan

            val_cindex = np.nan

            nonzero = np.nan

            status = (
                f"failed: "
                f"{type(error).__name__}: "
                f"{error}"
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

                "status":
                    status,
            }
        )


# =============================================================================
# SAVE SWEEP
# =============================================================================

pd.DataFrame(
    sweep_rows
).to_csv(
    SWEEP_FILE,
    index=False
)


if best_model is None:

    raise RuntimeError(
        "All models failed."
    )


# =============================================================================
# BEST RESULT
# =============================================================================

print()

print("=" * 80)

print(
    "BEST CLINICAL-ONLY ELASTIC-NET COX"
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
    f"{best_nonzero}/25"
)


print(
    f"Train -> Validation gap: "
    f"{best_train_cindex - best_val_cindex:+.4f}"
)


# =============================================================================
# COEFFICIENTS WITH REAL CLINICAL NAMES
# =============================================================================

coef_df = pd.DataFrame(
    {

        "feature_index":
            feature_columns,

        "clinical_feature":
            clinical_feature_names,

        "coefficient":
            best_model
            .params_
            .to_numpy(),
    }
)


coef_df[
    "abs_coefficient"
] = np.abs(
    coef_df[
        "coefficient"
    ]
)


coef_df[
    "nonzero"
] = (
    coef_df[
        "abs_coefficient"
    ]
    >
    1e-6
)


coef_df = (
    coef_df
    .sort_values(
        "abs_coefficient",
        ascending=False
    )
    .reset_index(
        drop=True
    )
)


coef_df.to_csv(
    COEFFICIENT_FILE,
    index=False
)


print()

print(
    "Active clinical features:"
)


print(
    coef_df[
        coef_df[
            "nonzero"
        ]
    ][
        [
            "clinical_feature",
            "coefficient",
        ]
    ].to_string(
        index=False
    )
)


# =============================================================================
# VALIDATION PREDICTIONS
# =============================================================================

best_val_risk = (
    best_model
    .predict_log_partial_hazard(
        val_feature_df
    )
    .to_numpy()
    .reshape(-1)
)


pd.DataFrame(
    {

        "subject_id":
            val_df[
                "subject_id"
            ].to_numpy(),

        "os":
            val_os,

        "event":
            val_event,

        "log_risk":
            best_val_risk,
    }
).to_csv(
    PREDICTIONS_FILE,
    index=False
)


# =============================================================================
# SAVE MODEL
# =============================================================================

joblib.dump(
    {

        "model_name":
            "clinical_only_elastic_net_cox",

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

        "clinical_feature_names":
            clinical_feature_names,

        "feature_columns":
            feature_columns,

        "clinical_preprocessor":
            clinical_preprocessor,

        "fusion_scaler":
            fusion_scaler,

        "clinical_numeric_features":
            NUMERIC_FEATURES,

        "clinical_categorical_features":
            CATEGORICAL_FEATURES,

        "mri_dim_for_scaler":
            MRI_DIM,

        "test_used":
            False,
    },

    BEST_MODEL_FILE
)


# =============================================================================
# SUMMARY
# =============================================================================

comparison_to_multimodal_en = (
    best_val_cindex
    -
    MULTIMODAL_ELASTIC_NET
)


pd.DataFrame(
    [
        {

            "model":
                "Clinical_Only_Elastic_Net_Cox",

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

            "original_clinical_cox":
                ORIGINAL_CLINICAL_COX,

            "simple_multimodal_cox":
                SIMPLE_MULTIMODAL_COX,

            "reliability_cox":
                RELIABILITY_COX,

            "multimodal_elastic_net":
                MULTIMODAL_ELASTIC_NET,

            "difference_vs_multimodal_en":
                comparison_to_multimodal_en,

            "test_used":
                False,
        }
    ]
).to_csv(
    SUMMARY_FILE,
    index=False
)


# =============================================================================
# FINAL COMPARISON
# =============================================================================

print()

print("=" * 80)

print(
    "SURVIVAL VALIDATION COMPARISON"
)

print("=" * 80)


print(
    f"Original Clinical Cox:       "
    f"{ORIGINAL_CLINICAL_COX:.4f}"
)


print(
    f"Simple MRI + Clinical Cox:   "
    f"{SIMPLE_MULTIMODAL_COX:.4f}"
)


print(
    f"Reliability-gated Cox:       "
    f"{RELIABILITY_COX:.4f}"
)


print(
    f"Multimodal Elastic-Net Cox:  "
    f"{MULTIMODAL_ELASTIC_NET:.4f}"
)


print(
    f"Clinical-only Elastic-Net:   "
    f"{best_val_cindex:.4f}"
)


print()

print(
    "Clinical-only minus multimodal Elastic-Net:"
)


print(
    f"{comparison_to_multimodal_en:+.4f}"
)


print()

if abs(
    comparison_to_multimodal_en
) < 0.002:

    print(
        "INTERPRETATION:"
    )

    print(
        "The 0.7817 Elastic-Net result is essentially"
    )

    print(
        "explained by the clinical modality alone."
    )


elif comparison_to_multimodal_en > 0:

    print(
        "INTERPRETATION:"
    )

    print(
        "Clinical-only Elastic-Net performs better."
    )

    print(
        "MRI does not improve this sparse survival model."
    )


else:

    print(
        "INTERPRETATION:"
    )

    print(
        "Multimodal Elastic-Net remains better,"
    )

    print(
        "despite strong clinical dominance."
    )


print()

print(
    "HELD-OUT SURVIVAL TEST SET HAS NOT BEEN USED."
)


print()

print("=" * 80)

print(
    "NOTEBOOK 37C2 COMPLETE"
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
    COEFFICIENT_FILE
)

print(
    PREDICTIONS_FILE
)
