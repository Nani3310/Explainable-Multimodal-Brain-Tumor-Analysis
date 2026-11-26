from pathlib import Path

import joblib
import numpy as np
import pandas as pd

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

TEST_MRI_FEATURE_FILE = (
    PROJECT_ROOT
    / "results"
    / "mri_survival_test_swin_roi_features.npz"
)

LOCKED_MODEL_FILE = (
    PROJECT_ROOT
    / "models"
    / "mri_clinical_survival_simple_fusion_best.pkl"
)

RESULT_DIR = (
    PROJECT_ROOT
    / "results"
)

RESULT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# =============================================================================
# OUTPUT FILES
# =============================================================================

TEST_RESULTS_FILE = (
    RESULT_DIR
    / "mri_clinical_survival_test_results.csv"
)

TEST_PREDICTIONS_FILE = (
    RESULT_DIR
    / "mri_clinical_survival_test_predictions.csv"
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
    candidate_names,
):

    normalized_map = {

        normalize_name(column):
            column

        for column in dataframe.columns
    }


    for candidate in candidate_names:

        normalized_candidate = normalize_name(
            candidate
        )


        if normalized_candidate in normalized_map:

            return normalized_map[
                normalized_candidate
            ]


    raise RuntimeError(

        "Could not find required column.\n"

        f"Tried: {candidate_names}\n\n"

        f"Available columns:\n"
        f"{list(dataframe.columns)}"
    )


# =============================================================================
# HEADER
# =============================================================================

print(
    "=" * 80
)

print(
    "NOTEBOOK 33B — FINAL SIMPLE MRI + CLINICAL SURVIVAL TEST EVALUATION"
)

print(
    "=" * 80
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

print(
    "=" * 80
)

print(
    "SURVIVAL SPLITS"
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


print()

print(
    "Test events:",
    int(
        test_df[
            "event"
        ].sum()
    )
)


print(
    "Test censored:",
    int(
        len(test_df)
        -
        test_df[
            "event"
        ].sum()
    )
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
# LOAD LOCKED NOTEBOOK-33 MODEL
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "LOADING LOCKED MULTIMODAL SURVIVAL MODEL"
)

print(
    "=" * 80
)


bundle = joblib.load(
    LOCKED_MODEL_FILE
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

feature_columns = bundle[
    "feature_columns"
]

NUMERIC_FEATURES = bundle[
    "clinical_numeric_features"
]

CATEGORICAL_FEATURES = bundle[
    "clinical_categorical_features"
]


print(
    "Model:",
    bundle[
        "model_name"
    ]
)


print(
    "Best penalizer:",
    bundle[
        "best_penalizer"
    ]
)


print(
    "Training C-index:",
    f"{bundle['train_cindex']:.4f}"
)


print(
    "Validation C-index:",
    f"{bundle['validation_cindex']:.4f}"
)


print()

print(
    "MRI feature dimension:",
    bundle[
        "mri_feature_dim"
    ]
)


print(
    "Clinical feature dimension:",
    bundle[
        "clinical_feature_dim"
    ]
)


print(
    "Fused feature dimension:",
    bundle[
        "fused_feature_dim"
    ]
)


print()

print(
    "Test used for model selection:",
    bundle[
        "test_used_for_selection"
    ]
)


# =============================================================================
# LOAD MASTER CLINICAL DATA
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "LOADING TEST CLINICAL DATA"
)

print(
    "=" * 80
)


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

        if pd.notna(
            value
        )

        else np.nan
    )


# =============================================================================
# MERGE TEST CLINICAL DATA
# =============================================================================

test_df = test_df.merge(

    clinical_df,

    on="subject_id",

    how="left",

    validate="one_to_one",
)


if len(
    test_df
) != 75:

    raise RuntimeError(
        f"Expected 75 test patients, "
        f"found {len(test_df)}"
    )


print(
    f"Test multimodal rows: {len(test_df)}"
)


print()

print(
    "Clinical survival predictors:"
)

print(
    NUMERIC_FEATURES
    +
    CATEGORICAL_FEATURES
)


print()

print(
    "Grade used as survival predictor: YES"
)

print(
    "OS/event used as predictors: NO"
)


# =============================================================================
# LOAD TEST MRI FEATURE CACHE
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "LOADING TEST MRI FEATURES"
)

print(
    "=" * 80
)


cache = np.load(

    TEST_MRI_FEATURE_FILE,

    allow_pickle=True
)


X_mri_test_raw = cache[
    "features"
]


test_subjects = (
    cache[
        "subject_id"
    ]
    .astype(str)
)


test_os_cache = cache[
    "os"
].astype(
    np.float64
)


test_event_cache = cache[
    "event"
].astype(
    np.int64
)


print(
    "Test MRI raw feature shape:",
    X_mri_test_raw.shape
)


if X_mri_test_raw.shape != (
    75,
    672
):

    raise RuntimeError(
        f"Unexpected test MRI shape: "
        f"{X_mri_test_raw.shape}"
    )


# =============================================================================
# VERIFY TEST CACHE
# =============================================================================

expected_subjects = (
    test_df[
        "subject_id"
    ]
    .astype(str)
    .to_numpy()
)


expected_os = (
    test_df[
        "os"
    ]
    .to_numpy(
        dtype=np.float64
    )
)


expected_event = (
    test_df[
        "event"
    ]
    .to_numpy(
        dtype=np.int64
    )
)


if not np.array_equal(

    test_subjects,

    expected_subjects
):

    raise RuntimeError(
        "Test MRI cache subject order mismatch."
    )


if not np.allclose(

    test_os_cache,

    expected_os
):

    raise RuntimeError(
        "Test OS mismatch."
    )


if not np.array_equal(

    test_event_cache,

    expected_event
):

    raise RuntimeError(
        "Test event mismatch."
    )


if not np.isfinite(
    X_mri_test_raw
).all():

    raise RuntimeError(
        "NaN/Inf found in test MRI features."
    )


print()

print(
    "Test MRI subject/outcome verification: PASSED"
)


# =============================================================================
# APPLY LOCKED TRAIN-FITTED MRI REPRESENTATION
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "APPLYING LOCKED MRI PREPROCESSING"
)

print(
    "=" * 80
)


X_mri_test = mri_pca.transform(

    mri_scaler.transform(
        X_mri_test_raw
    )
)


print(
    "Raw MRI dimension:",
    X_mri_test_raw.shape[
        1
    ]
)


print(
    "MRI PCA dimension:",
    X_mri_test.shape[
        1
    ]
)


print(
    "MRI scaler fitted on TRAIN only: YES"
)

print(
    "MRI PCA fitted on TRAIN only: YES"
)


# =============================================================================
# APPLY LOCKED TRAIN-FITTED CLINICAL PREPROCESSING
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "APPLYING LOCKED CLINICAL PREPROCESSING"
)

print(
    "=" * 80
)


X_clinical_test = (
    clinical_preprocessor.transform(

        test_df[
            NUMERIC_FEATURES
            +
            CATEGORICAL_FEATURES
        ]
    )
)


X_clinical_test = np.asarray(
    X_clinical_test,
    dtype=np.float64
)


print(
    "Clinical feature dimension:",
    X_clinical_test.shape[
        1
    ]
)


print(
    "Clinical preprocessor fitted on TRAIN only: YES"
)


# =============================================================================
# FUSE MRI + CLINICAL
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "LOCKED SIMPLE MULTIMODAL FUSION"
)

print(
    "=" * 80
)


X_test_fused = np.concatenate(

    [
        X_mri_test,
        X_clinical_test,
    ],

    axis=1
)


print(
    "MRI dimension:",
    X_mri_test.shape[
        1
    ]
)


print(
    "Clinical dimension:",
    X_clinical_test.shape[
        1
    ]
)


print(
    "Fused dimension:",
    X_test_fused.shape[
        1
    ]
)


if (
    X_test_fused.shape[
        1
    ]
    !=
    bundle[
        "fused_feature_dim"
    ]
):

    raise RuntimeError(
        "Fused test feature dimension mismatch."
    )


# =============================================================================
# APPLY TRAIN-FITTED FUSION SCALER
# =============================================================================

X_test_fused_scaled = (
    fusion_scaler.transform(
        X_test_fused
    )
)


print()

print(
    "Fusion scaler fitted on TRAIN only: YES"
)


# =============================================================================
# BUILD TEST COX DATAFRAME
# =============================================================================

test_cox_df = pd.DataFrame(

    X_test_fused_scaled,

    columns=feature_columns
)


# =============================================================================
# FINAL TEST PREDICTION
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "RUNNING ONE-TIME HELD-OUT TEST EVALUATION"
)

print(
    "=" * 80
)


test_log_risk = (

    cox_model
    .predict_log_partial_hazard(
        test_cox_df
    )
    .to_numpy()
    .reshape(
        -1
    )
)


test_partial_hazard = (

    cox_model
    .predict_partial_hazard(
        test_cox_df
    )
    .to_numpy()
    .reshape(
        -1
    )
)


# =============================================================================
# C-INDEX
#
# Higher Cox risk means shorter survival.
#
# lifelines concordance_index expects higher predicted score to correspond
# to longer survival, therefore use -risk.
# =============================================================================

test_cindex = concordance_index(

    expected_os,

    -test_log_risk,

    expected_event
)


print()

print(
    f"FINAL TEST C-INDEX: "
    f"{test_cindex:.4f}"
)


# =============================================================================
# RISK SUMMARY
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "TEST RISK SCORE SUMMARY"
)

print(
    "=" * 80
)


print(
    f"Mean log-risk:   "
    f"{np.mean(test_log_risk):.4f}"
)


print(
    f"Median log-risk: "
    f"{np.median(test_log_risk):.4f}"
)


print(
    f"Min log-risk:    "
    f"{np.min(test_log_risk):.4f}"
)


print(
    f"Max log-risk:    "
    f"{np.max(test_log_risk):.4f}"
)


print()

print(
    f"Mean partial hazard:   "
    f"{np.mean(test_partial_hazard):.4f}"
)


print(
    f"Median partial hazard: "
    f"{np.median(test_partial_hazard):.4f}"
)


# =============================================================================
# SAVE PATIENT-LEVEL PREDICTIONS
# =============================================================================

predictions_df = pd.DataFrame(
    {

        "subject_id":
            expected_subjects,

        "os":
            expected_os,

        "event":
            expected_event,

        "log_risk_score":
            test_log_risk,

        "partial_hazard":
            test_partial_hazard,
    }
)


predictions_df[
    "risk_rank"
] = predictions_df[
    "log_risk_score"
].rank(
    ascending=False,
    method="average"
)


# =============================================================================
# DESCRIPTIVE MEDIAN RISK GROUP
#
# Not used for fitting or selection.
# =============================================================================

median_test_risk = np.median(
    test_log_risk
)


predictions_df[
    "risk_group_median_split"
] = np.where(

    predictions_df[
        "log_risk_score"
    ]
    >=
    median_test_risk,

    "High",

    "Low"
)


predictions_df.to_csv(

    TEST_PREDICTIONS_FILE,

    index=False
)


# =============================================================================
# SAVE TEST SUMMARY
# =============================================================================

results_df = pd.DataFrame(
    [
        {

            "model":
                bundle[
                    "model_name"
                ],

            "test_n":
                len(
                    test_df
                ),

            "test_events":
                int(
                    expected_event.sum()
                ),

            "test_censored":
                int(
                    len(
                        expected_event
                    )
                    -
                    expected_event.sum()
                ),

            "best_penalizer":
                bundle[
                    "best_penalizer"
                ],

            "train_cindex":
                bundle[
                    "train_cindex"
                ],

            "validation_cindex":
                bundle[
                    "validation_cindex"
                ],

            "test_cindex":
                test_cindex,

            "mri_feature_dim":
                bundle[
                    "mri_feature_dim"
                ],

            "clinical_feature_dim":
                bundle[
                    "clinical_feature_dim"
                ],

            "fused_feature_dim":
                bundle[
                    "fused_feature_dim"
                ],

            "grade_used_as_survival_predictor":
                True,

            "ground_truth_segmentation_used":
                False,

            "test_used_for_training":
                False,

            "test_used_for_model_selection":
                False,
        }
    ]
)


results_df.to_csv(

    TEST_RESULTS_FILE,

    index=False
)


# =============================================================================
# COMPARISON
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "TRAIN / VALIDATION / TEST COMPARISON"
)

print(
    "=" * 80
)


print(
    f"Train C-index:      "
    f"{bundle['train_cindex']:.4f}"
)


print(
    f"Validation C-index: "
    f"{bundle['validation_cindex']:.4f}"
)


print(
    f"Test C-index:       "
    f"{test_cindex:.4f}"
)


print()

print(
    "Validation → Test change:",
    f"{test_cindex - bundle['validation_cindex']:+.4f}"
)


# =============================================================================
# REFERENCE TEST BASELINES
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "REFERENCE TEST SURVIVAL BASELINES"
)

print(
    "=" * 80
)


print(
    "Clinical-only Cox:"
)

print(
    "Test C-index = 0.7901"
)


print()

print(
    "MRI-only Cox:"
)

print(
    "Test C-index = 0.6667"
)


print()

print(
    "Simple MRI + Clinical Cox:"
)

print(
    f"Test C-index = "
    f"{test_cindex:.4f}"
)


# =============================================================================
# FINAL
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "SIMPLE MRI + CLINICAL SURVIVAL TEST EVALUATION COMPLETE"
)

print(
    "=" * 80
)


print()

print(
    f"FINAL TEST C-INDEX = "
    f"{test_cindex:.4f}"
)


print()

print(
    "This simple multimodal survival baseline is now LOCKED."
)


print(
    "Do NOT tune this baseline using the test result."
)


print()

print(
    "Saved:"
)


print(
    TEST_RESULTS_FILE
)


print(
    TEST_PREDICTIONS_FILE
)


print(
    "=" * 80
)
