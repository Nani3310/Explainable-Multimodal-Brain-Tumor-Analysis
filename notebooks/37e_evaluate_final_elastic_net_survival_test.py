from pathlib import Path
import joblib
import numpy as np
import pandas as pd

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

TEST_MRI_FEATURE_FILE = (
    ROOT
    / "results"
    / "mri_survival_test_swin_roi_features.npz"
)

FINAL_MODEL_FILE = (
    ROOT
    / "models"
    / "mri_clinical_survival_elastic_net_cox_best.pkl"
)

RESULT_DIR = (
    ROOT
    / "results"
)

RESULT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# =============================================================================
# OUTPUT FILES
# =============================================================================

SUMMARY_FILE = (
    RESULT_DIR
    / "final_elastic_net_survival_test_summary.csv"
)

PREDICTIONS_FILE = (
    RESULT_DIR
    / "final_elastic_net_survival_test_predictions.csv"
)

COEFFICIENT_FILE = (
    RESULT_DIR
    / "final_elastic_net_survival_test_coefficients.csv"
)


# =============================================================================
# LOCKED REFERENCES
# =============================================================================

MRI_ONLY_TEST_CINDEX = 0.6667

CLINICAL_COX_TEST_CINDEX = 0.7901

SIMPLE_MULTIMODAL_COX_TEST_CINDEX = 0.7898

FINAL_VALIDATION_CINDEX = 0.7817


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


# =============================================================================
# HEADER
# =============================================================================

print("=" * 80)

print(
    "NOTEBOOK 37E — FINAL LOCKED ELASTIC-NET SURVIVAL TEST"
)

print("=" * 80)

print()

print(
    "FINAL MODEL:"
)

print(
    "Notebook 37C — MRI + Clinical Elastic-Net Cox"
)

print()

print(
    "Model selected using VALIDATION ONLY."
)

print(
    "NO training."
)

print(
    "NO hyperparameter search."
)

print(
    "NO threshold tuning."
)

print(
    "NO architecture selection."
)

print()

print(
    "THIS IS THE ONE-TIME HELD-OUT TEST EVALUATION."
)


# =============================================================================
# LOAD FINAL MODEL
# =============================================================================

print()

print("=" * 80)

print(
    "LOADING FROZEN 37C MODEL"
)

print("=" * 80)


bundle = joblib.load(
    FINAL_MODEL_FILE
)


print(
    "Model:",
    bundle[
        "model_name"
    ]
)


print(
    "Locked penalizer:",
    bundle[
        "best_penalizer"
    ]
)


print(
    "Locked L1 ratio:",
    bundle[
        "best_l1_ratio"
    ]
)


print(
    "Locked validation C-index:",
    bundle[
        "validation_cindex"
    ]
)


print(
    "Locked non-zero coefficients:",
    bundle[
        "nonzero_coefficients"
    ]
)


if abs(
    bundle[
        "validation_cindex"
    ]
    -
    FINAL_VALIDATION_CINDEX
) > 0.001:

    raise RuntimeError(
        "The loaded model does not match "
        "the selected 37C validation model."
    )


cox_model = bundle[
    "cox_model"
]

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

NUMERIC_FEATURES = bundle[
    "clinical_numeric_features"
]

CATEGORICAL_FEATURES = bundle[
    "clinical_categorical_features"
]

FEATURE_COLUMNS = bundle[
    "feature_columns"
]


# =============================================================================
# LOAD FROZEN SURVIVAL INDEX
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
    "FROZEN TEST SET"
)

print("=" * 80)


print(
    "Test patients:",
    len(
        test_df
    )
)


print(
    "Events:",
    int(
        test_df[
            "event"
        ].sum()
    )
)


print(
    "Censored:",
    int(
        len(test_df)
        -
        test_df[
            "event"
        ].sum()
    )
)


if len(
    test_df
) != 75:

    raise RuntimeError(
        f"Expected 75 test patients, "
        f"found {len(test_df)}"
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
# MERGE CLINICAL DATA
# =============================================================================

test_df = test_df.merge(
    clinical_df,
    on="subject_id",
    how="left",
    validate="one_to_one"
)


if len(
    test_df
) != 75:

    raise RuntimeError(
        "Clinical merge changed test set size."
    )


# =============================================================================
# LOAD LOCKED TEST MRI FEATURES
# =============================================================================

print()

print("=" * 80)

print(
    "LOADING LOCKED TEST MRI FEATURES"
)

print("=" * 80)


test_cache = np.load(
    TEST_MRI_FEATURE_FILE,
    allow_pickle=True
)


print(
    "Cache keys:",
    list(
        test_cache.keys()
    )
)


X_mri_test_raw = test_cache[
    "features"
]


cache_subjects = (
    test_cache[
        "subject_id"
    ]
    .astype(str)
)


cache_os = (
    test_cache[
        "os"
    ]
    .astype(
        np.float64
    )
)


cache_event = (
    test_cache[
        "event"
    ]
    .astype(
        np.int64
    )
)


expected_subjects = (
    test_df[
        "subject_id"
    ]
    .astype(str)
    .to_numpy()
)


test_os = (
    test_df[
        "os"
    ]
    .to_numpy(
        dtype=np.float64
    )
)


test_event = (
    test_df[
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
        "Test MRI subject ordering mismatch."
    )


if not np.allclose(
    cache_os,
    test_os
):

    raise RuntimeError(
        "Test OS mismatch."
    )


if not np.array_equal(
    cache_event,
    test_event
):

    raise RuntimeError(
        "Test event mismatch."
    )


print(
    "Test MRI subject/outcome verification: PASSED"
)


print(
    "Raw MRI shape:",
    X_mri_test_raw.shape
)


# =============================================================================
# LOCKED MRI PREPROCESSING
# =============================================================================

X_mri_test_pca = mri_pca.transform(
    mri_scaler.transform(
        X_mri_test_raw
    )
)


# =============================================================================
# LOCKED CLINICAL PREPROCESSING
# =============================================================================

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


print()

print(
    "MRI PCA shape:",
    X_mri_test_pca.shape
)


print(
    "Clinical shape:",
    X_clinical_test.shape
)


# =============================================================================
# LOCKED MULTIMODAL SCALING
# =============================================================================

X_test = np.concatenate(
    [
        X_mri_test_pca,
        X_clinical_test,
    ],
    axis=1
)


X_test = fusion_scaler.transform(
    X_test
)


X_test = np.asarray(
    X_test,
    dtype=np.float64
)


if X_test.shape != (
    75,
    57
):

    raise RuntimeError(
        f"Expected final test shape "
        f"(75, 57), found {X_test.shape}"
    )


if len(
    FEATURE_COLUMNS
) != 57:

    raise RuntimeError(
        "Expected 57 locked feature names."
    )


print()

print(
    "Final locked test input:",
    X_test.shape
)


# =============================================================================
# FROZEN MODEL PREDICTION
# =============================================================================

test_feature_df = pd.DataFrame(
    X_test,
    columns=FEATURE_COLUMNS
)


test_log_risk = (
    cox_model
    .predict_log_partial_hazard(
        test_feature_df
    )
    .to_numpy()
    .reshape(-1)
)


test_cindex = calculate_cindex(
    test_os,
    test_event,
    test_log_risk
)


# =============================================================================
# COEFFICIENT AUDIT
# =============================================================================

coefficients = (
    cox_model
    .params_
    .to_numpy()
)


coef_df = pd.DataFrame(
    {

        "feature":
            cox_model
            .params_
            .index,

        "coefficient":
            coefficients,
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
    "active_gt_1e6"
] = (
    coef_df[
        "abs_coefficient"
    ]
    >
    1e-6
)


coef_df[
    "modality"
] = [

    "MRI"

    if index < 32

    else "Clinical"

    for index in range(
        len(
            coef_df
        )
    )
]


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


active_count = int(
    coef_df[
        "active_gt_1e6"
    ].sum()
)


active_mri = int(
    (
        coef_df[
            "active_gt_1e6"
        ]
        &
        (
            coef_df[
                "modality"
            ]
            ==
            "MRI"
        )
    ).sum()
)


active_clinical = int(
    (
        coef_df[
            "active_gt_1e6"
        ]
        &
        (
            coef_df[
                "modality"
            ]
            ==
            "Clinical"
        )
    ).sum()
)


# =============================================================================
# SAVE TEST PREDICTIONS
# =============================================================================

prediction_df = pd.DataFrame(
    {

        "subject_id":
            expected_subjects,

        "os":
            test_os,

        "event":
            test_event,

        "log_risk":
            test_log_risk,

        "risk_rank":
            pd.Series(
                test_log_risk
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
# SUMMARY
# =============================================================================

validation_to_test_delta = (
    test_cindex
    -
    FINAL_VALIDATION_CINDEX
)


summary_df = pd.DataFrame(
    [
        {

            "model":
                "Final_MRI_Clinical_Elastic_Net_Cox",

            "validation_cindex":
                FINAL_VALIDATION_CINDEX,

            "test_cindex":
                test_cindex,

            "validation_to_test_delta":
                validation_to_test_delta,

            "best_penalizer":
                bundle[
                    "best_penalizer"
                ],

            "best_l1_ratio":
                bundle[
                    "best_l1_ratio"
                ],

            "active_coefficients_gt_1e6":
                active_count,

            "active_mri_coefficients_gt_1e6":
                active_mri,

            "active_clinical_coefficients_gt_1e6":
                active_clinical,

            "mri_only_test_cindex":
                MRI_ONLY_TEST_CINDEX,

            "clinical_cox_test_cindex":
                CLINICAL_COX_TEST_CINDEX,

            "simple_multimodal_cox_test_cindex":
                SIMPLE_MULTIMODAL_COX_TEST_CINDEX,

            "delta_vs_mri_only":
                (
                    test_cindex
                    -
                    MRI_ONLY_TEST_CINDEX
                ),

            "delta_vs_clinical_cox":
                (
                    test_cindex
                    -
                    CLINICAL_COX_TEST_CINDEX
                ),

            "delta_vs_simple_multimodal":
                (
                    test_cindex
                    -
                    SIMPLE_MULTIMODAL_COX_TEST_CINDEX
                ),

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
# FINAL OUTPUT
# =============================================================================

print()

print("=" * 80)

print(
    "FINAL LOCKED SURVIVAL TEST RESULT"
)

print("=" * 80)


print()

print(
    f"Validation C-index: "
    f"{FINAL_VALIDATION_CINDEX:.4f}"
)


print(
    f"Test C-index:       "
    f"{test_cindex:.4f}"
)


print(
    f"Validation -> Test: "
    f"{validation_to_test_delta:+.4f}"
)


print()

print("=" * 80)

print(
    "TEST COMPARISON"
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
    f"{SIMPLE_MULTIMODAL_COX_TEST_CINDEX:.4f}"
)


print(
    f"FINAL Elastic-Net Cox:         "
    f"{test_cindex:.4f}"
)


print()

print(
    "Differences:"
)


print(
    f"vs MRI-only:              "
    f"{test_cindex - MRI_ONLY_TEST_CINDEX:+.4f}"
)


print(
    f"vs Clinical-only Cox:     "
    f"{test_cindex - CLINICAL_COX_TEST_CINDEX:+.4f}"
)


print(
    f"vs Simple multimodal Cox: "
    f"{test_cindex - SIMPLE_MULTIMODAL_COX_TEST_CINDEX:+.4f}"
)


print()

print("=" * 80)

print(
    "COEFFICIENT AUDIT"
)

print("=" * 80)


print(
    f"Active coefficients (>1e-6): "
    f"{active_count}/57"
)


print(
    f"Active MRI coefficients:      "
    f"{active_mri}"
)


print(
    f"Active clinical coefficients: "
    f"{active_clinical}"
)


print()

print(
    "Top coefficients:"
)


print(
    coef_df[
        [
            "feature",
            "modality",
            "coefficient",
            "abs_coefficient",
            "active_gt_1e6",
        ]
    ]
    .head(10)
    .to_string(
        index=False
    )
)


print()

print("=" * 80)

print(
    "LOCK STATUS"
)

print("=" * 80)


print(
    "37C model is now TEST-EVALUATED."
)


print(
    "NO further tuning, feature selection,"
)

print(
    "hyperparameter modification, or model selection"
)

print(
    "may be performed using this test result."
)


print()

print("=" * 80)

print(
    "NOTEBOOK 37E COMPLETE"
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
    PREDICTIONS_FILE
)

print(
    COEFFICIENT_FILE
)
