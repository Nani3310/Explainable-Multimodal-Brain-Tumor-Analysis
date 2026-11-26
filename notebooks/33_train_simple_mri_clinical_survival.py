from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder,
)

from lifelines import CoxPHFitter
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

MRI_TRAIN_FEATURE_FILE = (
    PROJECT_ROOT
    / "results"
    / "mri_survival_train_swin_roi_features.npz"
)

MRI_VAL_FEATURE_FILE = (
    PROJECT_ROOT
    / "results"
    / "mri_survival_validation_swin_roi_features.npz"
)

MRI_SURVIVAL_BUNDLE_FILE = (
    PROJECT_ROOT
    / "models"
    / "mri_survival_swin_roi_cox_best.pkl"
)

RESULT_DIR = (
    PROJECT_ROOT
    / "results"
)

MODEL_DIR = (
    PROJECT_ROOT
    / "models"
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
# OUTPUT FILES
# =============================================================================

CLINICAL_FEATURE_NAMES_FILE = (
    RESULT_DIR
    / "mri_clinical_survival_clinical_feature_names.csv"
)

PENALIZER_RESULTS_FILE = (
    RESULT_DIR
    / "mri_clinical_survival_validation_penalizer_sweep.csv"
)

VALIDATION_PREDICTIONS_FILE = (
    RESULT_DIR
    / "mri_clinical_survival_validation_predictions.csv"
)

VALIDATION_SUMMARY_FILE = (
    RESULT_DIR
    / "mri_clinical_survival_validation_summary.csv"
)

BEST_MODEL_FILE = (
    MODEL_DIR
    / "mri_clinical_survival_simple_fusion_best.pkl"
)


# =============================================================================
# SETTINGS
# =============================================================================

SEED = 42

PENALIZERS = [
    0.01,
    0.05,
    0.10,
    0.25,
    0.50,
    1.00,
    2.00,
    5.00,
    10.00,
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
    candidate_names,
):

    normalized_map = {

        normalize_name(column):
            column

        for column
        in dataframe.columns
    }


    for candidate in candidate_names:

        candidate_norm = normalize_name(
            candidate
        )

        if candidate_norm in normalized_map:

            return normalized_map[
                candidate_norm
            ]


    raise RuntimeError(

        "Could not find required column.\n"

        f"Tried: {candidate_names}\n\n"

        f"Available columns:\n"
        f"{list(dataframe.columns)}"
    )


def make_one_hot_encoder():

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


# =============================================================================
# HEADER
# =============================================================================

print(
    "=" * 80
)

print(
    "NOTEBOOK 33 — SIMPLE MRI + CLINICAL SURVIVAL"
)

print(
    "Frozen MRI Representation + Clinical Features + CoxPH"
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
# LOAD MASTER CLINICAL DATA
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "LOADING CLINICAL DATA"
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


print(
    "Clinical columns detected:"
)

print(
    f"Age:                     {age_column}"
)

print(
    f"Grade:                   {grade_column}"
)

print(
    f"Sex:                     {sex_column}"
)

print(
    f"MGMT:                    {mgmt_column}"
)

print(
    f"IDH:                     {idh_column}"
)

print(
    f"1p/19q:                  {one_p_19q_column}"
)

print(
    f"EOR:                     {eor_column}"
)

print(
    f"Biopsy prior to imaging: {biopsy_column}"
)


# =============================================================================
# CLEAN CLINICAL TABLE
# =============================================================================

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


if len(train_df) != 345:

    raise RuntimeError(
        f"Expected 345 train patients, "
        f"found {len(train_df)}"
    )


if len(val_df) != 74:

    raise RuntimeError(
        f"Expected 74 validation patients, "
        f"found {len(val_df)}"
    )


# =============================================================================
# CLINICAL FEATURE DESIGN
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
    "IMPORTANT:"
)

print(
    "Grade IS allowed here because survival is the target."
)

print(
    "OS and event status are NOT predictors."
)

print(
    "Pathologic diagnosis is excluded."
)


# =============================================================================
# LOAD EXISTING MRI FEATURES
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "LOADING MRI-SURVIVAL FEATURES"
)

print(
    "=" * 80
)


train_cache = np.load(

    MRI_TRAIN_FEATURE_FILE,

    allow_pickle=True
)


val_cache = np.load(

    MRI_VAL_FEATURE_FILE,

    allow_pickle=True
)


X_mri_train_raw = train_cache[
    "features"
]


train_subjects = (
    train_cache[
        "subject_id"
    ]
    .astype(str)
)


train_os_cache = train_cache[
    "os"
].astype(
    np.float64
)


train_event_cache = train_cache[
    "event"
].astype(
    np.int64
)


X_mri_val_raw = val_cache[
    "features"
]


val_subjects = (
    val_cache[
        "subject_id"
    ]
    .astype(str)
)


val_os_cache = val_cache[
    "os"
].astype(
    np.float64
)


val_event_cache = val_cache[
    "event"
].astype(
    np.int64
)


print(
    "Train MRI raw shape:",
    X_mri_train_raw.shape
)


print(
    "Validation MRI raw shape:",
    X_mri_val_raw.shape
)


if X_mri_train_raw.shape != (
    345,
    672
):

    raise RuntimeError(
        "Unexpected train MRI feature shape."
    )


if X_mri_val_raw.shape != (
    74,
    672
):

    raise RuntimeError(
        "Unexpected validation MRI feature shape."
    )


# =============================================================================
# VERIFY MRI CACHE ORDER
# =============================================================================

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

    train_subjects,

    expected_train_subjects
):

    raise RuntimeError(
        "Train MRI cache subject order mismatch."
    )


if not np.array_equal(

    val_subjects,

    expected_val_subjects
):

    raise RuntimeError(
        "Validation MRI cache subject order mismatch."
    )


if not np.allclose(

    train_os_cache,

    train_df[
        "os"
    ].to_numpy(
        dtype=np.float64
    )
):

    raise RuntimeError(
        "Train OS mismatch."
    )


if not np.array_equal(

    train_event_cache,

    train_df[
        "event"
    ].to_numpy(
        dtype=np.int64
    )
):

    raise RuntimeError(
        "Train event mismatch."
    )


if not np.allclose(

    val_os_cache,

    val_df[
        "os"
    ].to_numpy(
        dtype=np.float64
    )
):

    raise RuntimeError(
        "Validation OS mismatch."
    )


if not np.array_equal(

    val_event_cache,

    val_df[
        "event"
    ].to_numpy(
        dtype=np.int64
    )
):

    raise RuntimeError(
        "Validation event mismatch."
    )


print()

print(
    "MRI cache subject/outcome verification: PASSED"
)


# =============================================================================
# LOAD MRI TRAIN-FITTED SCALER + PCA
#
# We reuse ONLY the MRI transformations from Notebook 31.
# We do NOT use its Cox model.
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "APPLYING LOCKED MRI REPRESENTATION"
)

print(
    "=" * 80
)


mri_bundle = joblib.load(
    MRI_SURVIVAL_BUNDLE_FILE
)


mri_scaler = mri_bundle[
    "scaler"
]


mri_pca = mri_bundle[
    "pca"
]


X_mri_train = mri_pca.transform(

    mri_scaler.transform(
        X_mri_train_raw
    )
)


X_mri_val = mri_pca.transform(

    mri_scaler.transform(
        X_mri_val_raw
    )
)


print(
    "Raw MRI dimension:",
    X_mri_train_raw.shape[
        1
    ]
)


print(
    "MRI PCA dimension:",
    X_mri_train.shape[
        1
    ]
)


print(
    "MRI scaler/PCA fitted on TRAIN only: YES"
)


print(
    "MRI-only Cox model reused: NO"
)


# =============================================================================
# TRAIN-ONLY CLINICAL PREPROCESSING
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "TRAIN-ONLY CLINICAL PREPROCESSING"
)

print(
    "=" * 80
)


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
            make_one_hot_encoder()
        ),
    ]
)


clinical_preprocessor = ColumnTransformer(

    transformers=[
        (
            "numeric",
            numeric_pipeline,
            NUMERIC_FEATURES
        ),

        (
            "categorical",
            categorical_pipeline,
            CATEGORICAL_FEATURES
        ),
    ],

    remainder="drop",
)


X_clinical_train = (
    clinical_preprocessor.fit_transform(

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


clinical_feature_names = (
    clinical_preprocessor
    .get_feature_names_out()
)


print(
    "Processed clinical dimension:",
    X_clinical_train.shape[
        1
    ]
)


print()

print(
    "Clinical feature names:"
)


for feature in clinical_feature_names:

    print(
        feature
    )


pd.DataFrame(
    {
        "feature":
            clinical_feature_names
    }
).to_csv(

    CLINICAL_FEATURE_NAMES_FILE,

    index=False
)


# =============================================================================
# SIMPLE EARLY FUSION
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "SIMPLE MRI + CLINICAL FUSION"
)

print(
    "=" * 80
)


X_train_fused = np.concatenate(

    [
        X_mri_train,
        X_clinical_train,
    ],

    axis=1
)


X_val_fused = np.concatenate(

    [
        X_mri_val,
        X_clinical_val,
    ],

    axis=1
)


print(
    "MRI dimensions:",
    X_mri_train.shape[
        1
    ]
)


print(
    "Clinical dimensions:",
    X_clinical_train.shape[
        1
    ]
)


print(
    "Fused dimensions:",
    X_train_fused.shape[
        1
    ]
)


# =============================================================================
# TRAIN-ONLY FUSION STANDARDIZATION
# =============================================================================

fusion_scaler = StandardScaler()


X_train_fused_scaled = (
    fusion_scaler.fit_transform(
        X_train_fused
    )
)


X_val_fused_scaled = (
    fusion_scaler.transform(
        X_val_fused
    )
)


print()

print(
    "Fusion scaler fitted using TRAIN only."
)


# =============================================================================
# COX DATAFRAME
# =============================================================================

feature_columns = [

    f"F_{index + 1:02d}"

    for index in range(
        X_train_fused_scaled.shape[
            1
        ]
    )
]


train_cox_df = pd.DataFrame(

    X_train_fused_scaled,

    columns=feature_columns
)


train_cox_df[
    "os"
] = train_df[
    "os"
].to_numpy(
    dtype=np.float64
)


train_cox_df[
    "event"
] = train_df[
    "event"
].to_numpy(
    dtype=np.int64
)


val_cox_df = pd.DataFrame(

    X_val_fused_scaled,

    columns=feature_columns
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
# COX PENALIZER SWEEP
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "MULTIMODAL COXPH PENALIZER SWEEP"
)

print(
    "=" * 80
)


print(
    "Primary selection metric: Validation C-index"
)


sweep_rows = []

best_model = None

best_penalizer = None

best_validation_cindex = -np.inf

best_train_cindex = None


for penalizer in PENALIZERS:

    print()

    print(
        f"Penalizer = {penalizer}"
    )


    try:

        model = CoxPHFitter(

            penalizer=penalizer,

            l1_ratio=0.0
        )


        with warnings.catch_warnings():

            warnings.simplefilter(
                "ignore"
            )


            model.fit(

                train_cox_df,

                duration_col="os",

                event_col="event",

                show_progress=False
            )


        train_log_risk = (

            model
            .predict_log_partial_hazard(

                train_cox_df[
                    feature_columns
                ]
            )
            .to_numpy()
            .reshape(
                -1
            )
        )


        val_log_risk = (

            model
            .predict_log_partial_hazard(

                val_cox_df[
                    feature_columns
                ]
            )
            .to_numpy()
            .reshape(
                -1
            )
        )


        train_cindex = concordance_index(

            train_df[
                "os"
            ].to_numpy(
                dtype=np.float64
            ),

            -train_log_risk,

            train_df[
                "event"
            ].to_numpy(
                dtype=np.int64
            )
        )


        validation_cindex = concordance_index(

            val_os,

            -val_log_risk,

            val_event
        )


        print(
            f"Train C-index:      "
            f"{train_cindex:.4f}"
        )


        print(
            f"Validation C-index: "
            f"{validation_cindex:.4f}"
        )


        sweep_rows.append(
            {

                "penalizer":
                    penalizer,

                "train_cindex":
                    train_cindex,

                "validation_cindex":
                    validation_cindex,

                "status":
                    "success",
            }
        )


        if (
            validation_cindex
            >
            best_validation_cindex
        ):

            best_validation_cindex = (
                validation_cindex
            )

            best_train_cindex = (
                train_cindex
            )

            best_penalizer = (
                penalizer
            )

            best_model = model


    except Exception as error:

        print(
            "FAILED:"
        )

        print(
            str(
                error
            )
        )


        sweep_rows.append(
            {

                "penalizer":
                    penalizer,

                "train_cindex":
                    np.nan,

                "validation_cindex":
                    np.nan,

                "status":
                    f"failed: {error}",
            }
        )


# =============================================================================
# SAVE SWEEP
# =============================================================================

sweep_df = pd.DataFrame(
    sweep_rows
)


sweep_df.to_csv(

    PENALIZER_RESULTS_FILE,

    index=False
)


if best_model is None:

    raise RuntimeError(
        "All Cox models failed."
    )


# =============================================================================
# BEST VALIDATION PREDICTIONS
# =============================================================================

val_log_risk = (

    best_model
    .predict_log_partial_hazard(

        val_cox_df[
            feature_columns
        ]
    )
    .to_numpy()
    .reshape(
        -1
    )
)


val_partial_hazard = (

    best_model
    .predict_partial_hazard(

        val_cox_df[
            feature_columns
        ]
    )
    .to_numpy()
    .reshape(
        -1
    )
)


validation_predictions_df = pd.DataFrame(
    {

        "subject_id":
            val_df[
                "subject_id"
            ].to_numpy(),

        "os":
            val_os,

        "event":
            val_event,

        "log_risk_score":
            val_log_risk,

        "partial_hazard":
            val_partial_hazard,
    }
)


validation_predictions_df.to_csv(

    VALIDATION_PREDICTIONS_FILE,

    index=False
)


# =============================================================================
# SUMMARY
# =============================================================================

summary_df = pd.DataFrame(
    [
        {

            "model":
                "Simple_MRI_Clinical_CoxPH",

            "train_n":
                len(
                    train_df
                ),

            "validation_n":
                len(
                    val_df
                ),

            "train_events":
                int(
                    train_df[
                        "event"
                    ].sum()
                ),

            "validation_events":
                int(
                    val_df[
                        "event"
                    ].sum()
                ),

            "mri_feature_dim":
                X_mri_train.shape[
                    1
                ],

            "clinical_feature_dim":
                X_clinical_train.shape[
                    1
                ],

            "fused_feature_dim":
                X_train_fused.shape[
                    1
                ],

            "best_penalizer":
                best_penalizer,

            "train_cindex":
                best_train_cindex,

            "validation_cindex":
                best_validation_cindex,

            "grade_used_as_survival_predictor":
                True,

            "clinical_predictors_used":
                True,

            "ground_truth_segmentation_used":
                False,

            "test_used":
                False,
        }
    ]
)


summary_df.to_csv(

    VALIDATION_SUMMARY_FILE,

    index=False
)


# =============================================================================
# SAVE LOCKED BUNDLE
# =============================================================================

bundle = {

    "model_name":
        "Simple_MRI_Clinical_CoxPH",

    "mri_scaler":
        mri_scaler,

    "mri_pca":
        mri_pca,

    "clinical_preprocessor":
        clinical_preprocessor,

    "fusion_scaler":
        fusion_scaler,

    "cox_model":
        best_model,

    "feature_columns":
        feature_columns,

    "clinical_numeric_features":
        NUMERIC_FEATURES,

    "clinical_categorical_features":
        CATEGORICAL_FEATURES,

    "clinical_feature_names":
        list(
            clinical_feature_names
        ),

    "mri_feature_dim":
        X_mri_train.shape[
            1
        ],

    "clinical_feature_dim":
        X_clinical_train.shape[
            1
        ],

    "fused_feature_dim":
        X_train_fused.shape[
            1
        ],

    "best_penalizer":
        best_penalizer,

    "train_cindex":
        best_train_cindex,

    "validation_cindex":
        best_validation_cindex,

    "mri_encoder_source":
        "segmentation_pretrained_swin",

    "roi_source":
        "predicted_whole_tumor",

    "grade_used_as_survival_predictor":
        True,

    "ground_truth_segmentation_used":
        False,

    "test_used_for_selection":
        False,
}


joblib.dump(

    bundle,

    BEST_MODEL_FILE
)


# =============================================================================
# REFERENCE BASELINES
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "REFERENCE VALIDATION SURVIVAL BASELINES"
)

print(
    "=" * 80
)


print(
    "Clinical-only Cox:"
)

print(
    "Validation C-index ≈ 0.7477"
)


print()

print(
    "MRI-only Cox:"
)

print(
    "Validation C-index = 0.6919"
)


print()

print(
    "Simple MRI + Clinical Cox:"
)

print(
    f"Validation C-index = "
    f"{best_validation_cindex:.4f}"
)


# =============================================================================
# FINAL OUTPUT
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "BEST SIMPLE MRI + CLINICAL SURVIVAL MODEL"
)

print(
    "=" * 80
)


print(
    f"Best penalizer: "
    f"{best_penalizer}"
)


print(
    f"Train C-index:      "
    f"{best_train_cindex:.4f}"
)


print(
    f"Validation C-index: "
    f"{best_validation_cindex:.4f}"
)


print()

print(
    "HELD-OUT TEST SET HAS NOT BEEN USED."
)


print()

print(
    "Saved:"
)


print(
    CLINICAL_FEATURE_NAMES_FILE
)

print(
    PENALIZER_RESULTS_FILE
)

print(
    VALIDATION_PREDICTIONS_FILE
)

print(
    VALIDATION_SUMMARY_FILE
)

print(
    BEST_MODEL_FILE
)


print()

print(
    "=" * 80
)

print(
    "NOTEBOOK 33 COMPLETE"
)

print(
    "=" * 80
)
