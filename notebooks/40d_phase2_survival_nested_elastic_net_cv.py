from pathlib import Path
import warnings
import random

import joblib
import numpy as np
import pandas as pd

from lifelines import CoxPHFitter
from lifelines.utils import concordance_index

from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# =============================================================================
# NOTEBOOK 40D
# FINAL CONTROLLED SURVIVAL DEVELOPMENT EXPERIMENT
#
# NESTED ELASTIC-NET COX:
#   A) MRI + Clinical Elastic-Net Cox
#   B) Clinical-only Elastic-Net Cox
#
# WHY THIS NOTEBOOK
# -----------------
# Earlier single-validation experiments suggested Elastic-Net Cox was strong.
# Notebook 40B showed the fixed-Cox reliability gate adds almost no clean
# discrimination. Notebook 40C produced only a tiny fold-average gain and was
# selected in just 2/5 folds.
#
# 40D therefore tests the strongest remaining low-capacity survival hypothesis
# under a stricter protocol:
#
#   OUTER 5 folds: exact Notebook 40A assignments
#   INNER 3 folds: hyperparameter selection only inside each outer-train fold
#
# All preprocessing is refit inside every inner split.
#
# IMPORTANT
# ---------
# - Frozen test split/cache is NEVER loaded.
# - Primary metric is mean OUTER-FOLD C-index ± SD.
# - We deliberately DO NOT compute one naive pooled C-index across raw OOF risk
#   scores from different fold-specific Cox models, because Cox linear
#   predictors from independently fitted folds are not guaranteed to share a
#   common absolute risk scale.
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

RESULT_DIR = (
    ROOT
    / "results"
    / "phase2_survival_nested_elastic_net_cv"
)

MODEL_DIR = (
    ROOT
    / "models"
    / "phase2_survival_nested_elastic_net_cv"
)

RESULT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)


# =============================================================================
# SETTINGS
# =============================================================================

SEED = 42

OUTER_FOLDS = 5
INNER_FOLDS = 3

MRI_PCA_DIM = 32

# Original Notebook 37C predeclared search space.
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

# Reference ridge Cox used in 40B.
RIDGE_PENALIZER = 10.0


# =============================================================================
# CLINICAL FEATURES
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
# REPRODUCIBILITY
# =============================================================================

random.seed(SEED)
np.random.seed(SEED)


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


def calculate_cindex(
    duration,
    event,
    log_risk,
):
    return float(
        concordance_index(
            np.asarray(
                duration,
                dtype=np.float64,
            ).reshape(-1),
            -np.asarray(
                log_risk,
                dtype=np.float64,
            ).reshape(-1),
            np.asarray(
                event,
                dtype=np.int64,
            ).reshape(-1),
        )
    )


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

    if not required.issubset(
        set(cache.files)
    ):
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


def make_stratum(dataframe):
    return (
        "G"
        +
        dataframe["grade"]
        .astype(int)
        .astype(str)
        +
        "_E"
        +
        dataframe["event"]
        .astype(int)
        .astype(str)
    )


def fit_cox(
    X_train,
    duration,
    event,
    feature_columns,
    penalizer,
    l1_ratio,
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
        penalizer=float(penalizer),
        l1_ratio=float(l1_ratio),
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


def predict_risk(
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


def count_nonzero(model):
    coefficients = (
        model
        .params_
        .to_numpy(
            dtype=np.float64
        )
    )

    return int(
        np.sum(
            np.abs(coefficients)
            >
            1e-6
        )
    )


# =============================================================================
# HEADER
# =============================================================================

print("=" * 98)
print(
    "NOTEBOOK 40D — NESTED ELASTIC-NET COX SURVIVAL CV"
)
print("=" * 98)

print()
print("Development patients only: YES")
print("Frozen test split/cache accessed: NO")
print("Outer folds: exact Notebook 40A assignments")
print("Inner folds: 3-fold grade+event stratified")
print("Inner preprocessing leakage: NO")
print("Outer validation used for hyperparameter selection: NO")
print(
    "Primary metric: mean outer-fold C-index ± SD"
)
print(
    "Naive pooled raw-risk OOF C-index computed: NO"
)

print()
print(
    "Penalizers:",
    PENALIZERS
)

print(
    "L1 ratios:",
    L1_RATIOS
)


# =============================================================================
# LOAD FIXED OUTER FOLDS
# =============================================================================

if not FOLD_FILE.exists():
    raise FileNotFoundError(
        f"Notebook 40A fold file missing:\n{FOLD_FILE}"
    )

development_df = pd.read_csv(
    FOLD_FILE
)

required_columns = {
    "subject_id",
    "os",
    "event",
    "grade",
    "fold",
    "original_split",
}

missing_columns = (
    required_columns
    -
    set(development_df.columns)
)

if missing_columns:
    raise RuntimeError(
        f"Missing 40A columns: "
        f"{sorted(missing_columns)}"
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
        f"Expected 419 subjects, "
        f"found {len(development_df)}"
    )

if development_df["subject_id"].duplicated().any():
    raise RuntimeError(
        "Duplicate development subject IDs."
    )

if set(development_df["fold"]) != {
    1,
    2,
    3,
    4,
    5,
}:
    raise RuntimeError(
        "Unexpected outer fold IDs."
    )

print()
print("=" * 98)
print("DEVELOPMENT COHORT")
print("=" * 98)

print(
    "Subjects:",
    len(development_df)
)

print(
    "Events:",
    int(
        development_df["event"].sum()
    )
)

print(
    "Censored:",
    int(
        len(development_df)
        -
        development_df["event"].sum()
    )
)


# =============================================================================
# LOAD MRI CACHES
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

if len(all_subjects) != 419:
    raise RuntimeError(
        "Expected 419 MRI cache rows."
    )

if len(set(all_subjects.tolist())) != 419:
    raise RuntimeError(
        "Duplicate MRI cache IDs."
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

for row in development_df.itertuples():
    if row.subject_id not in mri_feature_map:
        raise RuntimeError(
            f"Missing MRI feature for "
            f"{row.subject_id}"
        )

    if not np.isclose(
        cache_os_map[row.subject_id],
        float(row.os),
    ):
        raise RuntimeError(
            f"OS mismatch for "
            f"{row.subject_id}"
        )

    if (
        cache_event_map[row.subject_id]
        !=
        int(row.event)
    ):
        raise RuntimeError(
            f"Event mismatch for "
            f"{row.subject_id}"
        )

print()
print("MRI cache verification: PASSED")
print(
    "Raw MRI dimension:",
    len(
        next(
            iter(
                mri_feature_map.values()
            )
        )
    )
)


# =============================================================================
# LOAD MASTER CLINICAL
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
    clinical_df[column] = (
        clinical_df[column]
        .apply(
            lambda value:
                str(value).strip()
                if pd.notna(value)
                else np.nan
        )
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
        "Missing age values."
    )

if development_df["grade_master"].isna().any():
    raise RuntimeError(
        "Missing master grade."
    )

if not np.allclose(
    development_df["grade"].to_numpy(
        dtype=np.float64
    ),
    development_df[
        "grade_master"
    ].to_numpy(
        dtype=np.float64
    ),
):
    raise RuntimeError(
        "Grade mismatch."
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

print("OS/event used as predictors: NO")


# =============================================================================
# PREPROCESSING
# =============================================================================

def preprocess_multimodal(
    train_df,
    val_df,
):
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

    pca = PCA(
        n_components=MRI_PCA_DIM,
        random_state=SEED,
    )

    X_mri_train = (
        pca
        .fit_transform(
            X_mri_train_scaled
        )
    )

    X_mri_val = (
        pca
        .transform(
            X_mri_val_scaled
        )
    )

    clinical_preprocessor = (
        build_clinical_preprocessor()
    )

    X_clinical_train = (
        clinical_preprocessor
        .fit_transform(
            train_df[
                NUMERIC_FEATURES
                +
                CATEGORICAL_FEATURES
            ]
        )
    )

    X_clinical_val = (
        clinical_preprocessor
        .transform(
            val_df[
                NUMERIC_FEATURES
                +
                CATEGORICAL_FEATURES
            ]
        )
    )

    X_clinical_train = np.asarray(
        X_clinical_train,
        dtype=np.float64,
    )

    X_clinical_val = np.asarray(
        X_clinical_val,
        dtype=np.float64,
    )

    X_train_raw = np.concatenate(
        [
            X_mri_train,
            X_clinical_train,
        ],
        axis=1,
    )

    X_val_raw = np.concatenate(
        [
            X_mri_val,
            X_clinical_val,
        ],
        axis=1,
    )

    final_scaler = StandardScaler()

    X_train = (
        final_scaler
        .fit_transform(
            X_train_raw
        )
    )

    X_val = (
        final_scaler
        .transform(
            X_val_raw
        )
    )

    try:
        clinical_names = (
            clinical_preprocessor
            .get_feature_names_out()
            .tolist()
        )

    except Exception:
        clinical_names = [
            f"clinical_{index:02d}"
            for index in range(
                X_clinical_train.shape[1]
            )
        ]

    feature_columns = (
        [
            f"mri_pc_{index:02d}"
            for index in range(
                MRI_PCA_DIM
            )
        ]
        +
        clinical_names
    )

    if len(feature_columns) != X_train.shape[1]:
        raise RuntimeError(
            "Multimodal feature-name mismatch."
        )

    bundle = {
        "mri_scaler":
            mri_scaler,

        "mri_pca":
            pca,

        "clinical_preprocessor":
            clinical_preprocessor,

        "final_scaler":
            final_scaler,

        "feature_columns":
            feature_columns,

        "test_used":
            False,
    }

    return (
        np.asarray(
            X_train,
            dtype=np.float64,
        ),
        np.asarray(
            X_val,
            dtype=np.float64,
        ),
        feature_columns,
        bundle,
    )


def preprocess_clinical_only(
    train_df,
    val_df,
):
    clinical_preprocessor = (
        build_clinical_preprocessor()
    )

    X_train_raw = (
        clinical_preprocessor
        .fit_transform(
            train_df[
                NUMERIC_FEATURES
                +
                CATEGORICAL_FEATURES
            ]
        )
    )

    X_val_raw = (
        clinical_preprocessor
        .transform(
            val_df[
                NUMERIC_FEATURES
                +
                CATEGORICAL_FEATURES
            ]
        )
    )

    X_train_raw = np.asarray(
        X_train_raw,
        dtype=np.float64,
    )

    X_val_raw = np.asarray(
        X_val_raw,
        dtype=np.float64,
    )

    final_scaler = StandardScaler()

    X_train = (
        final_scaler
        .fit_transform(
            X_train_raw
        )
    )

    X_val = (
        final_scaler
        .transform(
            X_val_raw
        )
    )

    try:
        feature_columns = (
            clinical_preprocessor
            .get_feature_names_out()
            .tolist()
        )

    except Exception:
        feature_columns = [
            f"clinical_{index:02d}"
            for index in range(
                X_train.shape[1]
            )
        ]

    if len(feature_columns) != X_train.shape[1]:
        raise RuntimeError(
            "Clinical feature-name mismatch."
        )

    bundle = {
        "clinical_preprocessor":
            clinical_preprocessor,

        "final_scaler":
            final_scaler,

        "feature_columns":
            feature_columns,

        "test_used":
            False,
    }

    return (
        np.asarray(
            X_train,
            dtype=np.float64,
        ),
        np.asarray(
            X_val,
            dtype=np.float64,
        ),
        feature_columns,
        bundle,
    )


# =============================================================================
# NESTED HYPERPARAMETER SEARCH
# =============================================================================

def build_inner_splits(
    outer_train_df,
    outer_fold,
):
    inner_df = (
        outer_train_df
        .copy()
        .reset_index(drop=True)
    )

    inner_df["stratum"] = make_stratum(
        inner_df
    )

    counts = (
        inner_df["stratum"]
        .value_counts()
    )

    if counts.min() < INNER_FOLDS:
        inner_df["stratum"] = (
            "E"
            +
            inner_df["event"]
            .astype(int)
            .astype(str)
        )

    splitter = StratifiedKFold(
        n_splits=INNER_FOLDS,
        shuffle=True,
        random_state=
            SEED
            +
            outer_fold
            *
            100,
    )

    return list(
        splitter.split(
            inner_df,
            inner_df["stratum"],
        )
    )


def prepare_inner_data(
    outer_train_df,
    outer_fold,
    mode,
):
    splits = build_inner_splits(
        outer_train_df,
        outer_fold,
    )

    prepared = []

    for inner_fold, (
        inner_train_idx,
        inner_val_idx,
    ) in enumerate(
        splits,
        start=1,
    ):
        inner_train_df = (
            outer_train_df
            .iloc[
                inner_train_idx
            ]
            .copy()
            .reset_index(drop=True)
        )

        inner_val_df = (
            outer_train_df
            .iloc[
                inner_val_idx
            ]
            .copy()
            .reset_index(drop=True)
        )

        if mode == "multimodal":
            (
                X_train,
                X_val,
                feature_columns,
                _,
            ) = preprocess_multimodal(
                inner_train_df,
                inner_val_df,
            )

        elif mode == "clinical":
            (
                X_train,
                X_val,
                feature_columns,
                _,
            ) = preprocess_clinical_only(
                inner_train_df,
                inner_val_df,
            )

        else:
            raise ValueError(
                f"Unknown mode: {mode}"
            )

        prepared.append(
            {
                "inner_fold":
                    inner_fold,

                "X_train":
                    X_train,

                "X_val":
                    X_val,

                "feature_columns":
                    feature_columns,

                "train_os":
                    inner_train_df[
                        "os"
                    ].to_numpy(
                        dtype=np.float64
                    ),

                "train_event":
                    inner_train_df[
                        "event"
                    ].to_numpy(
                        dtype=np.int64
                    ),

                "val_os":
                    inner_val_df[
                        "os"
                    ].to_numpy(
                        dtype=np.float64
                    ),

                "val_event":
                    inner_val_df[
                        "event"
                    ].to_numpy(
                        dtype=np.int64
                    ),
            }
        )

    return prepared


def nested_select_elastic_net(
    outer_train_df,
    outer_fold,
    mode,
):
    prepared_splits = prepare_inner_data(
        outer_train_df,
        outer_fold,
        mode,
    )

    sweep_rows = []

    best = None

    total_candidates = (
        len(PENALIZERS)
        *
        len(L1_RATIOS)
    )

    candidate_counter = 0

    for l1_ratio in L1_RATIOS:
        for penalizer in PENALIZERS:
            candidate_counter += 1

            fold_cindices = []
            fold_nonzero = []
            failed = False

            for data in prepared_splits:
                try:
                    model = fit_cox(
                        data["X_train"],
                        data["train_os"],
                        data["train_event"],
                        data["feature_columns"],
                        penalizer,
                        l1_ratio,
                    )

                    risk = predict_risk(
                        model,
                        data["X_val"],
                        data["feature_columns"],
                    )

                    cindex = calculate_cindex(
                        data["val_os"],
                        data["val_event"],
                        risk,
                    )

                    nonzero = count_nonzero(
                        model
                    )

                    fold_cindices.append(
                        cindex
                    )

                    fold_nonzero.append(
                        nonzero
                    )

                except Exception:
                    failed = True
                    break

            if failed:
                mean_cindex = np.nan
                std_cindex = np.nan
                mean_nonzero = np.nan
                status = "failed"

            else:
                mean_cindex = float(
                    np.mean(
                        fold_cindices
                    )
                )

                std_cindex = float(
                    np.std(
                        fold_cindices,
                        ddof=1,
                    )
                )

                mean_nonzero = float(
                    np.mean(
                        fold_nonzero
                    )
                )

                status = "success"

            sweep_rows.append(
                {
                    "outer_fold":
                        outer_fold,

                    "mode":
                        mode,

                    "penalizer":
                        penalizer,

                    "l1_ratio":
                        l1_ratio,

                    "mean_inner_cindex":
                        mean_cindex,

                    "std_inner_cindex":
                        std_cindex,

                    "mean_nonzero":
                        mean_nonzero,

                    "status":
                        status,
                }
            )

            if status == "success":
                candidate = {
                    "penalizer":
                        penalizer,

                    "l1_ratio":
                        l1_ratio,

                    "mean_inner_cindex":
                        mean_cindex,

                    "std_inner_cindex":
                        std_cindex,

                    "mean_nonzero":
                        mean_nonzero,
                }

                improved = False

                if best is None:
                    improved = True

                elif (
                    candidate[
                        "mean_inner_cindex"
                    ]
                    >
                    best[
                        "mean_inner_cindex"
                    ]
                    +
                    1e-8
                ):
                    improved = True

                elif abs(
                    candidate[
                        "mean_inner_cindex"
                    ]
                    -
                    best[
                        "mean_inner_cindex"
                    ]
                ) <= 1e-8:
                    # Historical tie logic:
                    # prefer sparser solution, then larger penalizer.
                    if (
                        candidate[
                            "mean_nonzero"
                        ]
                        <
                        best[
                            "mean_nonzero"
                        ]
                    ):
                        improved = True

                    elif (
                        abs(
                            candidate[
                                "mean_nonzero"
                            ]
                            -
                            best[
                                "mean_nonzero"
                            ]
                        )
                        <=
                        1e-8
                        and
                        candidate[
                            "penalizer"
                        ]
                        >
                        best[
                            "penalizer"
                        ]
                    ):
                        improved = True

                if improved:
                    best = candidate

            if (
                candidate_counter == 1
                or
                candidate_counter % 10 == 0
                or
                candidate_counter
                ==
                total_candidates
            ):
                print(
                    f"  {mode:10s} "
                    f"candidate "
                    f"{candidate_counter:02d}/"
                    f"{total_candidates}"
                )

    if best is None:
        raise RuntimeError(
            f"All inner {mode} models failed "
            f"for outer fold {outer_fold}."
        )

    sweep_df = pd.DataFrame(
        sweep_rows
    )

    sweep_df.to_csv(
        RESULT_DIR
        /
        f"outer_fold_{outer_fold}_{mode}_inner_sweep.csv",
        index=False,
    )

    return best


# =============================================================================
# OUTER CV
# =============================================================================

fold_rows = []
oof_rows = []


for outer_fold in range(
    1,
    OUTER_FOLDS + 1,
):
    print()
    print()
    print("=" * 98)
    print(
        f"OUTER FOLD {outer_fold}/"
        f"{OUTER_FOLDS}"
    )
    print("=" * 98)

    outer_train_df = (
        development_df[
            development_df["fold"]
            !=
            outer_fold
        ]
        .copy()
        .reset_index(drop=True)
    )

    outer_val_df = (
        development_df[
            development_df["fold"]
            ==
            outer_fold
        ]
        .copy()
        .reset_index(drop=True)
    )

    print(
        "Outer train:",
        len(outer_train_df)
    )

    print(
        "Outer validation:",
        len(outer_val_df)
    )

    print(
        "Outer train events:",
        int(
            outer_train_df[
                "event"
            ].sum()
        )
    )

    print(
        "Outer validation events:",
        int(
            outer_val_df[
                "event"
            ].sum()
        )
    )

    # -------------------------------------------------------------------------
    # Inner selection — multimodal
    # -------------------------------------------------------------------------

    print()
    print(
        "Selecting MULTIMODAL Elastic-Net "
        "inside outer training fold..."
    )

    best_multimodal = (
        nested_select_elastic_net(
            outer_train_df,
            outer_fold,
            mode="multimodal",
        )
    )

    print(
        "Best multimodal inner parameters:"
    )

    print(
        best_multimodal
    )

    # -------------------------------------------------------------------------
    # Inner selection — clinical-only
    # -------------------------------------------------------------------------

    print()
    print(
        "Selecting CLINICAL-ONLY Elastic-Net "
        "inside outer training fold..."
    )

    best_clinical = (
        nested_select_elastic_net(
            outer_train_df,
            outer_fold,
            mode="clinical",
        )
    )

    print(
        "Best clinical inner parameters:"
    )

    print(
        best_clinical
    )

    # -------------------------------------------------------------------------
    # OUTER multimodal preprocessing / ridge reference / Elastic-Net
    # -------------------------------------------------------------------------

    (
        X_mm_train,
        X_mm_val,
        mm_columns,
        mm_preprocessing,
    ) = preprocess_multimodal(
        outer_train_df,
        outer_val_df,
    )

    train_os = (
        outer_train_df[
            "os"
        ]
        .to_numpy(
            dtype=np.float64
        )
    )

    train_event = (
        outer_train_df[
            "event"
        ]
        .to_numpy(
            dtype=np.int64
        )
    )

    val_os = (
        outer_val_df[
            "os"
        ]
        .to_numpy(
            dtype=np.float64
        )
    )

    val_event = (
        outer_val_df[
            "event"
        ]
        .to_numpy(
            dtype=np.int64
        )
    )

    ridge_model = fit_cox(
        X_mm_train,
        train_os,
        train_event,
        mm_columns,
        penalizer=RIDGE_PENALIZER,
        l1_ratio=0.0,
    )

    ridge_val_risk = predict_risk(
        ridge_model,
        X_mm_val,
        mm_columns,
    )

    ridge_cindex = calculate_cindex(
        val_os,
        val_event,
        ridge_val_risk,
    )

    mm_model = fit_cox(
        X_mm_train,
        train_os,
        train_event,
        mm_columns,
        penalizer=
            best_multimodal[
                "penalizer"
            ],
        l1_ratio=
            best_multimodal[
                "l1_ratio"
            ],
    )

    mm_train_risk = predict_risk(
        mm_model,
        X_mm_train,
        mm_columns,
    )

    mm_val_risk = predict_risk(
        mm_model,
        X_mm_val,
        mm_columns,
    )

    mm_train_cindex = calculate_cindex(
        train_os,
        train_event,
        mm_train_risk,
    )

    mm_val_cindex = calculate_cindex(
        val_os,
        val_event,
        mm_val_risk,
    )

    mm_nonzero = count_nonzero(
        mm_model
    )

    # -------------------------------------------------------------------------
    # OUTER clinical-only Elastic-Net
    # -------------------------------------------------------------------------

    (
        X_clin_train,
        X_clin_val,
        clin_columns,
        clin_preprocessing,
    ) = preprocess_clinical_only(
        outer_train_df,
        outer_val_df,
    )

    clin_model = fit_cox(
        X_clin_train,
        train_os,
        train_event,
        clin_columns,
        penalizer=
            best_clinical[
                "penalizer"
            ],
        l1_ratio=
            best_clinical[
                "l1_ratio"
            ],
    )

    clin_train_risk = predict_risk(
        clin_model,
        X_clin_train,
        clin_columns,
    )

    clin_val_risk = predict_risk(
        clin_model,
        X_clin_val,
        clin_columns,
    )

    clin_train_cindex = (
        calculate_cindex(
            train_os,
            train_event,
            clin_train_risk,
        )
    )

    clin_val_cindex = (
        calculate_cindex(
            val_os,
            val_event,
            clin_val_risk,
        )
    )

    clin_nonzero = count_nonzero(
        clin_model
    )

    # -------------------------------------------------------------------------
    # SAVE OUTER MODELS / PREPROCESSING
    # -------------------------------------------------------------------------

    joblib.dump(
        {
            "outer_fold":
                outer_fold,

            "model_name":
                "nested_multimodal_elastic_net_cox",

            "cox_model":
                mm_model,

            "preprocessing":
                mm_preprocessing,

            "selected_penalizer":
                best_multimodal[
                    "penalizer"
                ],

            "selected_l1_ratio":
                best_multimodal[
                    "l1_ratio"
                ],

            "inner_mean_cindex":
                best_multimodal[
                    "mean_inner_cindex"
                ],

            "outer_validation_cindex":
                mm_val_cindex,

            "nonzero_coefficients":
                mm_nonzero,

            "test_used":
                False,
        },
        MODEL_DIR
        /
        f"outer_fold_{outer_fold}_multimodal_elastic_net.pkl",
    )

    joblib.dump(
        {
            "outer_fold":
                outer_fold,

            "model_name":
                "nested_clinical_only_elastic_net_cox",

            "cox_model":
                clin_model,

            "preprocessing":
                clin_preprocessing,

            "selected_penalizer":
                best_clinical[
                    "penalizer"
                ],

            "selected_l1_ratio":
                best_clinical[
                    "l1_ratio"
                ],

            "inner_mean_cindex":
                best_clinical[
                    "mean_inner_cindex"
                ],

            "outer_validation_cindex":
                clin_val_cindex,

            "nonzero_coefficients":
                clin_nonzero,

            "test_used":
                False,
        },
        MODEL_DIR
        /
        f"outer_fold_{outer_fold}_clinical_elastic_net.pkl",
    )

    # -------------------------------------------------------------------------
    # FOLD RESULT
    # -------------------------------------------------------------------------

    print()
    print("-" * 80)
    print(
        f"OUTER FOLD {outer_fold} RESULT"
    )
    print("-" * 80)

    print(
        f"Ridge multimodal C-index:      "
        f"{ridge_cindex:.4f}"
    )

    print(
        f"Multimodal Elastic-Net:        "
        f"{mm_val_cindex:.4f}"
    )

    print(
        f"Clinical-only Elastic-Net:     "
        f"{clin_val_cindex:.4f}"
    )

    print(
        f"Multimodal delta vs ridge:     "
        f"{mm_val_cindex - ridge_cindex:+.4f}"
    )

    print(
        f"Clinical delta vs ridge:       "
        f"{clin_val_cindex - ridge_cindex:+.4f}"
    )

    fold_rows.append(
        {
            "outer_fold":
                outer_fold,

            "n_validation":
                len(outer_val_df),

            "validation_events":
                int(
                    val_event.sum()
                ),

            "ridge_multimodal_cindex":
                ridge_cindex,

            "multimodal_penalizer":
                best_multimodal[
                    "penalizer"
                ],

            "multimodal_l1_ratio":
                best_multimodal[
                    "l1_ratio"
                ],

            "multimodal_inner_mean_cindex":
                best_multimodal[
                    "mean_inner_cindex"
                ],

            "multimodal_train_cindex":
                mm_train_cindex,

            "multimodal_outer_cindex":
                mm_val_cindex,

            "multimodal_nonzero":
                mm_nonzero,

            "clinical_penalizer":
                best_clinical[
                    "penalizer"
                ],

            "clinical_l1_ratio":
                best_clinical[
                    "l1_ratio"
                ],

            "clinical_inner_mean_cindex":
                best_clinical[
                    "mean_inner_cindex"
                ],

            "clinical_train_cindex":
                clin_train_cindex,

            "clinical_outer_cindex":
                clin_val_cindex,

            "clinical_nonzero":
                clin_nonzero,

            "multimodal_minus_ridge":
                mm_val_cindex
                -
                ridge_cindex,

            "clinical_minus_ridge":
                clin_val_cindex
                -
                ridge_cindex,

            "multimodal_minus_clinical":
                mm_val_cindex
                -
                clin_val_cindex,
        }
    )

    # -------------------------------------------------------------------------
    # OOF RECORDS
    #
    # Saved for patient-level downstream analysis/XAI, but raw fold-specific
    # risks are NOT pooled into one global C-index.
    # -------------------------------------------------------------------------

    for index in range(
        len(outer_val_df)
    ):
        oof_rows.append(
            {
                "outer_fold":
                    outer_fold,

                "subject_id":
                    outer_val_df.iloc[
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
                        outer_val_df.iloc[
                            index
                        ][
                            "grade"
                        ]
                    ),

                "ridge_log_risk":
                    float(
                        ridge_val_risk[
                            index
                        ]
                    ),

                "multimodal_elastic_net_log_risk":
                    float(
                        mm_val_risk[
                            index
                        ]
                    ),

                "clinical_elastic_net_log_risk":
                    float(
                        clin_val_risk[
                            index
                        ]
                    ),
            }
        )


# =============================================================================
# SAVE OUTER RESULTS
# =============================================================================

fold_results_df = pd.DataFrame(
    fold_rows
)

fold_results_file = (
    RESULT_DIR
    /
    "phase2_survival_nested_elastic_net_outer_results.csv"
)

fold_results_df.to_csv(
    fold_results_file,
    index=False,
)

oof_df = pd.DataFrame(
    oof_rows
)

if len(oof_df) != 419:
    raise RuntimeError(
        f"Expected 419 OOF rows, "
        f"found {len(oof_df)}"
    )

if oof_df[
    "subject_id"
].duplicated().any():
    raise RuntimeError(
        "Duplicate OOF subjects."
    )

oof_file = (
    RESULT_DIR
    /
    "phase2_survival_nested_elastic_net_oof_predictions.csv"
)

oof_df.to_csv(
    oof_file,
    index=False,
)


# =============================================================================
# SUMMARY
# =============================================================================

model_metrics = {
    "Ridge_Multimodal":
        fold_results_df[
            "ridge_multimodal_cindex"
        ]
        .to_numpy(
            dtype=np.float64
        ),

    "Multimodal_Elastic_Net":
        fold_results_df[
            "multimodal_outer_cindex"
        ]
        .to_numpy(
            dtype=np.float64
        ),

    "Clinical_Only_Elastic_Net":
        fold_results_df[
            "clinical_outer_cindex"
        ]
        .to_numpy(
            dtype=np.float64
        ),
}

summary_rows = []

for model_name, values in (
    model_metrics.items()
):
    summary_rows.append(
        {
            "model":
                model_name,

            "mean_outer_cindex":
                float(
                    np.mean(values)
                ),

            "std_outer_cindex":
                float(
                    np.std(
                        values,
                        ddof=1,
                    )
                ),

            "median_outer_cindex":
                float(
                    np.median(values)
                ),

            "minimum_outer_cindex":
                float(
                    np.min(values)
                ),

            "maximum_outer_cindex":
                float(
                    np.max(values)
                ),
        }
    )

summary_df = pd.DataFrame(
    summary_rows
)

summary_file = (
    RESULT_DIR
    /
    "phase2_survival_nested_elastic_net_summary.csv"
)

summary_df.to_csv(
    summary_file,
    index=False,
)


# =============================================================================
# FINAL OUTPUT
# =============================================================================

print()
print()
print("=" * 98)
print("NOTEBOOK 40D COMPLETE")
print("=" * 98)

print()
print("OUTER-FOLD RESULTS:")

print(
    fold_results_df[
        [
            "outer_fold",
            "ridge_multimodal_cindex",
            "multimodal_outer_cindex",
            "clinical_outer_cindex",
            "multimodal_penalizer",
            "multimodal_l1_ratio",
            "clinical_penalizer",
            "clinical_l1_ratio",
        ]
    ].to_string(
        index=False
    )
)

print()
print("PRIMARY NESTED-CV SUMMARY:")

print(
    summary_df.to_string(
        index=False
    )
)

ridge_mean = float(
    summary_df.loc[
        summary_df["model"]
        ==
        "Ridge_Multimodal",
        "mean_outer_cindex",
    ].iloc[0]
)

mm_mean = float(
    summary_df.loc[
        summary_df["model"]
        ==
        "Multimodal_Elastic_Net",
        "mean_outer_cindex",
    ].iloc[0]
)

clin_mean = float(
    summary_df.loc[
        summary_df["model"]
        ==
        "Clinical_Only_Elastic_Net",
        "mean_outer_cindex",
    ].iloc[0]
)

print()
print("=" * 98)
print("MATCHED MODEL COMPARISON")
print("=" * 98)

print(
    f"Ridge multimodal mean C-index:      "
    f"{ridge_mean:.4f}"
)

print(
    f"Multimodal Elastic-Net mean:        "
    f"{mm_mean:.4f}"
)

print(
    f"Clinical-only Elastic-Net mean:     "
    f"{clin_mean:.4f}"
)

print(
    f"Multimodal EN minus ridge:          "
    f"{mm_mean - ridge_mean:+.4f}"
)

print(
    f"Clinical EN minus ridge:            "
    f"{clin_mean - ridge_mean:+.4f}"
)

print(
    f"Multimodal EN minus clinical EN:    "
    f"{mm_mean - clin_mean:+.4f}"
)

print()
print(
    "Naive pooled raw-risk OOF C-index: "
    "NOT COMPUTED BY DESIGN"
)

print(
    "Reason: independently fitted Cox folds "
    "do not share a guaranteed common raw-risk scale."
)

print()
print("Saved:")
print(fold_results_file)
print(summary_file)
print(oof_file)

print()
print("Frozen test split/cache accessed: NO")
print(
    "Outer validation used for hyperparameter selection: NO"
)
print(
    "These are development nested-CV estimates, "
    "not external test results."
)
print("=" * 98)
