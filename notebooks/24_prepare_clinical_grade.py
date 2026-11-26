from pathlib import Path

import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MASTER_PATH = (
    PROJECT_ROOT
    / "clinical"
    / "UCSF_PDGM_Clean_495_Patient_Master.xlsx"
)

SPLIT_ROOT = PROJECT_ROOT / "splits"

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "clinical_processed"
)

OUTPUT_ROOT.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# LOAD MASTER + SPLITS
# ============================================================

print("=" * 80)
print("PREPARING CLINICAL DATA FOR GRADE PREDICTION")
print("=" * 80)

master = pd.read_excel(
    MASTER_PATH,
    sheet_name="Patient_Master_495"
)

train_ids = pd.read_csv(
    SPLIT_ROOT / "train.csv"
)["subject_id"]

val_ids = pd.read_csv(
    SPLIT_ROOT / "validation.csv"
)["subject_id"]

test_ids = pd.read_csv(
    SPLIT_ROOT / "test.csv"
)["subject_id"]


# ============================================================
# FEATURE DEFINITIONS
# ============================================================

TARGET = "grade"

NUMERIC_FEATURES = [
    "age",
]

CATEGORICAL_FEATURES = [
    "sex",
    "mgmt",
    "idh",
    "one_p_19q",
    "eor",
    "biopsy_prior_to_imaging",
]

FEATURES = (
    NUMERIC_FEATURES
    + CATEGORICAL_FEATURES
)


# ============================================================
# VALIDATE COLUMNS
# ============================================================

required_columns = (
    FEATURES
    + [TARGET, "subject_id"]
)

missing_columns = [
    c
    for c in required_columns
    if c not in master.columns
]

if missing_columns:

    raise ValueError(
        "Missing required columns:\n"
        + "\n".join(missing_columns)
    )


# ============================================================
# SELECT ONLY REQUIRED DATA
# ============================================================

clinical = master[
    ["subject_id"]
    + FEATURES
    + [TARGET]
].copy()


# ============================================================
# CHECK TARGET
# ============================================================

if clinical[TARGET].isna().any():

    raise ValueError(
        "Grade target contains missing values."
    )


if not set(
    clinical[TARGET].unique()
).issubset({2, 3, 4}):

    raise ValueError(
        "Unexpected grade values: "
        + str(
            sorted(
                clinical[TARGET].unique()
            )
        )
    )


# ============================================================
# SPLIT PATIENTS
# ============================================================

train_df = clinical[
    clinical["subject_id"].isin(train_ids)
].copy()

val_df = clinical[
    clinical["subject_id"].isin(val_ids)
].copy()

test_df = clinical[
    clinical["subject_id"].isin(test_ids)
].copy()


# ============================================================
# CHECK COUNTS
# ============================================================

print()
print("Dataset sizes")
print("-" * 60)

print("Train:", len(train_df))
print("Validation:", len(val_df))
print("Test:", len(test_df))


if len(train_df) != 346:
    raise ValueError(
        f"Expected 346 train patients, "
        f"found {len(train_df)}"
    )

if len(val_df) != 74:
    raise ValueError(
        f"Expected 74 validation patients, "
        f"found {len(val_df)}"
    )

if len(test_df) != 75:
    raise ValueError(
        f"Expected 75 test patients, "
        f"found {len(test_df)}"
    )


# ============================================================
# CHECK OVERLAP
# ============================================================

train_set = set(train_df["subject_id"])
val_set = set(val_df["subject_id"])
test_set = set(test_df["subject_id"])


assert not train_set & val_set
assert not train_set & test_set
assert not val_set & test_set


# ============================================================
# SHOW MISSINGNESS
# ============================================================

print()
print("=" * 80)
print("MISSING VALUES")
print("=" * 80)

for feature in FEATURES:

    print(
        f"{feature}: "
        f"{clinical[feature].isna().sum()} missing"
    )


# ============================================================
# PREPROCESSOR
# ============================================================

numeric_pipeline = Pipeline([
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
])


categorical_pipeline = Pipeline([
    (
        "imputer",
        SimpleImputer(
            strategy="most_frequent"
        )
    ),

    (
        "onehot",
        OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        )
    ),
])


preprocessor = ColumnTransformer([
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
])


# ============================================================
# FIT ON TRAIN ONLY
# ============================================================

X_train = train_df[
    FEATURES
]

X_val = val_df[
    FEATURES
]

X_test = test_df[
    FEATURES
]

y_train = train_df[
    TARGET
].astype(int)

y_val = val_df[
    TARGET
].astype(int)

y_test = test_df[
    TARGET
].astype(int)


print()
print("=" * 80)
print("FITTING PREPROCESSOR ON TRAINING SET ONLY")
print("=" * 80)

X_train_processed = preprocessor.fit_transform(
    X_train
)

X_val_processed = preprocessor.transform(
    X_val
)

X_test_processed = preprocessor.transform(
    X_test
)


# ============================================================
# FEATURE NAMES
# ============================================================

feature_names = (
    preprocessor
    .get_feature_names_out()
)


print(
    "Processed feature count:",
    len(feature_names)
)


# ============================================================
# SAVE PROCESSED DATA
# ============================================================

train_processed = pd.DataFrame(
    X_train_processed,
    columns=feature_names
)

val_processed = pd.DataFrame(
    X_val_processed,
    columns=feature_names
)

test_processed = pd.DataFrame(
    X_test_processed,
    columns=feature_names
)


train_processed["subject_id"] = (
    train_df["subject_id"]
    .values
)

train_processed["grade"] = (
    y_train.values
)

val_processed["subject_id"] = (
    val_df["subject_id"]
    .values
)

val_processed["grade"] = (
    y_val.values
)

test_processed["subject_id"] = (
    test_df["subject_id"]
    .values
)

test_processed["grade"] = (
    y_test.values
)


# Put ID and target first
def reorder_columns(df):

    cols = list(df.columns)

    feature_cols = [
        c
        for c in cols
        if c not in [
            "subject_id",
            "grade"
        ]
    ]

    return df[
        ["subject_id"]
        + feature_cols
        + ["grade"]
    ]


train_processed = reorder_columns(
    train_processed
)

val_processed = reorder_columns(
    val_processed
)

test_processed = reorder_columns(
    test_processed
)


# ============================================================
# SAVE
# ============================================================

train_path = (
    OUTPUT_ROOT
    / "train_grade.csv"
)

val_path = (
    OUTPUT_ROOT
    / "validation_grade.csv"
)

test_path = (
    OUTPUT_ROOT
    / "test_grade.csv"
)


train_processed.to_csv(
    train_path,
    index=False
)

val_processed.to_csv(
    val_path,
    index=False
)

test_processed.to_csv(
    test_path,
    index=False
)


# ============================================================
# SAVE FEATURE INFORMATION
# ============================================================

feature_info = pd.DataFrame({
    "feature": FEATURES
})

feature_info.to_csv(
    OUTPUT_ROOT
    / "grade_input_features.csv",
    index=False
)


# ============================================================
# TARGET DISTRIBUTIONS
# ============================================================

print()
print("=" * 80)
print("GRADE DISTRIBUTION")
print("=" * 80)

for name, df in [
    ("TRAIN", train_df),
    ("VALIDATION", val_df),
    ("TEST", test_df),
]:

    print()
    print(name)

    print(
        df["grade"]
        .value_counts()
        .sort_index()
        .to_string()
    )


# ============================================================
# FINAL
# ============================================================

print()
print("=" * 80)
print("CLINICAL GRADE PREPARATION COMPLETE")
print("=" * 80)

print(
    "Processed feature count:",
    len(feature_names)
)

print()
print("Created:")

print(train_path)
print(val_path)
print(test_path)

print(
    OUTPUT_ROOT
    / "grade_input_features.csv"
)
