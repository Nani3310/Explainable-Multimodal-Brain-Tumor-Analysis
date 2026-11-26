from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
import joblib


# =============================================================================
# CONFIG
# =============================================================================

PROJECT_ROOT = Path.home() / "Desktop" / "Project_Brain_Tumor"

MASTER_FILE = PROJECT_ROOT / "clinical"/ "UCSF_PDGM_Clean_495_Patient_Master.xlsx"

SPLIT_DIR = PROJECT_ROOT / "splits"
OUTPUT_DIR = PROJECT_ROOT / "clinical_processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_IDS_FILE = SPLIT_DIR / "train_FROZEN.csv"
VAL_IDS_FILE = SPLIT_DIR / "validation_FROZEN.csv"
TEST_IDS_FILE = SPLIT_DIR / "test_FROZEN.csv"

PREPROCESSOR_FILE = OUTPUT_DIR / "survival_preprocessor.pkl"
FEATURE_NAMES_FILE = OUTPUT_DIR / "survival_input_features.csv"


# =============================================================================
# COLUMNS
# =============================================================================

ID_COL = "subject_id"

TIME_COL = "os"
EVENT_COL = "survival_status"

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
# HELPERS
# =============================================================================

def load_ids(path):
    split_df = pd.read_csv(path)

    if "subject_id" not in split_df.columns:
        raise ValueError(
            f"'subject_id' column not found in {path}. "
            f"Available columns: {list(split_df.columns)}"
        )

    ids = (
        split_df["subject_id"]
        .astype(str)
        .str.strip()
    )

    return set(ids.tolist())


def clean_binary_event(series):
    """
    Converts survival_status to integer event indicator:
      1 = event/death
      0 = censored/alive
    """
    return pd.to_numeric(series, errors="coerce").astype("Int64")


# =============================================================================
# LOAD MASTER DATA
# =============================================================================

print("=" * 80)
print("PREPARING CLINICAL-ONLY SURVIVAL DATA")
print("=" * 80)

df = pd.read_excel(MASTER_FILE, sheet_name="Patient_Master_495")

print(f"Loaded rows: {len(df)}")

required_columns = [
    ID_COL,
    TIME_COL,
    EVENT_COL,
] + NUMERIC_FEATURES + CATEGORICAL_FEATURES

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )


# =============================================================================
# BASIC CLEANING
# =============================================================================

df[ID_COL] = df[ID_COL].astype(str).str.strip()

df[TIME_COL] = pd.to_numeric(df[TIME_COL], errors="coerce")
df[EVENT_COL] = clean_binary_event(df[EVENT_COL])

# Keep only valid survival outcomes.
before = len(df)

df = df[
    df[TIME_COL].notna() &
    df[EVENT_COL].notna()
].copy()

after = len(df)

print(f"Rows removed because survival outcome was missing: {before - after}")
print(f"Rows available for survival analysis: {after}")

# Sanity check event values
invalid_events = sorted(
    set(df[EVENT_COL].dropna().astype(int).unique()) - {0, 1}
)

if invalid_events:
    raise ValueError(
        f"Unexpected survival_status values: {invalid_events}"
    )


# =============================================================================
# LOAD FROZEN SPLITS
# =============================================================================

train_ids = load_ids(TRAIN_IDS_FILE)
val_ids = load_ids(VAL_IDS_FILE)
test_ids = load_ids(TEST_IDS_FILE)

print()
print("Frozen split IDs:")
print(f"Train IDs: {len(train_ids)}")
print(f"Validation IDs: {len(val_ids)}")
print(f"Test IDs: {len(test_ids)}")


# =============================================================================
# CHECK SPLIT OVERLAP
# =============================================================================

if train_ids & val_ids:
    raise ValueError("Train/validation overlap detected.")

if train_ids & test_ids:
    raise ValueError("Train/test overlap detected.")

if val_ids & test_ids:
    raise ValueError("Validation/test overlap detected.")


# =============================================================================
# ASSIGN SPLITS
# =============================================================================

def assign_split(subject_id):
    if subject_id in train_ids:
        return "train"
    if subject_id in val_ids:
        return "validation"
    if subject_id in test_ids:
        return "test"
    return None


df["split"] = df[ID_COL].apply(assign_split)

# Keep only patients belonging to frozen split
df = df[df["split"].notna()].copy()


# =============================================================================
# REPORT SURVIVAL DISTRIBUTION
# =============================================================================

print()
print("=" * 80)
print("SURVIVAL DATA DISTRIBUTION")
print("=" * 80)

for split_name in ["train", "validation", "test"]:
    part = df[df["split"] == split_name]

    events = int(part[EVENT_COL].sum())
    total = len(part)

    print(
        f"{split_name:12s}: "
        f"N={total:3d}, "
        f"events={events:3d}, "
        f"censored={total-events:3d}"
    )


# =============================================================================
# PREPROCESSOR
# =============================================================================

numeric_pipeline = Pipeline([
    (
        "imputer",
        SimpleImputer(strategy="median")
    ),
    (
        "scaler",
        StandardScaler()
    ),
])

categorical_pipeline = Pipeline([
    (
        "imputer",
        SimpleImputer(strategy="most_frequent")
    ),
    (
        "onehot",
        OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        )
    ),
])

preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
    ],
    remainder="drop",
)


# =============================================================================
# TRAIN/VAL/TEST TABLES
# =============================================================================

train_df = df[df["split"] == "train"].copy()
val_df = df[df["split"] == "validation"].copy()
test_df = df[df["split"] == "test"].copy()

X_train_raw = train_df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
X_val_raw = val_df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
X_test_raw = test_df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]

print()
print("Fitting preprocessing on TRAIN only...")

X_train = preprocessor.fit_transform(X_train_raw)
X_val = preprocessor.transform(X_val_raw)
X_test = preprocessor.transform(X_test_raw)


# =============================================================================
# FEATURE NAMES
# =============================================================================

feature_names = preprocessor.get_feature_names_out()

print()
print(f"Number of processed features: {len(feature_names)}")

for name in feature_names:
    print(f"  {name}")


# =============================================================================
# BUILD SURVIVAL DATAFRAMES
# =============================================================================

def build_output_dataframe(part, X):
    out = pd.DataFrame(
        X,
        columns=feature_names,
        index=part.index
    )

    out.insert(
        0,
        ID_COL,
        part[ID_COL].values
    )

    out.insert(
        1,
        TIME_COL,
        part[TIME_COL].values
    )

    out.insert(
        2,
        EVENT_COL,
        part[EVENT_COL].astype(int).values
    )

    return out.reset_index(drop=True)


train_out = build_output_dataframe(train_df, X_train)
val_out = build_output_dataframe(val_df, X_val)
test_out = build_output_dataframe(test_df, X_test)


# =============================================================================
# SAVE
# =============================================================================

train_path = OUTPUT_DIR / "train_survival.csv"
val_path = OUTPUT_DIR / "validation_survival.csv"
test_path = OUTPUT_DIR / "test_survival.csv"

train_out.to_csv(train_path, index=False)
val_out.to_csv(val_path, index=False)
test_out.to_csv(test_path, index=False)

joblib.dump(preprocessor, PREPROCESSOR_FILE)

pd.DataFrame({
    "feature_name": feature_names
}).to_csv(
    FEATURE_NAMES_FILE,
    index=False
)


# =============================================================================
# FINAL CHECKS
# =============================================================================

print()
print("=" * 80)
print("FINAL OUTPUT")
print("=" * 80)

print(f"Train:      {len(train_out)}")
print(f"Validation: {len(val_out)}")
print(f"Test:       {len(test_out)}")

print()
print("Event counts:")

print(
    "Train:",
    train_out[EVENT_COL].value_counts().sort_index().to_dict()
)

print(
    "Validation:",
    val_out[EVENT_COL].value_counts().sort_index().to_dict()
)

print(
    "Test:",
    test_out[EVENT_COL].value_counts().sort_index().to_dict()
)

print()
print("Saved:")
print(train_path)
print(val_path)
print(test_path)
print(PREPROCESSOR_FILE)
print(FEATURE_NAMES_FILE)

print()
print("=" * 80)
print("CLINICAL SURVIVAL PREPARATION COMPLETE")
print("=" * 80)
