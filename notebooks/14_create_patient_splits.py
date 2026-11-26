from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MASTER_PATH = (
    PROJECT_ROOT
    / "clinical"
    / "UCSF_PDGM_Clean_495_Patient_Master.xlsx"
)

SPLIT_DIR = PROJECT_ROOT / "splits"

SPLIT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# LOAD MASTER DATA
# ============================================================

master = pd.read_excel(
    MASTER_PATH,
    sheet_name="Patient_Master_495"
)

print("=" * 80)
print("UCSF-PDGM PATIENT-LEVEL DATA SPLIT")
print("=" * 80)

print("Total patients:", len(master))
print()


# ============================================================
# BASIC VALIDATION
# ============================================================

if master["subject_id"].duplicated().any():

    duplicates = master.loc[
        master["subject_id"].duplicated(),
        "subject_id"
    ]

    raise ValueError(
        "Duplicate patient IDs found:\n"
        + duplicates.to_string()
    )


# ============================================================
# PRIMARY STRATIFICATION TARGET
# ============================================================

# Grade is highly imbalanced in this dataset:
# Grade 2 / Grade 3 / Grade 4
#
# We therefore preserve grade distribution across splits.

master["grade_strata"] = (
    master["grade"]
    .fillna("Unknown")
    .astype(str)
)


# ============================================================
# FIRST SPLIT
# 70% TRAIN
# 30% TEMP
# ============================================================

train_df, temp_df = train_test_split(
    master,
    test_size=0.30,
    random_state=42,
    stratify=master["grade_strata"]
)


# ============================================================
# SECOND SPLIT
# TEMP → VALIDATION + TEST
#
# 15% VALIDATION
# 15% TEST
# ============================================================

val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    random_state=42,
    stratify=temp_df["grade_strata"]
)


# ============================================================
# REMOVE INTERNAL STRATIFICATION COLUMN
# ============================================================

for df in [train_df, val_df, test_df]:

    df.drop(
        columns=["grade_strata"],
        inplace=True
    )


# ============================================================
# SORT BY PATIENT ID
# ============================================================

train_df = train_df.sort_values(
    "subject_id"
).reset_index(drop=True)

val_df = val_df.sort_values(
    "subject_id"
).reset_index(drop=True)

test_df = test_df.sort_values(
    "subject_id"
).reset_index(drop=True)


# ============================================================
# CHECK NO PATIENT OVERLAP
# ============================================================

train_ids = set(train_df["subject_id"])
val_ids = set(val_df["subject_id"])
test_ids = set(test_df["subject_id"])


if train_ids & val_ids:
    raise ValueError(
        "Patient leakage: Train ∩ Validation is not empty."
    )

if train_ids & test_ids:
    raise ValueError(
        "Patient leakage: Train ∩ Test is not empty."
    )

if val_ids & test_ids:
    raise ValueError(
        "Patient leakage: Validation ∩ Test is not empty."
    )


# ============================================================
# CHECK TOTAL
# ============================================================

total = (
    len(train_df)
    + len(val_df)
    + len(test_df)
)

if total != len(master):

    raise ValueError(
        f"Split total mismatch: "
        f"{total} != {len(master)}"
    )


# ============================================================
# SAVE SPLITS
# ============================================================

train_path = SPLIT_DIR / "train.csv"
val_path = SPLIT_DIR / "validation.csv"
test_path = SPLIT_DIR / "test.csv"

train_df.to_csv(
    train_path,
    index=False
)

val_df.to_csv(
    val_path,
    index=False
)

test_df.to_csv(
    test_path,
    index=False
)


# ============================================================
# PRINT SUMMARY
# ============================================================

def print_distribution(name, df):

    print()
    print(name)
    print("-" * 50)

    print("Patients:", len(df))

    print(
        "Grade distribution:"
    )

    print(
        df["grade"]
        .value_counts(dropna=False)
        .sort_index()
        .to_string()
    )


print()
print("=" * 80)
print("SPLIT SUMMARY")
print("=" * 80)

print_distribution(
    "TRAIN",
    train_df
)

print_distribution(
    "VALIDATION",
    val_df
)

print_distribution(
    "TEST",
    test_df
)


# ============================================================
# SURVIVAL DISTRIBUTION CHECK
# ============================================================

print()
print("=" * 80)
print("SURVIVAL STATUS DISTRIBUTION")
print("=" * 80)

for name, df in [
    ("TRAIN", train_df),
    ("VALIDATION", val_df),
    ("TEST", test_df)
]:

    print()
    print(name)

    print(
        df["survival_status"]
        .value_counts(dropna=False)
        .sort_index()
        .to_string()
    )


# ============================================================
# FINAL SUMMARY
# ============================================================

print()
print("=" * 80)
print("FINAL SPLIT")
print("=" * 80)

print(
    f"Train      : {len(train_df)} "
    f"({len(train_df)/len(master)*100:.2f}%)"
)

print(
    f"Validation : {len(val_df)} "
    f"({len(val_df)/len(master)*100:.2f}%)"
)

print(
    f"Test       : {len(test_df)} "
    f"({len(test_df)/len(master)*100:.2f}%)"
)

print(
    f"Total      : {total}"
)

print()
print("Patient overlap check: PASSED")
print()
print("Files created:")
print(train_path)
print(val_path)
print(test_path)
