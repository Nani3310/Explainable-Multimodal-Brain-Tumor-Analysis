from pathlib import Path
import pandas as pd


# =============================================================================
# CONFIG
# =============================================================================

PROJECT_ROOT = Path.home() / "Desktop" / "Project_Brain_Tumor"

MASTER_FILE = (
    PROJECT_ROOT
    / "clinical"
    / "UCSF_PDGM_Clean_495_Patient_Master.xlsx"
)

PREPROCESSED_DIR = PROJECT_ROOT / "preprocessed"
SPLIT_DIR = PROJECT_ROOT / "splits"

OUTPUT_DIR = PROJECT_ROOT / "clinical_processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "mri_grade_index.csv"

TRAIN_SPLIT = SPLIT_DIR / "train_FROZEN.csv"
VAL_SPLIT = SPLIT_DIR / "validation_FROZEN.csv"
TEST_SPLIT = SPLIT_DIR / "test_FROZEN.csv"


# =============================================================================
# HELPERS
# =============================================================================

def load_split_ids(path):
    df = pd.read_csv(path)

    if "subject_id" not in df.columns:
        raise ValueError(
            f"'subject_id' column not found in {path}\n"
            f"Available columns: {list(df.columns)}"
        )

    return set(
        df["subject_id"]
        .astype(str)
        .str.strip()
        .tolist()
    )


def assign_split(subject_id, train_ids, val_ids, test_ids):

    if subject_id in train_ids:
        return "train"

    if subject_id in val_ids:
        return "validation"

    if subject_id in test_ids:
        return "test"

    return None


# =============================================================================
# START
# =============================================================================

print("=" * 80)
print("PREPARING MRI-ONLY GRADE INDEX")
print("=" * 80)


# =============================================================================
# LOAD MASTER DATA
# =============================================================================

df = pd.read_excel(
    MASTER_FILE,
    sheet_name="Patient_Master_495"
)

print(f"Master rows: {len(df)}")

required_columns = [
    "subject_id",
    "grade",
]

for column in required_columns:

    if column not in df.columns:
        raise ValueError(
            f"Required column missing: {column}"
        )


# =============================================================================
# CLEAN DATA
# =============================================================================

df["subject_id"] = (
    df["subject_id"]
    .astype(str)
    .str.strip()
)

df["grade"] = pd.to_numeric(
    df["grade"],
    errors="coerce"
)

if df["grade"].isna().any():
    raise ValueError(
        "Missing or invalid grade values detected."
    )

df["grade"] = df["grade"].astype(int)

valid_grades = {2, 3, 4}

invalid_grades = (
    set(df["grade"].unique())
    - valid_grades
)

if invalid_grades:
    raise ValueError(
        f"Unexpected grades detected: {invalid_grades}"
    )

if df["subject_id"].duplicated().any():
    raise ValueError(
        "Duplicate subject IDs detected in master data."
    )


# =============================================================================
# LOAD FROZEN SPLITS
# =============================================================================

train_ids = load_split_ids(TRAIN_SPLIT)
val_ids = load_split_ids(VAL_SPLIT)
test_ids = load_split_ids(TEST_SPLIT)

print()
print("Frozen split IDs:")
print(f"Train:      {len(train_ids)}")
print(f"Validation: {len(val_ids)}")
print(f"Test:       {len(test_ids)}")


# =============================================================================
# VERIFY NO SPLIT LEAKAGE
# =============================================================================

if train_ids & val_ids:
    raise ValueError(
        "Train-validation overlap detected."
    )

if train_ids & test_ids:
    raise ValueError(
        "Train-test overlap detected."
    )

if val_ids & test_ids:
    raise ValueError(
        "Validation-test overlap detected."
    )

print("Split overlap check: PASSED")


# =============================================================================
# ASSIGN SPLITS
# =============================================================================

df["split"] = df["subject_id"].apply(
    lambda x: assign_split(
        x,
        train_ids,
        val_ids,
        test_ids
    )
)

missing_split = df[
    df["split"].isna()
]

if len(missing_split) > 0:

    print()
    print("Subjects not found in frozen split:")

    print(
        missing_split[
            ["subject_id"]
        ].to_string(index=False)
    )

    raise ValueError(
        "Some master subjects are missing from frozen splits."
    )


# =============================================================================
# BUILD MRI INDEX
# =============================================================================

records = []
failures = []

print()
print("=" * 80)
print("VERIFYING PREPROCESSED MRI FILES")
print("=" * 80)

for count, (_, row) in enumerate(
    df.iterrows(),
    start=1
):

    subject_id = row["subject_id"]

    patient_dir = (
        PREPROCESSED_DIR
        / subject_id
    )

    paths = {
        "t1_path":
            patient_dir / "T1.nii.gz",

        "t1c_path":
            patient_dir / "T1C.nii.gz",

        "t2_path":
            patient_dir / "T2.nii.gz",

        "flair_path":
            patient_dir / "FLAIR.nii.gz",
    }

    missing = [
        str(path)
        for path in paths.values()
        if not path.exists()
    ]

    if missing:

        failures.append({
            "subject_id": subject_id,
            "missing_files":
                " | ".join(missing)
        })

        continue

    records.append({
        "subject_id":
            subject_id,

        "grade":
            int(row["grade"]),

        "split":
            row["split"],

        "t1_path":
            str(paths["t1_path"]),

        "t1c_path":
            str(paths["t1c_path"]),

        "t2_path":
            str(paths["t2_path"]),

        "flair_path":
            str(paths["flair_path"]),
    })

    if count % 50 == 0:
        print(
            f"Verified {count}/{len(df)}"
        )


# =============================================================================
# VERIFY RESULTS
# =============================================================================

print()
print("=" * 80)
print("MRI FILE VERIFICATION")
print("=" * 80)

print(
    f"Subjects checked : {len(df)}"
)

print(
    f"Complete MRI     : {len(records)}"
)

print(
    f"Failed           : {len(failures)}"
)


if failures:

    failure_file = (
        OUTPUT_DIR
        / "mri_grade_index_failures.csv"
    )

    pd.DataFrame(
        failures
    ).to_csv(
        failure_file,
        index=False
    )

    print()
    print("Failure details saved to:")
    print(failure_file)

    for failure in failures[:10]:

        print(
            failure["subject_id"],
            "->",
            failure["missing_files"]
        )

    raise RuntimeError(
        "Missing preprocessed MRI files detected."
    )


# =============================================================================
# SAVE INDEX
# =============================================================================

index_df = pd.DataFrame(records)

index_df.to_csv(
    OUTPUT_FILE,
    index=False
)


# =============================================================================
# SPLIT DISTRIBUTION
# =============================================================================

print()
print("=" * 80)
print("MRI GRADE DATASET DISTRIBUTION")
print("=" * 80)

for split in [
    "train",
    "validation",
    "test",
]:

    part = index_df[
        index_df["split"] == split
    ]

    distribution = (
        part["grade"]
        .value_counts()
        .sort_index()
        .to_dict()
    )

    print()
    print(
        f"{split.upper()}"
    )

    print(
        f"N = {len(part)}"
    )

    print(
        f"Grade distribution = "
        f"{distribution}"
    )


# =============================================================================
# FINAL SANITY CHECK
# =============================================================================

train_n = (
    index_df["split"]
    .eq("train")
    .sum()
)

val_n = (
    index_df["split"]
    .eq("validation")
    .sum()
)

test_n = (
    index_df["split"]
    .eq("test")
    .sum()
)

assert train_n == 346
assert val_n == 74
assert test_n == 75

assert len(index_df) == 495


# =============================================================================
# OUTPUT
# =============================================================================

print()
print("=" * 80)
print("MRI-ONLY GRADE PREPARATION COMPLETE")
print("=" * 80)

print()
print("Saved index:")
print(OUTPUT_FILE)

print()
print("Total subjects:")
print(len(index_df))

print()
print("MRI inputs:")
print("T1 + T1C + T2 + FLAIR")

print()
print("Target:")
print("Grade 2 / Grade 3 / Grade 4")

print()
print("Segmentation mask used as input: NO")
print("Clinical variables used as input: NO")
print("New MRI copies created: NO")

print()
print("=" * 80)
