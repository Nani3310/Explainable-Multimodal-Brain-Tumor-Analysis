from pathlib import Path

import pandas as pd
import numpy as np


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MASTER_PATH = (
    PROJECT_ROOT
    / "clinical"
    / "UCSF_PDGM_Clean_495_Patient_Master.xlsx"
)

RESULT_ROOT = PROJECT_ROOT / "results"

RESULT_ROOT.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# LOAD MASTER
# ============================================================

print("=" * 80)
print("UCSF-PDGM CLINICAL FEATURE AUDIT")
print("=" * 80)

df = pd.read_excel(
    MASTER_PATH,
    sheet_name="Patient_Master_495"
)

print()
print("Rows:", len(df))
print("Columns:", len(df.columns))


# ============================================================
# BASIC INFORMATION
# ============================================================

print()
print("=" * 80)
print("ALL COLUMNS")
print("=" * 80)

for i, col in enumerate(df.columns, start=1):

    print(
        f"{i:02d}. {col}"
    )


# ============================================================
# DATA TYPE + MISSINGNESS
# ============================================================

audit_rows = []

for col in df.columns:

    missing = int(
        df[col].isna().sum()
    )

    non_missing = int(
        df[col].notna().sum()
    )

    unique = int(
        df[col].nunique(
            dropna=True
        )
    )

    dtype = str(
        df[col].dtype
    )

    audit_rows.append({

        "feature":
            col,

        "dtype":
            dtype,

        "non_missing":
            non_missing,

        "missing":
            missing,

        "missing_percent":
            round(
                100 * missing / len(df),
                2
            ),

        "unique_values":
            unique,
    })


audit_df = pd.DataFrame(
    audit_rows
)


# ============================================================
# PRINT FEATURE AUDIT
# ============================================================

print()
print("=" * 80)
print("FEATURE COMPLETENESS")
print("=" * 80)

print(
    audit_df.to_string(
        index=False
    )
)


# ============================================================
# IMPORTANT CLINICAL COLUMNS
# ============================================================

candidate_features = [

    "age",

    "sex",

    "grade",

    "mgmt",

    "mgmt_index",

    "idh",

    "one_p_19q",

    "eor",

    "biopsy_prior_to_imaging",

    "os",

    "survival_status",

]


print()
print("=" * 80)
print("CANDIDATE CLINICAL FEATURES")
print("=" * 80)


for col in candidate_features:

    if col not in df.columns:

        print(
            f"\n{col}: NOT FOUND"
        )

        continue

    print()
    print(
        f"{col}"
    )

    print(
        "-" * len(col)
    )

    print(
        "dtype:",
        df[col].dtype
    )

    print(
        "missing:",
        df[col].isna().sum()
    )

    print(
        "unique:",
        df[col].nunique(
            dropna=True
        )
    )

    print(
        "values:"
    )

    print(
        df[col]
        .value_counts(
            dropna=False
        )
        .head(20)
        .to_string()
    )


# ============================================================
# GRADE TARGET AUDIT
# ============================================================

if "grade" in df.columns:

    print()
    print("=" * 80)
    print("GRADE TARGET DISTRIBUTION")
    print("=" * 80)

    grade_counts = (
        df["grade"]
        .value_counts(
            dropna=False
        )
        .sort_index()
    )

    print(
        grade_counts.to_string()
    )


# ============================================================
# SURVIVAL TARGET AUDIT
# ============================================================

if "os" in df.columns:

    print()
    print("=" * 80)
    print("OVERALL SURVIVAL AUDIT")
    print("=" * 80)

    print(
        df["os"]
        .describe()
        .to_string()
    )


if "survival_status" in df.columns:

    print()

    print(
        "Survival status:"
    )

    print(
        df["survival_status"]
        .value_counts(
            dropna=False
        )
        .sort_index()
        .to_string()
    )


# ============================================================
# CORRELATION FOR NUMERIC FEATURES
# ============================================================

numeric_df = df.select_dtypes(
    include=[np.number]
)

if not numeric_df.empty:

    corr = numeric_df.corr(
        numeric_only=True
    )

    corr_path = (
        RESULT_ROOT
        / "clinical_numeric_correlation.csv"
    )

    corr.to_csv(
        corr_path
    )

    print()
    print(
        "Numeric correlation saved:"
    )

    print(
        corr_path
    )


# ============================================================
# SAVE FULL AUDIT
# ============================================================

audit_path = (
    RESULT_ROOT
    / "clinical_feature_audit.csv"
)

audit_df.to_csv(
    audit_path,
    index=False
)

print()
print("=" * 80)
print("AUDIT COMPLETE")
print("=" * 80)

print(
    "Saved:",
    audit_path
)
