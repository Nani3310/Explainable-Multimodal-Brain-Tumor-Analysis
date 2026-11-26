from pathlib import Path

import numpy as np
import pandas as pd


# =============================================================================
# CONFIG
# =============================================================================

PROJECT_ROOT = (
    Path.home()
    / "Desktop"
    / "Project_Brain_Tumor"
)

MASTER_FILE = (
    PROJECT_ROOT
    / "clinical"
    / "UCSF_PDGM_Clean_495_Patient_Master.xlsx"
)

MASTER_SHEET = "Patient_Master_495"

MRI_GRADE_INDEX = (
    PROJECT_ROOT
    / "clinical_processed"
    / "mri_grade_index.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "clinical_processed"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

OUTPUT_FILE = (
    OUTPUT_DIR
    / "mri_survival_index.csv"
)

SUMMARY_FILE = (
    PROJECT_ROOT
    / "results"
    / "mri_survival_dataset_summary.csv"
)


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def normalize_name(name):
    """
    Convert column names to a simple normalized representation.
    """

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
    required=True,
):
    """
    Find a column using several possible names.
    """

    normalized_map = {
        normalize_name(column): column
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

    if required:

        raise RuntimeError(
            "Could not find column. Tried: "
            f"{candidate_names}\n\n"
            f"Available columns:\n"
            f"{list(dataframe.columns)}"
        )

    return None


def normalize_event_status(value):
    """
    Convert survival-status representation to:

        1 = event/death observed
        0 = censored/alive

    Handles numeric and common text encodings.
    """

    if pd.isna(value):

        return np.nan


    # -------------------------------------------------------------------------
    # Numeric
    # -------------------------------------------------------------------------

    if isinstance(
        value,
        (
            int,
            float,
            np.integer,
            np.floating,
        )
    ):

        value_float = float(
            value
        )

        if value_float == 1:

            return 1

        if value_float == 0:

            return 0


    # -------------------------------------------------------------------------
    # Text
    # -------------------------------------------------------------------------

    text = (
        str(value)
        .strip()
        .lower()
    )


    EVENT_VALUES = {
        "1",
        "dead",
        "deceased",
        "death",
        "died",
        "event",
        "yes",
        "true",
    }


    CENSORED_VALUES = {
        "0",
        "alive",
        "living",
        "censored",
        "no",
        "false",
    }


    if text in EVENT_VALUES:

        return 1


    if text in CENSORED_VALUES:

        return 0


    raise ValueError(
        f"Unknown survival_status value: {value}"
    )


# =============================================================================
# HEADER
# =============================================================================

print(
    "=" * 80
)

print(
    "NOTEBOOK 30 — MRI-ONLY SURVIVAL DATA PREPARATION"
)

print(
    "=" * 80
)


# =============================================================================
# LOAD MRI INDEX
# =============================================================================

print()

print(
    "Loading MRI index..."
)


mri_df = pd.read_csv(
    MRI_GRADE_INDEX
)


print(
    f"MRI index rows: {len(mri_df)}"
)


required_mri_columns = [
    "subject_id",
    "split",
    "t1_path",
    "t1c_path",
    "t2_path",
    "flair_path",
]


missing_mri_columns = [
    column
    for column in required_mri_columns
    if column not in mri_df.columns
]


if missing_mri_columns:

    raise RuntimeError(
        f"Missing MRI columns: "
        f"{missing_mri_columns}"
    )


mri_df[
    "subject_id"
] = (
    mri_df[
        "subject_id"
    ]
    .astype(str)
    .str.strip()
)


# =============================================================================
# LOAD MASTER CLINICAL WORKBOOK
# =============================================================================

print()

print(
    "Loading master workbook..."
)


master_df = pd.read_excel(
    MASTER_FILE,
    sheet_name=MASTER_SHEET
)


print(
    f"Master workbook rows: {len(master_df)}"
)


# =============================================================================
# IDENTIFY REQUIRED COLUMNS
# =============================================================================

subject_column = find_column(

    master_df,

    [
        "subject_id",
        "subject id",
        "patient_id",
        "patient id",
    ],
)


os_column = find_column(

    master_df,

    [
        "os",
        "overall_survival",
        "overall survival",
        "overall_survival_days",
        "overall survival days",
        "survival_time",
    ],
)


event_column = find_column(

    master_df,

    [
        "survival_status",
        "survival status",
        "event",
        "death_event",
        "death event",
        "vital_status",
        "vital status",
    ],
)


print()

print(
    "Detected columns:"
)

print(
    f"Subject ID:      {subject_column}"
)

print(
    f"Overall survival: {os_column}"
)

print(
    f"Event status:     {event_column}"
)


# =============================================================================
# PREPARE SURVIVAL TABLE
# =============================================================================

survival_df = master_df[
    [
        subject_column,
        os_column,
        event_column,
    ]
].copy()


survival_df.columns = [
    "subject_id",
    "os",
    "survival_status_raw",
]


survival_df[
    "subject_id"
] = (
    survival_df[
        "subject_id"
    ]
    .astype(str)
    .str.strip()
)


# =============================================================================
# OS NUMERIC CONVERSION
# =============================================================================

survival_df[
    "os"
] = pd.to_numeric(

    survival_df[
        "os"
    ],

    errors="coerce"
)


# =============================================================================
# EVENT CONVERSION
# =============================================================================

print()

print(
    "Raw survival-status values:"
)

print(
    survival_df[
        "survival_status_raw"
    ]
    .value_counts(
        dropna=False
    )
)


survival_df[
    "event"
] = (
    survival_df[
        "survival_status_raw"
    ]
    .apply(
        normalize_event_status
    )
)


# =============================================================================
# MERGE WITH MRI SPLIT
# =============================================================================

merged_df = mri_df.merge(

    survival_df[
        [
            "subject_id",
            "os",
            "event",
        ]
    ],

    on="subject_id",

    how="left",

    validate="one_to_one",
)


print()

print(
    "=" * 80
)

print(
    "MERGE SUMMARY"
)

print(
    "=" * 80
)


print(
    f"Rows after merge: {len(merged_df)}"
)


print(
    "Missing OS:",
    int(
        merged_df[
            "os"
        ].isna().sum()
    )
)


print(
    "Missing event:",
    int(
        merged_df[
            "event"
        ].isna().sum()
    )
)


# =============================================================================
# SHOW PATIENTS WITH MISSING OUTCOME
# =============================================================================

missing_outcome = merged_df[
    merged_df[
        "os"
    ].isna()
    |
    merged_df[
        "event"
    ].isna()
]


if len(
    missing_outcome
) > 0:

    print()

    print(
        "Patients excluded because survival outcome is incomplete:"
    )

    print(
        missing_outcome[
            [
                "subject_id",
                "split",
                "os",
                "event",
            ]
        ].to_string(
            index=False
        )
    )


# =============================================================================
# REMOVE INCOMPLETE OUTCOMES
# =============================================================================

survival_index = merged_df.dropna(

    subset=[
        "os",
        "event",
    ]

).copy()


survival_index[
    "event"
] = (
    survival_index[
        "event"
    ]
    .astype(
        int
    )
)


# =============================================================================
# VALIDATE SURVIVAL TIMES
# =============================================================================

invalid_time = survival_index[
    survival_index[
        "os"
    ]
    <=
    0
]


if len(
    invalid_time
) > 0:

    print()

    print(
        "WARNING: Non-positive survival times found:"
    )

    print(
        invalid_time[
            [
                "subject_id",
                "os",
                "event",
            ]
        ]
    )

    raise RuntimeError(
        "OS contains non-positive values."
    )


# =============================================================================
# MRI PATH CHECK
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "CHECKING MRI PATHS"
)

print(
    "=" * 80
)


path_columns = [
    "t1_path",
    "t1c_path",
    "t2_path",
    "flair_path",
]


missing_path_records = []


for _, row in survival_index.iterrows():

    for column in path_columns:

        path = Path(
            row[
                column
            ]
        )

        if not path.exists():

            missing_path_records.append(
                (
                    row[
                        "subject_id"
                    ],
                    column,
                    str(
                        path
                    ),
                )
            )


if missing_path_records:

    print(
        "Missing MRI files:"
    )

    for record in missing_path_records[:20]:

        print(
            record
        )

    raise RuntimeError(
        f"Found {len(missing_path_records)} "
        f"missing MRI paths."
    )


print(
    "MRI path check: PASSED"
)


# =============================================================================
# SPLIT COUNTS
# =============================================================================

train_df = survival_index[
    survival_index[
        "split"
    ]
    ==
    "train"
].copy()


val_df = survival_index[
    survival_index[
        "split"
    ]
    ==
    "validation"
].copy()


test_df = survival_index[
    survival_index[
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
    "FINAL MRI-SURVIVAL SPLITS"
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

print(
    f"Total:      {len(survival_index)}"
)


# =============================================================================
# SPLIT OVERLAP CHECK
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
# EVENT DISTRIBUTIONS
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "EVENT / CENSORING DISTRIBUTION"
)

print(
    "=" * 80
)


summary_rows = []


for split_name, split_df in [

    (
        "train",
        train_df
    ),

    (
        "validation",
        val_df
    ),

    (
        "test",
        test_df
    ),

]:

    events = int(
        split_df[
            "event"
        ].sum()
    )


    censored = int(
        len(
            split_df
        )
        -
        events
    )


    event_rate = (
        events
        /
        len(
            split_df
        )
    )


    median_os = split_df[
        "os"
    ].median()


    mean_os = split_df[
        "os"
    ].mean()


    min_os = split_df[
        "os"
    ].min()


    max_os = split_df[
        "os"
    ].max()


    print()

    print(
        split_name.upper()
    )

    print(
        f"N:        {len(split_df)}"
    )

    print(
        f"Events:   {events}"
    )

    print(
        f"Censored: {censored}"
    )

    print(
        f"Event rate: {event_rate:.4f}"
    )

    print(
        f"OS median: {median_os:.2f}"
    )

    print(
        f"OS mean:   {mean_os:.2f}"
    )

    print(
        f"OS range:  "
        f"{min_os:.2f} – {max_os:.2f}"
    )


    summary_rows.append(
        {

            "split":
                split_name,

            "n":
                len(
                    split_df
                ),

            "events":
                events,

            "censored":
                censored,

            "event_rate":
                event_rate,

            "median_os":
                median_os,

            "mean_os":
                mean_os,

            "min_os":
                min_os,

            "max_os":
                max_os,
        }
    )


# =============================================================================
# FULL COHORT SUMMARY
# =============================================================================

total_events = int(
    survival_index[
        "event"
    ].sum()
)


total_censored = int(
    len(
        survival_index
    )
    -
    total_events
)


print()

print(
    "=" * 80
)

print(
    "FULL MRI-SURVIVAL COHORT"
)

print(
    "=" * 80
)


print(
    f"Usable patients: {len(survival_index)}"
)


print(
    f"Events:           {total_events}"
)


print(
    f"Censored:         {total_censored}"
)


print(
    f"Overall event rate: "
    f"{total_events / len(survival_index):.4f}"
)


# =============================================================================
# FINAL COLUMN ORDER
# =============================================================================

final_columns = [
    "subject_id",
    "split",
    "os",
    "event",
    "t1_path",
    "t1c_path",
    "t2_path",
    "flair_path",
]


survival_index = survival_index[
    final_columns
].copy()


# =============================================================================
# SORT
# =============================================================================

split_order = {
    "train": 0,
    "validation": 1,
    "test": 2,
}


survival_index[
    "_split_order"
] = survival_index[
    "split"
].map(
    split_order
)


survival_index = (
    survival_index
    .sort_values(
        [
            "_split_order",
            "subject_id",
        ]
    )
    .drop(
        columns=[
            "_split_order"
        ]
    )
    .reset_index(
        drop=True
    )
)


# =============================================================================
# SAVE
# =============================================================================

survival_index.to_csv(
    OUTPUT_FILE,
    index=False
)


summary_df = pd.DataFrame(
    summary_rows
)


summary_df.to_csv(
    SUMMARY_FILE,
    index=False
)


# =============================================================================
# FINAL VALIDATION
# =============================================================================

reloaded_df = pd.read_csv(
    OUTPUT_FILE
)


assert len(
    reloaded_df
) == len(
    survival_index
)


assert not reloaded_df[
    [
        "os",
        "event",
    ]
].isna().any().any()


assert set(
    reloaded_df[
        "event"
    ].unique()
).issubset(
    {
        0,
        1,
    }
)


# =============================================================================
# FINAL OUTPUT
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "NOTEBOOK 30 COMPLETE"
)

print(
    "=" * 80
)


print()

print(
    "MRI-only survival index:"
)

print(
    OUTPUT_FILE
)


print()

print(
    "Dataset summary:"
)

print(
    SUMMARY_FILE
)


print()

print(
    "IMPORTANT:"
)

print(
    "No clinical predictors were added."
)

print(
    "No grade variable was added."
)

print(
    "No segmentation mask is used as an MRI-survival input."
)

print(
    "The held-out test split remains reserved for final evaluation."
)


print(
    "=" * 80
)
