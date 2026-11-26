from pathlib import Path
import json
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold


# =============================================================================
# NOTEBOOK 40A
# PHASE-2 SURVIVAL DEVELOPMENT AUDIT + FIXED 5-FOLD ASSIGNMENTS
#
# IMPORTANT:
# - Uses ONLY the original TRAIN and VALIDATION MRI-survival feature caches.
# - Does NOT load the frozen TEST cache.
# - Does NOT load test_FROZEN.csv.
# - Does NOT fit a model.
# - Produces a fixed 5-fold development assignment for later Phase-2 survival
#   experiments.
# =============================================================================


ROOT = (
    Path.home()
    / "Desktop"
    / "Project_Brain_Tumor"
)

TRAIN_CACHE_FILE = (
    ROOT
    / "results"
    / "mri_survival_train_swin_roi_features.npz"
)

VAL_CACHE_FILE = (
    ROOT
    / "results"
    / "mri_survival_validation_swin_roi_features.npz"
)

MASTER_FILE = (
    ROOT
    / "clinical"
    / "UCSF_PDGM_Clean_495_Patient_Master.xlsx"
)

MASTER_SHEET = "Patient_Master_495"

RESULT_DIR = (
    ROOT
    / "results"
    / "phase2_survival_audit"
)

RESULT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

AUDIT_SUMMARY_FILE = (
    RESULT_DIR
    / "survival_development_audit_summary.csv"
)

SUBJECT_AUDIT_FILE = (
    RESULT_DIR
    / "survival_development_subject_audit.csv"
)

FOLD_FILE = (
    RESULT_DIR
    / "survival_development_5fold_assignments.csv"
)

FOLD_SUMMARY_FILE = (
    RESULT_DIR
    / "survival_development_5fold_summary.csv"
)

JSON_FILE = (
    RESULT_DIR
    / "survival_development_audit.json"
)

SEED = 42
N_FOLDS = 5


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


def load_cache(path, source_name):
    if not path.exists():
        raise FileNotFoundError(
            f"Missing required development cache:\n{path}"
        )

    cache = np.load(
        path,
        allow_pickle=True
    )

    print()
    print(
        f"{source_name} cache keys:",
        list(cache.files)
    )

    required = {
        "features",
        "subject_id",
        "os",
        "event",
    }

    missing = (
        required
        -
        set(cache.files)
    )

    if missing:
        raise RuntimeError(
            f"{source_name} cache missing keys: "
            f"{sorted(missing)}"
        )

    features = np.asarray(
        cache["features"]
    )

    subject_id = (
        cache["subject_id"]
        .astype(str)
    )

    os_value = (
        cache["os"]
        .astype(np.float64)
    )

    event = (
        cache["event"]
        .astype(np.int64)
    )

    if features.shape[0] != len(subject_id):
        raise RuntimeError(
            f"{source_name}: feature-row count does not match "
            "subject count."
        )

    if not (
        len(subject_id)
        ==
        len(os_value)
        ==
        len(event)
    ):
        raise RuntimeError(
            f"{source_name}: cache arrays have inconsistent lengths."
        )

    return (
        features,
        subject_id,
        os_value,
        event,
    )


def describe_os(values):
    values = np.asarray(
        values,
        dtype=np.float64
    )

    quantiles = np.quantile(
        values,
        [
            0.00,
            0.10,
            0.25,
            0.50,
            0.75,
            0.90,
            1.00,
        ]
    )

    return {
        "min": float(quantiles[0]),
        "p10": float(quantiles[1]),
        "p25": float(quantiles[2]),
        "median": float(quantiles[3]),
        "p75": float(quantiles[4]),
        "p90": float(quantiles[5]),
        "max": float(quantiles[6]),
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=1)),
    }


# =============================================================================
# HEADER
# =============================================================================

print("=" * 90)
print(
    "NOTEBOOK 40A — PHASE-2 SURVIVAL DEVELOPMENT AUDIT"
)
print("=" * 90)

print()
print(
    "Frozen test split/cache accessed: NO"
)

print(
    "Model training performed: NO"
)

print(
    "Sources: original TRAIN + VALIDATION survival MRI feature caches only"
)


# =============================================================================
# LOAD DEVELOPMENT CACHES
# =============================================================================

(
    train_features,
    train_subjects,
    train_os,
    train_event,
) = load_cache(
    TRAIN_CACHE_FILE,
    "TRAIN"
)

(
    val_features,
    val_subjects,
    val_os,
    val_event,
) = load_cache(
    VAL_CACHE_FILE,
    "VALIDATION"
)

print()
print("=" * 90)
print("CACHE SHAPES")
print("=" * 90)

print(
    "Train features:",
    train_features.shape
)

print(
    "Validation features:",
    val_features.shape
)

if (
    train_features.ndim
    !=
    val_features.ndim
):
    raise RuntimeError(
        "Train/validation MRI feature rank mismatch."
    )

if (
    train_features.shape[1:]
    !=
    val_features.shape[1:]
):
    raise RuntimeError(
        "Train/validation MRI feature dimensions mismatch."
    )

raw_feature_dim = int(
    np.prod(
        train_features.shape[1:]
    )
)

print(
    "Flattened raw MRI feature dimension:",
    raw_feature_dim
)

if not np.isfinite(
    train_features
).all():
    raise RuntimeError(
        "NaN/Inf detected in training MRI features."
    )

if not np.isfinite(
    val_features
).all():
    raise RuntimeError(
        "NaN/Inf detected in validation MRI features."
    )

print(
    "MRI feature finite-value check: PASSED"
)


# =============================================================================
# BUILD DEVELOPMENT TABLE
# =============================================================================

train_df = pd.DataFrame(
    {
        "subject_id":
            train_subjects,

        "os":
            train_os,

        "event":
            train_event,

        "original_split":
            "train",
    }
)

val_df = pd.DataFrame(
    {
        "subject_id":
            val_subjects,

        "os":
            val_os,

        "event":
            val_event,

        "original_split":
            "validation",
    }
)

development_df = pd.concat(
    [
        train_df,
        val_df,
    ],
    axis=0,
    ignore_index=True
)

development_df[
    "subject_id"
] = (
    development_df[
        "subject_id"
    ]
    .astype(str)
    .str.strip()
)

print()
print("=" * 90)
print("DEVELOPMENT COHORT")
print("=" * 90)

print(
    "Original train subjects:",
    len(train_df)
)

print(
    "Original validation subjects:",
    len(val_df)
)

print(
    "Combined development subjects:",
    len(development_df)
)

if development_df[
    "subject_id"
].duplicated().any():

    duplicated = (
        development_df.loc[
            development_df[
                "subject_id"
            ].duplicated(
                keep=False
            ),
            "subject_id"
        ]
        .tolist()
    )

    raise RuntimeError(
        "Duplicate development subject IDs:\n"
        f"{duplicated[:20]}"
    )

print(
    "Unique subject check: PASSED"
)


# =============================================================================
# OUTCOME VALIDATION
# =============================================================================

print()
print("=" * 90)
print("SURVIVAL OUTCOME AUDIT")
print("=" * 90)

invalid_os = (
    ~np.isfinite(
        development_df[
            "os"
        ].to_numpy(
            dtype=np.float64
        )
    )
    |
    (
        development_df[
            "os"
        ]
        <=
        0
    )
)

invalid_event = (
    ~development_df[
        "event"
    ].isin(
        [
            0,
            1,
        ]
    )
)

print(
    "Invalid/non-positive OS rows:",
    int(
        invalid_os.sum()
    )
)

print(
    "Non-binary event rows:",
    int(
        invalid_event.sum()
    )
)

if invalid_os.any():
    raise RuntimeError(
        "Invalid/non-positive OS values found."
    )

if invalid_event.any():
    raise RuntimeError(
        "Non-binary event values found."
    )

events = int(
    development_df[
        "event"
    ].sum()
)

censored = int(
    len(
        development_df
    )
    -
    events
)

event_rate = (
    events
    /
    len(
        development_df
    )
)

print(
    "Events:",
    events
)

print(
    "Censored:",
    censored
)

print(
    f"Event rate: {event_rate:.4f}"
)

print(
    f"Censoring rate: {1.0 - event_rate:.4f}"
)

overall_os_stats = describe_os(
    development_df[
        "os"
    ]
)

event_os_stats = describe_os(
    development_df.loc[
        development_df[
            "event"
        ]
        ==
        1,
        "os"
    ]
)

censored_os_stats = describe_os(
    development_df.loc[
        development_df[
            "event"
        ]
        ==
        0,
        "os"
    ]
)

print()
print(
    "OS summary — all:"
)

for key, value in overall_os_stats.items():
    print(
        f"  {key:8s}: {value:.3f}"
    )

print()
print(
    "OS summary — events:"
)

for key, value in event_os_stats.items():
    print(
        f"  {key:8s}: {value:.3f}"
    )

print()
print(
    "OS summary — censored:"
)

for key, value in censored_os_stats.items():
    print(
        f"  {key:8s}: {value:.3f}"
    )


# =============================================================================
# LOAD ONLY DEVELOPMENT CLINICAL COVARIATES
#
# The master workbook is not the frozen test split.
# We merge ONLY the 419 development IDs from the two development caches.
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

grade_column = find_column(
    master_df,
    [
        "grade",
        "tumor_grade",
        "tumour_grade",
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

clinical_minimal = master_df[
    [
        subject_column,
        grade_column,
        age_column,
    ]
].copy()

clinical_minimal.columns = [
    "subject_id",
    "grade",
    "age",
]

clinical_minimal[
    "subject_id"
] = (
    clinical_minimal[
        "subject_id"
    ]
    .astype(str)
    .str.strip()
)

clinical_minimal = (
    clinical_minimal[
        clinical_minimal[
            "subject_id"
        ].isin(
            development_df[
                "subject_id"
            ]
        )
    ]
    .copy()
)

development_df = development_df.merge(
    clinical_minimal,
    on="subject_id",
    how="left",
    validate="one_to_one",
)

development_df[
    "grade"
] = pd.to_numeric(
    development_df[
        "grade"
    ],
    errors="coerce"
)

development_df[
    "age"
] = pd.to_numeric(
    development_df[
        "age"
    ],
    errors="coerce"
)

print()
print("=" * 90)
print("DEVELOPMENT CLINICAL AUDIT")
print("=" * 90)

print(
    "Missing grade:",
    int(
        development_df[
            "grade"
        ].isna().sum()
    )
)

print(
    "Missing age:",
    int(
        development_df[
            "age"
        ].isna().sum()
    )
)

print()
print(
    "Grade distribution:"
)

print(
    development_df[
        "grade"
    ]
    .value_counts(
        dropna=False
    )
    .sort_index()
)

print()
print(
    "Event counts by grade:"
)

print(
    pd.crosstab(
        development_df[
            "grade"
        ],
        development_df[
            "event"
        ],
        margins=True,
    )
)


# =============================================================================
# FIXED 5-FOLD DEVELOPMENT ASSIGNMENTS
#
# Primary stratum = grade + event when every stratum has >= 5 patients.
# Otherwise fallback to event only.
#
# We do NOT use OS itself for choosing among candidate fold assignments.
# This avoids over-engineering folds around the survival outcome.
# =============================================================================

grade_valid = (
    development_df[
        "grade"
    ].notna().all()
)

if grade_valid:

    development_df[
        "stratum"
    ] = (
        "G"
        +
        development_df[
            "grade"
        ]
        .astype(int)
        .astype(str)
        +
        "_E"
        +
        development_df[
            "event"
        ]
        .astype(int)
        .astype(str)
    )

    stratum_counts = (
        development_df[
            "stratum"
        ]
        .value_counts()
    )

    if (
        stratum_counts.min()
        >=
        N_FOLDS
    ):

        stratification_mode = (
            "grade_plus_event"
        )

    else:

        development_df[
            "stratum"
        ] = (
            "E"
            +
            development_df[
                "event"
            ]
            .astype(int)
            .astype(str)
        )

        stratification_mode = (
            "event_only_fallback"
        )

else:

    development_df[
        "stratum"
    ] = (
        "E"
        +
        development_df[
            "event"
        ]
        .astype(int)
        .astype(str)
    )

    stratification_mode = (
        "event_only_fallback"
    )


print()
print("=" * 90)
print("5-FOLD STRATIFICATION")
print("=" * 90)

print(
    "Mode:",
    stratification_mode
)

print()
print(
    "Stratum counts:"
)

print(
    development_df[
        "stratum"
    ]
    .value_counts()
    .sort_index()
)

skf = StratifiedKFold(
    n_splits=N_FOLDS,
    shuffle=True,
    random_state=SEED,
)

development_df[
    "fold"
] = 0

for fold, (
    train_indices,
    val_indices,
) in enumerate(
    skf.split(
        development_df,
        development_df[
            "stratum"
        ]
    ),
    start=1,
):

    development_df.loc[
        val_indices,
        "fold"
    ] = fold

if (
    development_df[
        "fold"
    ]
    ==
    0
).any():

    raise RuntimeError(
        "At least one subject did not receive a fold."
    )

development_df[
    "fold"
] = development_df[
    "fold"
].astype(int)


# =============================================================================
# FOLD SUMMARY
# =============================================================================

fold_rows = []

print()
print("=" * 90)
print("FOLD SUMMARY")
print("=" * 90)

for fold in range(
    1,
    N_FOLDS + 1
):

    fold_df = development_df[
        development_df[
            "fold"
        ]
        ==
        fold
    ]

    fold_events = int(
        fold_df[
            "event"
        ].sum()
    )

    fold_censored = int(
        len(
            fold_df
        )
        -
        fold_events
    )

    grade_counts = (
        fold_df[
            "grade"
        ]
        .value_counts()
    )

    row = {
        "fold":
            fold,

        "n":
            len(
                fold_df
            ),

        "events":
            fold_events,

        "censored":
            fold_censored,

        "event_rate":
            fold_events
            /
            len(
                fold_df
            ),

        "os_min":
            float(
                fold_df[
                    "os"
                ].min()
            ),

        "os_median":
            float(
                fold_df[
                    "os"
                ].median()
            ),

        "os_mean":
            float(
                fold_df[
                    "os"
                ].mean()
            ),

        "os_max":
            float(
                fold_df[
                    "os"
                ].max()
            ),

        "g2":
            int(
                grade_counts.get(
                    2,
                    0
                )
            ),

        "g3":
            int(
                grade_counts.get(
                    3,
                    0
                )
            ),

        "g4":
            int(
                grade_counts.get(
                    4,
                    0
                )
            ),
    }

    fold_rows.append(
        row
    )

    print()
    print(
        f"Fold {fold}: "
        f"N={row['n']}, "
        f"events={row['events']}, "
        f"censored={row['censored']}, "
        f"event_rate={row['event_rate']:.4f}"
    )

    print(
        f"  OS median={row['os_median']:.2f}, "
        f"mean={row['os_mean']:.2f}, "
        f"range=[{row['os_min']:.2f}, {row['os_max']:.2f}]"
    )

    print(
        f"  Grades: G2={row['g2']}, "
        f"G3={row['g3']}, "
        f"G4={row['g4']}"
    )


fold_summary_df = pd.DataFrame(
    fold_rows
)


# =============================================================================
# SAVE
# =============================================================================

subject_audit_columns = [
    "subject_id",
    "original_split",
    "os",
    "event",
    "age",
    "grade",
    "stratum",
    "fold",
]

development_df[
    subject_audit_columns
].to_csv(
    SUBJECT_AUDIT_FILE,
    index=False
)

development_df[
    [
        "subject_id",
        "os",
        "event",
        "grade",
        "original_split",
        "fold",
    ]
].to_csv(
    FOLD_FILE,
    index=False
)

fold_summary_df.to_csv(
    FOLD_SUMMARY_FILE,
    index=False
)

audit_rows = [
    {
        "item":
            "development_subjects",
        "value":
            len(
                development_df
            ),
    },
    {
        "item":
            "events",
        "value":
            events,
    },
    {
        "item":
            "censored",
        "value":
            censored,
    },
    {
        "item":
            "event_rate",
        "value":
            event_rate,
    },
    {
        "item":
            "censoring_rate",
        "value":
            1.0
            -
            event_rate,
    },
    {
        "item":
            "raw_mri_feature_dim",
        "value":
            raw_feature_dim,
    },
    {
        "item":
            "os_min",
        "value":
            overall_os_stats[
                "min"
            ],
    },
    {
        "item":
            "os_median",
        "value":
            overall_os_stats[
                "median"
            ],
    },
    {
        "item":
            "os_mean",
        "value":
            overall_os_stats[
                "mean"
            ],
    },
    {
        "item":
            "os_max",
        "value":
            overall_os_stats[
                "max"
            ],
    },
    {
        "item":
            "stratification_mode",
        "value":
            stratification_mode,
    },
    {
        "item":
            "frozen_test_accessed",
        "value":
            False,
    },
]

pd.DataFrame(
    audit_rows
).to_csv(
    AUDIT_SUMMARY_FILE,
    index=False
)

json_payload = {
    "development_subjects":
        int(
            len(
                development_df
            )
        ),

    "events":
        events,

    "censored":
        censored,

    "event_rate":
        event_rate,

    "censoring_rate":
        1.0
        -
        event_rate,

    "raw_mri_feature_dim":
        raw_feature_dim,

    "os_all":
        overall_os_stats,

    "os_events":
        event_os_stats,

    "os_censored":
        censored_os_stats,

    "stratification_mode":
        stratification_mode,

    "frozen_test_accessed":
        False,

    "model_training_performed":
        False,
}

with open(
    JSON_FILE,
    "w"
) as handle:

    json.dump(
        json_payload,
        handle,
        indent=2
    )


# =============================================================================
# FINAL
# =============================================================================

print()
print("=" * 90)
print("NOTEBOOK 40A COMPLETE")
print("=" * 90)

print()
print(
    "Development cohort:",
    len(
        development_df
    )
)

print(
    "Events:",
    events
)

print(
    "Censored:",
    censored
)

print(
    f"Event rate: {event_rate:.4f}"
)

print(
    f"Median OS: {overall_os_stats['median']:.3f}"
)

print(
    "Stratification mode:",
    stratification_mode
)

print()

print(
    "Saved:"
)

print(
    AUDIT_SUMMARY_FILE
)

print(
    SUBJECT_AUDIT_FILE
)

print(
    FOLD_FILE
)

print(
    FOLD_SUMMARY_FILE
)

print(
    JSON_FILE
)

print()
print(
    "Frozen test split/cache accessed: NO"
)

print(
    "Model training performed: NO"
)

print("=" * 90)
