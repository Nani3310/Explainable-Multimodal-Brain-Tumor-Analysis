from pathlib import Path

import pandas as pd
import numpy as np

from lifelines import CoxPHFitter
from lifelines.utils import concordance_index


# =============================================================================
# CONFIG
# =============================================================================

PROJECT_ROOT = Path.home() / "Desktop" / "Project_Brain_Tumor"

DATA_DIR = PROJECT_ROOT / "clinical_processed"
RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = PROJECT_ROOT / "models"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)


TRAIN_FILE = DATA_DIR / "train_survival.csv"
VAL_FILE = DATA_DIR / "validation_survival.csv"
TEST_FILE = DATA_DIR / "test_survival.csv"

MODEL_FILE = MODELS_DIR / "clinical_survival_cox_best.pkl"

VALIDATION_RESULTS_FILE = (
    RESULTS_DIR / "clinical_survival_validation_comparison.csv"
)

TEST_RESULTS_FILE = (
    RESULTS_DIR / "clinical_survival_test_results.csv"
)

TEST_PREDICTIONS_FILE = (
    RESULTS_DIR / "clinical_survival_test_predictions.csv"
)


TIME_COL = "os"
EVENT_COL = "survival_status"
ID_COL = "subject_id"


# =============================================================================
# LOAD DATA
# =============================================================================

print("=" * 80)
print("CLINICAL-ONLY SURVIVAL BASELINE")
print("=" * 80)

train = pd.read_csv(TRAIN_FILE)
val = pd.read_csv(VAL_FILE)
test = pd.read_csv(TEST_FILE)

print(f"Train: {len(train)}")
print(f"Validation: {len(val)}")
print(f"Test: {len(test)}")


# =============================================================================
# FEATURE COLUMNS
# =============================================================================

feature_columns = [
    col
    for col in train.columns
    if col not in [
        ID_COL,
        TIME_COL,
        EVENT_COL,
    ]
]

print()
print(f"Number of features: {len(feature_columns)}")


# =============================================================================
# SANITY CHECKS
# =============================================================================

for name, df in [
    ("Train", train),
    ("Validation", val),
    ("Test", test),
]:

    if df[TIME_COL].isna().any():
        raise ValueError(
            f"{name} contains missing survival time."
        )

    if df[EVENT_COL].isna().any():
        raise ValueError(
            f"{name} contains missing survival event."
        )

    invalid = set(df[EVENT_COL].unique()) - {0, 1}

    if invalid:
        raise ValueError(
            f"{name} contains invalid survival events: {invalid}"
        )


# =============================================================================
# HELPER
# =============================================================================

def fit_cox_and_score(train_df, eval_df, penalizer):
    """
    Fit Cox model on train_df and calculate validation C-index.
    """

    model = CoxPHFitter(
        penalizer=penalizer
    )

    model.fit(
        train_df[
            [TIME_COL, EVENT_COL] + feature_columns
        ],
        duration_col=TIME_COL,
        event_col=EVENT_COL,
    )

    risk_scores = model.predict_partial_hazard(
        eval_df[feature_columns]
    ).values.ravel()

    # Higher Cox partial hazard = higher risk = shorter survival.
    cindex = concordance_index(
        eval_df[TIME_COL].values,
        -risk_scores,
        eval_df[EVENT_COL].values,
    )

    return model, cindex


# =============================================================================
# VALIDATION MODEL SELECTION
# =============================================================================

print()
print("=" * 80)
print("COX MODEL VALIDATION")
print("=" * 80)

# Small regularization sweep.
# Selection is done ONLY using validation C-index.
penalizers = [
    0.0,
    0.01,
    0.1,
    0.5,
    1.0,
    2.0,
    5.0,
]

validation_rows = []

best_model = None
best_penalizer = None
best_cindex = -np.inf

for penalizer in penalizers:

    print()
    print(f"Testing penalizer = {penalizer}")

    try:

        model, cindex = fit_cox_and_score(
            train,
            val,
            penalizer
        )

        print(
            f"Validation C-index: {cindex:.4f}"
        )

        validation_rows.append({
            "model": "CoxPH",
            "penalizer": penalizer,
            "validation_cindex": cindex,
        })

        if cindex > best_cindex:
            best_cindex = cindex
            best_penalizer = penalizer
            best_model = model

    except Exception as e:

        print(
            f"Failed for penalizer={penalizer}: {e}"
        )


if best_model is None:
    raise RuntimeError(
        "No Cox model could be successfully trained."
    )


# =============================================================================
# VALIDATION COMPARISON
# =============================================================================

validation_results = pd.DataFrame(validation_rows)

print()
print("=" * 80)
print("VALIDATION MODEL COMPARISON")
print("=" * 80)

print(
    validation_results.to_string(index=False)
)


validation_results.to_csv(
    VALIDATION_RESULTS_FILE,
    index=False
)


# =============================================================================
# SELECTED MODEL
# =============================================================================

print()
print("=" * 80)
print("SELECTED CLINICAL SURVIVAL BASELINE")
print("=" * 80)

print(
    f"Model: Cox Proportional Hazards"
)

print(
    f"Selected penalizer: {best_penalizer}"
)

print(
    f"Validation C-index: {best_cindex:.4f}"
)


# =============================================================================
# FIT SELECTED MODEL ON TRAIN ONLY
# =============================================================================

final_model = CoxPHFitter(
    penalizer=best_penalizer
)

final_model.fit(
    train[
        [TIME_COL, EVENT_COL] + feature_columns
    ],
    duration_col=TIME_COL,
    event_col=EVENT_COL,
)


# =============================================================================
# TEST EVALUATION
# =============================================================================

test_risk = final_model.predict_partial_hazard(
    test[feature_columns]
).values.ravel()

test_cindex = concordance_index(
    test[TIME_COL].values,
    -test_risk,
    test[EVENT_COL].values,
)


# =============================================================================
# TEST RESULTS
# =============================================================================

print()
print("=" * 80)
print("COX TEST RESULTS")
print("=" * 80)

print(
    f"Test C-index: {test_cindex:.4f}"
)

print(
    f"Test N: {len(test)}"
)

print(
    f"Test events: {int(test[EVENT_COL].sum())}"
)

print(
    f"Test censored: {len(test) - int(test[EVENT_COL].sum())}"
)


# =============================================================================
# SAVE MODEL
# =============================================================================

import joblib

joblib.dump(
    final_model,
    MODEL_FILE
)


# =============================================================================
# SAVE TEST RESULTS
# =============================================================================

test_results = pd.DataFrame([{
    "model": "CoxPH",
    "selected_penalizer": best_penalizer,
    "validation_cindex": best_cindex,
    "test_cindex": test_cindex,
    "test_n": len(test),
    "test_events": int(test[EVENT_COL].sum()),
    "test_censored": len(test) - int(test[EVENT_COL].sum()),
}])

test_results.to_csv(
    TEST_RESULTS_FILE,
    index=False
)


# =============================================================================
# SAVE TEST PREDICTIONS
# =============================================================================

test_predictions = pd.DataFrame({
    ID_COL: test[ID_COL],
    TIME_COL: test[TIME_COL],
    EVENT_COL: test[EVENT_COL],
    "risk_score": test_risk,
})

test_predictions["risk_rank"] = (
    test_predictions["risk_score"]
    .rank(
        method="average",
        ascending=False
    )
)

test_predictions.to_csv(
    TEST_PREDICTIONS_FILE,
    index=False
)


# =============================================================================
# COEFFICIENTS
# =============================================================================

print()
print("=" * 80)
print("TOP COX MODEL COEFFICIENTS")
print("=" * 80)

coef_table = final_model.summary[
    [
        "coef",
        "exp(coef)",
        "p",
    ]
].copy()

coef_table = coef_table.sort_values(
    by="exp(coef)",
    ascending=False
)

print(
    coef_table.head(15).to_string()
)


# =============================================================================
# FINAL
# =============================================================================

print()
print("=" * 80)
print("CLINICAL SURVIVAL BASELINE COMPLETE")
print("=" * 80)

print(
    f"Selected penalizer: {best_penalizer}"
)

print(
    f"Validation C-index: {best_cindex:.4f}"
)

print(
    f"Test C-index: {test_cindex:.4f}"
)

print()
print("Files:")

print(VALIDATION_RESULTS_FILE)
print(TEST_RESULTS_FILE)
print(TEST_PREDICTIONS_FILE)
print(MODEL_FILE)

print("=" * 80)
