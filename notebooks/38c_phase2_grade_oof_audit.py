
from pathlib import Path
import re
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

# ============================================================
# NOTEBOOK 38C — PHASE-2 GRADE OOF AUDIT
#
# Read-only analysis of 420 development predictions.
# No MRI loading, model training, or test-set access.
# ============================================================

ROOT = Path.home() / "Desktop" / "Project_Brain_Tumor"

INPUT = (
    ROOT
    / "results"
    / "phase2_grade_hierarchical_cv"
    / "phase2_grade_oof_predictions.csv"
)

OUTPUT_DIR = (
    ROOT
    / "results"
    / "phase2_grade_hierarchical_cv"
    / "audit_38c"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT)

print("=" * 75)
print("NOTEBOOK 38C — PHASE-2 OOF AUDIT")
print("=" * 75)

print("\nRows:", len(df))
print("\nAvailable columns:")
for col in df.columns:
    print(" ", col)

if len(df) != 420:
    raise ValueError(
        f"Expected 420 OOF predictions, found {len(df)}"
    )


# ============================================================
# 1. DETECT LABEL COLUMNS
# ============================================================

def normalized_name(name):
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def find_column(candidates):
    lookup = {
        normalized_name(c): c
        for c in df.columns
    }
    for candidate in candidates:
        key = normalized_name(candidate)
        if key in lookup:
            return lookup[key]
    return None


true_col = find_column([
    "true_grade",
    "grade_true",
    "actual_grade",
    "ground_truth",
    "y_true",
    "true_label",
    "target",
    "grade",
])

pred_col = find_column([
    "predicted_grade",
    "grade_pred",
    "pred_grade",
    "prediction",
    "y_pred",
    "predicted_label",
    "pred_label",
])

if true_col is None or pred_col is None:
    raise ValueError(
        "\nCould not identify true/predicted grade columns.\n"
        "Check the printed column names and share them."
    )

print("\nDetected labels:")
print("True:", true_col)
print("Predicted:", pred_col)


# ============================================================
# 2. STANDARDIZE LABELS
# ============================================================

def convert_grades(series):
    values = (
        series.astype(str)
        .str.strip()
        .str.upper()
        .str.replace("GRADE", "", regex=False)
        .str.replace("G", "", regex=False)
        .str.strip()
    )

    numeric = pd.to_numeric(values, errors="coerce")

    if numeric.isna().any():
        raise ValueError(
            "Unrecognized grade values:\n"
            + str(series[numeric.isna()].unique())
        )

    numeric = numeric.astype(int)

    return numeric


y_true = convert_grades(df[true_col])
y_pred = convert_grades(df[pred_col])

# Some scripts encode G2/G3/G4 as 0/1/2.
if set(y_true.unique()) == {0, 1, 2}:
    y_true = y_true + 2
    y_pred = y_pred + 2

if not set(y_true.unique()).issubset({2, 3, 4}):
    raise ValueError(
        f"Unexpected true labels: {sorted(y_true.unique())}"
    )

if not set(y_pred.unique()).issubset({2, 3, 4}):
    raise ValueError(
        f"Unexpected predicted labels: {sorted(y_pred.unique())}"
    )

print("\nTrue grade distribution:")
print(y_true.value_counts().sort_index())

print("\nPredicted grade distribution:")
print(y_pred.value_counts().sort_index())

expected_counts = {2: 47, 3: 37, 4: 336}

actual_counts = y_true.value_counts().to_dict()

if actual_counts != expected_counts:
    raise ValueError(
        "OOF grade distribution does not match "
        f"the frozen development cohort: {actual_counts}"
    )


# ============================================================
# 3. CLASSIFICATION AUDIT
# ============================================================

labels = [2, 3, 4]

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=labels
)

print("\n" + "=" * 75)
print("CLASSIFICATION METRICS")
print("=" * 75)

accuracy = accuracy_score(y_true, y_pred)
balanced_acc = balanced_accuracy_score(y_true, y_pred)
macro_f1 = f1_score(
    y_true, y_pred, average="macro"
)

print(f"Accuracy:          {accuracy:.6f}")
print(f"Balanced accuracy: {balanced_acc:.6f}")
print(f"Macro-F1:          {macro_f1:.6f}")

print("\nConfusion matrix:")
print(cm)

print("\nClassification report:")
print(
    classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=["G2", "G3", "G4"],
        digits=4,
        zero_division=0,
    )
)

precision, recall, f1, support = (
    precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        zero_division=0,
    )
)

per_grade = pd.DataFrame({
    "grade": ["G2", "G3", "G4"],
    "precision": precision,
    "recall": recall,
    "f1": f1,
    "support": support,
})

per_grade.to_csv(
    OUTPUT_DIR / "per_grade_metrics.csv",
    index=False,
)

pd.DataFrame(
    cm,
    index=["Actual_G2", "Actual_G3", "Actual_G4"],
    columns=["Pred_G2", "Pred_G3", "Pred_G4"],
).to_csv(
    OUTPUT_DIR / "confusion_matrix.csv"
)


# ============================================================
# 4. DETECT PROBABILITY COLUMNS
# ============================================================

def probability_column(grade):
    candidates = [
        f"prob_g{grade}",
        f"prob_grade_{grade}",
        f"prob_grade{grade}",
        f"probability_g{grade}",
        f"probability_grade_{grade}",
        f"p_g{grade}",
        f"p_grade_{grade}",
        f"p{grade}",
        f"g{grade}_prob",
        f"grade_{grade}_prob",
        f"grade{grade}_probability",
        f"prob_{grade}",
        f"class_{grade}_prob",
        f"prob_class_{grade}",
    ]

    found = find_column(candidates)

    if found is not None:
        return found

    # Also support encoded class columns: 0=G2, 1=G3, 2=G4.
    encoded = grade - 2

    return find_column([
        f"prob_{encoded}",
        f"prob_class_{encoded}",
        f"class_{encoded}_prob",
        f"probability_{encoded}",
    ])


prob_cols = [
    probability_column(2),
    probability_column(3),
    probability_column(4),
]

print("\n" + "=" * 75)
print("PROBABILITY AUDIT")
print("=" * 75)

print("Detected probability columns:")
for grade, col in zip(labels, prob_cols):
    print(f"G{grade}: {col}")

if any(col is None for col in prob_cols):
    print(
        "\nPROBABILITY AUDIT INCOMPLETE:\n"
        "Could not automatically identify all probability columns.\n"
        "Share the printed column names so we can map them exactly.\n"
        "Classification metrics above remain valid."
    )
else:
    probs = df[prob_cols].apply(
        pd.to_numeric, errors="coerce"
    ).to_numpy(dtype=np.float64)

    finite_rows = np.isfinite(probs).all(axis=1)

    print(
        "\nRows with finite probabilities:",
        int(finite_rows.sum()),
        "/",
        len(df),
    )

    print("Probability minimum:", np.nanmin(probs))
    print("Probability maximum:", np.nanmax(probs))

    if not finite_rows.all():
        print(
            "WARNING: Non-finite probability rows:",
            np.flatnonzero(~finite_rows).tolist()[:20]
        )

    in_range = (
        (probs >= 0) &
        (probs <= 1)
    ).all(axis=1)

    valid_rows = finite_rows & in_range

    print(
        "Rows with valid [0,1] probabilities:",
        int(valid_rows.sum()),
    )

    if valid_rows.sum() == 0:
        print(
            "No valid probability rows available for AUC."
        )
    else:
        p = probs[valid_rows].copy()
        y = y_true.to_numpy()[valid_rows]

        sums = p.sum(axis=1)

        print("\nOriginal probability row sums:")
        print("Minimum:", float(sums.min()))
        print("Maximum:", float(sums.max()))
        print("Mean:", float(sums.mean()))

        print(
            "Rows not summing to 1 (tolerance 1e-5):",
            int((np.abs(sums - 1.0) > 1e-5).sum())
        )

        # Independent one-vs-rest AUC does not require
        # the three class scores to sum to exactly one.
        class_aucs = []

        print("\nOne-vs-rest AUC per grade:")

        for i, grade in enumerate(labels):
            binary_truth = (y == grade).astype(int)

            if len(np.unique(binary_truth)) < 2:
                auc = np.nan
            else:
                auc = roc_auc_score(
                    binary_truth,
                    p[:, i]
                )

            class_aucs.append(auc)

            print(f"G{grade} AUC: {auc:.6f}")

        print(
            "Macro OvR AUC (independent):",
            float(np.nanmean(class_aucs))
        )

        # Normalize strictly positive row sums for
        # sklearn's multiclass OvR calculation.
        positive = sums > 0

        if not positive.all():
            print(
                "Rows with zero total probability:",
                int((~positive).sum())
            )

        if positive.any():
            p_norm = p[positive] / sums[positive, None]
            y_norm = y[positive]

            try:
                multiclass_auc = roc_auc_score(
                    y_norm,
                    p_norm,
                    labels=labels,
                    multi_class="ovr",
                    average="macro",
                )

                print(
                    "Normalized multiclass Macro-AUC:",
                    f"{multiclass_auc:.6f}"
                )

            except ValueError as exc:
                print(
                    "Multiclass AUC could not be computed:",
                    exc
                )

        # Check consistency between probability argmax
        # and stored predicted grades.
        predicted_from_probs = (
            np.argmax(p, axis=1) + 2
        )

        saved_predictions = (
            y_pred.to_numpy()[valid_rows]
        )

        disagreements = int(
            np.sum(
                predicted_from_probs != saved_predictions
            )
        )

        print(
            "\nProbability argmax vs saved prediction "
            "disagreements:",
            disagreements
        )

        pd.DataFrame({
            "grade": ["G2", "G3", "G4"],
            "ovr_auc": class_aucs,
        }).to_csv(
            OUTPUT_DIR / "per_grade_auc.csv",
            index=False,
        )

print("\n" + "=" * 75)
print("AUDIT COMPLETE")
print("=" * 75)

print("Saved to:")
print(OUTPUT_DIR)

print("\nOriginal OOF file was not modified.")
print("Original held-out test set was not accessed.")
