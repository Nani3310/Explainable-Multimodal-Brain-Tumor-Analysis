from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)


# =============================================================================
# CONFIG
# =============================================================================

PROJECT_ROOT = (
    Path.home()
    / "Desktop"
    / "Project_Brain_Tumor"
)

PREDICTION_FILE = (
    PROJECT_ROOT
    / "results"
    / "mri_grade_tumor_roi_attention_validation_predictions.csv"
)

RESULT_DIR = (
    PROJECT_ROOT
    / "results"
)


PER_CLASS_AUC_FILE = (
    RESULT_DIR
    / "mri_grade_29h_per_class_probability_audit.csv"
)

G3_CASES_FILE = (
    RESULT_DIR
    / "mri_grade_29h_true_g3_probability_audit.csv"
)

G3_THRESHOLD_SEARCH_FILE = (
    RESULT_DIR
    / "mri_grade_29h_g3_threshold_search.csv"
)

G3_THRESHOLD_SUMMARY_FILE = (
    RESULT_DIR
    / "mri_grade_29h_g3_threshold_summary.csv"
)


# =============================================================================
# LOAD SAVED LOCKED-29H VALIDATION PREDICTIONS
# =============================================================================

print(
    "=" * 80
)

print(
    "29H-A — LOCKED 29H G3 PROBABILITY / DECISION-BOUNDARY AUDIT"
)

print(
    "=" * 80
)


df = pd.read_csv(
    PREDICTION_FILE
)


required_columns = [
    "subject_id",
    "true_grade",
    "predicted_grade",
    "prob_grade_2",
    "prob_grade_3",
    "prob_grade_4",
]


missing_columns = [
    column
    for column in required_columns
    if column not in df.columns
]


if missing_columns:

    raise RuntimeError(
        f"Missing required columns: {missing_columns}"
    )


print()

print(
    f"Validation patients: {len(df)}"
)


print()

print(
    "True-grade distribution:"
)

print(
    df[
        "true_grade"
    ]
    .value_counts()
    .sort_index()
)


# =============================================================================
# ARRAYS
# =============================================================================

true_grade = (
    df[
        "true_grade"
    ]
    .to_numpy(
        dtype=np.int64
    )
)


probabilities = (
    df[
        [
            "prob_grade_2",
            "prob_grade_3",
            "prob_grade_4",
        ]
    ]
    .to_numpy(
        dtype=np.float64
    )
)


if not np.isfinite(
    probabilities
).all():

    raise RuntimeError(
        "NaN/Inf found in saved probabilities."
    )


# Normalize again as a safety check.

probabilities = (
    probabilities
    /
    np.clip(
        probabilities.sum(
            axis=1,
            keepdims=True
        ),
        1e-12,
        None
    )
)


grades = np.array(
    [
        2,
        3,
        4,
    ],
    dtype=np.int64
)


# =============================================================================
# RECONSTRUCT ORIGINAL ARGMAX PREDICTIONS
# =============================================================================

original_pred_indices = np.argmax(
    probabilities,
    axis=1
)


original_pred_grade = grades[
    original_pred_indices
]


# =============================================================================
# ORIGINAL 29H METRICS
# =============================================================================

original_accuracy = accuracy_score(
    true_grade,
    original_pred_grade
)


original_balanced_accuracy = balanced_accuracy_score(
    true_grade,
    original_pred_grade
)


original_macro_f1 = f1_score(
    true_grade,
    original_pred_grade,
    labels=[
        2,
        3,
        4
    ],
    average="macro",
    zero_division=0
)


original_weighted_f1 = f1_score(
    true_grade,
    original_pred_grade,
    labels=[
        2,
        3,
        4
    ],
    average="weighted",
    zero_division=0
)


original_recalls = recall_score(
    true_grade,
    original_pred_grade,
    labels=[
        2,
        3,
        4
    ],
    average=None,
    zero_division=0
)


original_f1s = f1_score(
    true_grade,
    original_pred_grade,
    labels=[
        2,
        3,
        4
    ],
    average=None,
    zero_division=0
)


original_cm = confusion_matrix(
    true_grade,
    original_pred_grade,
    labels=[
        2,
        3,
        4
    ]
)


print()

print(
    "=" * 80
)

print(
    "ORIGINAL LOCKED 29H VALIDATION PERFORMANCE"
)

print(
    "=" * 80
)


print(
    f"Accuracy:          {original_accuracy:.4f}"
)

print(
    f"Balanced Accuracy: {original_balanced_accuracy:.4f}"
)

print(
    f"Macro-F1:          {original_macro_f1:.4f}"
)

print(
    f"Weighted-F1:       {original_weighted_f1:.4f}"
)


print()

print(
    f"G2 Recall: {original_recalls[0]:.4f}"
)

print(
    f"G3 Recall: {original_recalls[1]:.4f}"
)

print(
    f"G4 Recall: {original_recalls[2]:.4f}"
)


print()

print(
    f"G2 F1: {original_f1s[0]:.4f}"
)

print(
    f"G3 F1: {original_f1s[1]:.4f}"
)

print(
    f"G4 F1: {original_f1s[2]:.4f}"
)


print()

print(
    "Original confusion matrix:"
)

print(
    original_cm
)


# =============================================================================
# PER-CLASS ROC-AUC + PR-AUC
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "PER-CLASS PROBABILITY DISCRIMINATION"
)

print(
    "=" * 80
)


audit_rows = []


for class_index, grade in enumerate(
    grades
):

    binary_true = (
        true_grade
        ==
        grade
    ).astype(
        np.int64
    )


    class_probability = probabilities[
        :,
        class_index
    ]


    roc_auc = roc_auc_score(
        binary_true,
        class_probability
    )


    pr_auc = average_precision_score(
        binary_true,
        class_probability
    )


    true_class_probabilities = class_probability[
        binary_true
        ==
        1
    ]


    non_class_probabilities = class_probability[
        binary_true
        ==
        0
    ]


    row = {

        "grade":
            int(
                grade
            ),

        "roc_auc":
            roc_auc,

        "pr_auc":
            pr_auc,

        "true_class_mean_probability":
            true_class_probabilities.mean(),

        "true_class_median_probability":
            np.median(
                true_class_probabilities
            ),

        "true_class_min_probability":
            true_class_probabilities.min(),

        "true_class_max_probability":
            true_class_probabilities.max(),

        "non_class_mean_probability":
            non_class_probabilities.mean(),

        "non_class_median_probability":
            np.median(
                non_class_probabilities
            ),

        "non_class_max_probability":
            non_class_probabilities.max(),

        "n_positive":
            int(
                binary_true.sum()
            ),

        "n_negative":
            int(
                (
                    binary_true
                    ==
                    0
                ).sum()
            ),
    }


    audit_rows.append(
        row
    )


    print()

    print(
        f"Grade {grade}"
    )

    print(
        f"ROC-AUC: {roc_auc:.4f}"
    )

    print(
        f"PR-AUC:  {pr_auc:.4f}"
    )

    print(
        f"True-G{grade} mean probability:   "
        f"{true_class_probabilities.mean():.4f}"
    )

    print(
        f"Non-G{grade} mean probability:    "
        f"{non_class_probabilities.mean():.4f}"
    )

    print(
        f"True-G{grade} median probability: "
        f"{np.median(true_class_probabilities):.4f}"
    )

    print(
        f"True-G{grade} probability range:  "
        f"{true_class_probabilities.min():.4f} "
        f"to "
        f"{true_class_probabilities.max():.4f}"
    )


audit_df = pd.DataFrame(
    audit_rows
)


audit_df.to_csv(
    PER_CLASS_AUC_FILE,
    index=False
)


# =============================================================================
# DETAILED TRUE-G3 ANALYSIS
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "TRUE GRADE-3 PATIENT PROBABILITIES"
)

print(
    "=" * 80
)


g3_df = df[
    df[
        "true_grade"
    ]
    ==
    3
].copy()


g3_df = g3_df[
    [
        "subject_id",
        "true_grade",
        "predicted_grade",
        "prob_grade_2",
        "prob_grade_3",
        "prob_grade_4",
    ]
]


g3_df[
    "g3_rank"
] = g3_df[
    [
        "prob_grade_2",
        "prob_grade_3",
        "prob_grade_4",
    ]
].rank(
    axis=1,
    ascending=False,
    method="min"
)[
    "prob_grade_3"
].astype(
    int
)


g3_df[
    "margin_vs_g2"
] = (
    g3_df[
        "prob_grade_3"
    ]
    -
    g3_df[
        "prob_grade_2"
    ]
)


g3_df[
    "margin_vs_g4"
] = (
    g3_df[
        "prob_grade_3"
    ]
    -
    g3_df[
        "prob_grade_4"
    ]
)


g3_df = g3_df.sort_values(
    by="prob_grade_3",
    ascending=False
)


print()

print(
    g3_df.to_string(
        index=False
    )
)


g3_df.to_csv(
    G3_CASES_FILE,
    index=False
)


# =============================================================================
# TRUE-G3 VS NON-G3 PROBABILITY SUMMARY
# =============================================================================

g3_probability = probabilities[
    :,
    1
]


true_g3_mask = (
    true_grade
    ==
    3
)


non_g3_mask = (
    true_grade
    !=
    3
)


true_g3_prob = g3_probability[
    true_g3_mask
]


non_g3_prob = g3_probability[
    non_g3_mask
]


print()

print(
    "=" * 80
)

print(
    "GRADE-3 PROBABILITY SEPARATION"
)

print(
    "=" * 80
)


print(
    f"True G3 patients: {len(true_g3_prob)}"
)

print(
    f"Non-G3 patients:  {len(non_g3_prob)}"
)


print()

print(
    f"True G3 mean P(G3):   "
    f"{true_g3_prob.mean():.4f}"
)

print(
    f"Non-G3 mean P(G3):    "
    f"{non_g3_prob.mean():.4f}"
)


print()

print(
    f"True G3 median P(G3): "
    f"{np.median(true_g3_prob):.4f}"
)

print(
    f"Non-G3 median P(G3):  "
    f"{np.median(non_g3_prob):.4f}"
)


print()

print(
    f"True G3 min P(G3):    "
    f"{true_g3_prob.min():.4f}"
)

print(
    f"True G3 max P(G3):    "
    f"{true_g3_prob.max():.4f}"
)


print(
    f"Non-G3 max P(G3):     "
    f"{non_g3_prob.max():.4f}"
)


# =============================================================================
# G3 THRESHOLD AUDIT
#
# Decision rule:
#
# If P(G3) >= threshold:
#     predict Grade 3
#
# Otherwise:
#     choose whichever is larger:
#     P(G2) or P(G4)
#
# IMPORTANT:
#
# This is a VALIDATION-ONLY diagnostic.
#
# It is NOT test evaluation.
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "VALIDATION-ONLY G3 THRESHOLD AUDIT"
)

print(
    "=" * 80
)


thresholds = np.arange(
    0.01,
    0.61,
    0.01
)


threshold_rows = []


for threshold in thresholds:

    threshold_predictions = []


    for probability_row in probabilities:

        p_g2 = probability_row[
            0
        ]

        p_g3 = probability_row[
            1
        ]

        p_g4 = probability_row[
            2
        ]


        if (
            p_g3
            >=
            threshold
        ):

            predicted_grade = 3


        else:

            if (
                p_g2
                >=
                p_g4
            ):

                predicted_grade = 2

            else:

                predicted_grade = 4


        threshold_predictions.append(
            predicted_grade
        )


    threshold_predictions = np.asarray(
        threshold_predictions,
        dtype=np.int64
    )


    accuracy = accuracy_score(
        true_grade,
        threshold_predictions
    )


    balanced_accuracy = balanced_accuracy_score(
        true_grade,
        threshold_predictions
    )


    macro_f1 = f1_score(
        true_grade,
        threshold_predictions,
        labels=[
            2,
            3,
            4
        ],
        average="macro",
        zero_division=0
    )


    weighted_f1 = f1_score(
        true_grade,
        threshold_predictions,
        labels=[
            2,
            3,
            4
        ],
        average="weighted",
        zero_division=0
    )


    recalls = recall_score(
        true_grade,
        threshold_predictions,
        labels=[
            2,
            3,
            4
        ],
        average=None,
        zero_division=0
    )


    f1s = f1_score(
        true_grade,
        threshold_predictions,
        labels=[
            2,
            3,
            4
        ],
        average=None,
        zero_division=0
    )


    g3_precision = precision_score(
        (
            true_grade
            ==
            3
        ).astype(
            int
        ),
        (
            threshold_predictions
            ==
            3
        ).astype(
            int
        ),
        zero_division=0
    )


    predicted_g3_count = int(
        (
            threshold_predictions
            ==
            3
        ).sum()
    )


    threshold_rows.append(
        {

            "threshold":
                threshold,

            "accuracy":
                accuracy,

            "balanced_accuracy":
                balanced_accuracy,

            "macro_f1":
                macro_f1,

            "weighted_f1":
                weighted_f1,

            "grade2_recall":
                recalls[
                    0
                ],

            "grade3_recall":
                recalls[
                    1
                ],

            "grade4_recall":
                recalls[
                    2
                ],

            "grade2_f1":
                f1s[
                    0
                ],

            "grade3_f1":
                f1s[
                    1
                ],

            "grade4_f1":
                f1s[
                    2
                ],

            "grade3_precision":
                g3_precision,

            "predicted_grade3_count":
                predicted_g3_count,
        }
    )


threshold_df = pd.DataFrame(
    threshold_rows
)


threshold_df.to_csv(
    G3_THRESHOLD_SEARCH_FILE,
    index=False
)


# =============================================================================
# SELECT BEST THRESHOLD
#
# Primary:
# Macro-F1
#
# Tie break:
# Balanced Accuracy
# =============================================================================

best_threshold_df = (
    threshold_df
    .sort_values(
        by=[
            "macro_f1",
            "balanced_accuracy",
        ],
        ascending=[
            False,
            False,
        ]
    )
    .reset_index(
        drop=True
    )
)


best = best_threshold_df.iloc[
    0
]


best_threshold = float(
    best[
        "threshold"
    ]
)


# =============================================================================
# RECONSTRUCT BEST-THRESHOLD PREDICTIONS
# =============================================================================

best_predictions = []


for probability_row in probabilities:

    p_g2 = probability_row[
        0
    ]

    p_g3 = probability_row[
        1
    ]

    p_g4 = probability_row[
        2
    ]


    if (
        p_g3
        >=
        best_threshold
    ):

        predicted_grade = 3

    else:

        predicted_grade = (
            2
            if p_g2 >= p_g4
            else 4
        )


    best_predictions.append(
        predicted_grade
    )


best_predictions = np.asarray(
    best_predictions,
    dtype=np.int64
)


best_cm = confusion_matrix(
    true_grade,
    best_predictions,
    labels=[
        2,
        3,
        4
    ]
)


# =============================================================================
# PRINT THRESHOLD RESULT
# =============================================================================

print()

print(
    "Best validation-only threshold:"
)

print(
    f"P(G3) >= {best_threshold:.2f}"
)


print()

print(
    f"Accuracy:          "
    f"{best['accuracy']:.4f}"
)

print(
    f"Balanced Accuracy: "
    f"{best['balanced_accuracy']:.4f}"
)

print(
    f"Macro-F1:          "
    f"{best['macro_f1']:.4f}"
)

print(
    f"Weighted-F1:       "
    f"{best['weighted_f1']:.4f}"
)


print()

print(
    f"G2 Recall: "
    f"{best['grade2_recall']:.4f}"
)

print(
    f"G3 Recall: "
    f"{best['grade3_recall']:.4f}"
)

print(
    f"G4 Recall: "
    f"{best['grade4_recall']:.4f}"
)


print()

print(
    f"G2 F1: "
    f"{best['grade2_f1']:.4f}"
)

print(
    f"G3 F1: "
    f"{best['grade3_f1']:.4f}"
)

print(
    f"G4 F1: "
    f"{best['grade4_f1']:.4f}"
)


print()

print(
    f"G3 Precision: "
    f"{best['grade3_precision']:.4f}"
)

print(
    f"Number predicted as G3: "
    f"{int(best['predicted_grade3_count'])}"
)


print()

print(
    "Best-threshold confusion matrix:"
)

print(
    best_cm
)


# =============================================================================
# SAVE THRESHOLD SUMMARY
# =============================================================================

summary_df = pd.DataFrame(
    [
        {

            "original_accuracy":
                original_accuracy,

            "original_balanced_accuracy":
                original_balanced_accuracy,

            "original_macro_f1":
                original_macro_f1,

            "original_g2_recall":
                original_recalls[
                    0
                ],

            "original_g3_recall":
                original_recalls[
                    1
                ],

            "original_g4_recall":
                original_recalls[
                    2
                ],

            "best_g3_threshold":
                best_threshold,

            "threshold_accuracy":
                best[
                    "accuracy"
                ],

            "threshold_balanced_accuracy":
                best[
                    "balanced_accuracy"
                ],

            "threshold_macro_f1":
                best[
                    "macro_f1"
                ],

            "threshold_g2_recall":
                best[
                    "grade2_recall"
                ],

            "threshold_g3_recall":
                best[
                    "grade3_recall"
                ],

            "threshold_g4_recall":
                best[
                    "grade4_recall"
                ],

            "threshold_g3_precision":
                best[
                    "grade3_precision"
                ],

            "threshold_g3_f1":
                best[
                    "grade3_f1"
                ],
        }
    ]
)


summary_df.to_csv(
    G3_THRESHOLD_SUMMARY_FILE,
    index=False
)


# =============================================================================
# FINAL SUMMARY
# =============================================================================

g3_audit = audit_df[
    audit_df[
        "grade"
    ]
    ==
    3
].iloc[
    0
]


print()

print(
    "=" * 80
)

print(
    "29H-A G3 AUDIT SUMMARY"
)

print(
    "=" * 80
)


print(
    f"G3 ROC-AUC: "
    f"{g3_audit['roc_auc']:.4f}"
)


print(
    f"G3 PR-AUC:  "
    f"{g3_audit['pr_auc']:.4f}"
)


print()

print(
    f"True-G3 mean P(G3): "
    f"{g3_audit['true_class_mean_probability']:.4f}"
)


print(
    f"Non-G3 mean P(G3):  "
    f"{g3_audit['non_class_mean_probability']:.4f}"
)


print()

print(
    f"Original Macro-F1: "
    f"{original_macro_f1:.4f}"
)


print(
    f"Best threshold Macro-F1: "
    f"{best['macro_f1']:.4f}"
)


print()

print(
    f"Original G3 Recall: "
    f"{original_recalls[1]:.4f}"
)


print(
    f"Threshold G3 Recall: "
    f"{best['grade3_recall']:.4f}"
)


print()

print(
    "IMPORTANT:"
)

print(
    "This threshold search used VALIDATION data only."
)

print(
    "The held-out TEST set was not used."
)


print()

print(
    "Saved:"
)

print(
    PER_CLASS_AUC_FILE
)

print(
    G3_CASES_FILE
)

print(
    G3_THRESHOLD_SEARCH_FILE
)

print(
    G3_THRESHOLD_SUMMARY_FILE
)


print(
    "=" * 80
)
