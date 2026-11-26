from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
)


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CLINICAL_ROOT = PROJECT_ROOT / "clinical_processed"
RESULT_ROOT = PROJECT_ROOT / "results"
MODEL_ROOT = PROJECT_ROOT / "models"

RESULT_ROOT.mkdir(
    parents=True,
    exist_ok=True
)

MODEL_ROOT.mkdir(
    parents=True,
    exist_ok=True
)


TRAIN_PATH = (
    CLINICAL_ROOT
    / "train_grade.csv"
)

VAL_PATH = (
    CLINICAL_ROOT
    / "validation_grade.csv"
)

TEST_PATH = (
    CLINICAL_ROOT
    / "test_grade.csv"
)


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 80)
print("CLINICAL-ONLY GRADE BASELINE")
print("=" * 80)

train_df = pd.read_csv(TRAIN_PATH)
val_df = pd.read_csv(VAL_PATH)
test_df = pd.read_csv(TEST_PATH)

print(
    "Train:",
    len(train_df)
)

print(
    "Validation:",
    len(val_df)
)

print(
    "Test:",
    len(test_df)
)


# ============================================================
# PREPARE FEATURES
# ============================================================

META_COLUMNS = [
    "subject_id",
    "grade",
]


feature_columns = [
    c
    for c in train_df.columns
    if c not in META_COLUMNS
]


X_train = train_df[
    feature_columns
]

y_train = train_df[
    "grade"
].astype(int)


X_val = val_df[
    feature_columns
]

y_val = val_df[
    "grade"
].astype(int)


X_test = test_df[
    feature_columns
]

y_test = test_df[
    "grade"
].astype(int)


print()
print(
    "Number of features:",
    len(feature_columns)
)

print(
    "Feature names:"
)

for feature in feature_columns:
    print(
        " ",
        feature
    )


# ============================================================
# MODEL DEFINITIONS
# ============================================================

models = {

    "LogisticRegression":

        LogisticRegression(
            max_iter=5000,
            class_weight="balanced",
            solver="lbfgs",
            random_state=42,
        ),

    "RandomForest":

        RandomForestClassifier(
            n_estimators=500,
            max_depth=None,
            min_samples_split=2,
            min_samples_leaf=1,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
}


# ============================================================
# METRIC FUNCTION
# ============================================================

def evaluate_model(
    model,
    X,
    y,
    split_name,
):

    predictions = model.predict(
        X
    )

    probabilities = None

    if hasattr(
        model,
        "predict_proba"
    ):

        probabilities = model.predict_proba(
            X
        )

    accuracy = accuracy_score(
        y,
        predictions
    )

    balanced_accuracy = (
        balanced_accuracy_score(
            y,
            predictions
        )
    )

    macro_f1 = f1_score(
        y,
        predictions,
        average="macro"
    )

    weighted_f1 = f1_score(
        y,
        predictions,
        average="weighted"
    )

    macro_precision = precision_score(
        y,
        predictions,
        average="macro",
        zero_division=0,
    )

    macro_recall = recall_score(
        y,
        predictions,
        average="macro",
        zero_division=0,
    )

    auc = np.nan

    if probabilities is not None:

        try:

            auc = roc_auc_score(
                y,
                probabilities,
                multi_class="ovr",
                average="macro",
            )

        except ValueError:

            auc = np.nan


    cm = confusion_matrix(
        y,
        predictions,
        labels=[2, 3, 4]
    )


    print()
    print(
        "=" * 80
    )

    print(
        f"{split_name} RESULTS"
    )

    print(
        "=" * 80
    )

    print(
        f"Accuracy          : {accuracy:.4f}"
    )

    print(
        f"Balanced Accuracy : {balanced_accuracy:.4f}"
    )

    print(
        f"Macro F1          : {macro_f1:.4f}"
    )

    print(
        f"Weighted F1       : {weighted_f1:.4f}"
    )

    print(
        f"Macro Precision    : {macro_precision:.4f}"
    )

    print(
        f"Macro Recall      : {macro_recall:.4f}"
    )

    if not np.isnan(auc):

        print(
            f"Macro AUROC       : {auc:.4f}"
        )


    print()
    print(
        "Confusion Matrix"
    )

    print(
        "Rows = true, Columns = predicted"
    )

    print(
        "Labels = [2, 3, 4]"
    )

    print(cm)


    print()
    print(
        "Classification Report"
    )

    print(
        classification_report(
            y,
            predictions,
            labels=[2, 3, 4],
            target_names=[
                "Grade 2",
                "Grade 3",
                "Grade 4",
            ],
            zero_division=0,
        )
    )


    return {

        "split":
            split_name,

        "accuracy":
            accuracy,

        "balanced_accuracy":
            balanced_accuracy,

        "macro_f1":
            macro_f1,

        "weighted_f1":
            weighted_f1,

        "macro_precision":
            macro_precision,

        "macro_recall":
            macro_recall,

        "macro_auc":
            auc,
    }


# ============================================================
# TRAIN + VALIDATE
# ============================================================

validation_results = []
trained_models = {}


for model_name, model in models.items():

    print()
    print("=" * 80)

    print(
        f"TRAINING {model_name}"
    )

    print(
        "=" * 80
    )

    model.fit(
        X_train,
        y_train
    )

    trained_models[
        model_name
    ] = model

    metrics = evaluate_model(
        model,
        X_val,
        y_val,
        f"{model_name} VALIDATION"
    )

    metrics["model"] = model_name

    validation_results.append(
        metrics
    )


# ============================================================
# VALIDATION COMPARISON
# ============================================================

validation_df = pd.DataFrame(
    validation_results
)


print()
print("=" * 80)
print("VALIDATION MODEL COMPARISON")
print("=" * 80)

print(
    validation_df[
        [
            "model",
            "accuracy",
            "balanced_accuracy",
            "macro_f1",
            "weighted_f1",
            "macro_auc",
        ]
    ].to_string(
        index=False
    )
)


# ============================================================
# MODEL SELECTION
# ============================================================

# Primary selection criterion:
# Macro F1 because the grade classes are imbalanced.

best_row = validation_df.loc[
    validation_df["macro_f1"].idxmax()
]

best_model_name = best_row[
    "model"
]

best_model = trained_models[
    best_model_name
]


print()
print("=" * 80)
print("SELECTED CLINICAL BASELINE")
print("=" * 80)

print(
    "Model:",
    best_model_name
)

print(
    f"Validation Macro F1: "
    f"{best_row['macro_f1']:.4f}"
)


# ============================================================
# SAVE SELECTED MODEL
# ============================================================

import joblib

model_path = (
    MODEL_ROOT
    / "clinical_grade_best.pkl"
)

joblib.dump(
    best_model,
    model_path
)

print()
print(
    "Saved model:"
)

print(
    model_path
)


# ============================================================
# FINAL TEST EVALUATION
# ============================================================

test_metrics = evaluate_model(
    best_model,
    X_test,
    y_test,
    f"{best_model_name} TEST"
)

test_metrics["model"] = (
    best_model_name
)


# ============================================================
# SAVE RESULTS
# ============================================================

validation_output = (
    RESULT_ROOT
    / "clinical_grade_validation_comparison.csv"
)

validation_df.to_csv(
    validation_output,
    index=False
)


test_output = (
    RESULT_ROOT
    / "clinical_grade_test_results.csv"
)

pd.DataFrame(
    [test_metrics]
).to_csv(
    test_output,
    index=False
)


# ============================================================
# SAVE PREDICTIONS
# ============================================================

test_predictions = best_model.predict(
    X_test
)

prediction_output = pd.DataFrame({
    "subject_id":
        test_df["subject_id"],

    "true_grade":
        y_test.values,

    "predicted_grade":
        test_predictions,
})


# Add probability columns if available.
if hasattr(
    best_model,
    "predict_proba"
):

    probabilities = (
        best_model.predict_proba(
            X_test
        )
    )

    classes = best_model.classes_

    for i, cls in enumerate(classes):

        prediction_output[
            f"prob_grade_{cls}"
        ] = probabilities[:, i]


prediction_path = (
    RESULT_ROOT
    / "clinical_grade_test_predictions.csv"
)

prediction_output.to_csv(
    prediction_path,
    index=False
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print()
print("=" * 80)
print("CLINICAL GRADE BASELINE COMPLETE")
print("=" * 80)

print(
    "Selected model:",
    best_model_name
)

print(
    f"Test Accuracy: "
    f"{test_metrics['accuracy']:.4f}"
)

print(
    f"Test Balanced Accuracy: "
    f"{test_metrics['balanced_accuracy']:.4f}"
)

print(
    f"Test Macro F1: "
    f"{test_metrics['macro_f1']:.4f}"
)

print(
    f"Test Weighted F1: "
    f"{test_metrics['weighted_f1']:.4f}"
)

print(
    f"Test Macro AUROC: "
    f"{test_metrics['macro_auc']:.4f}"
)

print()
print("Files:")
print(validation_output)
print(test_output)
print(prediction_path)
print(model_path)

print()
print("=" * 80)
