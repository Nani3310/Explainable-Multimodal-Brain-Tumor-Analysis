from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
)


# =============================================================================
# CONFIG
# =============================================================================

PROJECT_ROOT = (
    Path.home()
    / "Desktop"
    / "Project_Brain_Tumor"
)

MRI_INDEX_FILE = (
    PROJECT_ROOT
    / "clinical_processed"
    / "mri_grade_index.csv"
)

MASTER_FILE = (
    PROJECT_ROOT
    / "clinical"
    / "UCSF_PDGM_Clean_495_Patient_Master.xlsx"
)

MASTER_SHEET = "Patient_Master_495"

TEST_MRI_FEATURE_FILE = (
    PROJECT_ROOT
    / "results"
    / "mri_clinical_grade_test_mri_features.npz"
)

PREPROCESSING_BUNDLE_FILE = (
    PROJECT_ROOT
    / "models"
    / "mri_clinical_grade_simple_fusion_best.pkl"
)

FINAL_GRADE_CHECKPOINT = (
    PROJECT_ROOT
    / "models"
    / "mri_clinical_grade_degradation_aware_reliability_best.pth"
)

RESULT_DIR = (
    PROJECT_ROOT
    / "results"
)

RESULT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# =============================================================================
# OUTPUT FILES
# =============================================================================

TEST_SUMMARY_FILE = (
    RESULT_DIR
    / "final_reliability_grade_test_summary.csv"
)

CONDITION_SUMMARY_FILE = (
    RESULT_DIR
    / "final_reliability_grade_test_condition_summary.csv"
)

PREDICTIONS_FILE = (
    RESULT_DIR
    / "final_reliability_grade_test_predictions.csv"
)

CLEAN_CONFUSION_FILE = (
    RESULT_DIR
    / "final_reliability_grade_test_clean_confusion_matrix.csv"
)

PER_CLASS_FILE = (
    RESULT_DIR
    / "final_reliability_grade_test_per_class_metrics.csv"
)


# =============================================================================
# CONSTANTS — MUST MATCH NOTEBOOK 35B
# =============================================================================

SEED = 42

BATCH_SIZE = 32

MRI_EMBED_DIM = 64

CLINICAL_EMBED_DIM = 64

DROPOUT_MRI = 0.25

DROPOUT_CLINICAL = 0.20

DROPOUT_FUSION = 0.30

GATE_HIDDEN_DIM = 64

GATE_DROPOUT = 0.10


# =============================================================================
# PREDECLARED DEGRADATION SETTINGS FROM NOTEBOOK 35B
# =============================================================================

MRI_MASK_RATE = 0.35

MRI_NOISE_STD = 0.75

CLINICAL_MASK_RATE = 0.30

CLINICAL_NOISE_STD = 0.50


# =============================================================================
# IMPORTANT
#
# Test perturbation seeds are fixed and different from the validation seeds.
#
# They are NOT tuned.
# =============================================================================

TEST_MRI_DEGRADATION_SEED = (
    SEED + 1101
)

TEST_CLINICAL_DEGRADATION_SEED = (
    SEED + 1202
)


DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


GRADES = np.asarray(
    [
        2,
        3,
        4,
    ],
    dtype=np.int64
)


GRADE_TO_CLASS = {
    2: 0,
    3: 1,
    4: 2,
}


CLASS_TO_GRADE = {
    0: 2,
    1: 3,
    2: 4,
}


# =============================================================================
# HELPERS
# =============================================================================

def normalize_name(
    name
):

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
):

    normalized_map = {

        normalize_name(column):
            column

        for column
        in dataframe.columns
    }


    for candidate in candidate_names:

        candidate_normalized = normalize_name(
            candidate
        )


        if candidate_normalized in normalized_map:

            return normalized_map[
                candidate_normalized
            ]


    raise RuntimeError(

        "Could not find required column.\n"

        f"Tried: {candidate_names}\n"

        f"Available:\n"
        f"{list(dataframe.columns)}"
    )


# =============================================================================
# HEADER
# =============================================================================

print(
    "=" * 80
)

print(
    "NOTEBOOK 36B — FINAL LOCKED GRADE NOVELTY TEST EVALUATION"
)

print(
    "=" * 80
)


print()

print(
    "Final Grade architecture:"
)

print(
    "Notebook 35B — Degradation-Aware Reliability Fusion"
)


print()

print(
    "NO training."
)

print(
    "NO parameter updates."
)

print(
    "NO threshold tuning."
)

print(
    "NO architecture selection."
)


print()

print(
    f"Device: {DEVICE}"
)


if torch.cuda.is_available():

    print(
        "GPU:",
        torch.cuda.get_device_name(
            0
        )
    )


# =============================================================================
# LOAD FROZEN SPLITS
# =============================================================================

mri_index = pd.read_csv(
    MRI_INDEX_FILE
)


mri_index[
    "subject_id"
] = (
    mri_index[
        "subject_id"
    ]
    .astype(str)
    .str.strip()
)


train_df = mri_index[
    mri_index[
        "split"
    ]
    ==
    "train"
].copy()


val_df = mri_index[
    mri_index[
        "split"
    ]
    ==
    "validation"
].copy()


test_df = mri_index[
    mri_index[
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
    "FROZEN GRADE SPLITS"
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


print()

print(
    "Test grade distribution:"
)

print(
    test_df[
        "grade"
    ]
    .value_counts()
    .sort_index()
)


# =============================================================================
# SPLIT SAFETY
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
# LOAD LOCKED PREPROCESSING
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "LOADING LOCKED PREPROCESSING"
)

print(
    "=" * 80
)


preprocessing_bundle = joblib.load(
    PREPROCESSING_BUNDLE_FILE
)


mri_scaler = preprocessing_bundle[
    "mri_scaler"
]


mri_pca = preprocessing_bundle[
    "mri_pca"
]


clinical_preprocessor = preprocessing_bundle[
    "clinical_preprocessor"
]


fusion_scaler = preprocessing_bundle[
    "fusion_scaler"
]


NUMERIC_FEATURES = preprocessing_bundle[
    "clinical_numeric_features"
]


CATEGORICAL_FEATURES = preprocessing_bundle[
    "clinical_categorical_features"
]


print(
    "MRI scaler fitted on TRAIN only: YES"
)

print(
    "MRI PCA fitted on TRAIN only: YES"
)

print(
    "Clinical preprocessor fitted on TRAIN only: YES"
)

print(
    "Fusion scaler fitted on TRAIN only: YES"
)


# =============================================================================
# LOAD CLINICAL MASTER
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "LOADING TEST CLINICAL DATA"
)

print(
    "=" * 80
)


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
    ],
)


age_column = find_column(
    master_df,
    [
        "age",
        "age_at_mri",
        "age at mri",
        "age_at_diagnosis",
    ],
)


sex_column = find_column(
    master_df,
    [
        "sex",
        "gender",
    ],
)


mgmt_column = find_column(
    master_df,
    [
        "mgmt",
        "mgmt_status",
        "mgmt status",
    ],
)


idh_column = find_column(
    master_df,
    [
        "idh",
        "idh_status",
        "idh status",
    ],
)


one_p_19q_column = find_column(
    master_df,
    [
        "one_p_19q",
        "1p_19q",
        "1p/19q",
        "1p19q",
        "1p_19q_status",
    ],
)


eor_column = find_column(
    master_df,
    [
        "eor",
        "extent_of_resection",
        "extent of resection",
    ],
)


biopsy_column = find_column(
    master_df,
    [
        "biopsy_prior_to_imaging",
        "biopsy prior to imaging",
        "prior_biopsy",
        "biopsy_prior",
    ],
)


clinical_df = master_df[
    [
        subject_column,
        age_column,
        sex_column,
        mgmt_column,
        idh_column,
        one_p_19q_column,
        eor_column,
        biopsy_column,
    ]
].copy()


clinical_df.columns = [
    "subject_id",
    "age",
    "sex",
    "mgmt",
    "idh",
    "one_p_19q",
    "eor",
    "biopsy_prior_to_imaging",
]


clinical_df[
    "subject_id"
] = (
    clinical_df[
        "subject_id"
    ]
    .astype(str)
    .str.strip()
)


clinical_df[
    "age"
] = pd.to_numeric(

    clinical_df[
        "age"
    ],

    errors="coerce"
)


for column in [
    "sex",
    "mgmt",
    "idh",
    "one_p_19q",
    "eor",
    "biopsy_prior_to_imaging",
]:

    clinical_df[
        column
    ] = clinical_df[
        column
    ].apply(

        lambda value:
            str(value).strip()

        if pd.notna(
            value
        )

        else np.nan
    )


# =============================================================================
# MERGE TEST CLINICAL DATA
# =============================================================================

test_df = test_df.merge(

    clinical_df,

    on="subject_id",

    how="left",

    validate="one_to_one",
)


if len(
    test_df
) != 75:

    raise RuntimeError(
        f"Expected 75 test patients, "
        f"found {len(test_df)}."
    )


print(
    f"Test multimodal rows: "
    f"{len(test_df)}"
)


print()

print(
    "Clinical predictors:"
)

print(
    NUMERIC_FEATURES
    +
    CATEGORICAL_FEATURES
)


print()

print(
    "Grade used as predictor: NO"
)

print(
    "Grade is target only."
)


# =============================================================================
# LOAD TEST MRI FEATURE CACHE
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "LOADING TEST MRI FEATURES"
)

print(
    "=" * 80
)


cache = np.load(

    TEST_MRI_FEATURE_FILE,

    allow_pickle=True
)


X_mri_test_raw = cache[
    "features"
]


test_subjects = (
    cache[
        "subject_id"
    ]
    .astype(str)
)


test_grades_cache = (
    cache[
        "grade"
    ]
    .astype(
        np.int64
    )
)


expected_subjects = (
    test_df[
        "subject_id"
    ]
    .astype(str)
    .to_numpy()
)


expected_grades = (
    test_df[
        "grade"
    ]
    .astype(int)
    .to_numpy()
)


print(
    "Raw MRI test shape:",
    X_mri_test_raw.shape
)


if X_mri_test_raw.shape != (
    75,
    672
):

    raise RuntimeError(
        f"Unexpected MRI feature shape: "
        f"{X_mri_test_raw.shape}"
    )


if not np.array_equal(

    test_subjects,

    expected_subjects
):

    raise RuntimeError(
        "Test subject order mismatch."
    )


if not np.array_equal(

    test_grades_cache,

    expected_grades
):

    raise RuntimeError(
        "Test grade mismatch."
    )


if not np.isfinite(
    X_mri_test_raw
).all():

    raise RuntimeError(
        "NaN/Inf found in test MRI features."
    )


print()

print(
    "MRI cache subject/grade verification: PASSED"
)


# =============================================================================
# APPLY LOCKED MRI PREPROCESSING
# =============================================================================

X_mri_test_pca = mri_pca.transform(

    mri_scaler.transform(
        X_mri_test_raw
    )
)


print()

print(
    "MRI raw dimension:",
    X_mri_test_raw.shape[
        1
    ]
)


print(
    "MRI PCA dimension:",
    X_mri_test_pca.shape[
        1
    ]
)


# =============================================================================
# APPLY LOCKED CLINICAL PREPROCESSING
# =============================================================================

X_clinical_test = (
    clinical_preprocessor.transform(

        test_df[
            NUMERIC_FEATURES
            +
            CATEGORICAL_FEATURES
        ]
    )
)


X_clinical_test = np.asarray(
    X_clinical_test,
    dtype=np.float64
)


print(
    "Clinical processed dimension:",
    X_clinical_test.shape[
        1
    ]
)


# =============================================================================
# SAME FINAL INPUT SCALING AS NOTEBOOK 35B
# =============================================================================

X_test_combined = np.concatenate(

    [
        X_mri_test_pca,
        X_clinical_test,
    ],

    axis=1
)


X_test_combined = fusion_scaler.transform(
    X_test_combined
)


MRI_INPUT_DIM = (
    X_mri_test_pca.shape[
        1
    ]
)


CLINICAL_INPUT_DIM = (
    X_clinical_test.shape[
        1
    ]
)


X_mri_test = X_test_combined[
    :,
    :MRI_INPUT_DIM
].astype(
    np.float32
)


X_clinical_test = X_test_combined[
    :,
    MRI_INPUT_DIM:
].astype(
    np.float32
)


print()

print(
    "=" * 80
)

print(
    "FINAL TEST INPUTS"
)

print(
    "=" * 80
)


print(
    "MRI dimensions:",
    MRI_INPUT_DIM
)


print(
    "Clinical dimensions:",
    CLINICAL_INPUT_DIM
)


print(
    "MRI shape:",
    X_mri_test.shape
)


print(
    "Clinical shape:",
    X_clinical_test.shape
)


if MRI_INPUT_DIM != 32:

    raise RuntimeError(
        "Expected 32 MRI dimensions."
    )


if CLINICAL_INPUT_DIM != 24:

    raise RuntimeError(
        "Expected 24 clinical dimensions."
    )


# =============================================================================
# LABELS
# =============================================================================

y_test = np.asarray(
    [
        GRADE_TO_CLASS[
            int(grade)
        ]

        for grade in expected_grades
    ],
    dtype=np.int64
)


# =============================================================================
# MODEL — EXACT NOTEBOOK 35B ARCHITECTURE
# =============================================================================

class DegradationAwareReliabilityNet(
    nn.Module
):

    def __init__(
        self,
        mri_input_dim,
        clinical_input_dim,
    ):

        super().__init__()


        self.mri_branch = nn.Sequential(

            nn.Linear(
                mri_input_dim,
                128
            ),

            nn.LayerNorm(
                128
            ),

            nn.GELU(),

            nn.Dropout(
                DROPOUT_MRI
            ),

            nn.Linear(
                128,
                MRI_EMBED_DIM
            ),

            nn.LayerNorm(
                MRI_EMBED_DIM
            ),

            nn.GELU(),
        )


        self.clinical_branch = nn.Sequential(

            nn.Linear(
                clinical_input_dim,
                64
            ),

            nn.LayerNorm(
                64
            ),

            nn.GELU(),

            nn.Dropout(
                DROPOUT_CLINICAL
            ),

            nn.Linear(
                64,
                CLINICAL_EMBED_DIM
            ),

            nn.LayerNorm(
                CLINICAL_EMBED_DIM
            ),

            nn.GELU(),
        )


        self.fusion_head = nn.Sequential(

            nn.Linear(
                MRI_EMBED_DIM
                +
                CLINICAL_EMBED_DIM,
                64
            ),

            nn.LayerNorm(
                64
            ),

            nn.GELU(),

            nn.Dropout(
                DROPOUT_FUSION
            ),

            nn.Linear(
                64,
                3
            ),
        )


        self.reliability_gate = nn.Sequential(

            nn.Linear(
                MRI_EMBED_DIM
                +
                CLINICAL_EMBED_DIM,
                GATE_HIDDEN_DIM
            ),

            nn.LayerNorm(
                GATE_HIDDEN_DIM
            ),

            nn.GELU(),

            nn.Dropout(
                GATE_DROPOUT
            ),

            nn.Linear(
                GATE_HIDDEN_DIM,
                2
            ),
        )


    def forward(
        self,
        mri,
        clinical,
    ):

        mri_embedding = self.mri_branch(
            mri
        )


        clinical_embedding = self.clinical_branch(
            clinical
        )


        gate_input = torch.cat(

            [
                mri_embedding,
                clinical_embedding,
            ],

            dim=1
        )


        reliability_logits = (
            self.reliability_gate(
                gate_input
            )
        )


        alpha = torch.softmax(

            reliability_logits,

            dim=1
        )


        alpha_mri = alpha[
            :,
            0:1
        ]


        alpha_clinical = alpha[
            :,
            1:2
        ]


        weighted_mri = (

            2.0

            *

            alpha_mri

            *

            mri_embedding
        )


        weighted_clinical = (

            2.0

            *

            alpha_clinical

            *

            clinical_embedding
        )


        fused = torch.cat(

            [
                weighted_mri,
                weighted_clinical,
            ],

            dim=1
        )


        logits = self.fusion_head(
            fused
        )


        return (
            logits,
            alpha,
        )


# =============================================================================
# LOAD FINAL LOCKED MODEL
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "LOADING FINAL LOCKED GRADE NOVELTY MODEL"
)

print(
    "=" * 80
)


checkpoint = torch.load(

    FINAL_GRADE_CHECKPOINT,

    map_location="cpu",

    weights_only=False
)


model = DegradationAwareReliabilityNet(

    MRI_INPUT_DIM,

    CLINICAL_INPUT_DIM,
)


model.load_state_dict(

    checkpoint[
        "model_state_dict"
    ]
)


model = model.to(
    DEVICE
)


model.eval()


print(
    "Checkpoint epoch:",
    checkpoint[
        "epoch"
    ]
)


print(
    "Validation clean Macro-F1:",
    f"{checkpoint['clean_macro_f1']:.4f}"
)


print(
    "Validation robustness Macro-F1:",
    f"{checkpoint['robustness_macro_f1']:.4f}"
)


print(
    "Checkpoint used test set:",
    checkpoint.get(
        "test_used",
        False
    )
)


print()

print(
    "Model parameters frozen for evaluation: YES"
)


# =============================================================================
# DATASET
# =============================================================================

class TestDataset(
    Dataset
):

    def __init__(
        self,
        mri,
        clinical,
        labels,
    ):

        self.mri = torch.tensor(
            mri,
            dtype=torch.float32
        )


        self.clinical = torch.tensor(
            clinical,
            dtype=torch.float32
        )


        self.labels = torch.tensor(
            labels,
            dtype=torch.long
        )


    def __len__(
        self
    ):

        return len(
            self.labels
        )


    def __getitem__(
        self,
        index,
    ):

        return (
            self.mri[
                index
            ],

            self.clinical[
                index
            ],

            self.labels[
                index
            ],
        )


# =============================================================================
# DETERMINISTIC TEST DEGRADATION
# =============================================================================

def deterministic_degrade(
    array,
    mask_rate,
    noise_std,
    seed,
):

    rng = np.random.default_rng(
        seed
    )


    output = array.copy().astype(
        np.float32
    )


    mask = (

        rng.random(
            output.shape
        )

        <

        mask_rate
    )


    noise = rng.normal(

        loc=0.0,

        scale=noise_std,

        size=output.shape
    ).astype(
        np.float32
    )


    output = np.where(

        mask,

        0.0,

        output
        +
        noise
    )


    return output.astype(
        np.float32
    )


X_mri_test_degraded = deterministic_degrade(

    X_mri_test,

    MRI_MASK_RATE,

    MRI_NOISE_STD,

    TEST_MRI_DEGRADATION_SEED
)


X_clinical_test_degraded = deterministic_degrade(

    X_clinical_test,

    CLINICAL_MASK_RATE,

    CLINICAL_NOISE_STD,

    TEST_CLINICAL_DEGRADATION_SEED
)


TEST_CONDITIONS = {

    "clean":
        (
            X_mri_test,
            X_clinical_test
        ),

    "mri_degraded":
        (
            X_mri_test_degraded,
            X_clinical_test
        ),

    "clinical_degraded":
        (
            X_mri_test,
            X_clinical_test_degraded
        ),

    "mri_missing":
        (
            np.zeros_like(
                X_mri_test
            ),
            X_clinical_test
        ),

    "clinical_missing":
        (
            X_mri_test,
            np.zeros_like(
                X_clinical_test
            )
        ),
}


# =============================================================================
# EVALUATION
# =============================================================================

def evaluate_condition(
    condition_name,
    mri_array,
    clinical_array,
):

    dataset = TestDataset(

        mri_array,

        clinical_array,

        y_test
    )


    loader = DataLoader(

        dataset,

        batch_size=BATCH_SIZE,

        shuffle=False,

        num_workers=0,
    )


    true_list = []

    pred_list = []

    probability_list = []

    alpha_list = []


    model.eval()


    with torch.no_grad():

        for (
            mri,
            clinical,
            labels
        ) in loader:

            mri = mri.to(
                DEVICE
            )


            clinical = clinical.to(
                DEVICE
            )


            labels = labels.to(
                DEVICE
            )


            (
                logits,
                alpha
            ) = model(

                mri,

                clinical
            )


            probabilities = torch.softmax(

                logits,

                dim=1
            )


            predictions = torch.argmax(

                probabilities,

                dim=1
            )


            true_list.extend(

                labels
                .cpu()
                .numpy()
                .tolist()
            )


            pred_list.extend(

                predictions
                .cpu()
                .numpy()
                .tolist()
            )


            probability_list.extend(

                probabilities
                .cpu()
                .numpy()
                .tolist()
            )


            alpha_list.extend(

                alpha
                .cpu()
                .numpy()
                .tolist()
            )


    y_true = np.asarray(
        true_list,
        dtype=np.int64
    )


    y_pred = np.asarray(
        pred_list,
        dtype=np.int64
    )


    y_prob = np.asarray(
        probability_list,
        dtype=np.float64
    )


    alpha = np.asarray(
        alpha_list,
        dtype=np.float64
    )


    recalls = recall_score(

        y_true,

        y_pred,

        labels=[
            0,
            1,
            2,
        ],

        average=None,

        zero_division=0
    )


    class_f1 = f1_score(

        y_true,

        y_pred,

        labels=[
            0,
            1,
            2,
        ],

        average=None,

        zero_division=0
    )


    class_precision = precision_score(

        y_true,

        y_pred,

        labels=[
            0,
            1,
            2,
        ],

        average=None,

        zero_division=0
    )


    try:

        macro_auc = roc_auc_score(

            y_true,

            y_prob,

            labels=[
                0,
                1,
                2,
            ],

            multi_class="ovr",

            average="macro"
        )

    except ValueError:

        macro_auc = np.nan


    return {

        "condition":
            condition_name,

        "accuracy":
            accuracy_score(
                y_true,
                y_pred
            ),

        "balanced_accuracy":
            balanced_accuracy_score(
                y_true,
                y_pred
            ),

        "macro_f1":
            f1_score(

                y_true,

                y_pred,

                labels=[
                    0,
                    1,
                    2,
                ],

                average="macro",

                zero_division=0
            ),

        "weighted_f1":
            f1_score(

                y_true,

                y_pred,

                labels=[
                    0,
                    1,
                    2,
                ],

                average="weighted",

                zero_division=0
            ),

        "macro_precision":
            precision_score(

                y_true,

                y_pred,

                labels=[
                    0,
                    1,
                    2,
                ],

                average="macro",

                zero_division=0
            ),

        "macro_recall":
            recall_score(

                y_true,

                y_pred,

                labels=[
                    0,
                    1,
                    2,
                ],

                average="macro",

                zero_division=0
            ),

        "macro_auc":
            macro_auc,

        "recalls":
            recalls,

        "class_f1":
            class_f1,

        "class_precision":
            class_precision,

        "y_true":
            y_true,

        "y_pred":
            y_pred,

        "y_prob":
            y_prob,

        "alpha":
            alpha,
    }


# =============================================================================
# RUN ALL PREDECLARED TEST CONDITIONS
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "RUNNING ONE-TIME LOCKED TEST EVALUATION"
)

print(
    "=" * 80
)


results = {}


for (
    condition_name,
    (
        mri_array,
        clinical_array
    )
) in TEST_CONDITIONS.items():

    metrics = evaluate_condition(

        condition_name,

        mri_array,

        clinical_array
    )


    results[
        condition_name
    ] = metrics


    print()

    print(
        condition_name
    )


    print(
        f"Accuracy:      "
        f"{metrics['accuracy']:.4f}"
    )


    print(
        f"Balanced Acc.: "
        f"{metrics['balanced_accuracy']:.4f}"
    )


    print(
        f"Macro-F1:      "
        f"{metrics['macro_f1']:.4f}"
    )


    print(
        f"Macro-AUROC:   "
        f"{metrics['macro_auc']:.4f}"
    )


    print(
        f"Mean α MRI:      "
        f"{metrics['alpha'][:,0].mean():.4f}"
    )


    print(
        f"Mean α Clinical: "
        f"{metrics['alpha'][:,1].mean():.4f}"
    )


# =============================================================================
# CLEAN RESULT
# =============================================================================

clean = results[
    "clean"
]


clean_true_grade = np.asarray(
    [
        CLASS_TO_GRADE[
            int(value)
        ]

        for value in clean[
            "y_true"
        ]
    ]
)


clean_pred_grade = np.asarray(
    [
        CLASS_TO_GRADE[
            int(value)
        ]

        for value in clean[
            "y_pred"
        ]
    ]
)


clean_cm = confusion_matrix(

    clean_true_grade,

    clean_pred_grade,

    labels=[
        2,
        3,
        4,
    ]
)


# =============================================================================
# PER-CLASS CLEAN METRICS
# =============================================================================

per_class_rows = []


for class_index, grade in enumerate(
    GRADES
):

    binary_true = (
        clean_true_grade
        ==
        grade
    ).astype(
        int
    )


    probability = clean[
        "y_prob"
    ][
        :,
        class_index
    ]


    class_roc_auc = roc_auc_score(

        binary_true,

        probability
    )


    class_pr_auc = average_precision_score(

        binary_true,

        probability
    )


    per_class_rows.append(
        {

            "grade":
                int(
                    grade
                ),

            "precision":
                clean[
                    "class_precision"
                ][
                    class_index
                ],

            "recall":
                clean[
                    "recalls"
                ][
                    class_index
                ],

            "f1":
                clean[
                    "class_f1"
                ][
                    class_index
                ],

            "roc_auc":
                class_roc_auc,

            "pr_auc":
                class_pr_auc,
        }
    )


per_class_df = pd.DataFrame(
    per_class_rows
)


# =============================================================================
# ROBUSTNESS SCORE
# =============================================================================

robustness_mean_f1 = float(
    np.mean(
        [

            results[
                "mri_degraded"
            ][
                "macro_f1"
            ],

            results[
                "clinical_degraded"
            ][
                "macro_f1"
            ],

            results[
                "mri_missing"
            ][
                "macro_f1"
            ],

            results[
                "clinical_missing"
            ][
                "macro_f1"
            ],
        ]
    )
)


# =============================================================================
# RELIABILITY SHIFT CHECKS
# =============================================================================

clean_alpha_mri = float(
    clean[
        "alpha"
    ][:, 0].mean()
)


clean_alpha_clinical = float(
    clean[
        "alpha"
    ][:, 1].mean()
)


mri_degraded_alpha_mri = float(
    results[
        "mri_degraded"
    ][
        "alpha"
    ][:, 0].mean()
)


clinical_degraded_alpha_clinical = float(
    results[
        "clinical_degraded"
    ][
        "alpha"
    ][:, 1].mean()
)


mri_missing_alpha_mri = float(
    results[
        "mri_missing"
    ][
        "alpha"
    ][:, 0].mean()
)


clinical_missing_alpha_clinical = float(
    results[
        "clinical_missing"
    ][
        "alpha"
    ][:, 1].mean()
)


shift_checks = {

    "MRI degradation":
        (
            mri_degraded_alpha_mri
            <
            clean_alpha_mri
        ),

    "Clinical degradation":
        (
            clinical_degraded_alpha_clinical
            <
            clean_alpha_clinical
        ),

    "MRI missing":
        (
            mri_missing_alpha_mri
            <
            clean_alpha_mri
        ),

    "Clinical missing":
        (
            clinical_missing_alpha_clinical
            <
            clean_alpha_clinical
        ),
}


# =============================================================================
# FINAL CLEAN REPORT
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "FINAL CLEAN TEST RESULT — GRADE NOVELTY MODEL"
)

print(
    "=" * 80
)


print(
    f"Accuracy:          "
    f"{clean['accuracy']:.4f}"
)


print(
    f"Balanced Accuracy: "
    f"{clean['balanced_accuracy']:.4f}"
)


print(
    f"Macro-F1:          "
    f"{clean['macro_f1']:.4f}"
)


print(
    f"Weighted-F1:       "
    f"{clean['weighted_f1']:.4f}"
)


print(
    f"Macro Precision:   "
    f"{clean['macro_precision']:.4f}"
)


print(
    f"Macro Recall:      "
    f"{clean['macro_recall']:.4f}"
)


print(
    f"Macro-AUROC:       "
    f"{clean['macro_auc']:.4f}"
)


print()

print(
    "Per-class metrics:"
)


print(
    per_class_df.to_string(
        index=False
    )
)


print()

print(
    "Confusion Matrix"
)

print(
    "Rows = true, Columns = predicted"
)

print(
    "Grades = [2, 3, 4]"
)

print(
    clean_cm
)


print()

print(
    classification_report(

        clean_true_grade,

        clean_pred_grade,

        labels=[
            2,
            3,
            4,
        ],

        target_names=[
            "Grade 2",
            "Grade 3",
            "Grade 4",
        ],

        zero_division=0
    )
)


# =============================================================================
# RELIABILITY REPORT
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "FINAL TEST RELIABILITY / ROBUSTNESS"
)

print(
    "=" * 80
)


print(
    f"Validation robustness Macro-F1: "
    f"{checkpoint['robustness_macro_f1']:.4f}"
)


print(
    f"Test robustness Macro-F1:       "
    f"{robustness_mean_f1:.4f}"
)


print()

print(
    f"Clean MRI weight:        "
    f"{clean_alpha_mri:.4f}"
)


print(
    f"Degraded MRI weight:     "
    f"{mri_degraded_alpha_mri:.4f}"
)


print(
    f"Missing MRI weight:      "
    f"{mri_missing_alpha_mri:.4f}"
)


print()

print(
    f"Clean Clinical weight:    "
    f"{clean_alpha_clinical:.4f}"
)


print(
    f"Degraded Clinical weight: "
    f"{clinical_degraded_alpha_clinical:.4f}"
)


print(
    f"Missing Clinical weight:  "
    f"{clinical_missing_alpha_clinical:.4f}"
)


print()

for name, passed in shift_checks.items():

    print(
        f"{name:24s}: "
        f"{passed}"
    )


# =============================================================================
# VALIDATION -> TEST
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "VALIDATION / TEST COMPARISON"
)

print(
    "=" * 80
)


print(
    f"Validation Clean Macro-F1: "
    f"{checkpoint['clean_macro_f1']:.4f}"
)


print(
    f"Test Clean Macro-F1:       "
    f"{clean['macro_f1']:.4f}"
)


print(
    f"Change:                    "
    f"{clean['macro_f1'] - checkpoint['clean_macro_f1']:+.4f}"
)


print()

print(
    f"Validation Robustness F1: "
    f"{checkpoint['robustness_macro_f1']:.4f}"
)


print(
    f"Test Robustness F1:       "
    f"{robustness_mean_f1:.4f}"
)


print(
    f"Change:                   "
    f"{robustness_mean_f1 - checkpoint['robustness_macro_f1']:+.4f}"
)


# =============================================================================
# REFERENCE TEST BASELINES
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "REFERENCE GRADE TEST BASELINES"
)

print(
    "=" * 80
)


print(
    "Clinical-only:"
)

print(
    "Macro-F1       = 0.5957"
)

print(
    "Balanced Acc.  = 0.6352"
)

print(
    "Macro-AUROC    = 0.8741"
)


print()

print(
    "MRI-only 29H:"
)

print(
    "Macro-F1       = 0.4741"
)

print(
    "Balanced Acc.  = 0.4759"
)

print(
    "Macro-AUROC    = 0.9145"
)


print()

print(
    "Simple MRI + Clinical:"
)

print(
    "Macro-F1       = 0.5675"
)

print(
    "Balanced Acc.  = 0.5370"
)

print(
    "Macro-AUROC    = 0.9442"
)


print()

print(
    "FINAL Reliability-Aware Model:"
)

print(
    f"Macro-F1       = "
    f"{clean['macro_f1']:.4f}"
)


print(
    f"Balanced Acc.  = "
    f"{clean['balanced_accuracy']:.4f}"
)


print(
    f"Macro-AUROC    = "
    f"{clean['macro_auc']:.4f}"
)


# =============================================================================
# SAVE CONDITION SUMMARY
# =============================================================================

condition_rows = []


for condition_name, metrics in results.items():

    condition_rows.append(
        {

            "condition":
                condition_name,

            "accuracy":
                metrics[
                    "accuracy"
                ],

            "balanced_accuracy":
                metrics[
                    "balanced_accuracy"
                ],

            "macro_f1":
                metrics[
                    "macro_f1"
                ],

            "weighted_f1":
                metrics[
                    "weighted_f1"
                ],

            "macro_auc":
                metrics[
                    "macro_auc"
                ],

            "grade2_recall":
                metrics[
                    "recalls"
                ][0],

            "grade3_recall":
                metrics[
                    "recalls"
                ][1],

            "grade4_recall":
                metrics[
                    "recalls"
                ][2],

            "mean_alpha_mri":
                metrics[
                    "alpha"
                ][:, 0].mean(),

            "std_alpha_mri":
                metrics[
                    "alpha"
                ][:, 0].std(),

            "mean_alpha_clinical":
                metrics[
                    "alpha"
                ][:, 1].mean(),

            "std_alpha_clinical":
                metrics[
                    "alpha"
                ][:, 1].std(),
        }
    )


pd.DataFrame(
    condition_rows
).to_csv(

    CONDITION_SUMMARY_FILE,

    index=False
)


# =============================================================================
# SAVE LONG-FORM PREDICTIONS
# =============================================================================

prediction_rows = []


for condition_name, metrics in results.items():

    true_grade = np.asarray(
        [
            CLASS_TO_GRADE[
                int(value)
            ]

            for value in metrics[
                "y_true"
            ]
        ]
    )


    predicted_grade = np.asarray(
        [
            CLASS_TO_GRADE[
                int(value)
            ]

            for value in metrics[
                "y_pred"
            ]
        ]
    )


    for index in range(
        len(
            true_grade
        )
    ):

        prediction_rows.append(
            {

                "condition":
                    condition_name,

                "subject_id":
                    expected_subjects[
                        index
                    ],

                "true_grade":
                    true_grade[
                        index
                    ],

                "predicted_grade":
                    predicted_grade[
                        index
                    ],

                "prob_grade_2":
                    metrics[
                        "y_prob"
                    ][
                        index,
                        0
                    ],

                "prob_grade_3":
                    metrics[
                        "y_prob"
                    ][
                        index,
                        1
                    ],

                "prob_grade_4":
                    metrics[
                        "y_prob"
                    ][
                        index,
                        2
                    ],

                "alpha_mri":
                    metrics[
                        "alpha"
                    ][
                        index,
                        0
                    ],

                "alpha_clinical":
                    metrics[
                        "alpha"
                    ][
                        index,
                        1
                    ],

                "correct":
                    int(
                        true_grade[
                            index
                        ]
                        ==
                        predicted_grade[
                            index
                        ]
                    ),
            }
        )


pd.DataFrame(
    prediction_rows
).to_csv(

    PREDICTIONS_FILE,

    index=False
)


# =============================================================================
# SAVE CLEAN CONFUSION MATRIX
# =============================================================================

pd.DataFrame(

    clean_cm,

    index=[
        "True_Grade_2",
        "True_Grade_3",
        "True_Grade_4",
    ],

    columns=[
        "Pred_Grade_2",
        "Pred_Grade_3",
        "Pred_Grade_4",
    ],
).to_csv(
    CLEAN_CONFUSION_FILE
)


# =============================================================================
# SAVE PER-CLASS METRICS
# =============================================================================

per_class_df.to_csv(

    PER_CLASS_FILE,

    index=False
)


# =============================================================================
# SAVE FINAL SUMMARY
# =============================================================================

summary_df = pd.DataFrame(
    [
        {

            "model":
                "Degradation_Aware_Reliability_Fusion",

            "checkpoint_epoch":
                checkpoint[
                    "epoch"
                ],

            "test_n":
                len(
                    y_test
                ),

            "test_accuracy":
                clean[
                    "accuracy"
                ],

            "test_balanced_accuracy":
                clean[
                    "balanced_accuracy"
                ],

            "test_macro_f1":
                clean[
                    "macro_f1"
                ],

            "test_weighted_f1":
                clean[
                    "weighted_f1"
                ],

            "test_macro_precision":
                clean[
                    "macro_precision"
                ],

            "test_macro_recall":
                clean[
                    "macro_recall"
                ],

            "test_macro_auc":
                clean[
                    "macro_auc"
                ],

            "test_grade2_recall":
                clean[
                    "recalls"
                ][0],

            "test_grade3_recall":
                clean[
                    "recalls"
                ][1],

            "test_grade4_recall":
                clean[
                    "recalls"
                ][2],

            "validation_clean_macro_f1":
                checkpoint[
                    "clean_macro_f1"
                ],

            "validation_robustness_macro_f1":
                checkpoint[
                    "robustness_macro_f1"
                ],

            "test_robustness_macro_f1":
                robustness_mean_f1,

            "clean_mean_alpha_mri":
                clean_alpha_mri,

            "clean_mean_alpha_clinical":
                clean_alpha_clinical,

            "mri_degraded_alpha_mri":
                mri_degraded_alpha_mri,

            "clinical_degraded_alpha_clinical":
                clinical_degraded_alpha_clinical,

            "mri_missing_alpha_mri":
                mri_missing_alpha_mri,

            "clinical_missing_alpha_clinical":
                clinical_missing_alpha_clinical,

            "mri_degradation_shift_correct":
                shift_checks[
                    "MRI degradation"
                ],

            "clinical_degradation_shift_correct":
                shift_checks[
                    "Clinical degradation"
                ],

            "mri_missing_shift_correct":
                shift_checks[
                    "MRI missing"
                ],

            "clinical_missing_shift_correct":
                shift_checks[
                    "Clinical missing"
                ],

            "test_used_for_training":
                False,

            "test_used_for_model_selection":
                False,

            "model_locked_before_test":
                True,
        }
    ]
)


summary_df.to_csv(

    TEST_SUMMARY_FILE,

    index=False
)


# =============================================================================
# FINAL
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "FINAL GRADE NOVELTY TEST EVALUATION COMPLETE"
)

print(
    "=" * 80
)


print()

print(
    f"FINAL CLEAN TEST MACRO-F1 = "
    f"{clean['macro_f1']:.4f}"
)


print(
    f"FINAL CLEAN TEST BALANCED ACCURACY = "
    f"{clean['balanced_accuracy']:.4f}"
)


print(
    f"FINAL CLEAN TEST MACRO-AUROC = "
    f"{clean['macro_auc']:.4f}"
)


print(
    f"FINAL TEST ROBUSTNESS MACRO-F1 = "
    f"{robustness_mean_f1:.4f}"
)


print()

print(
    "THE FINAL GRADE MODEL IS NOW LOCKED."
)


print(
    "Do NOT tune this model using these test results."
)


print()

print(
    "Saved:"
)


print(
    TEST_SUMMARY_FILE
)

print(
    CONDITION_SUMMARY_FILE
)

print(
    PREDICTIONS_FILE
)

print(
    CLEAN_CONFUSION_FILE
)

print(
    PER_CLASS_FILE
)


print(
    "=" * 80
)
