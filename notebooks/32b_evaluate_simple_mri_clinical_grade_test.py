from pathlib import Path
import random

import joblib
import nibabel as nib
import numpy as np
import pandas as pd

import torch
from torch.utils.data import Dataset, DataLoader

from monai.networks.nets import SwinUNETR
from monai.transforms import Resize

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

TEST_ROI_FILE = (
    PROJECT_ROOT
    / "results"
    / "mri_grade_29h_test_predicted_tumor_bboxes.csv"
)

SEGMENTATION_CHECKPOINT = (
    PROJECT_ROOT
    / "models"
    / "swinunetr_best.pth"
)

LOCKED_MODEL_FILE = (
    PROJECT_ROOT
    / "models"
    / "mri_clinical_grade_simple_fusion_best.pkl"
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

TEST_MRI_FEATURE_FILE = (
    RESULT_DIR
    / "mri_clinical_grade_test_mri_features.npz"
)

# Existing MRI-survival test features are mathematically identical:
# same four modalities, predicted tumor ROI, frozen segmentation-pretrained Swin,
# same 96^3 input and same 672-D GAP representation.
#
# We may safely reuse them only after subject-ID verification.

SURVIVAL_TEST_FEATURE_FILE = (
    RESULT_DIR
    / "mri_survival_test_swin_roi_features.npz"
)

TEST_RESULTS_FILE = (
    RESULT_DIR
    / "mri_clinical_grade_test_results.csv"
)

TEST_PREDICTIONS_FILE = (
    RESULT_DIR
    / "mri_clinical_grade_test_predictions.csv"
)

TEST_CONFUSION_FILE = (
    RESULT_DIR
    / "mri_clinical_grade_test_confusion_matrix.csv"
)

TEST_CLASS_METRICS_FILE = (
    RESULT_DIR
    / "mri_clinical_grade_test_per_class_metrics.csv"
)


# =============================================================================
# SETTINGS
# =============================================================================

INPUT_SIZE = (
    96,
    96,
    96,
)

MRI_RAW_FEATURE_DIM = (
    96
    +
    192
    +
    384
)

BATCH_SIZE = 1

NUM_WORKERS = 2

SEED = 42

REBUILD_TEST_MRI_FEATURE_CACHE = False

GRADES = np.array(
    [
        2,
        3,
        4,
    ],
    dtype=np.int64
)


DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


# =============================================================================
# REPRODUCIBILITY
# =============================================================================

random.seed(
    SEED
)

np.random.seed(
    SEED
)

torch.manual_seed(
    SEED
)

if torch.cuda.is_available():

    torch.cuda.manual_seed_all(
        SEED
    )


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

        normalized_candidate = (
            normalize_name(
                candidate
            )
        )


        if normalized_candidate in normalized_map:

            return normalized_map[
                normalized_candidate
            ]


    raise RuntimeError(

        "Could not find required column.\n"

        f"Tried: {candidate_names}\n\n"

        f"Available columns:\n"
        f"{list(dataframe.columns)}"
    )


# =============================================================================
# HEADER
# =============================================================================

print(
    "=" * 80
)

print(
    "NOTEBOOK 32B — FINAL SIMPLE MRI + CLINICAL GRADE TEST EVALUATION"
)

print(
    "=" * 80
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

    print(
        "GPU memory:",
        f"{torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB"
    )


# =============================================================================
# LOAD MRI GRADE INDEX
# =============================================================================

mri_df = pd.read_csv(
    MRI_INDEX_FILE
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


train_df = mri_df[
    mri_df[
        "split"
    ]
    ==
    "train"
].copy()


val_df = mri_df[
    mri_df[
        "split"
    ]
    ==
    "validation"
].copy()


test_df = mri_df[
    mri_df[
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
# LOAD LOCKED NOTEBOOK-32 MODEL
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "LOADING LOCKED SIMPLE-FUSION MODEL"
)

print(
    "=" * 80
)


bundle = joblib.load(
    LOCKED_MODEL_FILE
)


mri_scaler = bundle[
    "mri_scaler"
]

mri_pca = bundle[
    "mri_pca"
]

clinical_preprocessor = bundle[
    "clinical_preprocessor"
]

fusion_scaler = bundle[
    "fusion_scaler"
]

classifier = bundle[
    "classifier"
]


NUMERIC_FEATURES = bundle[
    "clinical_numeric_features"
]

CATEGORICAL_FEATURES = bundle[
    "clinical_categorical_features"
]


print(
    "Model:",
    bundle[
        "model_name"
    ]
)


print(
    "Validation Accuracy:",
    f"{bundle['validation_accuracy']:.4f}"
)


print(
    "Validation Balanced Accuracy:",
    f"{bundle['validation_balanced_accuracy']:.4f}"
)


print(
    "Validation Macro-F1:",
    f"{bundle['validation_macro_f1']:.4f}"
)


print(
    "Validation Macro-AUROC:",
    f"{bundle['validation_macro_auc']:.4f}"
)


print()

print(
    "Validation recalls:"
)

print(
    f"G2: {bundle['validation_grade2_recall']:.4f}"
)

print(
    f"G3: {bundle['validation_grade3_recall']:.4f}"
)

print(
    f"G4: {bundle['validation_grade4_recall']:.4f}"
)


print()

print(
    "Locked classifier:",
    bundle[
        "model_name"
    ]
)


print(
    "MRI PCA components:",
    bundle[
        "mri_pca_components"
    ]
)


print(
    "Test used for model selection:",
    bundle[
        "test_used_for_selection"
    ]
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
        f"found {len(test_df)}"
    )


print(
    f"Test multimodal rows: {len(test_df)}"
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
    "Grade is TARGET only, not a clinical predictor."
)


# =============================================================================
# LOAD PREDICTED TEST ROI
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "LOADING PREDICTED TEST TUMOR ROIs"
)

print(
    "=" * 80
)


roi_df = pd.read_csv(
    TEST_ROI_FILE
)


roi_df[
    "subject_id"
] = (
    roi_df[
        "subject_id"
    ]
    .astype(str)
)


test_df = test_df.merge(

    roi_df,

    on=[
        "subject_id",
        "split",
    ],

    how="inner",

    validate="one_to_one",
)


if len(
    test_df
) != 75:

    raise RuntimeError(
        f"Expected 75 test ROI records, "
        f"found {len(test_df)}"
    )


print(
    f"Usable test predicted ROIs: {len(test_df)}"
)


print(
    "Fallback full-volume cases:",
    int(
        test_df[
            "fallback_full_volume"
        ].sum()
    )
)


print()

print(
    "Ground-truth segmentation used: NO"
)


# =============================================================================
# MRI LOADING
# =============================================================================

def load_nifti(
    path
):

    volume = nib.load(
        str(path)
    ).get_fdata(
        dtype=np.float32
    )


    if not np.isfinite(
        volume
    ).all():

        raise RuntimeError(
            f"NaN/Inf found in {path}"
        )


    return volume


def load_four_modalities(
    row
):

    t1 = load_nifti(
        row[
            "t1_path"
        ]
    )

    t1c = load_nifti(
        row[
            "t1c_path"
        ]
    )

    t2 = load_nifti(
        row[
            "t2_path"
        ]
    )

    flair = load_nifti(
        row[
            "flair_path"
        ]
    )


    shapes = {
        t1.shape,
        t1c.shape,
        t2.shape,
        flair.shape,
    }


    if len(
        shapes
    ) != 1:

        raise RuntimeError(
            f"MRI shape mismatch for "
            f"{row['subject_id']}: "
            f"{shapes}"
        )


    return np.stack(

        [
            t1,
            t1c,
            t2,
            flair,
        ],

        axis=0

    ).astype(
        np.float32
    )


# =============================================================================
# MRI DATASET
# =============================================================================

class TestMRIRoiDataset(
    Dataset
):

    def __init__(
        self,
        dataframe,
    ):

        self.df = (
            dataframe
            .reset_index(
                drop=True
            )
            .copy()
        )


        self.resize = Resize(

            spatial_size=
                INPUT_SIZE,

            mode="trilinear",
        )


    def __len__(
        self
    ):

        return len(
            self.df
        )


    def __getitem__(
        self,
        index,
    ):

        row = self.df.iloc[
            index
        ]


        image = load_four_modalities(
            row
        )


        image = image[
            :,
            int(row["x0"]):int(row["x1"]),
            int(row["y0"]):int(row["y1"]),
            int(row["z0"]):int(row["z1"]),
        ]


        image = torch.from_numpy(
            image
        ).float()


        image = self.resize(
            image
        )


        return {

            "image":
                image,

            "subject_id":
                str(
                    row[
                        "subject_id"
                    ]
                ),

            "grade":
                torch.tensor(
                    int(
                        row[
                            "grade"
                        ]
                    ),
                    dtype=torch.long
                ),
        }


# =============================================================================
# LOAD FROZEN SEGMENTATION SWIN
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "LOADING FROZEN SEGMENTATION-PRETRAINED SWIN"
)

print(
    "=" * 80
)


swin_unetr = SwinUNETR(

    in_channels=4,

    out_channels=4,

    feature_size=24,

    use_checkpoint=False,
)


checkpoint = torch.load(

    SEGMENTATION_CHECKPOINT,

    map_location="cpu",

    weights_only=False,
)


swin_unetr.load_state_dict(

    checkpoint[
        "model_state_dict"
    ]
)


encoder = (
    swin_unetr.swinViT
)


for parameter in encoder.parameters():

    parameter.requires_grad = False


encoder = encoder.to(
    DEVICE
)

encoder.eval()


print(
    "Segmentation checkpoint epoch:",
    checkpoint[
        "epoch"
    ]
)


print(
    "Stored validation Dice:",
    checkpoint[
        "val_dice"
    ]
)


print()

print(
    "Encoder frozen: YES"
)

print(
    "MRI-grade-trained encoder used: NO"
)


# =============================================================================
# FEATURE EXTRACTION
# =============================================================================

def extract_test_mri_features():

    dataset = TestMRIRoiDataset(
        test_df
    )


    loader = DataLoader(

        dataset,

        batch_size=BATCH_SIZE,

        shuffle=False,

        num_workers=NUM_WORKERS,

        pin_memory=True,
    )


    features_list = []

    subject_list = []

    grade_list = []


    with torch.no_grad():

        for count, batch in enumerate(
            loader,
            start=1
        ):

            images = (
                batch[
                    "image"
                ]
                .to(
                    DEVICE,
                    non_blocking=True
                )
            )


            with torch.amp.autocast(

                device_type="cuda",

                enabled=torch.cuda.is_available()
            ):

                hidden_states = encoder(

                    images,

                    normalize=True
                )


                f96 = hidden_states[
                    -3
                ]

                f192 = hidden_states[
                    -2
                ]

                f384 = hidden_states[
                    -1
                ]


                p96 = f96.mean(
                    dim=(
                        2,
                        3,
                        4
                    )
                )


                p192 = f192.mean(
                    dim=(
                        2,
                        3,
                        4
                    )
                )


                p384 = f384.mean(
                    dim=(
                        2,
                        3,
                        4
                    )
                )


                fused = torch.cat(

                    [
                        p96,
                        p192,
                        p384,
                    ],

                    dim=1
                )


            features_list.append(

                fused
                .float()
                .cpu()
                .numpy()
            )


            subject_list.extend(
                batch[
                    "subject_id"
                ]
            )


            grade_list.extend(

                batch[
                    "grade"
                ]
                .cpu()
                .numpy()
                .tolist()
            )


            if (
                count % 10
                ==
                0
                or
                count
                ==
                len(
                    loader
                )
            ):

                print(
                    f"Test MRI features: "
                    f"{count}/"
                    f"{len(loader)}"
                )


    return (

        np.concatenate(
            features_list,
            axis=0
        ),

        np.asarray(
            subject_list
        ),

        np.asarray(
            grade_list,
            dtype=np.int64
        ),
    )


# =============================================================================
# GET TEST MRI FEATURES
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "TEST MRI FEATURE PREPARATION"
)

print(
    "=" * 80
)


expected_test_subjects = (
    test_df[
        "subject_id"
    ]
    .astype(str)
    .to_numpy()
)


expected_test_grades = (
    test_df[
        "grade"
    ]
    .astype(int)
    .to_numpy()
)


loaded_from_existing_cache = False


# -----------------------------------------------------------------------------
# Prefer dedicated Grade test cache if already available
# -----------------------------------------------------------------------------

if (
    TEST_MRI_FEATURE_FILE.exists()
    and
    not REBUILD_TEST_MRI_FEATURE_CACHE
):

    print(
        "Loading existing dedicated Grade test MRI feature cache..."
    )


    cached = np.load(

        TEST_MRI_FEATURE_FILE,

        allow_pickle=True
    )


    X_mri_test = cached[
        "features"
    ]


    test_subjects = cached[
        "subject_id"
    ]


    y_test = cached[
        "grade"
    ]


    loaded_from_existing_cache = True


# -----------------------------------------------------------------------------
# Otherwise reuse already-computed MRI-survival test representation
# if and ONLY if subject IDs match exactly.
# -----------------------------------------------------------------------------

elif (
    SURVIVAL_TEST_FEATURE_FILE.exists()
    and
    not REBUILD_TEST_MRI_FEATURE_CACHE
):

    print(
        "Found existing MRI-survival test feature cache."
    )

    print(
        "Verifying that its 672-D MRI representation "
        "and subject ordering match this Grade test split..."
    )


    survival_cache = np.load(

        SURVIVAL_TEST_FEATURE_FILE,

        allow_pickle=True
    )


    candidate_features = survival_cache[
        "features"
    ]


    candidate_subjects = (
        survival_cache[
            "subject_id"
        ]
        .astype(str)
    )


    if (
        candidate_features.shape
        ==
        (
            75,
            MRI_RAW_FEATURE_DIM
        )
        and
        np.array_equal(
            candidate_subjects,
            expected_test_subjects
        )
    ):

        print(
            "Subject-ID verification: PASSED"
        )

        print(
            "Reusing identical frozen-Swin MRI features."
        )


        X_mri_test = candidate_features

        test_subjects = candidate_subjects

        y_test = expected_test_grades


        np.savez_compressed(

            TEST_MRI_FEATURE_FILE,

            features=X_mri_test,

            subject_id=test_subjects,

            grade=y_test,
        )


        loaded_from_existing_cache = True


    else:

        print(
            "Existing survival cache could not be safely reused."
        )

        print(
            "Extracting Grade test MRI features directly..."
        )


# -----------------------------------------------------------------------------
# Extract if no verified cache was loaded
# -----------------------------------------------------------------------------

if not loaded_from_existing_cache:

    (
        X_mri_test,
        test_subjects,
        y_test,
    ) = extract_test_mri_features()


    np.savez_compressed(

        TEST_MRI_FEATURE_FILE,

        features=X_mri_test,

        subject_id=test_subjects,

        grade=y_test,
    )


print()

print(
    "Test MRI feature shape:",
    X_mri_test.shape
)


if X_mri_test.shape != (
    75,
    MRI_RAW_FEATURE_DIM
):

    raise RuntimeError(
        f"Unexpected MRI feature shape: "
        f"{X_mri_test.shape}"
    )


if not np.isfinite(
    X_mri_test
).all():

    raise RuntimeError(
        "NaN/Inf found in test MRI features."
    )


if not np.array_equal(

    test_subjects.astype(str),

    expected_test_subjects
):

    raise RuntimeError(
        "Test MRI feature subject ordering mismatch."
    )


if not np.array_equal(

    y_test.astype(int),

    expected_test_grades
):

    raise RuntimeError(
        "Test grade labels mismatch."
    )


# =============================================================================
# APPLY TRAIN-FITTED MRI TRANSFORMS
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "APPLYING LOCKED MRI PREPROCESSING"
)

print(
    "=" * 80
)


X_mri_test_scaled = (
    mri_scaler.transform(
        X_mri_test
    )
)


X_mri_test_pca = (
    mri_pca.transform(
        X_mri_test_scaled
    )
)


print(
    "Raw MRI dimensions:",
    X_mri_test.shape[
        1
    ]
)


print(
    "MRI PCA dimensions:",
    X_mri_test_pca.shape[
        1
    ]
)


print(
    "MRI scaler fitted on training set only: YES"
)

print(
    "MRI PCA fitted on training set only: YES"
)


# =============================================================================
# APPLY TRAIN-FITTED CLINICAL PREPROCESSOR
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "APPLYING LOCKED CLINICAL PREPROCESSING"
)

print(
    "=" * 80
)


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
    "Processed clinical dimensions:",
    X_clinical_test.shape[
        1
    ]
)


print(
    "Clinical preprocessor fitted on training set only: YES"
)


# =============================================================================
# SIMPLE FUSION
# =============================================================================

X_test_fused = np.concatenate(

    [
        X_mri_test_pca,
        X_clinical_test,
    ],

    axis=1
)


print()

print(
    "=" * 80
)

print(
    "LOCKED SIMPLE FUSION"
)

print(
    "=" * 80
)


print(
    "MRI dimensions:",
    X_mri_test_pca.shape[
        1
    ]
)


print(
    "Clinical dimensions:",
    X_clinical_test.shape[
        1
    ]
)


print(
    "Fused dimensions:",
    X_test_fused.shape[
        1
    ]
)


X_test_fused_scaled = (
    fusion_scaler.transform(
        X_test_fused
    )
)


print(
    "Fusion scaler fitted on training set only: YES"
)


# =============================================================================
# PROBABILITY ORDER HELPER
# =============================================================================

def ordered_probabilities(
    model,
    probabilities,
):

    ordered = np.zeros(

        (
            probabilities.shape[
                0
            ],
            3
        ),

        dtype=np.float64
    )


    model_classes = np.asarray(
        model.classes_
    )


    for output_index, grade in enumerate(
        GRADES
    ):

        matches = np.where(
            model_classes
            ==
            grade
        )[0]


        if len(
            matches
        ) != 1:

            raise RuntimeError(
                f"Grade {grade} missing "
                f"from classifier classes."
            )


        ordered[
            :,
            output_index
        ] = probabilities[
            :,
            matches[
                0
            ]
        ]


    return ordered


# =============================================================================
# FINAL TEST PREDICTION
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "RUNNING ONE-TIME HELD-OUT TEST EVALUATION"
)

print(
    "=" * 80
)


test_predictions = classifier.predict(
    X_test_fused_scaled
)


raw_probabilities = classifier.predict_proba(
    X_test_fused_scaled
)


test_probabilities = ordered_probabilities(

    classifier,

    raw_probabilities
)


# =============================================================================
# OVERALL METRICS
# =============================================================================

accuracy = accuracy_score(
    y_test,
    test_predictions
)


balanced_accuracy = (
    balanced_accuracy_score(
        y_test,
        test_predictions
    )
)


macro_f1 = f1_score(

    y_test,

    test_predictions,

    labels=GRADES,

    average="macro",

    zero_division=0
)


weighted_f1 = f1_score(

    y_test,

    test_predictions,

    labels=GRADES,

    average="weighted",

    zero_division=0
)


macro_precision = precision_score(

    y_test,

    test_predictions,

    labels=GRADES,

    average="macro",

    zero_division=0
)


macro_recall = recall_score(

    y_test,

    test_predictions,

    labels=GRADES,

    average="macro",

    zero_division=0
)


macro_auc = roc_auc_score(

    y_test,

    test_probabilities,

    labels=GRADES,

    multi_class="ovr",

    average="macro"
)


# =============================================================================
# PER-CLASS METRICS
# =============================================================================

precisions = precision_score(

    y_test,

    test_predictions,

    labels=GRADES,

    average=None,

    zero_division=0
)


recalls = recall_score(

    y_test,

    test_predictions,

    labels=GRADES,

    average=None,

    zero_division=0
)


class_f1s = f1_score(

    y_test,

    test_predictions,

    labels=GRADES,

    average=None,

    zero_division=0
)


per_class_rows = []


for class_index, grade in enumerate(
    GRADES
):

    binary_true = (
        y_test
        ==
        grade
    ).astype(
        int
    )


    class_probability = (
        test_probabilities[
            :,
            class_index
        ]
    )


    class_roc_auc = roc_auc_score(

        binary_true,

        class_probability
    )


    class_pr_auc = average_precision_score(

        binary_true,

        class_probability
    )


    per_class_rows.append(
        {

            "grade":
                int(
                    grade
                ),

            "precision":
                precisions[
                    class_index
                ],

            "recall":
                recalls[
                    class_index
                ],

            "f1":
                class_f1s[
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
# CONFUSION MATRIX
# =============================================================================

cm = confusion_matrix(

    y_test,

    test_predictions,

    labels=GRADES
)


# =============================================================================
# PRINT FINAL RESULTS
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "FINAL SIMPLE MRI + CLINICAL GRADE TEST RESULTS"
)

print(
    "=" * 80
)


print(
    f"Accuracy:          "
    f"{accuracy:.4f}"
)


print(
    f"Balanced Accuracy: "
    f"{balanced_accuracy:.4f}"
)


print(
    f"Macro-F1:          "
    f"{macro_f1:.4f}"
)


print(
    f"Weighted-F1:       "
    f"{weighted_f1:.4f}"
)


print(
    f"Macro Precision:   "
    f"{macro_precision:.4f}"
)


print(
    f"Macro Recall:      "
    f"{macro_recall:.4f}"
)


print(
    f"Macro-AUROC:       "
    f"{macro_auc:.4f}"
)


print()

print(
    "Per-grade metrics:"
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
    cm
)


print()

print(
    classification_report(

        y_test,

        test_predictions,

        labels=GRADES,

        target_names=[
            "Grade 2",
            "Grade 3",
            "Grade 4",
        ],

        zero_division=0
    )
)


# =============================================================================
# SAVE PATIENT-LEVEL PREDICTIONS
# =============================================================================

predictions_df = pd.DataFrame(
    {

        "subject_id":
            test_subjects,

        "true_grade":
            y_test,

        "predicted_grade":
            test_predictions,

        "prob_grade_2":
            test_probabilities[
                :,
                0
            ],

        "prob_grade_3":
            test_probabilities[
                :,
                1
            ],

        "prob_grade_4":
            test_probabilities[
                :,
                2
            ],

        "correct":
            (
                y_test
                ==
                test_predictions
            ).astype(
                int
            ),
    }
)


predictions_df.to_csv(

    TEST_PREDICTIONS_FILE,

    index=False
)


# =============================================================================
# SAVE CONFUSION MATRIX
# =============================================================================

cm_df = pd.DataFrame(

    cm,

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
)


cm_df.to_csv(
    TEST_CONFUSION_FILE
)


# =============================================================================
# SAVE CLASS METRICS
# =============================================================================

per_class_df.to_csv(

    TEST_CLASS_METRICS_FILE,

    index=False
)


# =============================================================================
# SAVE SUMMARY
# =============================================================================

results_df = pd.DataFrame(
    [
        {

            "model":
                bundle[
                    "model_name"
                ],

            "test_n":
                len(
                    y_test
                ),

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
                macro_auc,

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
                class_f1s[
                    0
                ],

            "grade3_f1":
                class_f1s[
                    1
                ],

            "grade4_f1":
                class_f1s[
                    2
                ],

            "validation_macro_f1":
                bundle[
                    "validation_macro_f1"
                ],

            "validation_balanced_accuracy":
                bundle[
                    "validation_balanced_accuracy"
                ],

            "validation_macro_auc":
                bundle[
                    "validation_macro_auc"
                ],

            "ground_truth_segmentation_used":
                False,

            "grade_used_as_clinical_predictor":
                False,

            "test_used_for_training":
                False,

            "test_used_for_model_selection":
                False,
        }
    ]
)


results_df.to_csv(

    TEST_RESULTS_FILE,

    index=False
)


# =============================================================================
# VALIDATION / TEST COMPARISON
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
    f"Validation Macro-F1: "
    f"{bundle['validation_macro_f1']:.4f}"
)


print(
    f"Test Macro-F1:       "
    f"{macro_f1:.4f}"
)


print(
    f"Change:              "
    f"{macro_f1 - bundle['validation_macro_f1']:+.4f}"
)


print()

print(
    f"Validation Balanced Accuracy: "
    f"{bundle['validation_balanced_accuracy']:.4f}"
)


print(
    f"Test Balanced Accuracy:       "
    f"{balanced_accuracy:.4f}"
)


print(
    f"Change:                       "
    f"{balanced_accuracy - bundle['validation_balanced_accuracy']:+.4f}"
)


print()

print(
    f"Validation Macro-AUROC: "
    f"{bundle['validation_macro_auc']:.4f}"
)


print(
    f"Test Macro-AUROC:       "
    f"{macro_auc:.4f}"
)


print(
    f"Change:                 "
    f"{macro_auc - bundle['validation_macro_auc']:+.4f}"
)


# =============================================================================
# REFERENCE TEST BASELINES
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "REFERENCE TEST BASELINES"
)

print(
    "=" * 80
)


print(
    "Clinical-only Grade Random Forest:"
)

print(
    "Accuracy       = 0.7867"
)

print(
    "Balanced Acc.  = 0.6352"
)

print(
    "Macro-F1       = 0.5957"
)

print(
    "Macro-AUROC    = 0.8741"
)


print()

print(
    "MRI-only 29H:"
)

print(
    "Accuracy       = 0.8400"
)

print(
    "Balanced Acc.  = 0.4759"
)

print(
    "Macro-F1       = 0.4741"
)

print(
    "Macro-AUROC    = 0.9145"
)


print()

print(
    "Simple MRI + Clinical:"
)

print(
    f"Accuracy       = {accuracy:.4f}"
)

print(
    f"Balanced Acc.  = {balanced_accuracy:.4f}"
)

print(
    f"Macro-F1       = {macro_f1:.4f}"
)

print(
    f"Macro-AUROC    = {macro_auc:.4f}"
)


# =============================================================================
# FINAL
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "SIMPLE MRI + CLINICAL GRADE TEST EVALUATION COMPLETE"
)

print(
    "=" * 80
)


print()

print(
    "This simple multimodal baseline is now LOCKED."
)


print(
    "Do NOT tune it using these test results."
)


print()

print(
    "Saved:"
)


print(
    TEST_MRI_FEATURE_FILE
)

print(
    TEST_RESULTS_FILE
)

print(
    TEST_PREDICTIONS_FILE
)

print(
    TEST_CONFUSION_FILE
)

print(
    TEST_CLASS_METRICS_FILE
)


print(
    "=" * 80
)
