from pathlib import Path
import random
import warnings

import joblib
import nibabel as nib
import numpy as np
import pandas as pd

import torch
from torch.utils.data import Dataset, DataLoader

from monai.networks.nets import SwinUNETR
from monai.transforms import Resize

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder,
)
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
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

ROI_CACHE_FILE = (
    PROJECT_ROOT
    / "results"
    / "mri_grade_predicted_tumor_roi_bboxes.csv"
)

SEGMENTATION_CHECKPOINT = (
    PROJECT_ROOT
    / "models"
    / "swinunetr_best.pth"
)

MODEL_DIR = (
    PROJECT_ROOT
    / "models"
)

RESULT_DIR = (
    PROJECT_ROOT
    / "results"
)

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)

RESULT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# =============================================================================
# OUTPUT FILES
# =============================================================================

TRAIN_MRI_FEATURE_FILE = (
    RESULT_DIR
    / "mri_clinical_grade_train_mri_features.npz"
)

VAL_MRI_FEATURE_FILE = (
    RESULT_DIR
    / "mri_clinical_grade_validation_mri_features.npz"
)

PCA_SUMMARY_FILE = (
    RESULT_DIR
    / "mri_clinical_grade_mri_pca_summary.csv"
)

CLINICAL_FEATURE_NAMES_FILE = (
    RESULT_DIR
    / "mri_clinical_grade_clinical_feature_names.csv"
)

MODEL_COMPARISON_FILE = (
    RESULT_DIR
    / "mri_clinical_grade_validation_model_comparison.csv"
)

VALIDATION_PREDICTIONS_FILE = (
    RESULT_DIR
    / "mri_clinical_grade_validation_predictions.csv"
)

VALIDATION_CONFUSION_FILE = (
    RESULT_DIR
    / "mri_clinical_grade_validation_confusion_matrix.csv"
)

VALIDATION_SUMMARY_FILE = (
    RESULT_DIR
    / "mri_clinical_grade_validation_summary.csv"
)

BEST_MODEL_FILE = (
    MODEL_DIR
    / "mri_clinical_grade_simple_fusion_best.pkl"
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

MRI_PCA_COMPONENTS = 32

BATCH_SIZE = 1

NUM_WORKERS = 2

SEED = 42

REBUILD_MRI_FEATURE_CACHE = False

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


        if (
            normalized_candidate
            in normalized_map
        ):

            return normalized_map[
                normalized_candidate
            ]


    raise RuntimeError(

        "Could not find required column.\n"

        f"Tried: {candidate_names}\n\n"

        f"Available columns:\n"
        f"{list(dataframe.columns)}"
    )


def make_one_hot_encoder():

    try:

        return OneHotEncoder(

            handle_unknown="ignore",

            sparse_output=False,
        )

    except TypeError:

        return OneHotEncoder(

            handle_unknown="ignore",

            sparse=False,
        )


# =============================================================================
# HEADER
# =============================================================================

print(
    "=" * 80
)

print(
    "NOTEBOOK 32 — SIMPLE MRI + CLINICAL GRADE CLASSIFICATION"
)

print(
    "Predicted Tumor ROI + Frozen Swin MRI Features + Clinical Features"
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


train_mri_df = mri_df[
    mri_df[
        "split"
    ]
    ==
    "train"
].copy()


val_mri_df = mri_df[
    mri_df[
        "split"
    ]
    ==
    "validation"
].copy()


test_mri_df = mri_df[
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
    f"Train:      {len(train_mri_df)}"
)

print(
    f"Validation: {len(val_mri_df)}"
)

print(
    f"Test:       {len(test_mri_df)}"
)


print()

print(
    "Training grade distribution:"
)

print(
    train_mri_df[
        "grade"
    ]
    .value_counts()
    .sort_index()
)


print()

print(
    "Validation grade distribution:"
)

print(
    val_mri_df[
        "grade"
    ]
    .value_counts()
    .sort_index()
)


# =============================================================================
# SPLIT SAFETY
# =============================================================================

train_ids = set(
    train_mri_df[
        "subject_id"
    ]
)

val_ids = set(
    val_mri_df[
        "subject_id"
    ]
)

test_ids = set(
    test_mri_df[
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
# LOAD CLINICAL MASTER
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "LOADING CLINICAL DATA"
)

print(
    "=" * 80
)


master_df = pd.read_excel(

    MASTER_FILE,

    sheet_name=MASTER_SHEET
)


# =============================================================================
# IDENTIFY CLINICAL COLUMNS
# =============================================================================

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


print(
    "Clinical columns detected:"
)

print(
    f"Age:                    {age_column}"
)

print(
    f"Sex:                    {sex_column}"
)

print(
    f"MGMT:                   {mgmt_column}"
)

print(
    f"IDH:                    {idh_column}"
)

print(
    f"1p/19q:                 {one_p_19q_column}"
)

print(
    f"EOR:                    {eor_column}"
)

print(
    f"Biopsy prior to imaging:{biopsy_column}"
)


# =============================================================================
# BUILD CLEAN CLINICAL TABLE
# =============================================================================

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


categorical_columns = [
    "sex",
    "mgmt",
    "idh",
    "one_p_19q",
    "eor",
    "biopsy_prior_to_imaging",
]


for column in categorical_columns:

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
# MERGE MRI + CLINICAL
# =============================================================================

train_df = train_mri_df.merge(

    clinical_df,

    on="subject_id",

    how="left",

    validate="one_to_one",
)


val_df = val_mri_df.merge(

    clinical_df,

    on="subject_id",

    how="left",

    validate="one_to_one",
)


if len(
    train_df
) != 346:

    raise RuntimeError(
        f"Expected 346 train patients, "
        f"found {len(train_df)}."
    )


if len(
    val_df
) != 74:

    raise RuntimeError(
        f"Expected 74 validation patients, "
        f"found {len(val_df)}."
    )


print()

print(
    f"Train multimodal rows:      {len(train_df)}"
)

print(
    f"Validation multimodal rows: {len(val_df)}"
)


# =============================================================================
# CLINICAL FEATURE DESIGN
# =============================================================================

NUMERIC_FEATURES = [
    "age",
]


CATEGORICAL_FEATURES = [
    "sex",
    "mgmt",
    "idh",
    "one_p_19q",
    "eor",
    "biopsy_prior_to_imaging",
]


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
    "Excluded intentionally:"
)

print(
    "Grade as a predictor"
)

print(
    "Pathologic diagnosis"
)

print(
    "Overall survival"
)

print(
    "Survival status"
)

print(
    "Identifiers / MRI paths"
)


# =============================================================================
# LOAD PREDICTED ROI CACHE
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "LOADING PREDICTED TUMOR ROI CACHE"
)

print(
    "=" * 80
)


roi_df = pd.read_csv(
    ROI_CACHE_FILE
)


roi_df[
    "subject_id"
] = (
    roi_df[
        "subject_id"
    ]
    .astype(str)
)


train_df = train_df.merge(

    roi_df,

    on=[
        "subject_id",
        "split",
    ],

    how="inner",

    validate="one_to_one",
)


val_df = val_df.merge(

    roi_df,

    on=[
        "subject_id",
        "split",
    ],

    how="inner",

    validate="one_to_one",
)


if len(
    train_df
) != 346:

    raise RuntimeError(
        f"Expected 346 train ROI records, "
        f"found {len(train_df)}."
    )


if len(
    val_df
) != 74:

    raise RuntimeError(
        f"Expected 74 validation ROI records, "
        f"found {len(val_df)}."
    )


print(
    f"Train predicted ROIs:      {len(train_df)}"
)

print(
    f"Validation predicted ROIs: {len(val_df)}"
)


print()

print(
    "Ground-truth segmentation used as classifier input: NO"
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
            f"NaN/Inf detected in {path}"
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

class MRIRoiDataset(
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


        x0 = int(
            row[
                "x0"
            ]
        )

        x1 = int(
            row[
                "x1"
            ]
        )

        y0 = int(
            row[
                "y0"
            ]
        )

        y1 = int(
            row[
                "y1"
            ]
        )

        z0 = int(
            row[
                "z0"
            ]
        )

        z1 = int(
            row[
                "z1"
            ]
        )


        image = image[
            :,
            x0:x1,
            y0:y1,
            z0:z1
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
# LOAD FROZEN SEGMENTATION-PRETRAINED SWIN
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "LOADING SEGMENTATION-PRETRAINED SWIN"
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
    "MRI-grade-trained weights used: NO"
)

print(
    "Clinical information fed to MRI encoder: NO"
)


# =============================================================================
# FEATURE SHAPE CHECK
# =============================================================================

shape_dataset = MRIRoiDataset(
    train_df.iloc[
        :1
    ]
)


sample = (
    shape_dataset[
        0
    ][
        "image"
    ]
    .unsqueeze(
        0
    )
    .to(
        DEVICE
    )
)


with torch.no_grad():

    with torch.amp.autocast(

        device_type="cuda",

        enabled=torch.cuda.is_available()
    ):

        hidden_states = encoder(

            sample,

            normalize=True
        )


print()

print(
    "=" * 80
)

print(
    "MRI FEATURE SHAPE CHECK"
)

print(
    "=" * 80
)


print(
    "ROI input:",
    tuple(
        sample.shape
    )
)


print(
    "Selected features:"
)


for feature in [
    hidden_states[
        -3
    ],
    hidden_states[
        -2
    ],
    hidden_states[
        -1
    ],
]:

    print(
        tuple(
            feature.shape
        )
    )


del (
    sample,
    hidden_states
)


if torch.cuda.is_available():

    torch.cuda.empty_cache()


# =============================================================================
# MRI FEATURE EXTRACTION
# =============================================================================

def extract_mri_features(
    dataframe,
    split_name,
):

    dataset = MRIRoiDataset(
        dataframe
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


    encoder.eval()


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


            if (
                fused.shape[
                    1
                ]
                !=
                MRI_RAW_FEATURE_DIM
            ):

                raise RuntimeError(
                    f"Expected "
                    f"{MRI_RAW_FEATURE_DIM} MRI features, "
                    f"got {fused.shape[1]}"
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
                count % 25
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
                    f"{split_name}: "
                    f"{count}/"
                    f"{len(loader)}"
                )


    features = np.concatenate(
        features_list,
        axis=0
    )


    return (

        features,

        np.asarray(
            subject_list
        ),

        np.asarray(
            grade_list,
            dtype=np.int64
        ),
    )


# =============================================================================
# FEATURE CACHE HELPERS
# =============================================================================

def save_feature_cache(
    path,
    features,
    subjects,
    grades,
):

    np.savez_compressed(

        path,

        features=features,

        subject_id=subjects,

        grade=grades,
    )


def load_feature_cache(
    path,
):

    data = np.load(

        path,

        allow_pickle=True
    )


    return (

        data[
            "features"
        ],

        data[
            "subject_id"
        ],

        data[
            "grade"
        ],
    )


# =============================================================================
# EXTRACT / LOAD MRI FEATURES
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "MRI FEATURE EXTRACTION"
)

print(
    "=" * 80
)


if (
    TRAIN_MRI_FEATURE_FILE.exists()
    and
    VAL_MRI_FEATURE_FILE.exists()
    and
    not REBUILD_MRI_FEATURE_CACHE
):

    print(
        "Loading existing MRI feature caches..."
    )


    (
        X_mri_train,
        train_subjects,
        y_train,
    ) = load_feature_cache(
        TRAIN_MRI_FEATURE_FILE
    )


    (
        X_mri_val,
        val_subjects,
        y_val,
    ) = load_feature_cache(
        VAL_MRI_FEATURE_FILE
    )


else:

    print()

    print(
        "Extracting TRAIN MRI features..."
    )


    (
        X_mri_train,
        train_subjects,
        y_train,
    ) = extract_mri_features(

        train_df,

        "Train"
    )


    save_feature_cache(

        TRAIN_MRI_FEATURE_FILE,

        X_mri_train,

        train_subjects,

        y_train,
    )


    print()

    print(
        "Extracting VALIDATION MRI features..."
    )


    (
        X_mri_val,
        val_subjects,
        y_val,
    ) = extract_mri_features(

        val_df,

        "Validation"
    )


    save_feature_cache(

        VAL_MRI_FEATURE_FILE,

        X_mri_val,

        val_subjects,

        y_val,
    )


print()

print(
    "Train MRI feature shape:",
    X_mri_train.shape
)


print(
    "Validation MRI feature shape:",
    X_mri_val.shape
)


if X_mri_train.shape != (
    346,
    MRI_RAW_FEATURE_DIM
):

    raise RuntimeError(
        f"Unexpected train MRI feature shape: "
        f"{X_mri_train.shape}"
    )


if X_mri_val.shape != (
    74,
    MRI_RAW_FEATURE_DIM
):

    raise RuntimeError(
        f"Unexpected validation MRI feature shape: "
        f"{X_mri_val.shape}"
    )


if not np.isfinite(
    X_mri_train
).all():

    raise RuntimeError(
        "NaN/Inf found in training MRI features."
    )


if not np.isfinite(
    X_mri_val
).all():

    raise RuntimeError(
        "NaN/Inf found in validation MRI features."
    )


# =============================================================================
# VERIFY ORDER AGAINST DATAFRAME
# =============================================================================

expected_train_subjects = (
    train_df[
        "subject_id"
    ]
    .astype(str)
    .to_numpy()
)


expected_val_subjects = (
    val_df[
        "subject_id"
    ]
    .astype(str)
    .to_numpy()
)


if not np.array_equal(

    train_subjects.astype(str),

    expected_train_subjects
):

    raise RuntimeError(
        "Train MRI feature subject order mismatch."
    )


if not np.array_equal(

    val_subjects.astype(str),

    expected_val_subjects
):

    raise RuntimeError(
        "Validation MRI feature subject order mismatch."
    )


# =============================================================================
# TRAIN-ONLY MRI STANDARDIZATION
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "MRI STANDARDIZATION + PCA"
)

print(
    "=" * 80
)


mri_scaler = StandardScaler()


X_mri_train_scaled = (
    mri_scaler.fit_transform(
        X_mri_train
    )
)


X_mri_val_scaled = (
    mri_scaler.transform(
        X_mri_val
    )
)


mri_pca = PCA(

    n_components=
        MRI_PCA_COMPONENTS,

    random_state=
        SEED
)


X_mri_train_pca = (
    mri_pca.fit_transform(
        X_mri_train_scaled
    )
)


X_mri_val_pca = (
    mri_pca.transform(
        X_mri_val_scaled
    )
)


mri_explained_variance = float(

    mri_pca
    .explained_variance_ratio_
    .sum()
)


print(
    "Raw MRI feature dimension:",
    MRI_RAW_FEATURE_DIM
)


print(
    "MRI PCA dimension:",
    MRI_PCA_COMPONENTS
)


print(
    "MRI PCA cumulative explained variance:",
    f"{mri_explained_variance:.4f}"
)


pca_summary = pd.DataFrame(
    {

        "component":
            np.arange(
                1,
                MRI_PCA_COMPONENTS + 1
            ),

        "explained_variance_ratio":
            mri_pca
            .explained_variance_ratio_,

        "cumulative_explained_variance":
            np.cumsum(
                mri_pca
                .explained_variance_ratio_
            ),
    }
)


pca_summary.to_csv(

    PCA_SUMMARY_FILE,

    index=False
)


# =============================================================================
# CLINICAL PREPROCESSING — TRAIN ONLY
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "TRAIN-ONLY CLINICAL PREPROCESSING"
)

print(
    "=" * 80
)


numeric_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(
                strategy="median"
            )
        ),

        (
            "scaler",
            StandardScaler()
        ),
    ]
)


categorical_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(
                strategy="most_frequent"
            )
        ),

        (
            "onehot",
            make_one_hot_encoder()
        ),
    ]
)


clinical_preprocessor = ColumnTransformer(

    transformers=[
        (
            "numeric",
            numeric_pipeline,
            NUMERIC_FEATURES
        ),

        (
            "categorical",
            categorical_pipeline,
            CATEGORICAL_FEATURES
        ),
    ],

    remainder="drop",
)


X_clinical_train = (
    clinical_preprocessor.fit_transform(

        train_df[
            NUMERIC_FEATURES
            +
            CATEGORICAL_FEATURES
        ]
    )
)


X_clinical_val = (
    clinical_preprocessor.transform(

        val_df[
            NUMERIC_FEATURES
            +
            CATEGORICAL_FEATURES
        ]
    )
)


X_clinical_train = np.asarray(
    X_clinical_train,
    dtype=np.float64
)


X_clinical_val = np.asarray(
    X_clinical_val,
    dtype=np.float64
)


clinical_feature_names = (
    clinical_preprocessor
    .get_feature_names_out()
)


print(
    "Processed clinical feature dimension:",
    X_clinical_train.shape[
        1
    ]
)


print()

print(
    "Clinical feature names:"
)


for name in clinical_feature_names:

    print(
        name
    )


pd.DataFrame(
    {

        "feature":
            clinical_feature_names
    }
).to_csv(

    CLINICAL_FEATURE_NAMES_FILE,

    index=False
)


# =============================================================================
# SIMPLE EARLY FUSION
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "SIMPLE MRI + CLINICAL EARLY FUSION"
)

print(
    "=" * 80
)


X_train_fused = np.concatenate(

    [
        X_mri_train_pca,
        X_clinical_train,
    ],

    axis=1
)


X_val_fused = np.concatenate(

    [
        X_mri_val_pca,
        X_clinical_val,
    ],

    axis=1
)


print(
    "MRI dimensions:",
    X_mri_train_pca.shape[
        1
    ]
)


print(
    "Clinical dimensions:",
    X_clinical_train.shape[
        1
    ]
)


print(
    "Fused dimensions:",
    X_train_fused.shape[
        1
    ]
)


# =============================================================================
# FUSED STANDARDIZATION — TRAIN ONLY
# =============================================================================

fusion_scaler = StandardScaler()


X_train_fused_scaled = (
    fusion_scaler.fit_transform(
        X_train_fused
    )
)


X_val_fused_scaled = (
    fusion_scaler.transform(
        X_val_fused
    )
)


# =============================================================================
# LABEL CHECK
# =============================================================================

expected_y_train = (
    train_df[
        "grade"
    ]
    .astype(int)
    .to_numpy()
)


expected_y_val = (
    val_df[
        "grade"
    ]
    .astype(int)
    .to_numpy()
)


if not np.array_equal(
    y_train,
    expected_y_train
):

    raise RuntimeError(
        "Training labels mismatch."
    )


if not np.array_equal(
    y_val,
    expected_y_val
):

    raise RuntimeError(
        "Validation labels mismatch."
    )


# =============================================================================
# MODELS
# =============================================================================

models = {

    "Logistic_Regression":
        LogisticRegression(

            class_weight="balanced",

            max_iter=5000,

            solver="lbfgs",

            random_state=SEED,
        ),


    "Random_Forest":
        RandomForestClassifier(

            n_estimators=1000,

            class_weight="balanced_subsample",

            max_features="sqrt",

            min_samples_leaf=2,

            random_state=SEED,

            n_jobs=-1,
        ),
}


# =============================================================================
# PROBABILITY REORDERING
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
# TRAIN + VALIDATION EVALUATION
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "MULTIMODAL BASELINE TRAINING"
)

print(
    "=" * 80
)


comparison_rows = []

trained_models = {}


for model_name, model in models.items():

    print()

    print(
        "-" * 80
    )

    print(
        model_name
    )

    print(
        "-" * 80
    )


    with warnings.catch_warnings():

        warnings.simplefilter(
            "ignore"
        )


        model.fit(

            X_train_fused_scaled,

            y_train
        )


    trained_models[
        model_name
    ] = model


    predictions = model.predict(
        X_val_fused_scaled
    )


    raw_probabilities = model.predict_proba(
        X_val_fused_scaled
    )


    probabilities = ordered_probabilities(

        model,

        raw_probabilities
    )


    accuracy = accuracy_score(
        y_val,
        predictions
    )


    balanced_accuracy = (
        balanced_accuracy_score(
            y_val,
            predictions
        )
    )


    macro_f1 = f1_score(

        y_val,

        predictions,

        labels=GRADES,

        average="macro",

        zero_division=0
    )


    weighted_f1 = f1_score(

        y_val,

        predictions,

        labels=GRADES,

        average="weighted",

        zero_division=0
    )


    macro_precision = precision_score(

        y_val,

        predictions,

        labels=GRADES,

        average="macro",

        zero_division=0
    )


    macro_recall = recall_score(

        y_val,

        predictions,

        labels=GRADES,

        average="macro",

        zero_division=0
    )


    recalls = recall_score(

        y_val,

        predictions,

        labels=GRADES,

        average=None,

        zero_division=0
    )


    class_f1s = f1_score(

        y_val,

        predictions,

        labels=GRADES,

        average=None,

        zero_division=0
    )


    macro_auc = roc_auc_score(

        y_val,

        probabilities,

        labels=GRADES,

        multi_class="ovr",

        average="macro"
    )


    cm = confusion_matrix(

        y_val,

        predictions,

        labels=GRADES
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
        f"Macro-AUROC:       "
        f"{macro_auc:.4f}"
    )


    print()

    print(
        f"G2 Recall: {recalls[0]:.4f}"
    )

    print(
        f"G3 Recall: {recalls[1]:.4f}"
    )

    print(
        f"G4 Recall: {recalls[2]:.4f}"
    )


    print()

    print(
        f"G2 F1: {class_f1s[0]:.4f}"
    )

    print(
        f"G3 F1: {class_f1s[1]:.4f}"
    )

    print(
        f"G4 F1: {class_f1s[2]:.4f}"
    )


    print()

    print(
        "Confusion matrix:"
    )

    print(
        cm
    )


    comparison_rows.append(
        {

            "model":
                model_name,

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
        }
    )


# =============================================================================
# MODEL SELECTION
#
# Primary:
# Validation Macro-F1
#
# Tie break:
# Balanced Accuracy
#
# Second tie break:
# Macro-AUROC
# =============================================================================

comparison_df = pd.DataFrame(
    comparison_rows
)


comparison_df = (
    comparison_df
    .sort_values(

        by=[
            "macro_f1",
            "balanced_accuracy",
            "macro_auc",
        ],

        ascending=[
            False,
            False,
            False,
        ]
    )
    .reset_index(
        drop=True
    )
)


comparison_df.to_csv(

    MODEL_COMPARISON_FILE,

    index=False
)


best_row = comparison_df.iloc[
    0
]


best_model_name = str(
    best_row[
        "model"
    ]
)


best_model = trained_models[
    best_model_name
]


# =============================================================================
# FINAL BEST-MODEL VALIDATION PREDICTIONS
# =============================================================================

best_predictions = best_model.predict(
    X_val_fused_scaled
)


best_raw_probabilities = (
    best_model.predict_proba(
        X_val_fused_scaled
    )
)


best_probabilities = ordered_probabilities(

    best_model,

    best_raw_probabilities
)


best_cm = confusion_matrix(

    y_val,

    best_predictions,

    labels=GRADES
)


# =============================================================================
# PRINT BEST MODEL
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "BEST SIMPLE MRI + CLINICAL GRADE MODEL"
)

print(
    "=" * 80
)


print(
    "Selected model:",
    best_model_name
)


print()

print(
    f"Validation Accuracy: "
    f"{best_row['accuracy']:.4f}"
)


print(
    f"Validation Balanced Accuracy: "
    f"{best_row['balanced_accuracy']:.4f}"
)


print(
    f"Validation Macro-F1: "
    f"{best_row['macro_f1']:.4f}"
)


print(
    f"Validation Weighted-F1: "
    f"{best_row['weighted_f1']:.4f}"
)


print(
    f"Validation Macro-AUROC: "
    f"{best_row['macro_auc']:.4f}"
)


print()

print(
    f"G2 Recall: "
    f"{best_row['grade2_recall']:.4f}"
)


print(
    f"G3 Recall: "
    f"{best_row['grade3_recall']:.4f}"
)


print(
    f"G4 Recall: "
    f"{best_row['grade4_recall']:.4f}"
)


print()

print(
    f"G2 F1: "
    f"{best_row['grade2_f1']:.4f}"
)


print(
    f"G3 F1: "
    f"{best_row['grade3_f1']:.4f}"
)


print(
    f"G4 F1: "
    f"{best_row['grade4_f1']:.4f}"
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
    best_cm
)


print()

print(
    classification_report(

        y_val,

        best_predictions,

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
# SAVE VALIDATION PREDICTIONS
# =============================================================================

validation_predictions_df = pd.DataFrame(
    {

        "subject_id":
            val_subjects,

        "true_grade":
            y_val,

        "predicted_grade":
            best_predictions,

        "prob_grade_2":
            best_probabilities[
                :,
                0
            ],

        "prob_grade_3":
            best_probabilities[
                :,
                1
            ],

        "prob_grade_4":
            best_probabilities[
                :,
                2
            ],

        "correct":
            (
                y_val
                ==
                best_predictions
            ).astype(
                int
            ),
    }
)


validation_predictions_df.to_csv(

    VALIDATION_PREDICTIONS_FILE,

    index=False
)


# =============================================================================
# SAVE CONFUSION MATRIX
# =============================================================================

cm_df = pd.DataFrame(

    best_cm,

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
    VALIDATION_CONFUSION_FILE
)


# =============================================================================
# SAVE SUMMARY
# =============================================================================

summary_df = pd.DataFrame(
    [
        {

            "model":
                best_model_name,

            "train_n":
                len(
                    train_df
                ),

            "validation_n":
                len(
                    val_df
                ),

            "raw_mri_feature_dim":
                MRI_RAW_FEATURE_DIM,

            "mri_pca_components":
                MRI_PCA_COMPONENTS,

            "mri_pca_explained_variance":
                mri_explained_variance,

            "clinical_feature_dim":
                X_clinical_train.shape[
                    1
                ],

            "fused_feature_dim":
                X_train_fused.shape[
                    1
                ],

            "validation_accuracy":
                best_row[
                    "accuracy"
                ],

            "validation_balanced_accuracy":
                best_row[
                    "balanced_accuracy"
                ],

            "validation_macro_f1":
                best_row[
                    "macro_f1"
                ],

            "validation_weighted_f1":
                best_row[
                    "weighted_f1"
                ],

            "validation_macro_auc":
                best_row[
                    "macro_auc"
                ],

            "grade2_recall":
                best_row[
                    "grade2_recall"
                ],

            "grade3_recall":
                best_row[
                    "grade3_recall"
                ],

            "grade4_recall":
                best_row[
                    "grade4_recall"
                ],

            "grade2_f1":
                best_row[
                    "grade2_f1"
                ],

            "grade3_f1":
                best_row[
                    "grade3_f1"
                ],

            "grade4_f1":
                best_row[
                    "grade4_f1"
                ],

            "ground_truth_segmentation_used":
                False,

            "grade_used_as_clinical_predictor":
                False,

            "survival_outcome_used":
                False,

            "test_used":
                False,
        }
    ]
)


summary_df.to_csv(

    VALIDATION_SUMMARY_FILE,

    index=False
)


# =============================================================================
# SAVE MODEL BUNDLE
# =============================================================================

model_bundle = {

    "model_name":
        best_model_name,

    "mri_scaler":
        mri_scaler,

    "mri_pca":
        mri_pca,

    "clinical_preprocessor":
        clinical_preprocessor,

    "fusion_scaler":
        fusion_scaler,

    "classifier":
        best_model,

    "mri_raw_feature_dim":
        MRI_RAW_FEATURE_DIM,

    "mri_pca_components":
        MRI_PCA_COMPONENTS,

    "mri_pca_explained_variance":
        mri_explained_variance,

    "clinical_numeric_features":
        NUMERIC_FEATURES,

    "clinical_categorical_features":
        CATEGORICAL_FEATURES,

    "clinical_feature_names":
        list(
            clinical_feature_names
        ),

    "grades":
        GRADES,

    "validation_accuracy":
        float(
            best_row[
                "accuracy"
            ]
        ),

    "validation_balanced_accuracy":
        float(
            best_row[
                "balanced_accuracy"
            ]
        ),

    "validation_macro_f1":
        float(
            best_row[
                "macro_f1"
            ]
        ),

    "validation_macro_auc":
        float(
            best_row[
                "macro_auc"
            ]
        ),

    "validation_grade2_recall":
        float(
            best_row[
                "grade2_recall"
            ]
        ),

    "validation_grade3_recall":
        float(
            best_row[
                "grade3_recall"
            ]
        ),

    "validation_grade4_recall":
        float(
            best_row[
                "grade4_recall"
            ]
        ),

    "segmentation_checkpoint_epoch":
        checkpoint[
            "epoch"
        ],

    "segmentation_checkpoint_val_dice":
        checkpoint[
            "val_dice"
        ],

    "mri_encoder_source":
        "segmentation_pretrained_swin",

    "roi_source":
        "predicted_whole_tumor",

    "ground_truth_segmentation_used":
        False,

    "test_used_for_selection":
        False,
}


joblib.dump(

    model_bundle,

    BEST_MODEL_FILE
)


# =============================================================================
# REFERENCE BASELINES
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "REFERENCE VALIDATION BASELINES"
)

print(
    "=" * 80
)


print(
    "Clinical-only Grade:"
)

print(
    "Macro-F1 ≈ 0.6782"
)

print(
    "Balanced Accuracy ≈ 0.7039"
)


print()

print(
    "MRI-only 29H:"
)

print(
    "Macro-F1 = 0.6270"
)

print(
    "Balanced Accuracy = 0.6310"
)


print()

print(
    "Simple MRI + Clinical:"
)

print(
    f"Macro-F1 = "
    f"{best_row['macro_f1']:.4f}"
)

print(
    f"Balanced Accuracy = "
    f"{best_row['balanced_accuracy']:.4f}"
)


# =============================================================================
# FINAL
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "NOTEBOOK 32 COMPLETE"
)

print(
    "=" * 80
)


print()

print(
    "HELD-OUT TEST SET HAS NOT BEEN USED."
)


print()

print(
    "Saved:"
)


print(
    TRAIN_MRI_FEATURE_FILE
)

print(
    VAL_MRI_FEATURE_FILE
)

print(
    PCA_SUMMARY_FILE
)

print(
    CLINICAL_FEATURE_NAMES_FILE
)

print(
    MODEL_COMPARISON_FILE
)

print(
    VALIDATION_PREDICTIONS_FILE
)

print(
    VALIDATION_CONFUSION_FILE
)

print(
    VALIDATION_SUMMARY_FILE
)

print(
    BEST_MODEL_FILE
)


print(
    "=" * 80
)
