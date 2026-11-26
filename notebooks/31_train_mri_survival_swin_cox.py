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

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

from lifelines import CoxPHFitter
from lifelines.utils import concordance_index


# =============================================================================
# CONFIG
# =============================================================================

PROJECT_ROOT = (
    Path.home()
    / "Desktop"
    / "Project_Brain_Tumor"
)

SURVIVAL_INDEX_FILE = (
    PROJECT_ROOT
    / "clinical_processed"
    / "mri_survival_index.csv"
)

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

TRAIN_FEATURE_FILE = (
    RESULT_DIR
    / "mri_survival_train_swin_roi_features.npz"
)

VAL_FEATURE_FILE = (
    RESULT_DIR
    / "mri_survival_validation_swin_roi_features.npz"
)

PENALIZER_RESULTS_FILE = (
    RESULT_DIR
    / "mri_survival_cox_validation_penalizer_sweep.csv"
)

VALIDATION_PREDICTIONS_FILE = (
    RESULT_DIR
    / "mri_survival_cox_validation_predictions.csv"
)

VALIDATION_SUMMARY_FILE = (
    RESULT_DIR
    / "mri_survival_cox_validation_summary.csv"
)

PCA_SUMMARY_FILE = (
    RESULT_DIR
    / "mri_survival_pca_summary.csv"
)

BEST_MODEL_FILE = (
    MODEL_DIR
    / "mri_survival_swin_roi_cox_best.pkl"
)


# =============================================================================
# SETTINGS
# =============================================================================

INPUT_SIZE = (
    96,
    96,
    96,
)

FEATURE_DIM = (
    96
    +
    192
    +
    384
)

PCA_COMPONENTS = 32

BATCH_SIZE = 1

NUM_WORKERS = 2

SEED = 42

REBUILD_FEATURE_CACHE = False


PENALIZERS = [
    0.01,
    0.05,
    0.10,
    0.25,
    0.50,
    1.00,
    2.00,
    5.00,
    10.00,
]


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
# HEADER
# =============================================================================

print(
    "=" * 80
)

print(
    "NOTEBOOK 31 — MRI-ONLY SURVIVAL"
)

print(
    "Predicted Tumor ROI + Frozen Swin Features + PCA + CoxPH"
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
# LOAD SURVIVAL INDEX
# =============================================================================

survival_df = pd.read_csv(
    SURVIVAL_INDEX_FILE
)


survival_df[
    "subject_id"
] = (
    survival_df[
        "subject_id"
    ]
    .astype(str)
)


train_df = survival_df[
    survival_df[
        "split"
    ]
    ==
    "train"
].copy()


val_df = survival_df[
    survival_df[
        "split"
    ]
    ==
    "validation"
].copy()


test_df = survival_df[
    survival_df[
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
    "SURVIVAL SPLITS"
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
    "Events / censored:"
)


for split_name, split_df in [
    ("Train", train_df),
    ("Validation", val_df),
    ("Test", test_df),
]:

    events = int(
        split_df[
            "event"
        ].sum()
    )

    censored = (
        len(
            split_df
        )
        -
        events
    )

    print(
        f"{split_name:10s}: "
        f"{events} events / "
        f"{censored} censored"
    )


# =============================================================================
# SAFETY — TEST MUST NOT ENTER TRAINING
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


print(
    f"ROI records available: {len(roi_df)}"
)


# =============================================================================
# ONLY TRAIN + VALIDATION
# =============================================================================

train_roi_df = train_df.merge(

    roi_df,

    on=[
        "subject_id",
        "split",
    ],

    how="inner",

    validate="one_to_one",
)


val_roi_df = val_df.merge(

    roi_df,

    on=[
        "subject_id",
        "split",
    ],

    how="inner",

    validate="one_to_one",
)


if len(
    train_roi_df
) != len(
    train_df
):

    raise RuntimeError(
        f"Expected {len(train_df)} train ROIs, "
        f"found {len(train_roi_df)}."
    )


if len(
    val_roi_df
) != len(
    val_df
):

    raise RuntimeError(
        f"Expected {len(val_df)} validation ROIs, "
        f"found {len(val_roi_df)}."
    )


print(
    f"Usable train ROI records:      {len(train_roi_df)}"
)

print(
    f"Usable validation ROI records: {len(val_roi_df)}"
)


print()

print(
    "NOTE:"
)

print(
    "These are PREDICTED tumor ROIs."
)

print(
    "No ground-truth segmentation mask is used as a survival input."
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
            f"NaN or Inf detected in {path}"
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
# DATASET
# =============================================================================

class SurvivalROIDataset(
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

            "os":
                torch.tensor(
                    float(
                        row[
                            "os"
                        ]
                    ),
                    dtype=torch.float32
                ),

            "event":
                torch.tensor(
                    int(
                        row[
                            "event"
                        ]
                    ),
                    dtype=torch.long
                ),
        }


# =============================================================================
# FEATURE EXTRACTION MODEL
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


encoder = swin_unetr.swinViT


for parameter in encoder.parameters():

    parameter.requires_grad = False


encoder = encoder.to(
    DEVICE
)

encoder.eval()


print()

print(
    "Encoder frozen: YES"
)

print(
    "Grade-trained weights used: NO"
)

print(
    "Clinical predictors used: NO"
)


# =============================================================================
# FEATURE SHAPE CHECK
# =============================================================================

sample_dataset = SurvivalROIDataset(
    train_roi_df.iloc[
        :1
    ]
)


sample = sample_dataset[
    0
][
    "image"
].unsqueeze(
    0
).to(
    DEVICE
)


with torch.no_grad():

    with torch.amp.autocast(

        device_type="cuda",

        enabled=torch.cuda.is_available()
    ):

        sample_hidden = encoder(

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
    "ROI input shape:",
    tuple(
        sample.shape
    )
)


print(
    "Selected Swin feature shapes:"
)


for feature in [
    sample_hidden[
        -3
    ],
    sample_hidden[
        -2
    ],
    sample_hidden[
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
    sample_hidden
)


if torch.cuda.is_available():

    torch.cuda.empty_cache()


# =============================================================================
# FEATURE EXTRACTION FUNCTION
# =============================================================================

def extract_features(
    dataframe,
    split_name,
):

    dataset = SurvivalROIDataset(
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

    os_list = []

    event_list = []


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


                feature_96 = hidden_states[
                    -3
                ]

                feature_192 = hidden_states[
                    -2
                ]

                feature_384 = hidden_states[
                    -1
                ]


                pooled_96 = feature_96.mean(
                    dim=(
                        2,
                        3,
                        4
                    )
                )


                pooled_192 = feature_192.mean(
                    dim=(
                        2,
                        3,
                        4
                    )
                )


                pooled_384 = feature_384.mean(
                    dim=(
                        2,
                        3,
                        4
                    )
                )


                fused = torch.cat(

                    [
                        pooled_96,
                        pooled_192,
                        pooled_384,
                    ],

                    dim=1
                )


            if (
                fused.shape[
                    1
                ]
                !=
                FEATURE_DIM
            ):

                raise RuntimeError(
                    f"Expected feature dimension "
                    f"{FEATURE_DIM}, got "
                    f"{fused.shape[1]}"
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


            os_list.extend(

                batch[
                    "os"
                ]
                .cpu()
                .numpy()
                .tolist()
            )


            event_list.extend(

                batch[
                    "event"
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


    os_array = np.asarray(
        os_list,
        dtype=np.float64
    )


    event_array = np.asarray(
        event_list,
        dtype=np.int64
    )


    subject_array = np.asarray(
        subject_list
    )


    return (
        features,
        subject_array,
        os_array,
        event_array,
    )


# =============================================================================
# FEATURE CACHE
# =============================================================================

def save_feature_cache(
    path,
    features,
    subjects,
    os_values,
    events,
):

    np.savez_compressed(

        path,

        features=features,

        subject_id=subjects,

        os=os_values,

        event=events,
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
            "os"
        ],
        data[
            "event"
        ],
    )


# =============================================================================
# TRAIN FEATURES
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
    TRAIN_FEATURE_FILE.exists()
    and
    VAL_FEATURE_FILE.exists()
    and
    not REBUILD_FEATURE_CACHE
):

    print()

    print(
        "Loading existing feature cache..."
    )


    (
        X_train,
        train_subjects,
        train_os,
        train_event,
    ) = load_feature_cache(
        TRAIN_FEATURE_FILE
    )


    (
        X_val,
        val_subjects,
        val_os,
        val_event,
    ) = load_feature_cache(
        VAL_FEATURE_FILE
    )


else:

    print()

    print(
        "Extracting TRAIN MRI features..."
    )


    (
        X_train,
        train_subjects,
        train_os,
        train_event,
    ) = extract_features(

        train_roi_df,

        "Train"
    )


    save_feature_cache(

        TRAIN_FEATURE_FILE,

        X_train,

        train_subjects,

        train_os,

        train_event,
    )


    print()

    print(
        "Extracting VALIDATION MRI features..."
    )


    (
        X_val,
        val_subjects,
        val_os,
        val_event,
    ) = extract_features(

        val_roi_df,

        "Validation"
    )


    save_feature_cache(

        VAL_FEATURE_FILE,

        X_val,

        val_subjects,

        val_os,

        val_event,
    )


print()

print(
    "Train feature shape:",
    X_train.shape
)

print(
    "Validation feature shape:",
    X_val.shape
)


if X_train.shape != (
    345,
    FEATURE_DIM
):

    raise RuntimeError(
        f"Unexpected train feature shape: "
        f"{X_train.shape}"
    )


if X_val.shape != (
    74,
    FEATURE_DIM
):

    raise RuntimeError(
        f"Unexpected validation feature shape: "
        f"{X_val.shape}"
    )


# =============================================================================
# CHECK FOR NAN / INF
# =============================================================================

if not np.isfinite(
    X_train
).all():

    raise RuntimeError(
        "NaN/Inf found in training features."
    )


if not np.isfinite(
    X_val
).all():

    raise RuntimeError(
        "NaN/Inf found in validation features."
    )


# =============================================================================
# TRAIN-ONLY STANDARDIZATION
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "TRAIN-ONLY FEATURE STANDARDIZATION"
)

print(
    "=" * 80
)


scaler = StandardScaler()


X_train_scaled = scaler.fit_transform(
    X_train
)


X_val_scaled = scaler.transform(
    X_val
)


print(
    "StandardScaler fitted using TRAIN only."
)


# =============================================================================
# TRAIN-ONLY PCA
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "TRAIN-ONLY PCA"
)

print(
    "=" * 80
)


pca = PCA(

    n_components=PCA_COMPONENTS,

    random_state=SEED
)


X_train_pca = pca.fit_transform(
    X_train_scaled
)


X_val_pca = pca.transform(
    X_val_scaled
)


explained_variance = float(
    pca.explained_variance_ratio_.sum()
)


print(
    "Original feature dimension:",
    FEATURE_DIM
)

print(
    "PCA feature dimension:",
    PCA_COMPONENTS
)

print(
    "Cumulative explained variance:",
    f"{explained_variance:.4f}"
)


pca_summary = pd.DataFrame(
    {

        "component":
            np.arange(
                1,
                PCA_COMPONENTS + 1
            ),

        "explained_variance_ratio":
            pca.explained_variance_ratio_,

        "cumulative_explained_variance":
            np.cumsum(
                pca.explained_variance_ratio_
            ),
    }
)


pca_summary.to_csv(

    PCA_SUMMARY_FILE,

    index=False
)


# =============================================================================
# COX DATAFRAME BUILDER
# =============================================================================

feature_columns = [
    f"PC_{index + 1:02d}"
    for index in range(
        PCA_COMPONENTS
    )
]


def build_cox_dataframe(
    features,
    os_values,
    events,
):

    dataframe = pd.DataFrame(

        features,

        columns=feature_columns
    )


    dataframe[
        "os"
    ] = os_values


    dataframe[
        "event"
    ] = events


    return dataframe


train_cox_df = build_cox_dataframe(

    X_train_pca,

    train_os,

    train_event
)


val_cox_df = build_cox_dataframe(

    X_val_pca,

    val_os,

    val_event
)


# =============================================================================
# PENALIZER SWEEP
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "COXPH PENALIZER SWEEP"
)

print(
    "=" * 80
)


print(
    "Primary selection metric: "
    "Validation C-index"
)


sweep_rows = []

best_model = None

best_penalizer = None

best_val_cindex = -np.inf

best_train_cindex = None


for penalizer in PENALIZERS:

    print()

    print(
        f"Penalizer = {penalizer}"
    )


    try:

        cox_model = CoxPHFitter(

            penalizer=penalizer,

            l1_ratio=0.0
        )


        with warnings.catch_warnings():

            warnings.simplefilter(
                "ignore"
            )


            cox_model.fit(

                train_cox_df,

                duration_col="os",

                event_col="event",

                show_progress=False
            )


        train_log_risk = (

            cox_model
            .predict_log_partial_hazard(
                train_cox_df[
                    feature_columns
                ]
            )
            .to_numpy()
            .reshape(
                -1
            )
        )


        val_log_risk = (

            cox_model
            .predict_log_partial_hazard(
                val_cox_df[
                    feature_columns
                ]
            )
            .to_numpy()
            .reshape(
                -1
            )
        )


        train_cindex = concordance_index(

            train_os,

            -train_log_risk,

            train_event
        )


        val_cindex = concordance_index(

            val_os,

            -val_log_risk,

            val_event
        )


        print(
            f"Train C-index:      "
            f"{train_cindex:.4f}"
        )


        print(
            f"Validation C-index: "
            f"{val_cindex:.4f}"
        )


        sweep_rows.append(
            {

                "penalizer":
                    penalizer,

                "train_cindex":
                    train_cindex,

                "validation_cindex":
                    val_cindex,

                "status":
                    "success",
            }
        )


        if (
            val_cindex
            >
            best_val_cindex
        ):

            best_val_cindex = (
                val_cindex
            )

            best_train_cindex = (
                train_cindex
            )

            best_penalizer = (
                penalizer
            )

            best_model = (
                cox_model
            )


    except Exception as error:

        print(
            "FAILED:"
        )

        print(
            str(
                error
            )
        )


        sweep_rows.append(
            {

                "penalizer":
                    penalizer,

                "train_cindex":
                    np.nan,

                "validation_cindex":
                    np.nan,

                "status":
                    f"failed: {error}",
            }
        )


# =============================================================================
# SAVE PENALIZER RESULTS
# =============================================================================

sweep_df = pd.DataFrame(
    sweep_rows
)


sweep_df.to_csv(

    PENALIZER_RESULTS_FILE,

    index=False
)


if best_model is None:

    raise RuntimeError(
        "All Cox models failed."
    )


# =============================================================================
# BEST MODEL VALIDATION PREDICTIONS
# =============================================================================

val_log_risk = (

    best_model
    .predict_log_partial_hazard(

        val_cox_df[
            feature_columns
        ]
    )
    .to_numpy()
    .reshape(
        -1
    )
)


val_partial_hazard = (

    best_model
    .predict_partial_hazard(

        val_cox_df[
            feature_columns
        ]
    )
    .to_numpy()
    .reshape(
        -1
    )
)


validation_predictions = pd.DataFrame(
    {

        "subject_id":
            val_subjects,

        "os":
            val_os,

        "event":
            val_event,

        "log_risk_score":
            val_log_risk,

        "partial_hazard":
            val_partial_hazard,
    }
)


validation_predictions.to_csv(

    VALIDATION_PREDICTIONS_FILE,

    index=False
)


# =============================================================================
# SAVE SUMMARY
# =============================================================================

summary_df = pd.DataFrame(
    [
        {

            "model":
                "Frozen_Swin_ROI_PCA_CoxPH",

            "train_n":
                len(
                    X_train
                ),

            "validation_n":
                len(
                    X_val
                ),

            "train_events":
                int(
                    train_event.sum()
                ),

            "validation_events":
                int(
                    val_event.sum()
                ),

            "raw_feature_dim":
                FEATURE_DIM,

            "pca_components":
                PCA_COMPONENTS,

            "pca_explained_variance":
                explained_variance,

            "best_penalizer":
                best_penalizer,

            "train_cindex":
                best_train_cindex,

            "validation_cindex":
                best_val_cindex,

            "ground_truth_segmentation_used":
                False,

            "clinical_predictors_used":
                False,

            "grade_used":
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
# SAVE LOCKED BUNDLE
# =============================================================================

model_bundle = {

    "model_name":
        "Frozen_Swin_ROI_PCA_CoxPH",

    "scaler":
        scaler,

    "pca":
        pca,

    "cox_model":
        best_model,

    "feature_columns":
        feature_columns,

    "raw_feature_dim":
        FEATURE_DIM,

    "pca_components":
        PCA_COMPONENTS,

    "best_penalizer":
        best_penalizer,

    "train_cindex":
        best_train_cindex,

    "validation_cindex":
        best_val_cindex,

    "segmentation_checkpoint_epoch":
        checkpoint[
            "epoch"
        ],

    "segmentation_checkpoint_val_dice":
        checkpoint[
            "val_dice"
        ],

    "roi_source":
        "predicted_whole_tumor",

    "ground_truth_segmentation_used":
        False,

    "clinical_predictors_used":
        False,

    "grade_used":
        False,

    "test_used_for_selection":
        False,
}


joblib.dump(

    model_bundle,

    BEST_MODEL_FILE
)


# =============================================================================
# FINAL OUTPUT
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "BEST MRI-ONLY SURVIVAL MODEL"
)

print(
    "=" * 80
)


print(
    f"Best penalizer: "
    f"{best_penalizer}"
)


print(
    f"Train C-index:      "
    f"{best_train_cindex:.4f}"
)


print(
    f"Validation C-index: "
    f"{best_val_cindex:.4f}"
)


print(
    f"PCA explained variance: "
    f"{explained_variance:.4f}"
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
    TRAIN_FEATURE_FILE
)

print(
    VAL_FEATURE_FILE
)

print(
    PCA_SUMMARY_FILE
)

print(
    PENALIZER_RESULTS_FILE
)

print(
    VALIDATION_PREDICTIONS_FILE
)

print(
    VALIDATION_SUMMARY_FILE
)

print(
    BEST_MODEL_FILE
)


print()

print(
    "=" * 80
)

print(
    "NOTEBOOK 31 COMPLETE"
)

print(
    "=" * 80
)
