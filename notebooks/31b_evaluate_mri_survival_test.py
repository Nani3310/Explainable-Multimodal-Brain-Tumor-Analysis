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
    / "mri_survival_swin_roi_cox_best.pkl"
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

TEST_FEATURE_FILE = (
    RESULT_DIR
    / "mri_survival_test_swin_roi_features.npz"
)

TEST_RESULTS_FILE = (
    RESULT_DIR
    / "mri_survival_cox_test_results.csv"
)

TEST_PREDICTIONS_FILE = (
    RESULT_DIR
    / "mri_survival_cox_test_predictions.csv"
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

BATCH_SIZE = 1

NUM_WORKERS = 2

SEED = 42

REBUILD_TEST_FEATURE_CACHE = False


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
    "NOTEBOOK 31B — FINAL MRI-ONLY SURVIVAL TEST EVALUATION"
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
    "Test events:",
    int(
        test_df[
            "event"
        ].sum()
    )
)


print(
    "Test censored:",
    int(
        len(
            test_df
        )
        -
        test_df[
            "event"
        ].sum()
    )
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
# LOAD TEST ROI CACHE
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "LOADING EXISTING PREDICTED TEST TUMOR ROIs"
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


print(
    f"Test ROI records available: {len(roi_df)}"
)


test_roi_df = test_df.merge(

    roi_df,

    on=[
        "subject_id",
        "split",
    ],

    how="inner",

    validate="one_to_one",
)


if len(
    test_roi_df
) != 75:

    raise RuntimeError(
        f"Expected 75 test ROI records, "
        f"found {len(test_roi_df)}."
    )


print(
    f"Usable test ROI records: {len(test_roi_df)}"
)


print(
    "Fallback full-volume cases:",
    int(
        test_roi_df[
            "fallback_full_volume"
        ].sum()
    )
)


print()

print(
    "IMPORTANT:"
)

print(
    "These are segmentation-model PREDICTED tumor ROIs."
)

print(
    "No ground-truth tumor mask is used."
)


# =============================================================================
# LOAD MRI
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
# DATASET
# =============================================================================

class SurvivalTestROIDataset(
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
# LOAD SEGMENTATION-PRETRAINED SWIN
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


encoder = (
    swin_unetr.swinViT
)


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
# TEST FEATURE EXTRACTION
# =============================================================================

def extract_test_features():

    dataset = SurvivalTestROIDataset(
        test_roi_df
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
                    f"Test feature extraction: "
                    f"{count}/"
                    f"{len(loader)}"
                )


    X_test = np.concatenate(
        features_list,
        axis=0
    )


    subject_array = np.asarray(
        subject_list
    )


    os_array = np.asarray(
        os_list,
        dtype=np.float64
    )


    event_array = np.asarray(
        event_list,
        dtype=np.int64
    )


    return (
        X_test,
        subject_array,
        os_array,
        event_array,
    )


# =============================================================================
# FEATURE CACHE
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "TEST MRI FEATURE EXTRACTION"
)

print(
    "=" * 80
)


if (
    TEST_FEATURE_FILE.exists()
    and
    not REBUILD_TEST_FEATURE_CACHE
):

    print(
        "Loading existing test feature cache..."
    )


    cached = np.load(

        TEST_FEATURE_FILE,

        allow_pickle=True
    )


    X_test = cached[
        "features"
    ]


    test_subjects = cached[
        "subject_id"
    ]


    test_os = cached[
        "os"
    ]


    test_event = cached[
        "event"
    ]


else:

    (
        X_test,
        test_subjects,
        test_os,
        test_event,
    ) = extract_test_features()


    np.savez_compressed(

        TEST_FEATURE_FILE,

        features=X_test,

        subject_id=test_subjects,

        os=test_os,

        event=test_event,
    )


print()

print(
    "Test feature shape:",
    X_test.shape
)


if X_test.shape != (
    75,
    FEATURE_DIM
):

    raise RuntimeError(
        f"Unexpected test feature shape: "
        f"{X_test.shape}"
    )


if not np.isfinite(
    X_test
).all():

    raise RuntimeError(
        "NaN/Inf found in test MRI features."
    )


# =============================================================================
# LOAD LOCKED MODEL BUNDLE
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "LOADING LOCKED MRI-SURVIVAL MODEL"
)

print(
    "=" * 80
)


bundle = joblib.load(
    LOCKED_MODEL_FILE
)


scaler = bundle[
    "scaler"
]


pca = bundle[
    "pca"
]


cox_model = bundle[
    "cox_model"
]


feature_columns = bundle[
    "feature_columns"
]


print(
    "Model:",
    bundle[
        "model_name"
    ]
)


print(
    "Best penalizer:",
    bundle[
        "best_penalizer"
    ]
)


print(
    "Training C-index:",
    f"{bundle['train_cindex']:.4f}"
)


print(
    "Validation C-index:",
    f"{bundle['validation_cindex']:.4f}"
)


print(
    "PCA components:",
    bundle[
        "pca_components"
    ]
)


print()

print(
    "Scaler fitted on TRAIN only: YES"
)

print(
    "PCA fitted on TRAIN only: YES"
)

print(
    "Cox model fitted on TRAIN only: YES"
)


# =============================================================================
# APPLY LOCKED TRAIN-FITTED TRANSFORMS
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "APPLYING LOCKED TRAIN-FITTED TRANSFORMS"
)

print(
    "=" * 80
)


X_test_scaled = scaler.transform(
    X_test
)


X_test_pca = pca.transform(
    X_test_scaled
)


print(
    "Raw feature shape:",
    X_test.shape
)


print(
    "PCA feature shape:",
    X_test_pca.shape
)


# =============================================================================
# COX TEST DATAFRAME
# =============================================================================

test_cox_df = pd.DataFrame(

    X_test_pca,

    columns=feature_columns
)


# =============================================================================
# PREDICT TEST RISK
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "RUNNING FINAL HELD-OUT TEST EVALUATION"
)

print(
    "=" * 80
)


test_log_risk = (

    cox_model
    .predict_log_partial_hazard(
        test_cox_df
    )
    .to_numpy()
    .reshape(
        -1
    )
)


test_partial_hazard = (

    cox_model
    .predict_partial_hazard(
        test_cox_df
    )
    .to_numpy()
    .reshape(
        -1
    )
)


# =============================================================================
# TEST C-INDEX
#
# Higher Cox risk = shorter survival.
#
# lifelines concordance_index expects higher predicted score to correspond
# to longer survival, so we negate the Cox risk score.
# =============================================================================

test_cindex = concordance_index(

    test_os,

    -test_log_risk,

    test_event
)


print()

print(
    f"FINAL TEST C-INDEX: "
    f"{test_cindex:.4f}"
)


# =============================================================================
# BASIC RISK-SCORE SUMMARY
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "TEST RISK SCORE SUMMARY"
)

print(
    "=" * 80
)


print(
    "Mean log-risk:",
    f"{np.mean(test_log_risk):.4f}"
)


print(
    "Median log-risk:",
    f"{np.median(test_log_risk):.4f}"
)


print(
    "Min log-risk:",
    f"{np.min(test_log_risk):.4f}"
)


print(
    "Max log-risk:",
    f"{np.max(test_log_risk):.4f}"
)


print()

print(
    "Mean partial hazard:",
    f"{np.mean(test_partial_hazard):.4f}"
)


print(
    "Median partial hazard:",
    f"{np.median(test_partial_hazard):.4f}"
)


# =============================================================================
# SAVE PATIENT-LEVEL TEST PREDICTIONS
# =============================================================================

predictions_df = pd.DataFrame(
    {

        "subject_id":
            test_subjects,

        "os":
            test_os,

        "event":
            test_event,

        "log_risk_score":
            test_log_risk,

        "partial_hazard":
            test_partial_hazard,
    }
)


# =============================================================================
# RISK RANK
# =============================================================================

predictions_df[
    "risk_rank"
] = predictions_df[
    "log_risk_score"
].rank(
    ascending=False,
    method="average"
)


# =============================================================================
# DESCRIPTIVE RISK GROUPS
#
# Important:
# These are descriptive only.
# They are NOT used for training or model selection.
# =============================================================================

median_risk = np.median(
    test_log_risk
)


predictions_df[
    "risk_group_median_split"
] = np.where(

    predictions_df[
        "log_risk_score"
    ]
    >=
    median_risk,

    "High",

    "Low"
)


predictions_df.to_csv(

    TEST_PREDICTIONS_FILE,

    index=False
)


# =============================================================================
# SAVE FINAL TEST RESULT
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
                    test_os
                ),

            "test_events":
                int(
                    test_event.sum()
                ),

            "test_censored":
                int(
                    len(
                        test_event
                    )
                    -
                    test_event.sum()
                ),

            "best_penalizer":
                bundle[
                    "best_penalizer"
                ],

            "train_cindex":
                bundle[
                    "train_cindex"
                ],

            "validation_cindex":
                bundle[
                    "validation_cindex"
                ],

            "test_cindex":
                test_cindex,

            "raw_feature_dim":
                FEATURE_DIM,

            "pca_components":
                bundle[
                    "pca_components"
                ],

            "ground_truth_segmentation_used":
                False,

            "clinical_predictors_used":
                False,

            "grade_used":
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
# COMPARISON
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "TRAIN / VALIDATION / TEST COMPARISON"
)

print(
    "=" * 80
)


print(
    f"Train C-index:      "
    f"{bundle['train_cindex']:.4f}"
)


print(
    f"Validation C-index: "
    f"{bundle['validation_cindex']:.4f}"
)


print(
    f"Test C-index:       "
    f"{test_cindex:.4f}"
)


print()

print(
    "Validation → Test change:",
    f"{test_cindex - bundle['validation_cindex']:+.4f}"
)


# =============================================================================
# FINAL MESSAGE
# =============================================================================

print()

print(
    "=" * 80
)

print(
    "MRI-ONLY SURVIVAL FINAL TEST EVALUATION COMPLETE"
)

print(
    "=" * 80
)


print()

print(
    f"FINAL TEST C-INDEX = "
    f"{test_cindex:.4f}"
)


print()

print(
    "MRI-survival model is now LOCKED."
)


print(
    "Do NOT tune this model using the test result."
)


print()

print(
    "Saved:"
)


print(
    TEST_FEATURE_FILE
)


print(
    TEST_RESULTS_FILE
)


print(
    TEST_PREDICTIONS_FILE
)


print(
    "=" * 80
)
