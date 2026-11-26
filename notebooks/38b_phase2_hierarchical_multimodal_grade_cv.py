from pathlib import Path
import copy
import json
import random
import time
import warnings

import joblib
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import (
    Dataset,
    DataLoader,
    WeightedRandomSampler,
)

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler,
)

from monai.networks.nets import SwinUNETR


# =============================================================================
# CONFIG
# =============================================================================

ROOT = (
    Path.home()
    / "Desktop"
    / "Project_Brain_Tumor"
)

ROI_CACHE_DIR = (
    ROOT
    / "clinical_processed"
    / "phase2_grade_roi_cache"
)

TRAIN_SPLIT_FILE = (
    ROOT
    / "splits"
    / "train_FROZEN.csv"
)

VAL_SPLIT_FILE = (
    ROOT
    / "splits"
    / "validation_FROZEN.csv"
)

MASTER_FILE = (
    ROOT
    / "clinical"
    / "UCSF_PDGM_Clean_495_Patient_Master.xlsx"
)

MASTER_SHEET = "Patient_Master_495"

SEGMENTATION_MODEL_FILE = (
    ROOT
    / "models"
    / "swinunetr_best.pth"
)

MODEL_DIR = (
    ROOT
    / "models"
    / "phase2_grade_hierarchical_cv"
)

RESULT_DIR = (
    ROOT
    / "results"
    / "phase2_grade_hierarchical_cv"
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
# IMPORTANT
# =============================================================================

# Phase-2 development experiment.
#
# ORIGINAL TEST SET IS NEVER LOADED.
#
# 420 subjects only:
#   original frozen train + original frozen validation.
#
# Model selection happens INSIDE 5-fold CV.
#
# No test-based tuning.


# =============================================================================
# REPRODUCIBILITY
# =============================================================================

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():

    torch.cuda.manual_seed_all(
        SEED
    )


DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


# =============================================================================
# TRAINING SETTINGS
# =============================================================================

N_FOLDS = 5

BATCH_SIZE = 1

GRAD_ACCUMULATION = 4

MAX_EPOCHS = 30

PATIENCE = 8

WARMUP_FROZEN_EPOCHS = 4

HEAD_LR = 2e-4

ENCODER_LR = 2e-5

WEIGHT_DECAY = 1e-4

DROPOUT = 0.30

NUM_WORKERS = 2


# =============================================================================
# LOSS SETTINGS
# =============================================================================

STAGE1_WEIGHT = 1.0

STAGE2_WEIGHT = 1.5

THREE_CLASS_WEIGHT = 0.75


# =============================================================================
# CLINICAL FEATURES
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


# =============================================================================
# HEADER
# =============================================================================

print("=" * 90)
print("NOTEBOOK 38B — PHASE-2 HIERARCHICAL MULTIMODAL GRADE 5-FOLD CV")
print("=" * 90)

print()

print(
    "MRI input:"
)

print(
    "Predicted-tumor ROI crops from Notebook 38A"
)

print()

print(
    "Clinical input:"
)

print(
    "Age + molecular/demographic/surgical variables"
)

print()

print(
    "Target leakage through grade input: NO"
)

print(
    "Ground-truth segmentation input: NO"
)

print(
    "Held-out original test set used: NO"
)

print()

print(
    f"Device: {DEVICE}"
)

if torch.cuda.is_available():

    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )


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


def find_column(
    dataframe,
    candidates
):

    mapping = {

        normalize_name(column):
            column

        for column in dataframe.columns
    }


    for candidate in candidates:

        key = normalize_name(
            candidate
        )

        if key in mapping:

            return mapping[
                key
            ]


    raise RuntimeError(
        f"Could not find column from {candidates}\n"
        f"Available columns: {list(dataframe.columns)}"
    )


def get_split_subjects(
    file_path
):

    df = pd.read_csv(
        file_path
    )


    subject_col = find_column(
        df,
        [
            "subject_id",
            "subject",
            "patient_id",
        ]
    )


    return (
        df[
            subject_col
        ]
        .astype(str)
        .str.strip()
        .tolist()
    )


# =============================================================================
# DEVELOPMENT SUBJECTS
# =============================================================================

train_subjects = get_split_subjects(
    TRAIN_SPLIT_FILE
)

val_subjects = get_split_subjects(
    VAL_SPLIT_FILE
)


development_subjects = (
    train_subjects
    +
    val_subjects
)


if len(
    development_subjects
) != 420:

    raise RuntimeError(
        f"Expected 420 development subjects, "
        f"found {len(development_subjects)}"
    )


if len(
    set(development_subjects)
) != 420:

    raise RuntimeError(
        "Duplicate development subjects detected."
    )


print()

print("=" * 90)
print("PHASE-2 DEVELOPMENT COHORT")
print("=" * 90)

print(
    "Development subjects:",
    len(development_subjects)
)

print(
    "Original test subjects loaded:",
    "NO"
)


# =============================================================================
# LOAD MASTER CLINICAL TABLE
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
    ]
)


sex_column = find_column(
    master_df,
    [
        "sex",
        "gender",
    ]
)


mgmt_column = find_column(
    master_df,
    [
        "mgmt",
        "mgmt_status",
        "mgmt status",
    ]
)


idh_column = find_column(
    master_df,
    [
        "idh",
        "idh_status",
        "idh status",
    ]
)


one_p_19q_column = find_column(
    master_df,
    [
        "one_p_19q",
        "1p_19q",
        "1p/19q",
        "1p19q",
        "1p_19q_status",
    ]
)


eor_column = find_column(
    master_df,
    [
        "eor",
        "extent_of_resection",
        "extent of resection",
    ]
)


biopsy_column = find_column(
    master_df,
    [
        "biopsy_prior_to_imaging",
        "biopsy prior to imaging",
        "prior_biopsy",
    ]
)


clinical_df = master_df[
    [
        subject_column,
        grade_column,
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
    "grade",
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
    "grade"
] = pd.to_numeric(
    clinical_df[
        "grade"
    ],
    errors="coerce"
)


clinical_df[
    "age"
] = pd.to_numeric(
    clinical_df[
        "age"
    ],
    errors="coerce"
)


clinical_df = clinical_df[
    clinical_df[
        "subject_id"
    ].isin(
        development_subjects
    )
].copy()


clinical_df = (
    clinical_df
    .set_index(
        "subject_id"
    )
    .loc[
        development_subjects
    ]
    .reset_index()
)


if len(
    clinical_df
) != 420:

    raise RuntimeError(
        "Clinical table does not contain "
        "all 420 development subjects."
    )


# =============================================================================
# LABELS
# =============================================================================

grade_map = {
    2: 0,
    3: 1,
    4: 2,
}


clinical_df[
    "label"
] = clinical_df[
    "grade"
].map(
    grade_map
)


if clinical_df[
    "label"
].isna().any():

    bad = clinical_df[
        clinical_df[
            "label"
        ].isna()
    ]

    raise RuntimeError(
        f"Invalid grade labels:\n{bad}"
    )


clinical_df[
    "label"
] = clinical_df[
    "label"
].astype(
    int
)


print()

print(
    "Development grade distribution:"
)

print(
    clinical_df[
        "grade"
    ]
    .value_counts()
    .sort_index()
)


# =============================================================================
# VERIFY ROI CACHE
# =============================================================================

missing_cache = []


for subject_id in development_subjects:

    cache_file = (
        ROI_CACHE_DIR
        /
        f"{subject_id}.npz"
    )


    if not cache_file.exists():

        missing_cache.append(
            subject_id
        )


if missing_cache:

    raise RuntimeError(
        f"Missing ROI cache for "
        f"{len(missing_cache)} subjects:\n"
        f"{missing_cache[:20]}"
    )


print()

print(
    "ROI cache verification: "
    "420/420 PASSED"
)


# =============================================================================
# CLINICAL PREPROCESSOR
# =============================================================================

def build_clinical_preprocessor():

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
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                )
            ),
        ]
    )


    return ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_pipeline,
                NUMERIC_FEATURES,
            ),
            (
                "categorical",
                categorical_pipeline,
                CATEGORICAL_FEATURES,
            ),
        ]
    )


# =============================================================================
# DATASET
# =============================================================================

class GradeDataset(
    Dataset
):

    def __init__(
        self,
        dataframe,
        clinical_array,
        augment=False,
    ):

        self.dataframe = (
            dataframe
            .reset_index(
                drop=True
            )
        )

        self.clinical_array = (
            clinical_array.astype(
                np.float32
            )
        )

        self.augment = augment


    def __len__(
        self
    ):

        return len(
            self.dataframe
        )


    def augment_image(
        self,
        image
    ):

        # -------------------------------------------------------------
        # Spatial flips
        # -------------------------------------------------------------

        for axis in [
            1,
            2,
            3,
        ]:

            if (
                torch.rand(1).item()
                <
                0.5
            ):

                image = torch.flip(
                    image,
                    dims=[
                        axis
                    ]
                )


        # -------------------------------------------------------------
        # Intensity scale
        # -------------------------------------------------------------

        if (
            torch.rand(1).item()
            <
            0.5
        ):

            scale = (
                0.90
                +
                0.20
                *
                torch.rand(1).item()
            )

            image = (
                image
                *
                scale
            )


        # -------------------------------------------------------------
        # Intensity shift
        # -------------------------------------------------------------

        if (
            torch.rand(1).item()
            <
            0.5
        ):

            shift = (
                -0.10
                +
                0.20
                *
                torch.rand(1).item()
            )

            image = (
                image
                +
                shift
            )


        # -------------------------------------------------------------
        # Gaussian noise
        # -------------------------------------------------------------

        if (
            torch.rand(1).item()
            <
            0.30
        ):

            image = (
                image
                +
                0.03
                *
                torch.randn_like(
                    image
                )
            )


        return image


    def __getitem__(
        self,
        index
    ):

        row = self.dataframe.iloc[
            index
        ]


        subject_id = row[
            "subject_id"
        ]


        cache_file = (
            ROI_CACHE_DIR
            /
            f"{subject_id}.npz"
        )


        cached = np.load(
            cache_file,
            allow_pickle=True
        )


        image = cached[
            "image"
        ].astype(
            np.float32
        )


        image = torch.from_numpy(
            image
        )


        if self.augment:

            image = self.augment_image(
                image
            )


        clinical = torch.from_numpy(
            self.clinical_array[
                index
            ]
        )


        label = int(
            row[
                "label"
            ]
        )


        return {

            "image":
                image,

            "clinical":
                clinical,

            "label":
                torch.tensor(
                    label,
                    dtype=torch.long
                ),

            "subject_id":
                subject_id,
        }


# =============================================================================
# LOAD SEGMENTATION PRETRAINED WEIGHTS
# =============================================================================

def load_segmentation_backbone():

    model = SwinUNETR(
        in_channels=4,
        out_channels=4,
        feature_size=24,
        use_checkpoint=False,
    )


    checkpoint = torch.load(
        SEGMENTATION_MODEL_FILE,
        map_location="cpu",
        weights_only=False
    )


    if isinstance(
        checkpoint,
        dict
    ):

        if "model_state_dict" in checkpoint:

            state_dict = checkpoint[
                "model_state_dict"
            ]

        elif "state_dict" in checkpoint:

            state_dict = checkpoint[
                "state_dict"
            ]

        elif "model" in checkpoint:

            state_dict = checkpoint[
                "model"
            ]

        else:

            state_dict = checkpoint

    else:

        state_dict = checkpoint


    clean_state = {}


    for key, value in state_dict.items():

        if key.startswith(
            "module."
        ):

            key = key[
                len("module.") :
            ]


        clean_state[
            key
        ] = value


    result = model.load_state_dict(
        clean_state,
        strict=False
    )


    if len(
        result.missing_keys
    ) > 5:

        raise RuntimeError(
            f"Too many missing segmentation keys:\n"
            f"{result.missing_keys[:20]}"
        )


    return model


# =============================================================================
# MODEL
# =============================================================================

class HierarchicalMultimodalGradeModel(
    nn.Module
):

    def __init__(
        self,
        clinical_dim
    ):

        super().__init__()


        base_model = (
            load_segmentation_backbone()
        )


        self.swin = (
            base_model.swinViT
        )


        # Decoder is deliberately discarded.

        del base_model


        # -------------------------------------------------------------
        # Freeze entire MRI encoder initially
        # -------------------------------------------------------------

        for parameter in self.swin.parameters():

            parameter.requires_grad = False


        # -------------------------------------------------------------
        # MONAI SwinViT final hidden state for feature_size=24
        # has 384 channels
        # -------------------------------------------------------------

        self.mri_projection = nn.Sequential(

            nn.Linear(
                384,
                256
            ),

            nn.LayerNorm(
                256
            ),

            nn.GELU(),

            nn.Dropout(
                DROPOUT
            ),

            nn.Linear(
                256,
                128
            ),

            nn.LayerNorm(
                128
            ),

            nn.GELU(),
        )


        self.clinical_encoder = nn.Sequential(

            nn.Linear(
                clinical_dim,
                128
            ),

            nn.LayerNorm(
                128
            ),

            nn.GELU(),

            nn.Dropout(
                DROPOUT
            ),

            nn.Linear(
                128,
                64
            ),

            nn.LayerNorm(
                64
            ),

            nn.GELU(),
        )


        self.fusion = nn.Sequential(

            nn.Linear(
                128 + 64,
                128
            ),

            nn.LayerNorm(
                128
            ),

            nn.GELU(),

            nn.Dropout(
                DROPOUT
            ),

            nn.Linear(
                128,
                64
            ),

            nn.LayerNorm(
                64
            ),

            nn.GELU(),
        )


        # -------------------------------------------------------------
        # Stage 1:
        #   lower grade (G2/G3) vs G4
        # -------------------------------------------------------------

        self.stage1_head = nn.Linear(
            64,
            1
        )


        # -------------------------------------------------------------
        # Stage 2:
        #   G2 vs G3
        # -------------------------------------------------------------

        self.stage2_head = nn.Linear(
            64,
            1
        )


    def unfreeze_last_mri_stage(
        self
    ):

        count = 0


        for name, parameter in self.swin.named_parameters():

            # MONAI Swin final transformer stage

            if (
                "layers4"
                in name
                or
                "norm"
                in name
            ):

                parameter.requires_grad = True

                count += (
                    parameter.numel()
                )


        return count


    def encode_mri(
        self,
        image
    ):

        hidden_states = self.swin(
            image,
            normalize=True
        )


        x = hidden_states[
            -1
        ]


        # Global average pooling

        x = x.mean(
            dim=(
                2,
                3,
                4
            )
        )


        x = self.mri_projection(
            x
        )


        return x


    def forward(
        self,
        image,
        clinical
    ):

        mri_embedding = self.encode_mri(
            image
        )


        clinical_embedding = (
            self.clinical_encoder(
                clinical
            )
        )


        fused = torch.cat(
            [
                mri_embedding,
                clinical_embedding
            ],
            dim=1
        )


        fused = self.fusion(
            fused
        )


        stage1_logit = (
            self.stage1_head(
                fused
            )
            .squeeze(
                1
            )
        )


        stage2_logit = (
            self.stage2_head(
                fused
            )
            .squeeze(
                1
            )
        )


        return (
            stage1_logit,
            stage2_logit,
            mri_embedding,
            clinical_embedding,
        )


# =============================================================================
# HIERARCHICAL PROBABILITIES
# =============================================================================

def hierarchical_probabilities(
    stage1_logit,
    stage2_logit
):

    # Stage 1 probability:
    # probability of G4

    p_g4 = torch.sigmoid(
        stage1_logit
    )


    # Stage 2 probability:
    # within lower-grade cases,
    # probability of G3 rather than G2

    p_g3_given_lower = torch.sigmoid(
        stage2_logit
    )


    p_lower = (
        1.0
        -
        p_g4
    )


    p_g2 = (
        p_lower
        *
        (
            1.0
            -
            p_g3_given_lower
        )
    )


    p_g3 = (
        p_lower
        *
        p_g3_given_lower
    )


    probabilities = torch.stack(
        [
            p_g2,
            p_g3,
            p_g4,
        ],
        dim=1
    )


    probabilities = torch.clamp(
        probabilities,
        min=1e-7,
        max=1.0
    )


    return probabilities


# =============================================================================
# LOSS
# =============================================================================

def hierarchical_loss(
    stage1_logit,
    stage2_logit,
    labels,
    class_weights,
):

    # -------------------------------------------------------------------------
    # Stage 1
    #
    # target 1 = G4
    # target 0 = G2/G3
    # -------------------------------------------------------------------------

    stage1_target = (
        labels
        ==
        2
    ).float()


    loss_stage1 = F.binary_cross_entropy_with_logits(
        stage1_logit,
        stage1_target,
    )


    # -------------------------------------------------------------------------
    # Stage 2
    #
    # only G2/G3 subjects
    #
    # target 0 = G2
    # target 1 = G3
    # -------------------------------------------------------------------------

    lower_mask = (
        labels
        <
        2
    )


    if lower_mask.any():

        stage2_target = (
            labels[
                lower_mask
            ]
            ==
            1
        ).float()


        loss_stage2 = F.binary_cross_entropy_with_logits(
            stage2_logit[
                lower_mask
            ],
            stage2_target,
        )


    else:

        loss_stage2 = torch.zeros(
            (),
            device=labels.device
        )


    # -------------------------------------------------------------------------
    # Auxiliary 3-class NLL
    # -------------------------------------------------------------------------

    probabilities = hierarchical_probabilities(
        stage1_logit,
        stage2_logit
    )


    log_probabilities = torch.log(
        probabilities
    )


    loss_three_class = F.nll_loss(
        log_probabilities,
        labels,
        weight=class_weights,
    )


    total_loss = (

        STAGE1_WEIGHT
        *
        loss_stage1

        +

        STAGE2_WEIGHT
        *
        loss_stage2

        +

        THREE_CLASS_WEIGHT
        *
        loss_three_class
    )


    return (
        total_loss,
        loss_stage1,
        loss_stage2,
        loss_three_class,
    )


# =============================================================================
# METRICS
# =============================================================================

def calculate_metrics(
    y_true,
    probabilities
):

    y_true = np.asarray(
        y_true
    )


    probabilities = np.asarray(
        probabilities
    )


    predictions = np.argmax(
        probabilities,
        axis=1
    )


    accuracy = accuracy_score(
        y_true,
        predictions
    )


    balanced_accuracy = balanced_accuracy_score(
        y_true,
        predictions
    )


    macro_f1 = f1_score(
        y_true,
        predictions,
        average="macro",
        zero_division=0,
    )


    weighted_f1 = f1_score(
        y_true,
        predictions,
        average="weighted",
        zero_division=0,
    )


    try:

        macro_auc = roc_auc_score(
            y_true,
            probabilities,
            multi_class="ovr",
            average="macro",
        )

    except Exception:

        macro_auc = np.nan


    cm = confusion_matrix(
        y_true,
        predictions,
        labels=[
            0,
            1,
            2,
        ]
    )


    per_class_f1 = f1_score(
        y_true,
        predictions,
        labels=[
            0,
            1,
            2,
        ],
        average=None,
        zero_division=0,
    )


    return {

        "accuracy":
            accuracy,

        "balanced_accuracy":
            balanced_accuracy,

        "macro_f1":
            macro_f1,

        "weighted_f1":
            weighted_f1,

        "macro_auc":
            macro_auc,

        "g2_f1":
            per_class_f1[
                0
            ],

        "g3_f1":
            per_class_f1[
                1
            ],

        "g4_f1":
            per_class_f1[
                2
            ],

        "confusion_matrix":
            cm,
    }


# =============================================================================
# EVALUATION
# =============================================================================

@torch.no_grad()
def evaluate(
    model,
    loader,
    class_weights,
):

    model.eval()


    losses = []

    y_true = []

    probabilities_all = []

    subject_ids = []


    for batch in loader:

        image = (
            batch[
                "image"
            ]
            .to(
                DEVICE,
                non_blocking=True
            )
        )


        clinical = (
            batch[
                "clinical"
            ]
            .to(
                DEVICE,
                non_blocking=True
            )
        )


        labels = (
            batch[
                "label"
            ]
            .to(
                DEVICE,
                non_blocking=True
            )
        )


        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=(
                DEVICE.type
                ==
                "cuda"
            ),
        ):

            (
                stage1_logit,
                stage2_logit,
                _,
                _
            ) = model(
                image,
                clinical
            )


            (
                total_loss,
                _,
                _,
                _
            ) = hierarchical_loss(
                stage1_logit,
                stage2_logit,
                labels,
                class_weights,
            )


            probabilities = (
                hierarchical_probabilities(
                    stage1_logit,
                    stage2_logit
                )
            )


        losses.append(
            float(
                total_loss.item()
            )
        )


        y_true.extend(
            labels
            .cpu()
            .numpy()
            .tolist()
        )


        probabilities_all.extend(
            probabilities
            .cpu()
            .numpy()
            .tolist()
        )


        subject_ids.extend(
            batch[
                "subject_id"
            ]
        )


    metrics = calculate_metrics(
        y_true,
        probabilities_all
    )


    metrics[
        "loss"
    ] = float(
        np.mean(
            losses
        )
    )


    return (
        metrics,
        np.asarray(
            y_true
        ),
        np.asarray(
            probabilities_all
        ),
        subject_ids,
    )


# =============================================================================
# CV SPLITS
# =============================================================================

labels_all = clinical_df[
    "label"
].to_numpy()


skf = StratifiedKFold(
    n_splits=N_FOLDS,
    shuffle=True,
    random_state=SEED,
)


fold_results = []

all_oof_rows = []


# =============================================================================
# CROSS-VALIDATION
# =============================================================================

for fold, (
    train_indices,
    val_indices,
) in enumerate(
    skf.split(
        clinical_df,
        labels_all
    ),
    start=1,
):

    print()
    print()
    print("=" * 90)
    print(
        f"FOLD {fold}/{N_FOLDS}"
    )
    print("=" * 90)


    fold_train_df = (
        clinical_df
        .iloc[
            train_indices
        ]
        .copy()
        .reset_index(
            drop=True
        )
    )


    fold_val_df = (
        clinical_df
        .iloc[
            val_indices
        ]
        .copy()
        .reset_index(
            drop=True
        )
    )


    print()

    print(
        "Train:",
        len(
            fold_train_df
        )
    )


    print(
        "Validation:",
        len(
            fold_val_df
        )
    )


    print()

    print(
        "Train grades:"
    )

    print(
        fold_train_df[
            "grade"
        ]
        .value_counts()
        .sort_index()
    )


    print()

    print(
        "Validation grades:"
    )

    print(
        fold_val_df[
            "grade"
        ]
        .value_counts()
        .sort_index()
    )


    # =========================================================================
    # FOLD-SPECIFIC CLINICAL PREPROCESSING
    # =========================================================================

    clinical_preprocessor = (
        build_clinical_preprocessor()
    )


    clinical_train = (
        clinical_preprocessor
        .fit_transform(
            fold_train_df[
                NUMERIC_FEATURES
                +
                CATEGORICAL_FEATURES
            ]
        )
    )


    clinical_val = (
        clinical_preprocessor
        .transform(
            fold_val_df[
                NUMERIC_FEATURES
                +
                CATEGORICAL_FEATURES
            ]
        )
    )


    clinical_train = np.asarray(
        clinical_train,
        dtype=np.float32
    )


    clinical_val = np.asarray(
        clinical_val,
        dtype=np.float32
    )


    clinical_dim = (
        clinical_train.shape[
            1
        ]
    )


    print()

    print(
        "Clinical dimension:",
        clinical_dim
    )


    # =========================================================================
    # BALANCED SAMPLER
    # =========================================================================

    train_labels = (
        fold_train_df[
            "label"
        ]
        .to_numpy()
    )


    class_counts = np.bincount(
        train_labels,
        minlength=3
    )


    class_sampling_weights = (

        len(
            train_labels
        )

        /

        (
            3.0
            *
            class_counts
        )
    )


    sample_weights = (
        class_sampling_weights[
            train_labels
        ]
    )


    sampler = WeightedRandomSampler(
        weights=torch.tensor(
            sample_weights,
            dtype=torch.double
        ),
        num_samples=len(
            train_labels
        ),
        replacement=True,
    )


    print(
        "Class counts:",
        class_counts.tolist()
    )


    print(
        "Sampling weights:",
        class_sampling_weights.tolist()
    )


    # =========================================================================
    # CLASS LOSS WEIGHTS
    # =========================================================================

    class_loss_weights = (

        len(
            train_labels
        )

        /

        (
            3.0
            *
            class_counts
        )
    )


    class_loss_weights = torch.tensor(
        class_loss_weights,
        dtype=torch.float32,
        device=DEVICE
    )


    # =========================================================================
    # DATASETS
    # =========================================================================

    train_dataset = GradeDataset(
        fold_train_df,
        clinical_train,
        augment=True,
    )


    val_dataset = GradeDataset(
        fold_val_df,
        clinical_val,
        augment=False,
    )


    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        sampler=sampler,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )


    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )


    # =========================================================================
    # MODEL
    # =========================================================================

    model = HierarchicalMultimodalGradeModel(
        clinical_dim=clinical_dim
    ).to(
        DEVICE
    )


    trainable_parameters = sum(

        parameter.numel()

        for parameter in model.parameters()

        if parameter.requires_grad
    )


    total_parameters = sum(

        parameter.numel()

        for parameter in model.parameters()
    )


    print()

    print(
        f"Total parameters: "
        f"{total_parameters:,}"
    )


    print(
        f"Initially trainable: "
        f"{trainable_parameters:,}"
    )


    # =========================================================================
    # OPTIMIZER — HEAD ONLY DURING WARMUP
    # =========================================================================

    optimizer = torch.optim.AdamW(

        [

            {
                "params":
                    [
                        parameter

                        for name, parameter
                        in model.named_parameters()

                        if (
                            parameter.requires_grad
                            and
                            not name.startswith(
                                "swin."
                            )
                        )
                    ],

                "lr":
                    HEAD_LR,
            },
        ],

        weight_decay=WEIGHT_DECAY,
    )


    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=(
            DEVICE.type
            ==
            "cuda"
        ),
    )


    # =========================================================================
    # TRAINING STATE
    # =========================================================================

    best_macro_f1 = -np.inf

    best_balanced_accuracy = -np.inf

    best_epoch = 0

    best_state = None

    epochs_without_improvement = 0

    history_rows = []

    encoder_unfrozen = False


    # =========================================================================
    # EPOCHS
    # =========================================================================

    for epoch in range(
        1,
        MAX_EPOCHS + 1
    ):

        # ---------------------------------------------------------------------
        # Unfreeze final MRI transformer stage
        # ---------------------------------------------------------------------

        if (
            epoch
            ==
            WARMUP_FROZEN_EPOCHS
            +
            1
        ):

            unfrozen_count = (
                model
                .unfreeze_last_mri_stage()
            )


            print()

            print(
                "=" * 70
            )

            print(
                f"UNFREEZING FINAL MRI STAGE "
                f"AT EPOCH {epoch}"
            )

            print(
                f"Newly trainable MRI parameters: "
                f"{unfrozen_count:,}"
            )

            print(
                "=" * 70
            )


            optimizer = torch.optim.AdamW(

                [

                    {
                        "params":
                            [
                                parameter

                                for name, parameter
                                in model.named_parameters()

                                if (
                                    parameter.requires_grad
                                    and
                                    not name.startswith(
                                        "swin."
                                    )
                                )
                            ],

                        "lr":
                            HEAD_LR,
                    },

                    {
                        "params":
                            [
                                parameter

                                for name, parameter
                                in model.named_parameters()

                                if (
                                    parameter.requires_grad
                                    and
                                    name.startswith(
                                        "swin."
                                    )
                                )
                            ],

                        "lr":
                            ENCODER_LR,
                    },
                ],

                weight_decay=WEIGHT_DECAY,
            )


            encoder_unfrozen = True


        # ---------------------------------------------------------------------
        # TRAIN
        # ---------------------------------------------------------------------

        model.train()


        running_loss = 0.0

        optimizer.zero_grad(
            set_to_none=True
        )


        for batch_index, batch in enumerate(
            train_loader,
            start=1
        ):

            image = (
                batch[
                    "image"
                ]
                .to(
                    DEVICE,
                    non_blocking=True
                )
            )


            clinical = (
                batch[
                    "clinical"
                ]
                .to(
                    DEVICE,
                    non_blocking=True
                )
            )


            labels = (
                batch[
                    "label"
                ]
                .to(
                    DEVICE,
                    non_blocking=True
                )
            )


            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=(
                    DEVICE.type
                    ==
                    "cuda"
                ),
            ):

                (
                    stage1_logit,
                    stage2_logit,
                    _,
                    _
                ) = model(
                    image,
                    clinical
                )


                (
                    total_loss,
                    _,
                    _,
                    _
                ) = hierarchical_loss(
                    stage1_logit,
                    stage2_logit,
                    labels,
                    class_loss_weights,
                )


                total_loss = (
                    total_loss
                    /
                    GRAD_ACCUMULATION
                )


            scaler.scale(
                total_loss
            ).backward()


            if (
                batch_index
                %
                GRAD_ACCUMULATION
                ==
                0

                or

                batch_index
                ==
                len(
                    train_loader
                )
            ):

                scaler.unscale_(
                    optimizer
                )


                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=5.0
                )


                scaler.step(
                    optimizer
                )


                scaler.update()


                optimizer.zero_grad(
                    set_to_none=True
                )


            running_loss += (

                float(
                    total_loss.item()
                )

                *
                GRAD_ACCUMULATION
            )


        train_loss = (

            running_loss
            /
            len(
                train_loader
            )
        )


        # ---------------------------------------------------------------------
        # VALIDATION
        # ---------------------------------------------------------------------

        (
            val_metrics,
            val_true,
            val_probabilities,
            val_subject_ids,
        ) = evaluate(
            model,
            val_loader,
            class_loss_weights,
        )


        print()

        print(
            f"Fold {fold} | "
            f"Epoch {epoch:02d}/{MAX_EPOCHS}"
        )


        print(
            f"Train Loss: "
            f"{train_loss:.4f}"
        )


        print(
            f"Val Loss: "
            f"{val_metrics['loss']:.4f}"
        )


        print(
            f"Val Accuracy: "
            f"{val_metrics['accuracy']:.4f}"
        )


        print(
            f"Val Balanced Accuracy: "
            f"{val_metrics['balanced_accuracy']:.4f}"
        )


        print(
            f"Val Macro-F1: "
            f"{val_metrics['macro_f1']:.4f}"
        )


        print(
            f"Val Macro-AUC: "
            f"{val_metrics['macro_auc']:.4f}"
        )


        print(
            f"G2 F1: "
            f"{val_metrics['g2_f1']:.4f}"
            f" | "
            f"G3 F1: "
            f"{val_metrics['g3_f1']:.4f}"
            f" | "
            f"G4 F1: "
            f"{val_metrics['g4_f1']:.4f}"
        )


        print(
            "Confusion matrix:"
        )

        print(
            val_metrics[
                "confusion_matrix"
            ]
        )


        history_rows.append(
            {

                "fold":
                    fold,

                "epoch":
                    epoch,

                "encoder_unfrozen":
                    encoder_unfrozen,

                "train_loss":
                    train_loss,

                "val_loss":
                    val_metrics[
                        "loss"
                    ],

                "val_accuracy":
                    val_metrics[
                        "accuracy"
                    ],

                "val_balanced_accuracy":
                    val_metrics[
                        "balanced_accuracy"
                    ],

                "val_macro_f1":
                    val_metrics[
                        "macro_f1"
                    ],

                "val_macro_auc":
                    val_metrics[
                        "macro_auc"
                    ],

                "g2_f1":
                    val_metrics[
                        "g2_f1"
                    ],

                "g3_f1":
                    val_metrics[
                        "g3_f1"
                    ],

                "g4_f1":
                    val_metrics[
                        "g4_f1"
                    ],
            }
        )


        # ---------------------------------------------------------------------
        # MODEL SELECTION
        #
        # Primary: Macro-F1
        # Tie: balanced accuracy
        # ---------------------------------------------------------------------

        improved = False


        if (
            val_metrics[
                "macro_f1"
            ]
            >
            best_macro_f1
            +
            1e-8
        ):

            improved = True


        elif (
            abs(
                val_metrics[
                    "macro_f1"
                ]
                -
                best_macro_f1
            )
            <=
            1e-8

            and

            val_metrics[
                "balanced_accuracy"
            ]
            >
            best_balanced_accuracy
        ):

            improved = True


        if improved:

            best_macro_f1 = (
                val_metrics[
                    "macro_f1"
                ]
            )


            best_balanced_accuracy = (
                val_metrics[
                    "balanced_accuracy"
                ]
            )


            best_epoch = epoch


            best_state = copy.deepcopy(
                model.state_dict()
            )


            epochs_without_improvement = 0


            print()

            print(
                "*** NEW BEST FOLD MODEL ***"
            )


        else:

            epochs_without_improvement += 1


        if (
            epochs_without_improvement
            >=
            PATIENCE
        ):

            print()

            print(
                "Early stopping."
            )

            break


    # =========================================================================
    # SAVE HISTORY
    # =========================================================================

    history_df = pd.DataFrame(
        history_rows
    )


    history_df.to_csv(
        RESULT_DIR
        /
        f"fold_{fold}_history.csv",
        index=False
    )


    # =========================================================================
    # LOAD BEST
    # =========================================================================

    if best_state is None:

        raise RuntimeError(
            f"Fold {fold}: "
            f"no best checkpoint."
        )


    model.load_state_dict(
        best_state
    )


    # =========================================================================
    # FINAL FOLD VALIDATION
    # =========================================================================

    (
        final_metrics,
        final_true,
        final_probabilities,
        final_subject_ids,
    ) = evaluate(
        model,
        val_loader,
        class_loss_weights,
    )


    final_predictions = np.argmax(
        final_probabilities,
        axis=1
    )


    print()

    print("=" * 70)

    print(
        f"FOLD {fold} BEST RESULT"
    )

    print("=" * 70)

    print(
        "Best epoch:",
        best_epoch
    )


    print(
        "Macro-F1:",
        f"{final_metrics['macro_f1']:.4f}"
    )


    print(
        "Balanced Accuracy:",
        f"{final_metrics['balanced_accuracy']:.4f}"
    )


    print(
        "Macro-AUC:",
        f"{final_metrics['macro_auc']:.4f}"
    )


    print(
        "G2 F1:",
        f"{final_metrics['g2_f1']:.4f}"
    )


    print(
        "G3 F1:",
        f"{final_metrics['g3_f1']:.4f}"
    )


    print(
        "G4 F1:",
        f"{final_metrics['g4_f1']:.4f}"
    )


    # =========================================================================
    # SAVE MODEL
    # =========================================================================

    model_file = (
        MODEL_DIR
        /
        f"fold_{fold}_best.pth"
    )


    torch.save(
        {

            "fold":
                fold,

            "best_epoch":
                best_epoch,

            "model_state_dict":
                model.state_dict(),

            "clinical_dim":
                clinical_dim,

            "macro_f1":
                final_metrics[
                    "macro_f1"
                ],

            "balanced_accuracy":
                final_metrics[
                    "balanced_accuracy"
                ],

            "macro_auc":
                final_metrics[
                    "macro_auc"
                ],

            "g2_f1":
                final_metrics[
                    "g2_f1"
                ],

            "g3_f1":
                final_metrics[
                    "g3_f1"
                ],

            "g4_f1":
                final_metrics[
                    "g4_f1"
                ],

            "phase":
                "phase2_development_cv",

            "original_test_used":
                False,

            "ground_truth_segmentation_used":
                False,
        },

        model_file
    )


    # Save preprocessor

    joblib.dump(
        clinical_preprocessor,

        MODEL_DIR
        /
        f"fold_{fold}_clinical_preprocessor.pkl"
    )


    # =========================================================================
    # OOF PREDICTIONS
    # =========================================================================

    for index in range(
        len(
            final_true
        )
    ):

        all_oof_rows.append(
            {

                "fold":
                    fold,

                "subject_id":
                    final_subject_ids[
                        index
                    ],

                "true_label":
                    int(
                        final_true[
                            index
                        ]
                    ),

                "true_grade":
                    int(
                        final_true[
                            index
                        ]
                        +
                        2
                    ),

                "predicted_label":
                    int(
                        final_predictions[
                            index
                        ]
                    ),

                "predicted_grade":
                    int(
                        final_predictions[
                            index
                        ]
                        +
                        2
                    ),

                "p_g2":
                    float(
                        final_probabilities[
                            index,
                            0
                        ]
                    ),

                "p_g3":
                    float(
                        final_probabilities[
                            index,
                            1
                        ]
                    ),

                "p_g4":
                    float(
                        final_probabilities[
                            index,
                            2
                        ]
                    ),
            }
        )


    fold_results.append(
        {

            "fold":
                fold,

            "best_epoch":
                best_epoch,

            "accuracy":
                final_metrics[
                    "accuracy"
                ],

            "balanced_accuracy":
                final_metrics[
                    "balanced_accuracy"
                ],

            "macro_f1":
                final_metrics[
                    "macro_f1"
                ],

            "weighted_f1":
                final_metrics[
                    "weighted_f1"
                ],

            "macro_auc":
                final_metrics[
                    "macro_auc"
                ],

            "g2_f1":
                final_metrics[
                    "g2_f1"
                ],

            "g3_f1":
                final_metrics[
                    "g3_f1"
                ],

            "g4_f1":
                final_metrics[
                    "g4_f1"
                ],
        }
    )


    # -------------------------------------------------------------------------
    # GPU cleanup between folds
    # -------------------------------------------------------------------------

    del model

    torch.cuda.empty_cache()


# =============================================================================
# SAVE FOLD RESULTS
# =============================================================================

fold_results_df = pd.DataFrame(
    fold_results
)


fold_results_df.to_csv(
    RESULT_DIR
    /
    "phase2_grade_5fold_results.csv",
    index=False
)


# =============================================================================
# OOF RESULTS
# =============================================================================

oof_df = pd.DataFrame(
    all_oof_rows
)


oof_df.to_csv(
    RESULT_DIR
    /
    "phase2_grade_oof_predictions.csv",
    index=False
)


oof_true = (
    oof_df[
        "true_label"
    ]
    .to_numpy()
)


oof_probabilities = (
    oof_df[
        [
            "p_g2",
            "p_g3",
            "p_g4",
        ]
    ]
    .to_numpy()
)


oof_metrics = calculate_metrics(
    oof_true,
    oof_probabilities
)


# =============================================================================
# AGGREGATE CV SUMMARY
# =============================================================================

metric_columns = [
    "accuracy",
    "balanced_accuracy",
    "macro_f1",
    "weighted_f1",
    "macro_auc",
    "g2_f1",
    "g3_f1",
    "g4_f1",
]


summary_rows = []


for metric in metric_columns:

    values = (
        fold_results_df[
            metric
        ]
        .to_numpy(
            dtype=float
        )
    )


    summary_rows.append(
        {

            "metric":
                metric,

            "mean":
                np.nanmean(
                    values
                ),

            "std":
                np.nanstd(
                    values,
                    ddof=1
                ),

            "minimum":
                np.nanmin(
                    values
                ),

            "maximum":
                np.nanmax(
                    values
                ),
        }
    )


summary_df = pd.DataFrame(
    summary_rows
)


summary_df.to_csv(
    RESULT_DIR
    /
    "phase2_grade_5fold_summary.csv",
    index=False
)


# =============================================================================
# FINAL OUTPUT
# =============================================================================

print()

print()
print("=" * 90)

print(
    "PHASE-2 HIERARCHICAL MULTIMODAL GRADE — 5-FOLD COMPLETE"
)

print("=" * 90)


print()

print(
    fold_results_df.to_string(
        index=False
    )
)


print()

print("=" * 90)

print(
    "MEAN ± SD ACROSS FOLDS"
)

print("=" * 90)


for metric in metric_columns:

    values = (
        fold_results_df[
            metric
        ]
        .to_numpy(
            dtype=float
        )
    )


    print(
        f"{metric:20s}: "
        f"{np.nanmean(values):.4f} "
        f"± "
        f"{np.nanstd(values, ddof=1):.4f}"
    )


print()

print("=" * 90)

print(
    "AGGREGATED OUT-OF-FOLD PERFORMANCE"
)

print("=" * 90)


print(
    f"Accuracy:          "
    f"{oof_metrics['accuracy']:.4f}"
)


print(
    f"Balanced Accuracy: "
    f"{oof_metrics['balanced_accuracy']:.4f}"
)


print(
    f"Macro-F1:          "
    f"{oof_metrics['macro_f1']:.4f}"
)


print(
    f"Weighted F1:       "
    f"{oof_metrics['weighted_f1']:.4f}"
)


print(
    f"Macro-AUC:         "
    f"{oof_metrics['macro_auc']:.4f}"
)


print()

print(
    f"G2 F1: "
    f"{oof_metrics['g2_f1']:.4f}"
)


print(
    f"G3 F1: "
    f"{oof_metrics['g3_f1']:.4f}"
)


print(
    f"G4 F1: "
    f"{oof_metrics['g4_f1']:.4f}"
)


print()

print(
    "OOF confusion matrix:"
)

print(
    oof_metrics[
        "confusion_matrix"
    ]
)


print()

print("=" * 90)

print(
    "PHASE-2 SAFETY STATUS"
)

print("=" * 90)


print(
    "Development subjects:",
    420
)


print(
    "Original held-out test used:",
    "NO"
)


print(
    "Ground-truth segmentation input:",
    "NO"
)


print(
    "ROI source:",
    "locked predicted SwinUNETR tumor ROI"
)


print()

print(
    "DO NOT evaluate on the original test set yet."
)

print(
    "First compare 5-fold development performance "
    "against our existing grade models."
)


print()

print(
    "Saved results:"
)

print(
    RESULT_DIR
)
