from pathlib import Path
import random

import joblib
import numpy as np
import pandas as pd

import torch
import torch.nn as nn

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

MASTER_FILE = (
    PROJECT_ROOT
    / "clinical"
    / "UCSF_PDGM_Clean_495_Patient_Master.xlsx"
)

MASTER_SHEET = "Patient_Master_495"

TRAIN_MRI_FEATURE_FILE = (
    PROJECT_ROOT
    / "results"
    / "mri_survival_train_swin_roi_features.npz"
)

VAL_MRI_FEATURE_FILE = (
    PROJECT_ROOT
    / "results"
    / "mri_survival_validation_swin_roi_features.npz"
)

SIMPLE_SURVIVAL_BUNDLE_FILE = (
    PROJECT_ROOT
    / "models"
    / "mri_clinical_survival_simple_fusion_best.pkl"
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
# OUTPUTS
# =============================================================================

BEST_MODEL_FILE = (
    MODEL_DIR
    / "mri_clinical_survival_learned_embedding_best.pth"
)

HISTORY_FILE = (
    RESULT_DIR
    / "mri_clinical_survival_learned_embedding_history.csv"
)

VALIDATION_SUMMARY_FILE = (
    RESULT_DIR
    / "mri_clinical_survival_learned_embedding_validation_summary.csv"
)

VALIDATION_PREDICTIONS_FILE = (
    RESULT_DIR
    / "mri_clinical_survival_learned_embedding_validation_predictions.csv"
)


# =============================================================================
# HYPERPARAMETERS
# =============================================================================

SEED = 42

MAX_EPOCHS = 400

EARLY_STOPPING_PATIENCE = 50

LEARNING_RATE = 3e-4

WEIGHT_DECAY = 1e-3

MRI_EMBED_DIM = 32

CLINICAL_EMBED_DIM = 32

FUSION_HIDDEN_DIM = 32

DROPOUT_MRI = 0.25

DROPOUT_CLINICAL = 0.20

DROPOUT_FUSION = 0.25


DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


# =============================================================================
# REPRODUCIBILITY
# =============================================================================

random.seed(SEED)

np.random.seed(SEED)

torch.manual_seed(SEED)

if torch.cuda.is_available():

    torch.cuda.manual_seed_all(SEED)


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
    candidate_names,
):

    normalized_map = {

        normalize_name(column):
            column

        for column in dataframe.columns
    }


    for candidate in candidate_names:

        normalized_candidate = normalize_name(
            candidate
        )


        if normalized_candidate in normalized_map:

            return normalized_map[
                normalized_candidate
            ]


    raise RuntimeError(
        f"Could not find required column.\n"
        f"Tried: {candidate_names}\n"
        f"Available:\n{list(dataframe.columns)}"
    )


# =============================================================================
# BRESLOW COX NEGATIVE PARTIAL LOG-LIKELIHOOD
#
# log_risk:
#   Higher value = greater hazard / shorter expected survival.
#
# Full-batch training is deliberately used because every event requires its
# complete risk set.
# =============================================================================

def cox_breslow_loss(
    log_risk,
    duration,
    event,
):

    log_risk = log_risk.reshape(-1)

    duration = duration.reshape(-1)

    event = event.reshape(-1)


    event_mask_all = (
        event
        >
        0.5
    )


    event_times = torch.unique(
        duration[
            event_mask_all
        ]
    )


    log_likelihood = torch.zeros(
        (),
        dtype=log_risk.dtype,
        device=log_risk.device
    )


    total_events = torch.clamp(
        event.sum(),
        min=1.0
    )


    for event_time in event_times:

        event_at_time = (

            (duration == event_time)

            &

            event_mask_all
        )


        number_events = event_at_time.sum()


        risk_set = (
            duration
            >=
            event_time
        )


        event_risk_sum = log_risk[
            event_at_time
        ].sum()


        risk_logsumexp = torch.logsumexp(

            log_risk[
                risk_set
            ],

            dim=0
        )


        log_likelihood = (

            log_likelihood

            +

            event_risk_sum

            -

            number_events
            *
            risk_logsumexp
        )


    return (
        -log_likelihood
        /
        total_events
    )


# =============================================================================
# HEADER
# =============================================================================

print("=" * 80)

print(
    "NOTEBOOK 37 — LEARNED MRI + CLINICAL EMBEDDINGS FOR SURVIVAL"
)

print("=" * 80)


print()

print(
    "Goal:"
)

print(
    "Learn modality-specific MRI and clinical survival representations"
)

print(
    "before neural Cox risk prediction."
)


print()

print(
    "NO reliability gate."
)

print(
    "NO cross-modal interaction."
)

print(
    "NO test evaluation."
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
    .str.strip()
)


# Keep only survival identifiers/targets to avoid any possible
# clinical-column collision during the merge.
survival_df = survival_df[
    [
        "subject_id",
        "os",
        "event",
        "split",
    ]
].copy()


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

print("=" * 80)

print(
    "FROZEN SURVIVAL SPLITS"
)

print("=" * 80)


print(
    f"Train:      {len(train_df)}"
)

print(
    f"Validation: {len(val_df)}"
)

print(
    f"Test:       {len(test_df)}"
)


for name, dataframe in [
    (
        "Train",
        train_df
    ),
    (
        "Validation",
        val_df
    ),
    (
        "Test",
        test_df
    ),
]:

    events = int(
        dataframe[
            "event"
        ].sum()
    )

    censored = (
        len(dataframe)
        -
        events
    )

    print(
        f"{name:10s}: "
        f"{events} events / "
        f"{censored} censored"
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
# LOAD SIMPLE-SURVIVAL BUNDLE
#
# We reuse ONLY train-fitted preprocessing.
#
# We do NOT reuse its Cox model.
# =============================================================================

print()

print("=" * 80)

print(
    "LOADING LOCKED SURVIVAL PREPROCESSING"
)

print("=" * 80)


bundle = joblib.load(
    SIMPLE_SURVIVAL_BUNDLE_FILE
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


NUMERIC_FEATURES = bundle[
    "clinical_numeric_features"
]


CATEGORICAL_FEATURES = bundle[
    "clinical_categorical_features"
]


print(
    "MRI scaler: reused"
)

print(
    "MRI PCA: reused"
)

print(
    "Clinical preprocessor: reused"
)

print(
    "Fusion scaler: reused"
)


print()

print(
    "Simple-fusion Cox model reused: NO"
)


# =============================================================================
# LOAD MASTER CLINICAL DATA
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


grade_column = find_column(
    master_df,
    [
        "grade",
        "tumor_grade",
        "tumour_grade",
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
        grade_column,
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
    "grade",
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


clinical_df[
    "grade"
] = pd.to_numeric(
    clinical_df[
        "grade"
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

        if pd.notna(value)

        else np.nan
    )


# =============================================================================
# MERGE
# =============================================================================

train_df = train_df.merge(

    clinical_df,

    on="subject_id",

    how="left",

    validate="one_to_one",
)


val_df = val_df.merge(

    clinical_df,

    on="subject_id",

    how="left",

    validate="one_to_one",
)


if len(train_df) != 345:

    raise RuntimeError(
        "Unexpected train row count."
    )


if len(val_df) != 74:

    raise RuntimeError(
        "Unexpected validation row count."
    )


print()

print(
    "Clinical survival predictors:"
)

print(
    NUMERIC_FEATURES
    +
    CATEGORICAL_FEATURES
)


print()

print(
    "Grade allowed as survival predictor: YES"
)

print(
    "OS/event used as predictors: NO"
)


# =============================================================================
# LOAD MRI FEATURE CACHES
# =============================================================================

print()

print("=" * 80)

print(
    "LOADING SURVIVAL MRI FEATURES"
)

print("=" * 80)


train_cache = np.load(

    TRAIN_MRI_FEATURE_FILE,

    allow_pickle=True
)


val_cache = np.load(

    VAL_MRI_FEATURE_FILE,

    allow_pickle=True
)


X_mri_train_raw = train_cache[
    "features"
]


X_mri_val_raw = val_cache[
    "features"
]


train_subjects_cache = (
    train_cache[
        "subject_id"
    ]
    .astype(str)
)


val_subjects_cache = (
    val_cache[
        "subject_id"
    ]
    .astype(str)
)


train_os_cache = (
    train_cache[
        "os"
    ]
    .astype(
        np.float64
    )
)


val_os_cache = (
    val_cache[
        "os"
    ]
    .astype(
        np.float64
    )
)


train_event_cache = (
    train_cache[
        "event"
    ]
    .astype(
        np.int64
    )
)


val_event_cache = (
    val_cache[
        "event"
    ]
    .astype(
        np.int64
    )
)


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


train_os = (
    train_df[
        "os"
    ]
    .to_numpy(
        dtype=np.float64
    )
)


val_os = (
    val_df[
        "os"
    ]
    .to_numpy(
        dtype=np.float64
    )
)


train_event = (
    train_df[
        "event"
    ]
    .to_numpy(
        dtype=np.int64
    )
)


val_event = (
    val_df[
        "event"
    ]
    .to_numpy(
        dtype=np.int64
    )
)


if not np.array_equal(
    train_subjects_cache,
    expected_train_subjects
):

    raise RuntimeError(
        "Train MRI subject mismatch."
    )


if not np.array_equal(
    val_subjects_cache,
    expected_val_subjects
):

    raise RuntimeError(
        "Validation MRI subject mismatch."
    )


if not np.allclose(
    train_os_cache,
    train_os
):

    raise RuntimeError(
        "Train OS mismatch."
    )


if not np.allclose(
    val_os_cache,
    val_os
):

    raise RuntimeError(
        "Validation OS mismatch."
    )


if not np.array_equal(
    train_event_cache,
    train_event
):

    raise RuntimeError(
        "Train event mismatch."
    )


if not np.array_equal(
    val_event_cache,
    val_event
):

    raise RuntimeError(
        "Validation event mismatch."
    )


print(
    "MRI feature/outcome verification: PASSED"
)


print()

print(
    "Raw train MRI shape:",
    X_mri_train_raw.shape
)


print(
    "Raw validation MRI shape:",
    X_mri_val_raw.shape
)


# =============================================================================
# MRI PREPROCESSING
# =============================================================================

X_mri_train_pca = mri_pca.transform(

    mri_scaler.transform(
        X_mri_train_raw
    )
)


X_mri_val_pca = mri_pca.transform(

    mri_scaler.transform(
        X_mri_val_raw
    )
)


# =============================================================================
# CLINICAL PREPROCESSING
# =============================================================================

X_clinical_train = (
    clinical_preprocessor.transform(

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


# =============================================================================
# SAME TRAIN-FITTED FUSION SCALING AS NOTEBOOK 33
# =============================================================================

X_train_combined = np.concatenate(

    [
        X_mri_train_pca,
        X_clinical_train,
    ],

    axis=1
)


X_val_combined = np.concatenate(

    [
        X_mri_val_pca,
        X_clinical_val,
    ],

    axis=1
)


X_train_combined = fusion_scaler.transform(
    X_train_combined
)


X_val_combined = fusion_scaler.transform(
    X_val_combined
)


MRI_INPUT_DIM = X_mri_train_pca.shape[
    1
]


CLINICAL_INPUT_DIM = X_clinical_train.shape[
    1
]


X_mri_train = X_train_combined[
    :,
    :MRI_INPUT_DIM
].astype(
    np.float32
)


X_clinical_train = X_train_combined[
    :,
    MRI_INPUT_DIM:
].astype(
    np.float32
)


X_mri_val = X_val_combined[
    :,
    :MRI_INPUT_DIM
].astype(
    np.float32
)


X_clinical_val = X_val_combined[
    :,
    MRI_INPUT_DIM:
].astype(
    np.float32
)


print()

print("=" * 80)

print(
    "FINAL SURVIVAL MODEL INPUTS"
)

print("=" * 80)


print(
    "MRI dimension:",
    MRI_INPUT_DIM
)


print(
    "Clinical dimension:",
    CLINICAL_INPUT_DIM
)


print(
    "Train MRI:",
    X_mri_train.shape
)


print(
    "Train Clinical:",
    X_clinical_train.shape
)


print(
    "Validation MRI:",
    X_mri_val.shape
)


print(
    "Validation Clinical:",
    X_clinical_val.shape
)


# =============================================================================
# TORCH TENSORS
# =============================================================================

X_mri_train_t = torch.tensor(

    X_mri_train,

    dtype=torch.float32,

    device=DEVICE
)


X_clinical_train_t = torch.tensor(

    X_clinical_train,

    dtype=torch.float32,

    device=DEVICE
)


train_os_t = torch.tensor(

    train_os,

    dtype=torch.float32,

    device=DEVICE
)


train_event_t = torch.tensor(

    train_event,

    dtype=torch.float32,

    device=DEVICE
)


X_mri_val_t = torch.tensor(

    X_mri_val,

    dtype=torch.float32,

    device=DEVICE
)


X_clinical_val_t = torch.tensor(

    X_clinical_val,

    dtype=torch.float32,

    device=DEVICE
)


# =============================================================================
# MODEL
# =============================================================================

class LearnedEmbeddingSurvivalNet(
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
                64
            ),

            nn.LayerNorm(
                64
            ),

            nn.GELU(),

            nn.Dropout(
                DROPOUT_MRI
            ),

            nn.Linear(
                64,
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


        self.risk_head = nn.Sequential(

            nn.Linear(
                MRI_EMBED_DIM
                +
                CLINICAL_EMBED_DIM,
                FUSION_HIDDEN_DIM
            ),

            nn.LayerNorm(
                FUSION_HIDDEN_DIM
            ),

            nn.GELU(),

            nn.Dropout(
                DROPOUT_FUSION
            ),

            nn.Linear(
                FUSION_HIDDEN_DIM,
                1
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


        fused = torch.cat(

            [
                mri_embedding,
                clinical_embedding,
            ],

            dim=1
        )


        log_risk = self.risk_head(
            fused
        ).reshape(-1)


        return (
            log_risk,
            mri_embedding,
            clinical_embedding,
        )


model = LearnedEmbeddingSurvivalNet(

    MRI_INPUT_DIM,

    CLINICAL_INPUT_DIM
).to(
    DEVICE
)


# =============================================================================
# MODEL SUMMARY
# =============================================================================

total_parameters = sum(

    parameter.numel()

    for parameter in model.parameters()
)


trainable_parameters = sum(

    parameter.numel()

    for parameter in model.parameters()

    if parameter.requires_grad
)


print()

print("=" * 80)

print(
    "LEARNED SURVIVAL EMBEDDING MODEL"
)

print("=" * 80)


print(
    f"Total parameters: "
    f"{total_parameters:,}"
)


print(
    f"Trainable parameters: "
    f"{trainable_parameters:,}"
)


print()

print(
    f"MRI: "
    f"{MRI_INPUT_DIM} -> 64 -> {MRI_EMBED_DIM}"
)


print(
    f"Clinical: "
    f"{CLINICAL_INPUT_DIM} -> 64 -> {CLINICAL_EMBED_DIM}"
)


print(
    f"Fusion: "
    f"{MRI_EMBED_DIM + CLINICAL_EMBED_DIM} "
    f"-> {FUSION_HIDDEN_DIM} -> risk"
)


# =============================================================================
# OPTIMIZER
# =============================================================================

optimizer = torch.optim.AdamW(

    model.parameters(),

    lr=LEARNING_RATE,

    weight_decay=WEIGHT_DECAY
)


# =============================================================================
# C-INDEX FUNCTION
# =============================================================================

def calculate_cindex(
    duration,
    event,
    log_risk,
):

    return float(
        concordance_index(

            duration,

            -np.asarray(
                log_risk
            ),

            event
        )
    )


# =============================================================================
# TRAINING
# =============================================================================

print()

print("=" * 80)

print(
    "TRAINING NEURAL COX MODEL"
)

print("=" * 80)


history = []


best_val_cindex = -np.inf

best_train_cindex = np.nan

best_epoch = None

epochs_without_improvement = 0


for epoch in range(
    1,
    MAX_EPOCHS + 1
):

    model.train()


    optimizer.zero_grad(
        set_to_none=True
    )


    (
        train_log_risk,
        _,
        _
    ) = model(

        X_mri_train_t,

        X_clinical_train_t
    )


    loss = cox_breslow_loss(

        train_log_risk,

        train_os_t,

        train_event_t
    )


    loss.backward()


    torch.nn.utils.clip_grad_norm_(

        model.parameters(),

        max_norm=5.0
    )


    optimizer.step()


    # =========================================================================
    # EVALUATION
    # =========================================================================

    model.eval()


    with torch.no_grad():

        (
            train_risk_eval,
            _,
            _
        ) = model(

            X_mri_train_t,

            X_clinical_train_t
        )


        (
            val_risk_eval,
            _,
            _
        ) = model(

            X_mri_val_t,

            X_clinical_val_t
        )


    train_risk_np = (
        train_risk_eval
        .detach()
        .cpu()
        .numpy()
    )


    val_risk_np = (
        val_risk_eval
        .detach()
        .cpu()
        .numpy()
    )


    train_cindex = calculate_cindex(

        train_os,

        train_event,

        train_risk_np
    )


    val_cindex = calculate_cindex(

        val_os,

        val_event,

        val_risk_np
    )


    history.append(
        {

            "epoch":
                epoch,

            "train_cox_loss":
                float(
                    loss.item()
                ),

            "train_cindex":
                train_cindex,

            "validation_cindex":
                val_cindex,
        }
    )


    if (
        epoch == 1
        or
        epoch % 10 == 0
    ):

        print()

        print(
            f"Epoch {epoch:03d}/{MAX_EPOCHS}"
        )


        print(
            f"Train Cox Loss: "
            f"{loss.item():.4f}"
        )


        print(
            f"Train C-index:  "
            f"{train_cindex:.4f}"
        )


        print(
            f"Val C-index:    "
            f"{val_cindex:.4f}"
        )


    # =========================================================================
    # MODEL SELECTION
    # =========================================================================

    if (
        val_cindex
        >
        best_val_cindex
        +
        1e-8
    ):

        best_val_cindex = val_cindex

        best_train_cindex = train_cindex

        best_epoch = epoch

        epochs_without_improvement = 0


        torch.save(
            {

                "epoch":
                    epoch,

                "model_state_dict":
                    model.state_dict(),

                "optimizer_state_dict":
                    optimizer.state_dict(),

                "train_cindex":
                    train_cindex,

                "validation_cindex":
                    val_cindex,

                "train_cox_loss":
                    float(
                        loss.item()
                    ),

                "mri_input_dim":
                    MRI_INPUT_DIM,

                "clinical_input_dim":
                    CLINICAL_INPUT_DIM,

                "mri_embed_dim":
                    MRI_EMBED_DIM,

                "clinical_embed_dim":
                    CLINICAL_EMBED_DIM,

                "architecture":
                    "separate_embeddings_neural_cox",

                "reliability_gate":
                    False,

                "cross_modal_interaction":
                    False,

                "test_used":
                    False,
            },

            BEST_MODEL_FILE
        )


        print(
            f"*** NEW BEST VAL C-INDEX: "
            f"{val_cindex:.4f} "
            f"@ epoch {epoch} ***"
        )


    else:

        epochs_without_improvement += 1


    if (
        epochs_without_improvement
        >=
        EARLY_STOPPING_PATIENCE
    ):

        print()

        print(
            "Early stopping triggered."
        )

        break


# =============================================================================
# SAVE HISTORY
# =============================================================================

history_df = pd.DataFrame(
    history
)


history_df.to_csv(

    HISTORY_FILE,

    index=False
)


# =============================================================================
# LOAD BEST MODEL
# =============================================================================

checkpoint = torch.load(

    BEST_MODEL_FILE,

    map_location=DEVICE,

    weights_only=False
)


model.load_state_dict(
    checkpoint[
        "model_state_dict"
    ]
)


model.eval()


with torch.no_grad():

    (
        train_log_risk,
        _,
        _
    ) = model(

        X_mri_train_t,

        X_clinical_train_t
    )


    (
        val_log_risk,
        val_mri_embedding,
        val_clinical_embedding
    ) = model(

        X_mri_val_t,

        X_clinical_val_t
    )


train_log_risk = (
    train_log_risk
    .cpu()
    .numpy()
)


val_log_risk = (
    val_log_risk
    .cpu()
    .numpy()
)


final_train_cindex = calculate_cindex(

    train_os,

    train_event,

    train_log_risk
)


final_val_cindex = calculate_cindex(

    val_os,

    val_event,

    val_log_risk
)


# =============================================================================
# FINAL RESULTS
# =============================================================================

print()

print("=" * 80)

print(
    "BEST LEARNED-EMBEDDING SURVIVAL MODEL"
)

print("=" * 80)


print(
    f"Best epoch: "
    f"{checkpoint['epoch']}"
)


print()

print(
    f"Train C-index:      "
    f"{final_train_cindex:.4f}"
)


print(
    f"Validation C-index: "
    f"{final_val_cindex:.4f}"
)


print(
    f"Train → Val gap:    "
    f"{final_train_cindex - final_val_cindex:+.4f}"
)


# =============================================================================
# VALIDATION PREDICTIONS
# =============================================================================

prediction_df = pd.DataFrame(
    {

        "subject_id":
            expected_val_subjects,

        "os":
            val_os,

        "event":
            val_event,

        "log_risk_score":
            val_log_risk,

        "risk_rank":
            pd.Series(
                val_log_risk
            ).rank(
                ascending=False,
                method="average"
            ).to_numpy(),
    }
)


prediction_df.to_csv(

    VALIDATION_PREDICTIONS_FILE,

    index=False
)


# =============================================================================
# SUMMARY
# =============================================================================

summary_df = pd.DataFrame(
    [
        {

            "model":
                "Learned_MRI_Clinical_Neural_Cox",

            "best_epoch":
                checkpoint[
                    "epoch"
                ],

            "train_n":
                len(
                    train_df
                ),

            "validation_n":
                len(
                    val_df
                ),

            "train_events":
                int(
                    train_event.sum()
                ),

            "validation_events":
                int(
                    val_event.sum()
                ),

            "mri_input_dim":
                MRI_INPUT_DIM,

            "clinical_input_dim":
                CLINICAL_INPUT_DIM,

            "mri_embedding_dim":
                MRI_EMBED_DIM,

            "clinical_embedding_dim":
                CLINICAL_EMBED_DIM,

            "train_cindex":
                final_train_cindex,

            "validation_cindex":
                final_val_cindex,

            "reliability_gate":
                False,

            "cross_modal_interaction":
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
# BASELINE COMPARISON
# =============================================================================

print()

print("=" * 80)

print(
    "SURVIVAL VALIDATION COMPARISON"
)

print("=" * 80)


print(
    "MRI-only:"
)

print(
    "C-index = 0.6919"
)


print()

print(
    "Clinical-only:"
)

print(
    "C-index ≈ 0.7477"
)


print()

print(
    "Simple MRI + Clinical Cox:"
)

print(
    "C-index = 0.7649"
)


print()

print(
    "Learned MRI + Clinical embeddings:"
)

print(
    f"C-index = "
    f"{final_val_cindex:.4f}"
)


print()

print(
    "HELD-OUT SURVIVAL TEST SET HAS NOT BEEN USED."
)


print()

print("=" * 80)

print(
    "NOTEBOOK 37 COMPLETE"
)

print("=" * 80)


print()

print(
    "Saved:"
)

print(
    BEST_MODEL_FILE
)

print(
    HISTORY_FILE
)

print(
    VALIDATION_SUMMARY_FILE
)

print(
    VALIDATION_PREDICTIONS_FILE
)
