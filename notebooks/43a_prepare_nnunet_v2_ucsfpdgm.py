from pathlib import Path
import json
import os

import pandas as pd


# =============================================================================
# NOTEBOOK 43A
# PREPARE UCSF-PDGM FOR nnU-Net v2
# =============================================================================


ROOT = (
    Path.home()
    / "Desktop"
    / "Project_Brain_Tumor"
)

PREPROCESSED_SOURCE = (
    ROOT
    / "preprocessed"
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

TEST_SPLIT_FILE = (
    ROOT
    / "splits"
    / "test_FROZEN.csv"
)

NNUNET_BASE = (
    ROOT
    / "nnunet"
)

NNUNET_RAW = (
    NNUNET_BASE
    / "nnUNet_raw"
)

NNUNET_PREPROCESSED = (
    NNUNET_BASE
    / "nnUNet_preprocessed"
)

NNUNET_RESULTS = (
    NNUNET_BASE
    / "nnUNet_results"
)

DATASET_ID = 501
DATASET_NAME = "UCSFPDGM"

DATASET_FOLDER_NAME = (
    f"Dataset{DATASET_ID:03d}_{DATASET_NAME}"
)

DATASET_DIR = (
    NNUNET_RAW
    / DATASET_FOLDER_NAME
)

IMAGES_TR = (
    DATASET_DIR
    / "imagesTr"
)

LABELS_TR = (
    DATASET_DIR
    / "labelsTr"
)

IMAGES_TS = (
    DATASET_DIR
    / "imagesTs"
)

SPLIT_TEMPLATE_DIR = (
    NNUNET_BASE
    / "split_templates"
)

SPLIT_TEMPLATE_FILE = (
    SPLIT_TEMPLATE_DIR
    / f"{DATASET_FOLDER_NAME}_splits_final.json"
)

MANIFEST_DIR = (
    NNUNET_BASE
    / "manifests"
)

DEV_MANIFEST_FILE = (
    MANIFEST_DIR
    / f"{DATASET_FOLDER_NAME}_development_manifest.csv"
)

TEST_MANIFEST_FILE = (
    MANIFEST_DIR
    / f"{DATASET_FOLDER_NAME}_test_manifest.csv"
)

ENV_FILE = (
    NNUNET_BASE
    / "activate_nnunet_paths.sh"
)


EXPECTED_TRAIN = 346
EXPECTED_VALIDATION = 74
EXPECTED_TEST = 75
EXPECTED_DEVELOPMENT = 420
EXPECTED_TOTAL = 495


CHANNELS = [
    (
        "0000",
        "T1",
        "T1.nii.gz",
    ),
    (
        "0001",
        "T1C",
        "T1C.nii.gz",
    ),
    (
        "0002",
        "T2",
        "T2.nii.gz",
    ),
    (
        "0003",
        "FLAIR",
        "FLAIR.nii.gz",
    ),
]

SEGMENTATION_FILE = "SEG.nii.gz"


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
    candidates,
):
    mapping = {
        normalize_name(column):
            column
        for column
        in dataframe.columns
    }

    for candidate in candidates:
        key = normalize_name(
            candidate
        )

        if key in mapping:
            return mapping[key]

    raise RuntimeError(
        f"Could not find subject ID column in "
        f"{list(dataframe.columns)}"
    )


def load_subjects(
    csv_file,
):
    if not csv_file.exists():
        raise FileNotFoundError(
            f"Missing split file:\n{csv_file}"
        )

    dataframe = pd.read_csv(
        csv_file
    )

    subject_column = find_column(
        dataframe,
        [
            "subject_id",
            "subject",
            "patient_id",
            "patient",
        ],
    )

    subjects = (
        dataframe[
            subject_column
        ]
        .astype(str)
        .str.strip()
        .tolist()
    )

    if len(subjects) != len(
        set(subjects)
    ):
        raise RuntimeError(
            f"Duplicate subject IDs inside "
            f"{csv_file}"
        )

    return subjects


def ensure_symlink(
    source,
    destination,
):
    source = source.resolve()

    if not source.exists():
        raise FileNotFoundError(
            f"Missing source file:\n{source}"
        )

    if destination.exists() or destination.is_symlink():
        if destination.is_symlink():
            existing_target = (
                destination
                .resolve()
            )

            if existing_target == source:
                return "already_correct"

        raise RuntimeError(
            f"Destination already exists and is "
            f"not the expected symlink:\n"
            f"{destination}"
        )

    os.symlink(
        source,
        destination,
    )

    return "created"


def source_patient_dir(
    subject_id,
):
    return (
        PREPROCESSED_SOURCE
        / subject_id
    )


print("=" * 94)
print(
    "NOTEBOOK 43A — PREPARE UCSF-PDGM FOR nnU-Net v2"
)
print("=" * 94)

print()
print(
    "Project root:",
    ROOT
)

print(
    "Source MRI directory:",
    PREPROCESSED_SOURCE
)

print(
    "nnU-Net dataset:",
    DATASET_FOLDER_NAME
)

print()
print(
    "Frozen test labels exposed to nnU-Net training: NO"
)

print(
    "Development subjects used for nnU-Net training pool: "
    "TRAIN + VALIDATION only"
)


train_subjects = load_subjects(
    TRAIN_SPLIT_FILE
)

validation_subjects = load_subjects(
    VAL_SPLIT_FILE
)

test_subjects = load_subjects(
    TEST_SPLIT_FILE
)

if len(train_subjects) != EXPECTED_TRAIN:
    raise RuntimeError(
        f"Expected {EXPECTED_TRAIN} train subjects, "
        f"found {len(train_subjects)}"
    )

if len(validation_subjects) != EXPECTED_VALIDATION:
    raise RuntimeError(
        f"Expected {EXPECTED_VALIDATION} validation "
        f"subjects, found {len(validation_subjects)}"
    )

if len(test_subjects) != EXPECTED_TEST:
    raise RuntimeError(
        f"Expected {EXPECTED_TEST} test subjects, "
        f"found {len(test_subjects)}"
    )

train_set = set(
    train_subjects
)

validation_set = set(
    validation_subjects
)

test_set = set(
    test_subjects
)

if train_set & validation_set:
    raise RuntimeError(
        "Train/validation overlap detected."
    )

if train_set & test_set:
    raise RuntimeError(
        "Train/test overlap detected."
    )

if validation_set & test_set:
    raise RuntimeError(
        "Validation/test overlap detected."
    )

development_subjects = (
    train_subjects
    +
    validation_subjects
)

if len(development_subjects) != EXPECTED_DEVELOPMENT:
    raise RuntimeError(
        f"Expected {EXPECTED_DEVELOPMENT} development "
        f"subjects, found {len(development_subjects)}"
    )

if len(
    set(
        development_subjects
        +
        test_subjects
    )
) != EXPECTED_TOTAL:
    raise RuntimeError(
        "Frozen splits do not cover exactly "
        f"{EXPECTED_TOTAL} unique subjects."
    )

print()
print("=" * 94)
print("FROZEN SPLIT SAFETY")
print("=" * 94)

print(
    "Train:",
    len(train_subjects)
)

print(
    "Validation:",
    len(validation_subjects)
)

print(
    "Development total:",
    len(development_subjects)
)

print(
    "Frozen test:",
    len(test_subjects)
)

print(
    "Split overlap check: PASSED"
)


print()
print("=" * 94)
print("SOURCE FILE VERIFICATION")
print("=" * 94)

missing_rows = []

for subject_id in (
    development_subjects
    +
    test_subjects
):
    patient_dir = source_patient_dir(
        subject_id
    )

    for (
        _channel_id,
        channel_name,
        filename,
    ) in CHANNELS:
        file_path = (
            patient_dir
            / filename
        )

        if not file_path.exists():
            missing_rows.append(
                {
                    "subject_id":
                        subject_id,
                    "item":
                        channel_name,
                    "path":
                        str(file_path),
                }
            )

    seg_path = (
        patient_dir
        / SEGMENTATION_FILE
    )

    if not seg_path.exists():
        missing_rows.append(
            {
                "subject_id":
                    subject_id,
                "item":
                    "SEG",
                "path":
                    str(seg_path),
            }
        )

if missing_rows:
    missing_df = pd.DataFrame(
        missing_rows
    )

    print(
        missing_df.to_string(
            index=False
        )
    )

    raise RuntimeError(
        f"Found {len(missing_rows)} missing "
        "source files. Nothing was prepared."
    )

print(
    "All 495 × 5 expected source files exist: PASSED"
)


for directory in [
    NNUNET_RAW,
    NNUNET_PREPROCESSED,
    NNUNET_RESULTS,
    DATASET_DIR,
    IMAGES_TR,
    LABELS_TR,
    IMAGES_TS,
    SPLIT_TEMPLATE_DIR,
    MANIFEST_DIR,
]:
    directory.mkdir(
        parents=True,
        exist_ok=True,
    )


print()
print("=" * 94)
print("CREATING DEVELOPMENT LINKS")
print("=" * 94)

development_manifest = []

created_count = 0
already_count = 0

for subject_id in development_subjects:
    patient_dir = source_patient_dir(
        subject_id
    )

    original_split = (
        "train"
        if subject_id in train_set
        else
        "validation"
    )

    for (
        channel_id,
        _channel_name,
        filename,
    ) in CHANNELS:
        source = (
            patient_dir
            / filename
        )

        destination = (
            IMAGES_TR
            /
            f"{subject_id}_{channel_id}.nii.gz"
        )

        status = ensure_symlink(
            source,
            destination,
        )

        if status == "created":
            created_count += 1
        else:
            already_count += 1

    seg_source = (
        patient_dir
        / SEGMENTATION_FILE
    )

    seg_destination = (
        LABELS_TR
        /
        f"{subject_id}.nii.gz"
    )

    status = ensure_symlink(
        seg_source,
        seg_destination,
    )

    if status == "created":
        created_count += 1
    else:
        already_count += 1

    development_manifest.append(
        {
            "subject_id":
                subject_id,

            "original_split":
                original_split,

            "nnunet_role":
                "training_pool",

            "has_label_in_nnunet_raw":
                True,
        }
    )

print(
    "Development symlinks created:",
    created_count
)

print(
    "Development symlinks already correct:",
    already_count
)


print()
print("=" * 94)
print("CREATING FROZEN TEST IMAGE LINKS")
print("=" * 94)

test_manifest = []

test_created = 0
test_already = 0

for subject_id in test_subjects:
    patient_dir = source_patient_dir(
        subject_id
    )

    for (
        channel_id,
        _channel_name,
        filename,
    ) in CHANNELS:
        source = (
            patient_dir
            / filename
        )

        destination = (
            IMAGES_TS
            /
            f"{subject_id}_{channel_id}.nii.gz"
        )

        status = ensure_symlink(
            source,
            destination,
        )

        if status == "created":
            test_created += 1
        else:
            test_already += 1

    test_manifest.append(
        {
            "subject_id":
                subject_id,

            "original_split":
                "test",

            "nnunet_role":
                "imagesTs_only",

            "has_label_in_nnunet_raw":
                False,
        }
    )

print(
    "Test image symlinks created:",
    test_created
)

print(
    "Test image symlinks already correct:",
    test_already
)

print(
    "Test segmentation symlinks created:",
    0
)


dataset_json = {
    "channel_names": {
        "0": "T1",
        "1": "T1C",
        "2": "T2",
        "3": "FLAIR",
    },

    "labels": {
        "background": 0,
        "whole_tumor": [
            1,
            2,
            4,
        ],
        "tumor_core": [
            1,
            4,
        ],
        "enhancing_tumor": 4,
    },

    "regions_class_order": [
        2,
        1,
        4,
    ],

    "numTraining":
        EXPECTED_DEVELOPMENT,

    "file_ending":
        ".nii.gz",

    "name":
        DATASET_NAME,

    "description":
        (
            "UCSF-PDGM four-channel MRI brain tumor "
            "segmentation. Development-only training pool. "
            "Frozen held-out test images are in imagesTs and "
            "test labels are intentionally excluded from nnUNet_raw."
        ),
}

with open(
    DATASET_DIR
    / "dataset.json",
    "w",
) as handle:
    json.dump(
        dataset_json,
        handle,
        indent=2,
        sort_keys=False,
    )


split_template = [
    {
        "train":
            train_subjects,

        "val":
            validation_subjects,
    }
]

with open(
    SPLIT_TEMPLATE_FILE,
    "w",
) as handle:
    json.dump(
        split_template,
        handle,
        indent=2,
        sort_keys=False,
    )


pd.DataFrame(
    development_manifest
).to_csv(
    DEV_MANIFEST_FILE,
    index=False,
)

pd.DataFrame(
    test_manifest
).to_csv(
    TEST_MANIFEST_FILE,
    index=False,
)


env_lines = [
    "#!/usr/bin/env bash",
    f'export nnUNet_raw="{NNUNET_RAW}"',
    f'export nnUNet_preprocessed="{NNUNET_PREPROCESSED}"',
    f'export nnUNet_results="{NNUNET_RESULTS}"',
    "",
    'echo "nnUNet_raw=$nnUNet_raw"',
    'echo "nnUNet_preprocessed=$nnUNet_preprocessed"',
    'echo "nnUNet_results=$nnUNet_results"',
    "",
]

ENV_FILE.write_text(
    "\n".join(
        env_lines
    )
)

ENV_FILE.chmod(
    0o755
)


expected_images_tr = (
    EXPECTED_DEVELOPMENT
    *
    len(CHANNELS)
)

expected_labels_tr = (
    EXPECTED_DEVELOPMENT
)

expected_images_ts = (
    EXPECTED_TEST
    *
    len(CHANNELS)
)

actual_images_tr = len(
    list(
        IMAGES_TR.glob(
            "*.nii.gz"
        )
    )
)

actual_labels_tr = len(
    list(
        LABELS_TR.glob(
            "*.nii.gz"
        )
    )
)

actual_images_ts = len(
    list(
        IMAGES_TS.glob(
            "*.nii.gz"
        )
    )
)

if actual_images_tr != expected_images_tr:
    raise RuntimeError(
        f"imagesTr count mismatch: "
        f"{actual_images_tr} vs "
        f"{expected_images_tr}"
    )

if actual_labels_tr != expected_labels_tr:
    raise RuntimeError(
        f"labelsTr count mismatch: "
        f"{actual_labels_tr} vs "
        f"{expected_labels_tr}"
    )

if actual_images_ts != expected_images_ts:
    raise RuntimeError(
        f"imagesTs count mismatch: "
        f"{actual_images_ts} vs "
        f"{expected_images_ts}"
    )


print()
print("=" * 94)
print("NOTEBOOK 43A COMPLETE")
print("=" * 94)

print()
print(
    "Dataset directory:"
)

print(
    DATASET_DIR
)

print()
print(
    "imagesTr:",
    actual_images_tr,
    "files =",
    EXPECTED_DEVELOPMENT,
    "cases ×",
    len(CHANNELS),
    "channels"
)

print(
    "labelsTr:",
    actual_labels_tr,
    "files"
)

print(
    "imagesTs:",
    actual_images_ts,
    "files =",
    EXPECTED_TEST,
    "cases ×",
    len(CHANNELS),
    "channels"
)

print(
    "Test labels inside nnUNet_raw:",
    0
)

print()
print(
    "dataset.json:"
)

print(
    DATASET_DIR
    / "dataset.json"
)

print()
print(
    "Frozen train/validation split template:"
)

print(
    SPLIT_TEMPLATE_FILE
)

print()
print(
    "Environment helper:"
)

print(
    ENV_FILE
)

print()
print(
    "NEXT STEPS:"
)

print(
    "1) Check disk space."
)

print(
    "2) Install/activate nnU-Net v2 environment."
)

print(
    "3) source "
    f"{ENV_FILE}"
)

print(
    "4) nnUNetv2_plan_and_preprocess "
    f"-d {DATASET_ID} --verify_dataset_integrity"
)

print(
    "5) AFTER preprocessing, copy the custom split:"
)

print(
    "   cp "
    f"{SPLIT_TEMPLATE_FILE} "
    f"{NNUNET_PREPROCESSED / DATASET_FOLDER_NAME / 'splits_final.json'}"
)

print()
print(
    "Frozen test used for training/model selection: NO"
)

print(
    "Original preprocessed NIfTI files modified: NO"
)

print("=" * 94)
