from pathlib import Path
import json
import time

import nibabel as nib
import numpy as np
import pandas as pd

import torch
import torch.nn.functional as F

from monai.inferers import sliding_window_inference
from monai.networks.nets import SwinUNETR


# =============================================================================
# CONFIG
# =============================================================================

ROOT = (
    Path.home()
    / "Desktop"
    / "Project_Brain_Tumor"
)

PREPROCESSED_DIR = (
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

SEGMENTATION_MODEL_FILE = (
    ROOT
    / "models"
    / "swinunetr_best.pth"
)

CACHE_DIR = (
    ROOT
    / "clinical_processed"
    / "phase2_grade_roi_cache"
)

CACHE_DIR.mkdir(
    parents=True,
    exist_ok=True
)

MANIFEST_FILE = (
    ROOT
    / "clinical_processed"
    / "phase2_grade_roi_manifest.csv"
)

SUMMARY_FILE = (
    ROOT
    / "clinical_processed"
    / "phase2_grade_roi_cache_summary.json"
)


# =============================================================================
# IMPORTANT
# =============================================================================

# NO TEST SUBJECTS ARE USED.
#
# Ground-truth SEG files are NEVER loaded.
#
# Tumor ROI is generated using the locked SwinUNETR prediction only.


# =============================================================================
# SETTINGS
# =============================================================================

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

MODALITIES = [
    "T1",
    "T1C",
    "T2",
    "FLAIR",
]

SEG_ROI_SIZE = (
    96,
    96,
    96,
)

OUTPUT_SIZE = (
    96,
    96,
    96,
)

SEG_OVERLAP = 0.50

MARGIN = 16

MIN_ROI_SIDE = 48


# =============================================================================
# HEADER
# =============================================================================

print("=" * 80)
print("NOTEBOOK 38A — PHASE-2 GRADE ROI CACHE")
print("=" * 80)

print()
print("Purpose:")
print("Generate MRI crops directly from the image dataset")
print("using LOCKED predicted tumor ROIs.")

print()
print("Ground-truth tumor masks used: NO")
print("Original held-out test subjects used: NO")

print()
print("Device:", DEVICE)

if torch.cuda.is_available():

    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )


# =============================================================================
# LOAD DEVELOPMENT SUBJECTS
# =============================================================================

train_df = pd.read_csv(
    TRAIN_SPLIT_FILE
)

val_df = pd.read_csv(
    VAL_SPLIT_FILE
)


def get_subject_column(df):

    candidates = [
        "subject_id",
        "Subject_ID",
        "subject",
        "patient_id",
    ]

    for column in candidates:

        if column in df.columns:

            return column

    raise RuntimeError(
        f"Could not identify subject column.\n"
        f"Available columns: {list(df.columns)}"
    )


train_subject_col = get_subject_column(
    train_df
)

val_subject_col = get_subject_column(
    val_df
)


train_subjects = (
    train_df[
        train_subject_col
    ]
    .astype(str)
    .str.strip()
    .tolist()
)


val_subjects = (
    val_df[
        val_subject_col
    ]
    .astype(str)
    .str.strip()
    .tolist()
)


subjects = (
    train_subjects
    +
    val_subjects
)


# =============================================================================
# SAFETY
# =============================================================================

if len(
    train_subjects
) != 346:

    raise RuntimeError(
        f"Expected 346 train subjects, "
        f"found {len(train_subjects)}"
    )


if len(
    val_subjects
) != 74:

    raise RuntimeError(
        f"Expected 74 validation subjects, "
        f"found {len(val_subjects)}"
    )


if len(
    subjects
) != 420:

    raise RuntimeError(
        f"Expected 420 development subjects, "
        f"found {len(subjects)}"
    )


if len(
    set(subjects)
) != 420:

    raise RuntimeError(
        "Duplicate subjects detected."
    )


print()

print("=" * 80)
print("PHASE-2 DEVELOPMENT COHORT")
print("=" * 80)

print(
    "Original train:",
    len(train_subjects)
)

print(
    "Original validation:",
    len(val_subjects)
)

print(
    "Phase-2 development total:",
    len(subjects)
)

print()

print(
    "Held-out test subjects loaded:",
    "NO"
)


# =============================================================================
# BUILD SEGMENTATION MODEL
# =============================================================================

print()

print("=" * 80)
print("LOADING LOCKED SWINUNETR SEGMENTATION MODEL")
print("=" * 80)


seg_model = SwinUNETR(
    in_channels=4,
    out_channels=4,
    feature_size=24,
    use_checkpoint=False,
).to(
    DEVICE
)


checkpoint = torch.load(
    SEGMENTATION_MODEL_FILE,
    map_location=DEVICE,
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


# Remove DataParallel prefix if present.

clean_state_dict = {}

for key, value in state_dict.items():

    if key.startswith(
        "module."
    ):

        key = key[
            len("module.") :
        ]

    clean_state_dict[
        key
    ] = value


load_result = seg_model.load_state_dict(
    clean_state_dict,
    strict=False
)


print(
    "Missing keys:",
    len(
        load_result.missing_keys
    )
)

print(
    "Unexpected keys:",
    len(
        load_result.unexpected_keys
    )
)


if len(
    load_result.missing_keys
) > 5:

    print(
        load_result.missing_keys[
            :20
        ]
    )

    raise RuntimeError(
        "Too many missing checkpoint keys. "
        "Segmentation architecture probably does not match."
    )


if len(
    load_result.unexpected_keys
) > 5:

    print(
        load_result.unexpected_keys[
            :20
        ]
    )

    raise RuntimeError(
        "Too many unexpected checkpoint keys."
    )


seg_model.eval()


for parameter in seg_model.parameters():

    parameter.requires_grad = False


print()
print("Locked segmentation model loaded: PASSED")


# =============================================================================
# LOAD MRI
# =============================================================================

def load_subject_mri(
    subject_id
):

    subject_dir = (
        PREPROCESSED_DIR
        /
        subject_id
    )


    arrays = []


    for modality in MODALITIES:

        file_path = (
            subject_dir
            /
            f"{modality}.nii.gz"
        )


        if not file_path.exists():

            raise FileNotFoundError(
                file_path
            )


        image = nib.load(
            str(
                file_path
            )
        )


        array = image.get_fdata(
            dtype=np.float32
        )


        if array.ndim != 3:

            raise RuntimeError(
                f"{subject_id} {modality}: "
                f"expected 3D image, "
                f"found {array.shape}"
            )


        arrays.append(
            array
        )


    shapes = [
        array.shape
        for array in arrays
    ]


    if len(
        set(shapes)
    ) != 1:

        raise RuntimeError(
            f"{subject_id}: "
            f"modality shape mismatch "
            f"{shapes}"
        )


    x = np.stack(
        arrays,
        axis=0
    )


    return x


# =============================================================================
# PREDICT SEGMENTATION
# =============================================================================

@torch.no_grad()
def predict_tumor_mask(
    mri_array
):

    x = torch.from_numpy(
        mri_array
    ).unsqueeze(
        0
    ).to(
        DEVICE
    )


    with torch.autocast(
        device_type="cuda",
        dtype=torch.float16,
        enabled=(
            DEVICE.type
            ==
            "cuda"
        )
    ):

        logits = sliding_window_inference(
            inputs=x,
            roi_size=SEG_ROI_SIZE,
            sw_batch_size=1,
            predictor=seg_model,
            overlap=SEG_OVERLAP,
            mode="gaussian",
        )


    prediction = torch.argmax(
        logits,
        dim=1
    )


    mask = (
        prediction[
            0
        ]
        >
        0
    )


    return (
        mask
        .cpu()
        .numpy()
        .astype(
            np.uint8
        )
    )


# =============================================================================
# ROI HELPERS
# =============================================================================

def brain_bbox(
    mri_array
):

    brain_mask = np.any(
        np.abs(
            mri_array
        )
        >
        1e-6,
        axis=0
    )


    coords = np.argwhere(
        brain_mask
    )


    if len(
        coords
    ) == 0:

        shape = np.array(
            mri_array.shape[
                1:
            ]
        )

        return (
            np.zeros(
                3,
                dtype=int
            ),
            shape
        )


    minimum = coords.min(
        axis=0
    )

    maximum = (
        coords.max(
            axis=0
        )
        +
        1
    )


    return (
        minimum,
        maximum
    )


def ensure_minimum_side(
    minimum,
    maximum,
    volume_shape,
    minimum_side
):

    minimum = minimum.astype(
        int
    ).copy()

    maximum = maximum.astype(
        int
    ).copy()

    volume_shape = np.asarray(
        volume_shape,
        dtype=int
    )


    for axis in range(3):

        size = (
            maximum[
                axis
            ]
            -
            minimum[
                axis
            ]
        )


        if size >= minimum_side:

            continue


        center = (
            minimum[
                axis
            ]
            +
            maximum[
                axis
            ]
        ) / 2.0


        new_min = int(
            np.floor(
                center
                -
                minimum_side
                /
                2
            )
        )


        new_max = (
            new_min
            +
            minimum_side
        )


        if new_min < 0:

            new_max -= new_min

            new_min = 0


        if new_max > volume_shape[
            axis
        ]:

            shift = (
                new_max
                -
                volume_shape[
                    axis
                ]
            )

            new_min -= shift

            new_max = volume_shape[
                axis
            ]


        new_min = max(
            0,
            new_min
        )


        minimum[
            axis
        ] = new_min

        maximum[
            axis
        ] = new_max


    return (
        minimum,
        maximum
    )


def predicted_roi_bbox(
    predicted_mask,
    mri_array
):

    coords = np.argwhere(
        predicted_mask
        >
        0
    )


    used_fallback = False


    if len(
        coords
    ) == 0:

        minimum, maximum = (
            brain_bbox(
                mri_array
            )
        )

        used_fallback = True


    else:

        minimum = coords.min(
            axis=0
        )

        maximum = (
            coords.max(
                axis=0
            )
            +
            1
        )


        minimum = (
            minimum
            -
            MARGIN
        )


        maximum = (
            maximum
            +
            MARGIN
        )


        shape = np.asarray(
            predicted_mask.shape
        )


        minimum = np.maximum(
            minimum,
            0
        )


        maximum = np.minimum(
            maximum,
            shape
        )


    minimum, maximum = (
        ensure_minimum_side(
            minimum,
            maximum,
            predicted_mask.shape,
            MIN_ROI_SIDE
        )
    )


    return (
        minimum,
        maximum,
        used_fallback
    )


# =============================================================================
# CROP + RESIZE
# =============================================================================

def crop_and_resize(
    mri_array,
    minimum,
    maximum
):

    crop = mri_array[
        :,
        minimum[0] : maximum[0],
        minimum[1] : maximum[1],
        minimum[2] : maximum[2],
    ]


    if min(
        crop.shape[
            1:
        ]
    ) <= 0:

        raise RuntimeError(
            f"Invalid crop shape: "
            f"{crop.shape}"
        )


    crop_t = torch.from_numpy(
        crop
    ).unsqueeze(
        0
    )


    crop_t = F.interpolate(
        crop_t,
        size=OUTPUT_SIZE,
        mode="trilinear",
        align_corners=False,
    )


    crop = (
        crop_t[
            0
        ]
        .numpy()
        .astype(
            np.float16
        )
    )


    return crop


# =============================================================================
# PROCESS SUBJECTS
# =============================================================================

manifest_rows = []

fallback_count = 0

start_time = time.time()


for index, subject_id in enumerate(
    subjects,
    start=1
):

    output_file = (
        CACHE_DIR
        /
        f"{subject_id}.npz"
    )


    print()

    print(
        f"[{index:03d}/{len(subjects)}] "
        f"{subject_id}"
    )


    # -------------------------------------------------------------------------
    # Resume support
    # -------------------------------------------------------------------------

    if output_file.exists():

        try:

            cached = np.load(
                output_file,
                allow_pickle=True
            )


            image = cached[
                "image"
            ]


            if image.shape == (
                4,
                *OUTPUT_SIZE
            ):

                print(
                    "Already cached — SKIP"
                )


                fallback = bool(
                    cached[
                        "fallback"
                    ]
                )


                if fallback:

                    fallback_count += 1


                manifest_rows.append(
                    {

                        "subject_id":
                            subject_id,

                        "cache_file":
                            str(
                                output_file
                            ),

                        "fallback":
                            fallback,

                        "status":
                            "existing",
                    }
                )


                continue

        except Exception:

            print(
                "Existing cache invalid; regenerating."
            )


    try:

        # ---------------------------------------------------------------------
        # Load MRI only.
        # SEG.nii.gz is deliberately never opened.
        # ---------------------------------------------------------------------

        mri_array = load_subject_mri(
            subject_id
        )


        print(
            "MRI shape:",
            mri_array.shape
        )


        # ---------------------------------------------------------------------
        # Locked predicted segmentation
        # ---------------------------------------------------------------------

        predicted_mask = predict_tumor_mask(
            mri_array
        )


        predicted_voxels = int(
            predicted_mask.sum()
        )


        print(
            "Predicted tumor voxels:",
            predicted_voxels
        )


        # ---------------------------------------------------------------------
        # Bounding box
        # ---------------------------------------------------------------------

        (
            minimum,
            maximum,
            fallback
        ) = predicted_roi_bbox(
            predicted_mask,
            mri_array
        )


        if fallback:

            fallback_count += 1


        print(
            "ROI min:",
            minimum.tolist()
        )


        print(
            "ROI max:",
            maximum.tolist()
        )


        print(
            "Fallback brain ROI:",
            fallback
        )


        # ---------------------------------------------------------------------
        # Crop
        # ---------------------------------------------------------------------

        crop = crop_and_resize(
            mri_array,
            minimum,
            maximum
        )


        print(
            "Cached crop:",
            crop.shape,
            crop.dtype
        )


        # ---------------------------------------------------------------------
        # Save compressed
        # ---------------------------------------------------------------------

        np.savez_compressed(
            output_file,

            image=crop,

            subject_id=np.asarray(
                subject_id
            ),

            bbox_min=minimum.astype(
                np.int16
            ),

            bbox_max=maximum.astype(
                np.int16
            ),

            predicted_tumor_voxels=np.asarray(
                predicted_voxels,
                dtype=np.int32
            ),

            fallback=np.asarray(
                fallback,
                dtype=np.bool_
            ),

            roi_source=np.asarray(
                "locked_swinunetr_prediction"
            ),

            ground_truth_segmentation_used=np.asarray(
                False,
                dtype=np.bool_
            ),
        )


        manifest_rows.append(
            {

                "subject_id":
                    subject_id,

                "cache_file":
                    str(
                        output_file
                    ),

                "fallback":
                    fallback,

                "predicted_tumor_voxels":
                    predicted_voxels,

                "bbox_min":
                    str(
                        minimum.tolist()
                    ),

                "bbox_max":
                    str(
                        maximum.tolist()
                    ),

                "status":
                    "success",
            }
        )


    except Exception as error:

        print(
            "FAILED:",
            type(error).__name__,
            error
        )


        manifest_rows.append(
            {

                "subject_id":
                    subject_id,

                "cache_file":
                    str(
                        output_file
                    ),

                "fallback":
                    np.nan,

                "status":
                    (
                        f"failed: "
                        f"{type(error).__name__}: "
                        f"{error}"
                    ),
            }
        )


# =============================================================================
# SAVE MANIFEST
# =============================================================================

manifest_df = pd.DataFrame(
    manifest_rows
)


manifest_df.to_csv(
    MANIFEST_FILE,
    index=False
)


success_count = int(
    manifest_df[
        "status"
    ]
    .isin(
        [
            "success",
            "existing",
        ]
    )
    .sum()
)


failed_count = (
    len(manifest_df)
    -
    success_count
)


elapsed_seconds = (
    time.time()
    -
    start_time
)


# =============================================================================
# SUMMARY
# =============================================================================

summary = {

    "phase":
        "Phase-2 grade improvement",

    "development_subjects":
        len(subjects),

    "original_train_subjects":
        len(train_subjects),

    "original_validation_subjects":
        len(val_subjects),

    "held_out_test_subjects_used":
        False,

    "ground_truth_segmentation_used":
        False,

    "roi_source":
        "locked_swinunetr_prediction",

    "roi_output_size":
        list(
            OUTPUT_SIZE
        ),

    "margin_voxels":
        MARGIN,

    "successful":
        success_count,

    "failed":
        failed_count,

    "fallback_brain_roi":
        fallback_count,

    "elapsed_minutes":
        elapsed_seconds
        /
        60.0,
}


with open(
    SUMMARY_FILE,
    "w"
) as file:

    json.dump(
        summary,
        file,
        indent=2
    )


# =============================================================================
# FINAL OUTPUT
# =============================================================================

print()

print("=" * 80)
print("PHASE-2 GRADE ROI CACHE COMPLETE")
print("=" * 80)

print()

print(
    "Development subjects:",
    len(subjects)
)

print(
    "Successful:",
    success_count
)

print(
    "Failed:",
    failed_count
)

print(
    "Fallback brain ROIs:",
    fallback_count
)

print()

print(
    "Elapsed minutes:",
    f"{elapsed_seconds / 60.0:.2f}"
)

print()

print(
    "Ground-truth SEG used:",
    "NO"
)

print(
    "Held-out test used:",
    "NO"
)

print()

print(
    "Cache directory:"
)

print(
    CACHE_DIR
)

print()

print(
    "Manifest:"
)

print(
    MANIFEST_FILE
)

print()

print(
    "Summary:"
)

print(
    SUMMARY_FILE
)


if failed_count > 0:

    print()

    print(
        "WARNING:"
    )

    print(
        "Some subjects failed."
    )

    print(
        "Do NOT start 5-fold training until "
        "all failures are resolved."
    )


if success_count == 420:

    print()

    print(
        "ALL 420 DEVELOPMENT SUBJECTS READY."
    )

    print(
        "Proceed to Notebook 38B:"
    )

    print(
        "5-fold end-to-end hierarchical "
        "MRI + clinical grade training."
    )
