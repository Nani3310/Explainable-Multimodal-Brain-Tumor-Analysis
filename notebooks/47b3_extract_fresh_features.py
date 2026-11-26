
#!/usr/bin/env python3

"""
Notebook 47B.3 — Fresh MRI Feature Extraction and Parity

Reproduces the 672-dimensional MRI feature extraction from
Notebooks 31 and 32 using the original frozen Swin encoder.

Uses only frozen-validation MRI and its saved predicted ROI.
No retraining, no test MRI inference, no cache overwriting.
"""

from pathlib import Path
import argparse
import gc
import json

import nibabel as nib
import numpy as np
import pandas as pd
import torch

from monai.networks.nets import SwinUNETR
from monai.transforms import Resize


ROOT = Path.home() / "Desktop" / "Project_Brain_Tumor"
RESULTS = ROOT / "results"
OUT = RESULTS / "xai" / "new_case_47b"

GRADE_INDEX = ROOT / "clinical_processed/mri_grade_index.csv"

BBOX_CSV = (
    RESULTS / "mri_grade_predicted_tumor_roi_bboxes.csv"
)

CHECKPOINT = ROOT / "models/swinunetr_best.pth"

GRADE_CACHE = (
    RESULTS / "mri_clinical_grade_validation_mri_features.npz"
)

SURVIVAL_CACHE = (
    RESULTS / "mri_survival_validation_swin_roi_features.npz"
)

VAL_SPLIT = ROOT / "splits/validation_FROZEN.csv"

MODALITIES = (
    "t1_path",
    "t1c_path",
    "t2_path",
    "flair_path",
)

BOUNDS = ("x0", "x1", "y0", "y1", "z0", "z1")


def one_patient(frame, subject, label):

    if "subject_id" not in frame:
        raise RuntimeError(f"{label}: missing subject_id")

    mask = (
        frame["subject_id"]
        .astype(str)
        .str.strip()
        .eq(subject)
    )

    matched = frame.loc[mask]

    if len(matched) != 1:
        raise RuntimeError(
            f"{label}: expected one patient, found {len(matched)}"
        )

    return matched.iloc[0]


def load_case_record(subject):

    split = pd.read_csv(VAL_SPLIT)

    id_column = next(
        (
            column for column in split.columns
            if column.strip().lower().replace(" ", "_")
            in ("subject_id", "subject", "patient_id")
        ),
        None,
    )

    if id_column is None:
        raise RuntimeError("Validation split has no subject ID")

    validation_ids = set(
        split[id_column].astype(str).str.strip()
    )

    if subject not in validation_ids:
        raise RuntimeError(
            "Only frozen-validation subjects are permitted"
        )

    index = pd.read_csv(GRADE_INDEX)

    row = one_patient(
        index,
        subject,
        "Original MRI grade index",
    )

    if str(row["split"]).strip().lower() != "validation":
        raise RuntimeError("Patient split mismatch")

    roi = pd.read_csv(BBOX_CSV)

    selected = roi.loc[
        roi["subject_id"].astype(str).str.strip().eq(subject)
        &
        roi["split"].astype(str).str.strip().eq("validation")
    ]

    if len(selected) != 1:
        raise RuntimeError(
            "Expected exactly one original predicted ROI"
        )

    return row, selected.iloc[0]


def prepare_roi(row, roi):

    volumes = []

    for key in MODALITIES:

        path = Path(str(row[key]))

        if not path.is_file():
            raise FileNotFoundError(path)

        volume = nib.load(str(path)).get_fdata(
            dtype=np.float32
        )

        if volume.ndim != 3:
            raise RuntimeError(f"Invalid MRI dimensions: {key}")

        if not np.isfinite(volume).all():
            raise RuntimeError(f"Invalid MRI intensities: {key}")

        volumes.append(volume)

    if len({v.shape for v in volumes}) != 1:
        raise RuntimeError("Four MRI volumes have different shapes")

    image = np.stack(volumes, axis=0).astype(np.float32)

    x0, x1, y0, y1, z0, z1 = [
        int(roi[key]) for key in BOUNDS
    ]

    sx, sy, sz = image.shape[1:]

    if not (
        0 <= x0 < x1 <= sx
        and 0 <= y0 < y1 <= sy
        and 0 <= z0 < z1 <= sz
    ):
        raise RuntimeError("Invalid original predicted ROI")

    # Same crop operation as Notebooks 31 and 32.
    cropped = torch.from_numpy(
        image[:, x0:x1, y0:y1, z0:z1]
    ).float()

    # Same MONAI resizing operation as original models.
    resized = Resize(
        spatial_size=(96, 96, 96),
        mode="trilinear",
    )(cropped)

    if tuple(resized.shape) != (4, 96, 96, 96):
        raise RuntimeError("Unexpected resized ROI shape")

    return resized.unsqueeze(0), [x0, x1, y0, y1, z0, z1]


def load_encoder(device):

    network = SwinUNETR(
        in_channels=4,
        out_channels=4,
        feature_size=24,
        use_checkpoint=False,
    )

    checkpoint = torch.load(
        CHECKPOINT,
        map_location="cpu",
        weights_only=False,
    )

    state = checkpoint["model_state_dict"]

    network.load_state_dict(state, strict=True)
    network.eval()

    # Original segmentation-pretrained Swin feature encoder.
    encoder = network.swinViT.to(device).eval()

    for parameter in encoder.parameters():
        parameter.requires_grad_(False)

    return network, encoder


def extract_features(batch, encoder, device):

    batch = batch.to(device)

    with torch.no_grad():

        with torch.amp.autocast(
            device_type="cuda",
            enabled=(device.type == "cuda"),
        ):

            hidden = encoder(
                batch,
                normalize=True,
            )

            # Exact Notebook 31/32 multi-scale pooling.
            pooled = [
                h.mean(dim=(2, 3, 4))
                for h in hidden[-3:]
            ]

            features = torch.cat(pooled, dim=1)

    raw = features.float().cpu().numpy()

    if raw.shape != (1, 672):
        raise RuntimeError(
            f"Expected (1, 672), got {raw.shape}"
        )

    if not np.isfinite(raw).all():
        raise RuntimeError("Extracted features contain NaN/Inf")

    return raw[0]


def cached_features(path, subject):

    with np.load(path, allow_pickle=False) as data:

        ids = [
            str(value).strip()
            for value in data["subject_id"]
        ]

        if ids.count(subject) != 1:
            raise RuntimeError(
                f"Patient not uniquely found in {path.name}"
            )

        if data["features"].shape != (74, 672):
            raise RuntimeError("Unexpected original cache shape")

        return np.asarray(
            data["features"][ids.index(subject)],
            dtype=np.float32,
        )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--subject",
        default="UCSF-PDGM-0005",
    )

    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )

    args = parser.parse_args()

    subject = args.subject.strip()

    required = (
        GRADE_INDEX,
        BBOX_CSV,
        CHECKPOINT,
        GRADE_CACHE,
        SURVIVAL_CACHE,
        VAL_SPLIT,
    )

    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)

    row, bounds = load_case_record(subject)

    batch, roi_coords = prepare_roi(row, bounds)

    device_name = (
        "cuda" if torch.cuda.is_available() else "cpu"
    ) if args.device == "auto" else args.device

    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    device = torch.device(device_name)

    print("=" * 75)
    print("NOTEBOOK 47B.3 — ORIGINAL MRI FEATURE REPRODUCTION")
    print("=" * 75)

    print("Patient:", subject)
    print("Device:", device)
    print("Predicted ROI coordinates:", roi_coords)
    print("Resized MRI tensor:", tuple(batch.shape))

    network, encoder = load_encoder(device)

    print("\nExtracting fresh features from MRI...")

    fresh = extract_features(batch, encoder, device)

    del batch, encoder, network
    gc.collect()

    if device.type == "cuda":
        torch.cuda.empty_cache()

    print("Fresh feature vector:", fresh.shape)

    comparisons = {}

    for label, path in [
        ("grade", GRADE_CACHE),
        ("survival", SURVIVAL_CACHE),
    ]:

        original = cached_features(path, subject)

        diff = np.abs(
            fresh.astype(np.float64)
            - original.astype(np.float64)
        )

        passed = bool(
            np.allclose(
                fresh,
                original,
                atol=1e-5,
                rtol=1e-5,
            )
        )

        comparisons[label] = {
            "passed": passed,
            "maximum_absolute_error": float(diff.max()),
            "mean_absolute_error": float(diff.mean()),
            "rmse": float(np.sqrt(np.mean(diff ** 2))),
        }

        print(
            f"\n{label.upper()} feature parity:",
            "PASSED" if passed else "FAILED",
        )

        print(
            "Maximum absolute error:",
            comparisons[label]["maximum_absolute_error"],
        )

        print(
            "RMSE:",
            comparisons[label]["rmse"],
        )

    success = all(
        result["passed"]
        for result in comparisons.values()
    )

    OUT.mkdir(parents=True, exist_ok=True)

    feature_file = OUT / f"{subject}_fresh_672.npy"

    np.save(feature_file, fresh)

    report = {
        "subject_id": subject,
        "device": str(device),
        "predicted_roi": roi_coords,
        "feature_dimension": 672,
        "grade": comparisons["grade"],
        "survival": comparisons["survival"],
        "all_checks_passed": success,
        "models_retrained": False,
        "test_mri_accessed": False,
    }

    report_file = (
        OUT / f"{subject}_fresh_extraction_audit.json"
    )

    report_file.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 75)
    print("FINAL RESULT")
    print("=" * 75)

    print(
        "Fresh MRI feature parity:",
        "PASSED" if success else "FAILED",
    )

    print("Feature file:", feature_file)
    print("Audit report:", report_file)
    print("Models retrained: NO")
    print("Test MRI accessed: NO")

    if not success:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
