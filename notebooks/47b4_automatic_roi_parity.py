
#!/usr/bin/env python3
"""Notebook 47B.4: automatic predicted ROI and fresh feature parity.

Validation only. Uses predicted segmentation, never true tumor labels.
The bbox algorithm is a candidate that must match the original ROI cache.
"""

from pathlib import Path
import argparse
import importlib.util
import json

import nibabel as nib
import numpy as np
import torch
from monai.transforms import Resize


ROOT = Path.home() / "Desktop" / "Project_Brain_Tumor"
OUT = ROOT / "results/xai/new_case_47b"

COORDS = ("x0", "x1", "y0", "y1", "z0", "z1")
MODALITIES = ("t1_path", "t1c_path", "t2_path", "flair_path")


def load_module(name, filename):
    path = ROOT / "notebooks" / filename

    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def proposed_bbox(mask, margin=12, minimum=(80, 80, 64)):
    """
    Candidate reproduction of the historical ROI policy:
    predicted whole tumor, 12-voxel margin, minimum ROI size.

    An exact comparison against saved boxes is mandatory.
    """

    if mask.ndim != 3:
        raise RuntimeError("Expected a 3D segmentation")

    if not np.isin(mask, (0, 1, 2, 4)).all():
        raise RuntimeError("Unexpected segmentation labels")

    points = np.where(mask != 0)

    if points[0].size == 0:
        raise RuntimeError(
            "No tumor predicted. Refusing to invent a tumor ROI."
        )

    result = []

    for axis, dimension in enumerate(mask.shape):
        low = int(points[axis].min())
        high = int(points[axis].max()) + 1

        start = max(0, low - margin)
        stop = min(dimension, high + margin)

        target = min(dimension, minimum[axis])

        if stop - start < target:
            missing = target - (stop - start)

            start -= (missing + 1) // 2
            stop += missing // 2

            if start < 0:
                stop -= start
                start = 0

            if stop > dimension:
                start -= stop - dimension
                stop = dimension

            start = max(start, 0)
            stop = min(stop, dimension)

        if not (0 <= start < stop <= dimension):
            raise RuntimeError("Generated invalid ROI coordinates")

        result.extend((start, stop))

    return result


def load_mri(row):
    images = []

    for name in MODALITIES:
        path = Path(str(row[name]))

        if not path.is_file():
            raise FileNotFoundError(path)

        volume = nib.load(str(path)).get_fdata(
            dtype=np.float32
        )

        if volume.ndim != 3 or not np.isfinite(volume).all():
            raise RuntimeError(f"Invalid MRI: {path}")

        images.append(volume)

    if len({volume.shape for volume in images}) != 1:
        raise RuntimeError("MRI modality shapes differ")

    return np.stack(images).astype(np.float32)


def extract_from_bbox(image, bbox, encoder, device, original):
    x0, x1, y0, y1, z0, z1 = bbox

    crop = torch.from_numpy(
        np.ascontiguousarray(
            image[:, x0:x1, y0:y1, z0:z1]
        )
    ).float()

    resized = Resize(
        spatial_size=(96, 96, 96),
        mode="trilinear",
    )(crop)

    batch = resized.unsqueeze(0)

    return original.extract_features(
        batch,
        encoder,
        device,
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--subjects",
        nargs="+",
        default=["UCSF-PDGM-0005"],
    )

    args = parser.parse_args()

    original = load_module(
        "fresh47b4",
        "47b3_extract_fresh_features.py",
    )

    segmentation = load_module(
        "seg47b4",
        "41c_locked_swin_segmentation_xai.py",
    )

    valid_ids = set(
        segmentation.load_subject_ids(
            segmentation.VAL_SPLIT
        )
    )

    subjects = [
        subject.strip()
        for subject in args.subjects
    ]

    if (
        len(subjects) != len(set(subjects))
        or not set(subjects).issubset(valid_ids)
    ):
        raise RuntimeError(
            "Only unique frozen-validation subjects are permitted"
        )

    settings = segmentation.load_historical_settings(
        segmentation.EVALUATOR
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 75)
    print("NOTEBOOK 47B.4 — AUTOMATIC ROI + FRESH MRI FEATURES")
    print("=" * 75)
    print("Device:", device)
    print("Validation cases:", subjects)
    print("Training: NO | Original test access: NO")

    model, encoder = original.load_encoder(device)

    # The original extractor moves only the encoder to CUDA.
    # Segmentation also needs the decoder on the same device.
    model = model.to(device).eval()

    results = []

    for subject in subjects:
        print("\n" + "-" * 75)
        print("Patient:", subject)

        row, reference = original.load_case_record(subject)

        image = load_mri(row)

        # Genuine segmentation inference from MRI.
        prediction = segmentation.infer(
            model,
            image,
            settings,
            device,
        )

        # Generate ROI from model prediction, not the cache.
        generated = proposed_bbox(prediction)

        saved = [
            int(reference[column])
            for column in COORDS
        ]

        bbox_pass = generated == saved

        # Fresh MRI features using newly computed ROI.
        fresh = extract_from_bbox(
            image,
            generated,
            encoder,
            device,
            original,
        )

        grade_cached = original.cached_features(
            original.GRADE_CACHE,
            subject,
        )

        survival_cached = original.cached_features(
            original.SURVIVAL_CACHE,
            subject,
        )

        grade_error = float(
            np.max(
                np.abs(
                    fresh.astype(np.float64)
                    - grade_cached.astype(np.float64)
                )
            )
        )

        survival_error = float(
            np.max(
                np.abs(
                    fresh.astype(np.float64)
                    - survival_cached.astype(np.float64)
                )
            )
        )

        grade_pass = bool(
            np.allclose(
                fresh,
                grade_cached,
                atol=1e-5,
                rtol=1e-5,
            )
        )

        survival_pass = bool(
            np.allclose(
                fresh,
                survival_cached,
                atol=1e-5,
                rtol=1e-5,
            )
        )

        complete_pass = (
            bbox_pass
            and grade_pass
            and survival_pass
        )

        result = {
            "subject_id": subject,
            "predicted_wt_voxels": int((prediction != 0).sum()),
            "generated_bbox": generated,
            "historical_bbox": saved,
            "bbox_exact": bbox_pass,
            "grade_feature_max_error": grade_error,
            "survival_feature_max_error": survival_error,
            "grade_feature_parity": grade_pass,
            "survival_feature_parity": survival_pass,
            "end_to_end_pass": complete_pass,
        }

        results.append(result)

        print("Generated ROI:", generated)
        print("Historical ROI:", saved)

        print(
            "Bounding-box parity:",
            "PASS" if bbox_pass else "FAIL",
        )

        print(
            "Grade feature parity:",
            "PASS" if grade_pass else "FAIL",
            "| maximum error:", grade_error,
        )

        print(
            "Survival feature parity:",
            "PASS" if survival_pass else "FAIL",
            "| maximum error:", survival_error,
        )

        print(
            "MRI-to-feature parity:",
            "PASS" if complete_pass else "FAIL",
        )

    all_passed = all(
        result["end_to_end_pass"]
        for result in results
    )

    report = {
        "method": (
            "Candidate predicted-WT ROI: 12-voxel margin, "
            "minimum size 80x80x64"
        ),
        "validation_only": True,
        "models_retrained": False,
        "original_test_accessed": False,
        "cases": results,
        "all_passed": all_passed,
    }

    OUT.mkdir(parents=True, exist_ok=True)

    report_file = OUT / "automatic_roi_parity_47b4.json"

    report_file.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 75)
    print("FINAL RESULT")
    print("=" * 75)

    print("Cases tested:", len(results))
    print(
        "Overall parity:",
        "PASSED" if all_passed else "FAILED",
    )
    print("Report:", report_file)

    if not all_passed:
        print(
            "Automatic ROI integration remains blocked. "
            "Compare the bbox implementation against "
            "Notebook 29H before enabling new-case predictions."
        )
        raise SystemExit(2)


if __name__ == "__main__":
    main()
