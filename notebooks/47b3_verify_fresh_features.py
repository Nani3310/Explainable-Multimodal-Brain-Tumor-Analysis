
from pathlib import Path
import argparse
import json

import numpy as np


ROOT = Path.home() / "Desktop/Project_Brain_Tumor"
RESULTS = ROOT / "results"


def cached_vector(filename, subject):
    path = RESULTS / filename

    with np.load(path, allow_pickle=False) as data:
        ids = [str(x).strip() for x in data["subject_id"]]
        features = np.asarray(data["features"], dtype=np.float64)

    if ids.count(subject) != 1:
        raise RuntimeError(
            f"Subject missing or duplicated in {filename}"
        )

    if features.shape != (74, 672):
        raise RuntimeError(f"Unexpected cache shape: {features.shape}")

    return features[ids.index(subject)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--subject", required=True)
    parser.add_argument("--features", required=True)
    args = parser.parse_args()

    subject = args.subject.strip()

    validation_file = ROOT / "splits/validation_FROZEN.csv"
    import pandas as pd

    split = pd.read_csv(validation_file)
    id_col = next(
        (c for c in split.columns
         if c.strip().lower().replace(" ", "_")
         in ("subject_id", "subject", "patient_id")),
        None,
    )
    if id_col is None:
        raise RuntimeError("Validation subject column not found")

    allowed = set(split[id_col].astype(str).str.strip())
    if subject not in allowed:
        raise RuntimeError(
            "Only original frozen-validation subjects are allowed"
        )

    fresh_path = Path(args.features).resolve()
    if fresh_path.suffix != ".npy":
        raise RuntimeError("Expected a .npy feature-vector file")

    fresh = np.asarray(
        np.load(fresh_path, allow_pickle=False),
        dtype=np.float64,
    ).reshape(-1)

    if fresh.shape != (672,) or not np.isfinite(fresh).all():
        raise RuntimeError(
            "Fresh feature vector must contain 672 finite values"
        )

    sources = {
        "grade": "mri_clinical_grade_validation_mri_features.npz",
        "survival": "mri_survival_validation_swin_roi_features.npz",
    }

    checks = {}

    for model_name, filename in sources.items():
        original = cached_vector(filename, subject)
        diff = np.abs(fresh - original)

        close = bool(np.allclose(
            fresh,
            original,
            rtol=1e-5,
            atol=1e-5,
        ))

        checks[model_name] = {
            "passed": close,
            "max_absolute_error": float(diff.max()),
            "mean_absolute_error": float(diff.mean()),
            "rmse": float(np.sqrt(np.mean(diff ** 2))),
        }

    passed = all(v["passed"] for v in checks.values())

    report = {
        "subject_id": subject,
        "fresh_feature_file": str(fresh_path),
        "feature_dimension": 672,
        "grade": checks["grade"],
        "survival": checks["survival"],
        "all_checks_passed": passed,
        "models_retrained": False,
        "test_data_accessed": False,
    }

    out = RESULTS / "xai/new_case_47b"
    out.mkdir(parents=True, exist_ok=True)

    output = out / f"{subject}_fresh_feature_parity.json"
    output.write_text(json.dumps(report, indent=2))

    print("\nNOTEBOOK 47B.3 — FRESH MRI FEATURE PARITY")
    print("=" * 65)
    print("Patient:", subject)

    for name, result in checks.items():
        print(
            f"{name}: "
            f"{'PASS' if result['passed'] else 'FAIL'} "
            f"| max error={result['max_absolute_error']:.8g} "
            f"| RMSE={result['rmse']:.8g}"
        )

    print("OVERALL:", "PASSED" if passed else "FAILED")
    print("Report:", output)
    print("No training. No held-out test access.")

    if not passed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
