
#!/usr/bin/env python3
"""
NOTEBOOK 47B.1 — ORIGINAL MRI FEATURE CONTRACT AUDIT

Checks:
1. Original frozen validation patient identities
2. Grade and survival MRI feature dimensions
3. Whether the two 672-dimensional vectors are identical
4. Original extraction function signatures
5. Input artifact and source-code fingerprints

Does NOT execute old training scripts.
Does NOT access held-out test data.
Does NOT retrain or modify locked models.
"""

from pathlib import Path
from datetime import datetime, timezone
import ast
import hashlib
import json

import numpy as np
import pandas as pd


ROOT = Path.home() / "Desktop" / "Project_Brain_Tumor"
RESULTS = ROOT / "results"
OUT = RESULTS / "xai" / "new_case_47b"

GRADE_CACHE = (
    RESULTS /
    "mri_clinical_grade_validation_mri_features.npz"
)

SURVIVAL_CACHE = (
    RESULTS /
    "mri_survival_validation_swin_roi_features.npz"
)

VALIDATION_SPLIT = ROOT / "splits" / "validation_FROZEN.csv"

EXTRACTORS = [
    (
        ROOT / "notebooks" /
        "32_train_simple_mri_clinical_grade.py",
        "extract_mri_features",
    ),
    (
        ROOT / "notebooks" /
        "31_train_mri_survival_swin_cox.py",
        "extract_features",
    ),
]


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


def read_feature_cache(path, expected_target):

    with np.load(path, allow_pickle=False) as cache:

        required = {
            "subject_id",
            "features",
            expected_target,
        }

        missing = required - set(cache.files)

        if missing:
            raise RuntimeError(
                f"{path.name}: missing keys {missing}"
            )

        ids = (
            np.asarray(cache["subject_id"])
            .astype(str)
            .tolist()
        )

        features = np.asarray(
            cache["features"],
            dtype=np.float64,
        )

    if features.shape != (74, 672):
        raise RuntimeError(
            f"{path.name}: unexpected feature shape "
            f"{features.shape}"
        )

    if len(ids) != 74 or len(set(ids)) != 74:
        raise RuntimeError(
            f"{path.name}: expected 74 unique subjects"
        )

    if not np.isfinite(features).all():
        raise RuntimeError(
            f"{path.name}: NaN or infinite values found"
        )

    return ids, features


def read_validation_ids():

    df = pd.read_csv(VALIDATION_SPLIT)

    columns = {
        str(c).strip().lower().replace(" ", "_"): c
        for c in df.columns
    }

    id_column = next(
        (
            columns[k]
            for k in (
                "subject_id",
                "subject",
                "patient_id",
            )
            if k in columns
        ),
        None,
    )

    if id_column is None:
        raise RuntimeError(
            "Cannot identify validation subject column"
        )

    ids = (
        df[id_column]
        .astype(str)
        .str.strip()
        .tolist()
    )

    if len(ids) != 74 or len(set(ids)) != 74:
        raise RuntimeError(
            "Expected exactly 74 frozen validation subjects"
        )

    return ids


def inspect_extractor(path, function_name):

    source = path.read_text(encoding="utf-8")

    tree = ast.parse(
        source,
        filename=str(path),
    )

    functions = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == function_name
    ]

    if len(functions) != 1:
        raise RuntimeError(
            f"Cannot uniquely identify {function_name}"
        )

    function = functions[0]

    return {
        "source_file": str(path.relative_to(ROOT)),
        "function": function_name,
        "signature": (
            f"{function_name}("
            f"{ast.unparse(function.args)})"
        ),
        "start_line": function.lineno,
        "end_line": function.end_lineno,
        "source_sha256": sha256_file(path),
    }


def main():

    print("=" * 80)
    print("NOTEBOOK 47B.1 — MRI FEATURE CONTRACT AUDIT")
    print("=" * 80)

    required_files = [
        GRADE_CACHE,
        SURVIVAL_CACHE,
        VALIDATION_SPLIT,
    ] + [path for path, _ in EXTRACTORS]

    for path in required_files:
        if not path.is_file():
            raise FileNotFoundError(path)

    validation_ids = read_validation_ids()

    grade_ids, grade_features = read_feature_cache(
        GRADE_CACHE,
        "grade",
    )

    survival_ids, survival_features = read_feature_cache(
        SURVIVAL_CACHE,
        "os",
    )

    if (
        set(grade_ids) != set(validation_ids)
        or set(survival_ids) != set(validation_ids)
    ):
        raise RuntimeError(
            "Patient identity mismatch across validation caches"
        )

    grade_lookup = {
        subject: i
        for i, subject in enumerate(grade_ids)
    }

    survival_lookup = {
        subject: i
        for i, subject in enumerate(survival_ids)
    }

    grade_aligned = np.stack([
        grade_features[grade_lookup[subject]]
        for subject in validation_ids
    ])

    survival_aligned = np.stack([
        survival_features[survival_lookup[subject]]
        for subject in validation_ids
    ])

    # Compare all 672 features on the SAME patient.

    difference = np.abs(
        grade_aligned - survival_aligned
    )

    exact = np.all(
        grade_aligned == survival_aligned,
        axis=1,
    )

    close = np.all(
        np.isclose(
            grade_aligned,
            survival_aligned,
            rtol=1e-5,
            atol=1e-5,
        ),
        axis=1,
    )

    exact_count = int(exact.sum())
    close_count = int(close.sum())

    maximum_difference = float(
        difference.max()
    )

    mean_difference = float(
        difference.mean()
    )

    patient_report = pd.DataFrame({
        "subject_id": validation_ids,
        "exact_match": exact,
        "numerically_close": close,
        "maximum_absolute_difference": (
            difference.max(axis=1)
        ),
        "mean_absolute_difference": (
            difference.mean(axis=1)
        ),
    })

    print("\nVALIDATION DATA")

    print("Frozen validation subjects:", len(validation_ids))
    print("Grade MRI features:", grade_aligned.shape)
    print("Survival MRI features:", survival_aligned.shape)

    print("\nCROSS-MODEL FEATURE COMPARISON")

    print(
        "Exactly matching patient vectors:",
        f"{exact_count}/74",
    )

    print(
        "Numerically matching patient vectors:",
        f"{close_count}/74",
    )

    print(
        "Maximum absolute difference:",
        maximum_difference,
    )

    print(
        "Mean absolute difference:",
        mean_difference,
    )

    contracts = []

    print("\nORIGINAL EXTRACTION FUNCTIONS")

    for path, function_name in EXTRACTORS:

        contract = inspect_extractor(
            path,
            function_name,
        )

        contracts.append(contract)

        print("\nSource:", contract["source_file"])
        print("Function:", contract["signature"])
        print(
            "Lines:",
            contract["start_line"],
            "-",
            contract["end_line"],
        )

    same_features = close_count == 74

    if same_features:
        interpretation = (
            "Both validation caches are numerically equivalent. "
            "A shared extractor may be possible, but original "
            "MRI-to-feature parity must still be verified."
        )
    else:
        interpretation = (
            "The two models have different MRI features. "
            "Their original extraction procedures must be "
            "preserved separately."
        )

    print("\nCONCLUSION")
    print(interpretation)

    OUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    patient_report.to_csv(
        OUT / "cached_feature_parity_by_patient.csv",
        index=False,
    )

    summary = {
        "timestamp_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "cohort": "Frozen validation only",
        "validation_subjects": 74,
        "feature_dimension": 672,
        "exact_matching_patients": exact_count,
        "numerically_matching_patients": close_count,
        "maximum_absolute_difference": maximum_difference,
        "mean_absolute_difference": mean_difference,
        "grade_cache_sha256": sha256_file(GRADE_CACHE),
        "survival_cache_sha256": sha256_file(SURVIVAL_CACHE),
        "extractors": contracts,
        "interpretation": interpretation,
        "test_data_accessed": False,
        "models_retrained": False,
    }

    output_file = OUT / "feature_contract_audit.json"

    output_file.write_text(
        json.dumps(
            summary,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\nAUDIT FILES SAVED")

    print(output_file)

    print(
        OUT / "cached_feature_parity_by_patient.csv"
    )

    print("\nTEST accessed: NO")
    print("Models retrained: NO")
    print("=" * 80)


if __name__ == "__main__":
    main()
