from pathlib import Path
import nibabel as nib
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_ROOT = PROJECT_ROOT / "preprocessed"
QC_ROOT = PROJECT_ROOT / "qc"

QC_ROOT.mkdir(parents=True, exist_ok=True)


PATIENTS = sorted(
    [
        p.name
        for p in PROCESSED_ROOT.iterdir()
        if p.is_dir()
    ]
)

print("=" * 80)
print("PROCESSED DATA QC")
print("=" * 80)

print("Patients found:", len(PATIENTS))
print()


MODALITIES = [
    "T1",
    "T1C",
    "T2",
    "FLAIR",
    "SEG",
]


results = []


for index, patient in enumerate(PATIENTS, start=1):

    patient_dir = PROCESSED_ROOT / patient

    result = {
        "patient_id": patient,
        "T1": False,
        "T1C": False,
        "T2": False,
        "FLAIR": False,
        "SEG": False,
        "shape_consistent": False,
        "normalized": False,
        "seg_labels_valid": False,
        "passed": False,
        "error": "",
    }

    try:

        images = {}

        # ------------------------------------------------------
        # Load all five files
        # ------------------------------------------------------

        for modality in MODALITIES:

            path = patient_dir / f"{modality}.nii.gz"

            if not path.exists():
                raise FileNotFoundError(
                    f"Missing {modality}"
                )

            img = nib.load(str(path))

            images[modality] = img

            result[modality] = True


        # ------------------------------------------------------
        # Shape consistency
        # ------------------------------------------------------

        shapes = [
            images[m].shape
            for m in MODALITIES
        ]

        result["shape_consistent"] = (
            len(set(shapes)) == 1
        )

        if not result["shape_consistent"]:
            raise ValueError(
                f"Inconsistent shapes: {shapes}"
            )


        # ------------------------------------------------------
        # MRI normalization check
        # ------------------------------------------------------

        normalization_ok = True

        for modality in [
            "T1",
            "T1C",
            "T2",
            "FLAIR"
        ]:

            data = images[
                modality
            ].get_fdata()

            mask = data != 0

            if not np.any(mask):
                normalization_ok = False
                break

            values = data[mask]

            mean = float(values.mean())
            std = float(values.std())

            if abs(mean) > 0.01:
                normalization_ok = False

            if abs(std - 1.0) > 0.02:
                normalization_ok = False

        result["normalized"] = normalization_ok

        if not normalization_ok:
            raise ValueError(
                "Intensity normalization check failed"
            )


        # ------------------------------------------------------
        # Segmentation labels
        # ------------------------------------------------------

        seg = images[
            "SEG"
        ].get_fdata()

        labels = np.unique(seg)

        allowed = {
            0,
            1,
            2,
            4,
        }

        result["seg_labels_valid"] = (
            set(labels.astype(int))
            .issubset(allowed)
        )

        if not result["seg_labels_valid"]:
            raise ValueError(
                f"Unexpected SEG labels: {labels}"
            )


        # ------------------------------------------------------
        # PASS
        # ------------------------------------------------------

        result["passed"] = True


    except Exception as e:

        result["error"] = str(e)


    results.append(result)


    if index % 25 == 0 or index == len(PATIENTS):

        print(
            f"Checked {index}/{len(PATIENTS)}"
        )


# --------------------------------------------------------------
# Save report
# --------------------------------------------------------------

df = pd.DataFrame(results)

report = QC_ROOT / "processed_qc_495.csv"

df.to_csv(
    report,
    index=False
)


# --------------------------------------------------------------
# Summary
# --------------------------------------------------------------

passed = int(
    df["passed"].sum()
)

failed = len(df) - passed


print()
print("=" * 80)
print("PROCESSED DATA QC SUMMARY")
print("=" * 80)

print(
    "Patients:",
    len(df)
)

print(
    "Passed:",
    passed
)

print(
    "Failed:",
    failed
)

print()

print(
    "Report:",
    report
)


if failed == 0:

    print()
    print(
        "SUCCESS: All processed patients passed QC."
    )

else:

    print()
    print(
        "FAILED PATIENTS:"
    )

    print(
        df[
            ~df["passed"]
        ][[
            "patient_id",
            "error"
        ]].to_string(
            index=False
        )
    )
