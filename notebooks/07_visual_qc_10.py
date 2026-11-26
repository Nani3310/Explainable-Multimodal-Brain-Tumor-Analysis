from pathlib import Path
import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_ROOT = PROJECT_ROOT / "raw_data"
OUTPUT_ROOT = PROJECT_ROOT / "qc" / "visual"

OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

PATIENTS = [
    "UCSF-PDGM-0004",
    "UCSF-PDGM-0005",
    "UCSF-PDGM-0007",
    "UCSF-PDGM-0008",
    "UCSF-PDGM-0009",
    "UCSF-PDGM-0010",
    "UCSF-PDGM-0011",
    "UCSF-PDGM-0012",
    "UCSF-PDGM-0013",
    "UCSF-PDGM-0014",
]

FILES = {
    "T1": "_T1.nii.gz",
    "T1C": "_T1c.nii.gz",
    "T2": "_T2.nii.gz",
    "FLAIR": "_FLAIR.nii.gz",
    "SEG": "_tumor_segmentation.nii.gz",
}

for patient in PATIENTS:

    patient_dir = RAW_ROOT / f"{patient}_nifti"

    if not patient_dir.exists():
        print(f"[SKIP] Missing folder: {patient_dir}")
        continue

    output_dir = OUTPUT_ROOT / patient
    output_dir.mkdir(parents=True, exist_ok=True)

    images = {}

    try:
        for name, suffix in FILES.items():
            path = patient_dir / f"{patient}{suffix}"

            if not path.exists():
                raise FileNotFoundError(f"Missing {name}: {path}")

            images[name] = nib.load(str(path)).get_fdata()

        print(f"\nProcessing {patient}")

        # ---------------------------------------------------------
        # Find a useful axial slice based on tumor mask
        # ---------------------------------------------------------
        seg = images["SEG"]

        tumor_voxels = np.argwhere(seg > 0)

        if len(tumor_voxels) > 0:
            z_min = tumor_voxels[:, 2].min()
            z_max = tumor_voxels[:, 2].max()
            z = (z_min + z_max) // 2
        else:
            z = images["T1"].shape[2] // 2

        # ---------------------------------------------------------
        # Figure 1: Four MRI modalities
        # ---------------------------------------------------------
        fig, axes = plt.subplots(1, 4, figsize=(16, 4))

        for ax, name in zip(axes, ["T1", "T1C", "T2", "FLAIR"]):

            data = images[name]

            ax.imshow(
                np.rot90(data[:, :, z]),
                cmap="gray"
            )

            ax.set_title(name)
            ax.axis("off")

        fig.suptitle(f"{patient} - MRI QC", fontsize=14)

        plt.tight_layout()

        output_file = output_dir / "modalities.png"

        plt.savefig(
            output_file,
            dpi=180,
            bbox_inches="tight"
        )

        plt.close()

        # ---------------------------------------------------------
        # Figure 2: FLAIR + segmentation
        # ---------------------------------------------------------
        plt.figure(figsize=(7, 7))

        flair_slice = np.rot90(images["FLAIR"][:, :, z])
        seg_slice = np.rot90(images["SEG"][:, :, z])

        plt.imshow(
            flair_slice,
            cmap="gray"
        )

        masked_seg = np.ma.masked_where(
            seg_slice == 0,
            seg_slice
        )

        plt.imshow(
            masked_seg,
            cmap="jet",
            alpha=0.45
        )

        plt.title(
            f"{patient} - FLAIR + Tumor Segmentation"
        )

        plt.axis("off")

        output_file = output_dir / "segmentation_overlay.png"

        plt.savefig(
            output_file,
            dpi=180,
            bbox_inches="tight"
        )

        plt.close()

        print(f"  Saved: {output_dir}")

    except Exception as e:
        print(f"[ERROR] {patient}: {e}")

print("\nVisual QC generation complete.")
