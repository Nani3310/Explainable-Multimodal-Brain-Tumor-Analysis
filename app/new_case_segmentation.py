
"""Notebook 47B: new-case MRI segmentation component.

Executed inside the existing Streamlit research dashboard.
Uses the locked segmentation checkpoint and Notebook 41C inference.

Input: four ALREADY PREPROCESSED, aligned RAS NIfTI volumes.
Does not execute grade/survival predictors for an unseen patient.

No training, no test-set access, no persistent MRI uploads.
"""

from pathlib import Path
import importlib.util
import gzip

import nibabel as nib
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import streamlit as st


PROJECT = Path.home() / "Desktop" / "Project_Brain_Tumor"
NOTEBOOKS = PROJECT / "notebooks"
MODALITIES = ("T1", "T1C", "T2", "FLAIR")


def import_research_module():
    filename = NOTEBOOKS / "41c_locked_swin_segmentation_xai.py"

    if not filename.is_file():
        raise FileNotFoundError(filename)

    spec = importlib.util.spec_from_file_location(
        "locked_swin_segmentation_47b",
        filename,
    )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


@st.cache_resource(show_spinner="Loading locked Swin UNETR...")
def load_swin():
    research = import_research_module()

    config = research.load_historical_settings(
        research.EVALUATOR
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = research.SwinUNETR(
        in_channels=4,
        out_channels=4,
        feature_size=24,
        use_checkpoint=False,
    )

    checkpoint = torch.load(
        research.CHECKPOINT,
        map_location="cpu",
        weights_only=False,
    )

    state = (
        checkpoint.get("model_state_dict", checkpoint)
        if isinstance(checkpoint, dict)
        else checkpoint
    )

    model.load_state_dict(state, strict=True)
    model.to(device).eval()

    return research, model, config, device


def parse_nifti(upload):
    """Decode a NIfTI upload in memory without persisting patient images."""

    if upload is None:
        raise ValueError("All four MRI volumes are required.")

    # Restrict compressed upload size before decompression.
    if upload.size > 200 * 1024 * 1024:
        raise ValueError(
            f"{upload.name}: compressed input exceeds 200 MiB."
        )

    raw = upload.getvalue()

    if upload.name.lower().endswith(".nii.gz"):
        raw = gzip.decompress(raw)
    elif not upload.name.lower().endswith(".nii"):
        raise ValueError(
            f"{upload.name}: only .nii and .nii.gz are supported."
        )

    if len(raw) > 300 * 1024 * 1024:
        raise ValueError(
            f"{upload.name}: uncompressed input exceeds 300 MiB."
        )

    nii = nib.Nifti1Image.from_bytes(raw)

    if len(nii.shape) != 3:
        raise ValueError(
            f"{upload.name}: expected 3D MRI, got {nii.shape}."
        )

    if np.prod(nii.shape) > 40_000_000:
        raise ValueError(
            f"{upload.name}: MRI volume is too large for this prototype."
        )

    array = np.asarray(
        nii.dataobj,
        dtype=np.float32,
    )

    if not np.isfinite(array).all():
        raise ValueError(
            f"{upload.name}: MRI contains NaN or infinity."
        )

    return array, np.asarray(nii.affine, dtype=np.float64)


def validate_preprocessed(volumes, affines):
    """Fail closed on likely raw/unregistered inputs."""

    reference_shape = volumes[0].shape
    reference_affine = affines[0]

    if min(reference_shape) < 32:
        raise ValueError(
            "One MRI dimension is unusually small."
        )

    if nib.aff2axcodes(reference_affine) != ("R", "A", "S"):
        raise ValueError(
            "MRI must already be oriented to canonical RAS."
        )

    rows = []

    for name, array, affine in zip(
        MODALITIES, volumes, affines
    ):
        if array.shape != reference_shape:
            raise ValueError(
                f"{name}: shape does not match the T1 volume."
            )

        if nib.aff2axcodes(affine) != ("R", "A", "S"):
            raise ValueError(
                f"{name}: orientation is not RAS."
            )

        if not np.allclose(
            affine,
            reference_affine,
            atol=1e-3,
            rtol=1e-5,
        ):
            raise ValueError(
                f"{name}: spatial affine does not match T1. "
                "Registration/resampling is required."
            )

        foreground = array[array != 0]

        if foreground.size < 1000:
            raise ValueError(
                f"{name}: insufficient nonzero MRI foreground."
            )

        mean = float(foreground.mean())
        std = float(foreground.std())

        # These are sanity bounds, not a replacement
        # for the original preprocessing pipeline.
        if abs(mean) > 0.25 or not 0.5 <= std <= 1.5:
            raise ValueError(
                f"{name}: intensity distribution does not "
                "look like our nonzero-voxel z-score "
                "preprocessing. Run the exact original "
                "preprocessing pipeline first."
            )

        rows.append({
            "Modality": name,
            "Shape": str(array.shape),
            "Foreground mean": round(mean, 5),
            "Foreground std": round(std, 5),
        })

    return pd.DataFrame(rows)


def mask_figure(research, images, pred):
    """MRI display with predicted ET/TC/WT contours."""

    regions = research.regions(pred)
    count_by_slice = regions["WT"].sum(axis=(0, 1))

    slice_index = (
        int(np.argmax(count_by_slice))
        if np.any(count_by_slice)
        else images.shape[-1] // 2
    )

    background = research.image_2d(
        images[3], slice_index
    )

    foreground = background[
        np.isfinite(background) & (background != 0)
    ]

    if foreground.size:
        low, high = np.percentile(
            foreground,
            [2, 98],
        )
    else:
        low, high = 0.0, 1.0

    fig, axes = plt.subplots(
        1, 3,
        figsize=(13, 4.6),
    )

    for ax, region in zip(axes, ("ET", "TC", "WT")):
        ax.imshow(
            background,
            cmap="gray",
            vmin=low,
            vmax=max(high, low + 1e-6),
        )

        contour = research.image_2d(
            regions[region],
            slice_index,
        )

        if contour.any():
            ax.contour(
                contour.astype(float),
                levels=[0.5],
                colors=[research.COLORS[region]],
                linewidths=1.3,
            )

        ax.set_title(f"Predicted {region}")
        ax.axis("off")

    fig.suptitle(
        f"Locked Swin UNETR | FLAIR | axial slice {slice_index}"
    )
    fig.tight_layout()

    return fig


def run_segmentation(images):
    research, model, config, device = load_swin()

    prediction = research.infer(
        model,
        images,
        config,
        device,
    )

    if prediction.shape != tuple(images.shape[1:]):
        raise RuntimeError(
            "Segmentation output shape does not match MRI input."
        )

    if not set(np.unique(prediction)).issubset({0, 1, 2, 4}):
        raise RuntimeError(
            "Invalid predicted segmentation label values."
        )

    return research, prediction


def predicted_summary(prediction, affine):
    research = import_research_module()
    regions = research.regions(prediction)

    voxel_volume_mm3 = abs(
        np.linalg.det(affine[:3, :3])
    )

    # Meaningful only when affine spatial units are millimeters.
    rows = []

    for region in ("ET", "TC", "WT"):
        count = int(regions[region].sum())

        rows.append({
            "Tumor region": region,
            "Predicted voxels": count,
            "Approx. volume (cm³)": (
                count * voxel_volume_mm3 / 1000
            ),
        })

    return pd.DataFrame(rows)


def render_page():
    st.header("New MRI Case — Locked Segmentation")

    st.caption(
        "Uploads are processed in memory. "
        "This page is restricted to already-preprocessed "
        "four-modality NIfTI volumes."
    )

    st.warning(
        "Research use only. No diagnosis or treatment decisions. "
        "The current page does not predict grade or survival "
        "for previously unseen patients."
    )

    st.info(
        "The locked grade and survival models require separate "
        "tumor-focused Swin feature extraction. That pipeline "
        "must pass parity checks before new-patient predictions "
        "can be enabled."
    )

    mode = st.radio(
        "MRI source",
        [
            "Known validation case (parity test)",
            "Upload preprocessed NIfTI volumes",
        ],
        horizontal=True,
    )

    subject = None
    truth = None

    if mode.startswith("Known"):

        research = import_research_module()

        ids = research.load_subject_ids(
            research.VAL_SPLIT
        )

        available = [
            sid for sid in ids
            if (research.PREPROCESSED / sid).is_dir()
        ]

        subject = st.selectbox(
            "Frozen-validation subject",
            available,
        )

        st.caption(
            "Uses the project's original preprocessed "
            "MRI files, not held-out test cases."
        )

        uploads = None

    else:
        st.write(
            "Upload the four images after the project's "
            "original MRI preprocessing. "
            "Do not upload arbitrary raw scanner files."
        )

        uploads = {}

        columns = st.columns(2)

        for index, name in enumerate(MODALITIES):
            with columns[index % 2]:
                uploads[name] = st.file_uploader(
                    f"{name} NIfTI",
                    type=["nii", "gz"],
                    key=f"newcase_{name}",
                )

        if not all(uploads.values()):
            st.info("Provide all four MRI modalities to continue.")

    ready = (
        subject is not None
        if uploads is None
        else all(uploads.values())
    )

    if st.button(
        "Run Locked MRI Segmentation",
        type="primary",
        disabled=not ready,
    ):
        try:
            with st.spinner(
                "Validating MRI and running locked Swin UNETR..."
            ):
                if uploads is None:
                    research = import_research_module()

                    images, truth = research.load_case(
                        subject
                    )

                    affine = np.asarray(
                        nib.load(
                            str(
                                research.PREPROCESSED
                                / subject
                                / "T1.nii.gz"
                            )
                        ).affine
                    )

                else:
                    loaded = [
                        parse_nifti(uploads[m])
                        for m in MODALITIES
                    ]

                    images = np.stack(
                        [r[0] for r in loaded],
                        axis=0,
                    )

                    affine = loaded[0][1]

                    checks = validate_preprocessed(
                        [r[0] for r in loaded],
                        [r[1] for r in loaded],
                    )

                    st.dataframe(
                        checks,
                        hide_index=True,
                    )

                research, prediction = run_segmentation(
                    images
                )

                if uploads is None:
                    ref = (
                        PROJECT
                        / "results/xai/segmentation_locked_41c"
                        / "validation_case_metrics.csv"
                    )

                    if ref.is_file():
                        df = pd.read_csv(ref)
                        row = df.loc[
                            df.subject_id == subject
                        ]

                        if len(row) == 1:
                            current = research.regions(
                                prediction
                            )
                            ground = research.regions(truth)

                            for key in ("ET", "TC", "WT"):
                                now = research.dice(
                                    ground[key],
                                    current[key],
                                )

                                old = float(
                                    row.iloc[0][
                                        f"{key.lower()}_dice"
                                    ]
                                )

                                if abs(now - old) > 0.002:
                                    raise RuntimeError(
                                        f"{key} failed Notebook 41C "
                                        "segmentation parity verification."
                                    )

                            st.success(
                                "Segmentation parity with Notebook 41C: PASSED"
                            )
                        else:
                            st.info(
                                "This validation subject was not in "
                                "Notebook 41C's three-case series."
                            )

                fig = mask_figure(
                    research,
                    images,
                    prediction,
                )

                summary = predicted_summary(
                    prediction,
                    affine,
                )

                output_img = nib.Nifti1Image(
                    prediction.astype(np.uint8),
                    affine,
                )

                output_bytes = gzip.compress(
                    output_img.to_bytes()
                )

            st.success(
                "Locked Swin UNETR segmentation completed."
            )

            st.pyplot(
                fig,
                clear_figure=True,
            )

            plt.close(fig)

            st.subheader("Predicted tumor regions")

            st.dataframe(
                summary,
                hide_index=True,
                width="stretch",
            )

            st.caption(
                "Volume estimates assume MRI affine spatial "
                "units are millimeters. These are model-derived "
                "estimates, not confirmed anatomical measurements."
            )

            st.download_button(
                "Download predicted segmentation (.nii.gz)",
                data=output_bytes,
                file_name="research_predicted_SEG.nii.gz",
                mime="application/gzip",
            )

            st.info(
                "Predictions use the original four MRI sequences, "
                "locked Swin UNETR weights, and historical "
                "sliding-window inference settings."
            )

        except Exception as exc:
            st.error(
                f"MRI analysis blocked: {exc}"
            )
            st.exception(exc)


render_page()
