
"""Unified, research-only brain-tumor inference for Streamlit.

Pipeline:
Four preprocessed MRI volumes
    -> locked Swin UNETR segmentation
    -> automatic predicted tumor ROI
    -> 672-dimensional frozen Swin MRI features
    -> locked Grade 35B and Survival 37B.

No retraining or held-out test evaluation.
Uploaded MRIs are not written to disk.
"""

from pathlib import Path
import gzip
import io
import importlib.util

import joblib
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
import streamlit as st
import torch


ROOT = Path(__file__).resolve().parents[1]

MODALITIES = ("T1", "T1C", "T2", "FLAIR")
BOUNDS = ("x0", "x1", "y0", "y1", "z0", "z1")


# ============================================================
# ORIGINAL RESEARCH MODULES
# ============================================================

def research_module(name, filename):
    path = ROOT / "notebooks" / filename

    if not path.is_file():
        raise FileNotFoundError(
            f"Missing required research notebook: {path}"
        )

    spec = importlib.util.spec_from_file_location(name, path)

    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import {path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


# ============================================================
# LOAD ALL LOCKED MODELS
# ============================================================

@st.cache_resource(
    show_spinner="Loading frozen MRI, grade and survival models..."
)
def load_engine():

    seg = research_module(
        "locked_seg_unified",
        "41c_locked_swin_segmentation_xai.py",
    )

    fresh = research_module(
        "locked_features_unified",
        "47b3_extract_fresh_features.py",
    )

    roi = research_module(
        "locked_roi_unified",
        "47b4_automatic_roi_parity.py",
    )

    grade = research_module(
        "locked_grade_unified",
        "41a_locked_grade_xai.py",
    )

    survival = research_module(
        "locked_survival_unified",
        "41b_locked_survival_xai.py",
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    segmenter, encoder = fresh.load_encoder(device)

    segmenter = segmenter.to(device).eval()
    encoder.eval()

    settings = seg.load_historical_settings(
        seg.EVALUATOR
    )

    gp = joblib.load(grade.PREPROCESSOR)
    sp = joblib.load(survival.PREPROCESSOR)

    required_keys = {
        "mri_scaler",
        "mri_pca",
        "clinical_preprocessor",
        "fusion_scaler",
        "clinical_numeric_features",
        "clinical_categorical_features",
    }

    for label, bundle in (
        ("grade", gp),
        ("survival", sp),
    ):
        missing = required_keys.difference(bundle)

        if missing:
            raise RuntimeError(
                f"{label} preprocessing bundle missing {missing}"
            )

    gm_dim = int(gp["mri_pca"].n_components_)
    sm_dim = int(sp["mri_pca"].n_components_)

    gc_dim = (
        int(gp["fusion_scaler"].n_features_in_) - gm_dim
    )

    sc_dim = (
        int(sp["fusion_scaler"].n_features_in_) - sm_dim
    )

    if min(gm_dim, sm_dim, gc_dim, sc_dim) <= 0:
        raise RuntimeError(
            "Invalid locked MRI/clinical feature dimensions"
        )

    # --------------------------------------------------------
    # LOCKED GRADE MODEL 35B
    # --------------------------------------------------------

    grade_model = grade.DegradationAwareReliabilityNet(
        gm_dim,
        gc_dim,
    )

    grade_checkpoint = torch.load(
        grade.CHECKPOINT,
        map_location="cpu",
        weights_only=False,
    )

    grade_model.load_state_dict(
        grade_checkpoint["model_state_dict"],
        strict=True,
    )

    grade_model.eval()

    # --------------------------------------------------------
    # LOCKED SURVIVAL MODEL 37B
    # --------------------------------------------------------

    survival_checkpoint = torch.load(
        survival.CHECKPOINT,
        map_location="cpu",
        weights_only=False,
    )

    if "cox_coefficients" in survival_checkpoint:

        beta = np.asarray(
            survival_checkpoint["cox_coefficients"]
        ).ravel()

    else:

        cox = next(
            (
                sp[k]
                for k in (
                    "cox_model",
                    "model",
                    "best_model",
                    "coxph_model",
                    "coxph",
                )
                if k in sp
            ),
            None,
        )

        if cox is None:
            raise RuntimeError(
                "Locked survival Cox coefficients not found"
            )

        beta = np.asarray(cox.params_).ravel()

    if beta.size != sm_dim + sc_dim:
        raise RuntimeError(
            "Locked Cox coefficient dimension mismatch"
        )

    survival_model = survival.ReliabilityCoxFusion(
        sm_dim,
        sc_dim,
        beta[:sm_dim],
        beta[sm_dim:],
    )

    historical = survival_checkpoint["model_state_dict"]

    expected = (
        set(survival_model.state_dict())
        - {"beta_mri", "beta_clinical"}
    )

    if set(historical) != expected:
        raise RuntimeError(
            "Survival reliability gate checkpoint mismatch"
        )

    survival_model.load_state_dict(
        {
            **historical,
            "beta_mri": survival_model.beta_mri,
            "beta_clinical": survival_model.beta_clinical,
        },
        strict=True,
    )

    survival_model.eval()

    return (
        seg,
        fresh,
        roi,
        grade,
        survival,
        segmenter,
        encoder,
        settings,
        device,
        gp,
        sp,
        grade_model,
        survival_model,
    )


# ============================================================
# CLINICAL FEATURE PREPROCESSING
# ============================================================

def fitted_categories(bundle):

    names = list(
        bundle["clinical_categorical_features"]
    )

    transformer = bundle["clinical_preprocessor"]

    encoder = (
        transformer.named_transformers_["categorical"]
        .named_steps["onehot"]
    )

    if len(names) != len(encoder.categories_):
        raise RuntimeError(
            "Fitted clinical feature vocabulary mismatch"
        )

    return {
        name: [
            str(value)
            for value in values
            if pd.notna(value)
        ]
        for name, values in zip(
            names,
            encoder.categories_,
        )
    }


def common_categories(gp, sp, field):

    options = [
        categories[field]
        for categories in (
            fitted_categories(gp),
            fitted_categories(sp),
        )
        if field in categories
    ]

    if not options:
        raise RuntimeError(
            f"No fitted clinical vocabulary for {field}"
        )

    selected = [
        value
        for value in options[0]
        if all(
            value in group
            for group in options[1:]
        )
    ]

    if not selected:
        raise RuntimeError(
            f"No shared model category encoding for {field}"
        )

    return selected


def prepared_model_inputs(
    bundle,
    raw_features,
    clinical,
):

    numeric = list(
        bundle["clinical_numeric_features"]
    )

    categorical = list(
        bundle["clinical_categorical_features"]
    )

    required = numeric + categorical

    missing = [
        name
        for name in required
        if clinical.get(name) is None
    ]

    if missing:
        raise ValueError(
            f"Missing required clinical values: {missing}"
        )

    cleaned = {}

    for name in numeric:
        cleaned[name] = float(clinical[name])

    categories = fitted_categories(bundle)

    for name in categorical:

        value = str(clinical[name]).strip()

        if value not in categories[name]:
            raise ValueError(
                f"{name}={value!r} was not present in "
                "the locked model's fitted clinical vocabulary"
            )

        cleaned[name] = value

    clinical_frame = pd.DataFrame(
        [cleaned],
        columns=required,
    )

    raw_features = np.asarray(
        raw_features,
        dtype=np.float64,
    ).reshape(1, -1)

    if (
        raw_features.shape != (1, 672)
        or not np.isfinite(raw_features).all()
    ):
        raise RuntimeError(
            "Expected 672 finite raw Swin features"
        )

    mri = bundle["mri_pca"].transform(
        bundle["mri_scaler"].transform(
            raw_features
        )
    )

    clinical_encoded = np.asarray(
        bundle["clinical_preprocessor"].transform(
            clinical_frame
        ),
        dtype=np.float64,
    )

    joined = bundle["fusion_scaler"].transform(
        np.concatenate(
            (mri, clinical_encoded),
            axis=1,
        )
    )

    if not np.isfinite(joined).all():
        raise RuntimeError(
            "Nonfinite preprocessed model inputs"
        )

    boundary = mri.shape[1]

    return (
        joined[:, :boundary].astype(np.float32),
        joined[:, boundary:].astype(np.float32),
    )


# ============================================================
# MRI VALIDATION
# ============================================================

def validate_images(images, affines):

    if (
        images.ndim != 4
        or images.shape[0] != 4
        or len(affines) != 4
    ):
        raise ValueError(
            "Four aligned 3D MRI volumes are required"
        )

    if (
        min(images.shape[1:]) < 32
        or np.prod(images.shape[1:]) > 40_000_000
    ):
        raise ValueError(
            f"Unexpected MRI volume shape: {images.shape}"
        )

    if not np.isfinite(images).all():
        raise ValueError(
            "MRI contains NaN or infinite intensities"
        )

    orientations = [
        tuple(nib.aff2axcodes(affine))
        for affine in affines
    ]

    if any(
        orientation != ("R", "A", "S")
        for orientation in orientations
    ):

        found = ", ".join(
            f"{name}={orientation}"
            for name, orientation in zip(
                MODALITIES,
                orientations,
            )
        )

        raise ValueError(
            f"MRI orientation check failed: {found}. "
            "The locked research preprocessing expects "
            "canonical RAS volumes. Upload the original "
            "preprocessed files, not raw MRI scans. "
            "Do not merely change the affine header "
            "or rotate images blindly."
        )

    for index, affine in enumerate(affines):

        if not np.allclose(
            affine,
            affines[0],
            atol=1e-3,
            rtol=1e-5,
        ):
            raise ValueError(
                f"{MODALITIES[index]} affine differs from T1. "
                "The MRI modalities may not be registered "
                "to the same voxel grid."
            )

        foreground = images[index][
            images[index] != 0
        ]

        if foreground.size < 1000:
            raise ValueError(
                f"{MODALITIES[index]} has too little MRI foreground"
            )

        mean = float(foreground.mean())
        std = float(foreground.std())

        if (
            abs(mean) > 0.25
            or not 0.5 <= std <= 1.5
        ):
            raise ValueError(
                f"{MODALITIES[index]} intensity statistics: "
                f"mean={mean:.3f}, std={std:.3f}. "
                "Expected the original nonzero-voxel "
                "z-score preprocessing."
            )


# ============================================================
# NIFTI UPLOADS
# ============================================================

def read_uploaded_nifti(upload):

    if upload is None:
        raise ValueError("Missing MRI upload")

    if upload.size > 140 * 1024**2:
        raise ValueError(
            f"{upload.name}: upload exceeds 140 MiB"
        )

    raw = upload.getvalue()

    if upload.name.lower().endswith(".nii.gz"):

        with gzip.GzipFile(
            fileobj=io.BytesIO(raw)
        ) as compressed:

            raw = compressed.read(
                300 * 1024**2 + 1
            )

    elif not upload.name.lower().endswith(".nii"):
        raise ValueError(
            f"{upload.name}: only .nii and .nii.gz are accepted"
        )

    if len(raw) > 300 * 1024**2:
        raise ValueError(
            f"{upload.name}: decompressed MRI too large"
        )

    volume = nib.Nifti1Image.from_bytes(raw)

    if (
        len(volume.shape) != 3
        or np.prod(volume.shape) > 40_000_000
    ):
        raise ValueError(
            f"{upload.name}: expected a 3D NIfTI volume"
        )

    array = np.asarray(
        volume.dataobj,
        dtype=np.float32,
    )

    affine = np.asarray(
        volume.affine,
        dtype=np.float64,
    ).copy()

    return array, affine


# ============================================================
# COMPLETE LOCKED INFERENCE
# ============================================================

def predict_case(images, affines, clinical):

    (
        seg,
        fresh,
        roi,
        grade,
        survival,
        segmenter,
        encoder,
        settings,
        device,
        gp,
        sp,
        grade_model,
        survival_model,
    ) = load_engine()

    validate_images(images, affines)

    # 1. Original locked MRI segmentation.
    mask = seg.infer(
        segmenter,
        images,
        settings,
        device,
    )

    # 2. Predicted tumor ROI (not ground truth).
    bbox = roi.proposed_bbox(mask)

    # 3. Shared frozen Swin MRI feature extraction.
    features = roi.extract_from_bbox(
        images,
        bbox,
        encoder,
        device,
        fresh,
    )

    if (
        features.shape != (672,)
        or not np.isfinite(features).all()
    ):
        raise RuntimeError(
            "MRI encoder returned an invalid 672-feature vector"
        )

    # 4. Separate locked preprocessing pipelines.
    grade_mri, grade_clinical = prepared_model_inputs(
        gp,
        features,
        clinical,
    )

    survival_mri, survival_clinical = prepared_model_inputs(
        sp,
        features,
        clinical,
    )

    # 5. Grade 35B inference.
    probabilities, grade_gate = grade.infer(
        grade_model,
        grade_mri,
        grade_clinical,
    )

    # 6. Survival 37B inference.
    risks, survival_gate, *_ = survival.infer(
        survival_model,
        survival_mri,
        survival_clinical,
    )

    return {
        "mask": mask,
        "bbox": bbox,
        "features": features,
        "probabilities": probabilities[0],
        "grade_alpha": grade_gate[0],
        "log_risk": float(risks[0]),
        "survival_alpha": survival_gate[0],
    }


# ============================================================
# ORIGINAL VALIDATION CLINICAL INPUTS
# ============================================================

def clinical_for_validation(subject):

    (
        seg,
        fresh,
        roi,
        grade,
        survival,
        segmenter,
        encoder,
        settings,
        device,
        gp,
        sp,
        grade_model,
        survival_model,
    ) = load_engine()

    master = pd.read_excel(
        grade.MASTER,
        sheet_name="Patient_Master_495",
    )

    grade_row = grade.clinical_data(
        master,
        [subject],
        gp["clinical_numeric_features"],
        gp["clinical_categorical_features"],
    ).iloc[0].to_dict()

    survival_row = survival.clinical_data(
        master,
        [subject],
        sp["clinical_numeric_features"],
        sp["clinical_categorical_features"],
    ).iloc[0].to_dict()

    return {
        **grade_row,
        **survival_row,
    }


# ============================================================
# VALIDATION PARITY CHECKS
# ============================================================

def verify_validation(subject, result):

    (
        seg,
        fresh,
        roi,
        grade,
        survival,
        segmenter,
        encoder,
        settings,
        device,
        gp,
        sp,
        grade_model,
        survival_model,
    ) = load_engine()

    historical_roi = fresh.load_case_record(
        subject
    )[1]

    expected_bbox = [
        int(historical_roi[name])
        for name in BOUNDS
    ]

    if result["bbox"] != expected_bbox:
        raise RuntimeError(
            f"ROI parity failed: "
            f"{result['bbox']} != {expected_bbox}"
        )

    for path in (
        fresh.GRADE_CACHE,
        fresh.SURVIVAL_CACHE,
    ):

        cached = fresh.cached_features(
            path,
            subject,
        )

        if not np.allclose(
            result["features"],
            cached,
            atol=1e-5,
            rtol=1e-5,
        ):
            raise RuntimeError(
                f"Fresh MRI feature parity failed: {path.name}"
            )

    grade_csv = (
        ROOT
        / "results/xai/grade_locked_41a"
        / "grade_xai_validation_predictions.csv"
    )

    survival_csv = (
        ROOT
        / "results/xai/survival_locked_41b"
        / "survival_xai_validation_risk_decomposition.csv"
    )

    grade_frame = pd.read_csv(grade_csv)
    survival_frame = pd.read_csv(survival_csv)

    grade_row = grade_frame.loc[
        grade_frame["subject_id"]
        .astype(str)
        .str.strip()
        .eq(subject)
    ]

    survival_row = survival_frame.loc[
        survival_frame["subject_id"]
        .astype(str)
        .str.strip()
        .eq(subject)
    ]

    if (
        len(grade_row) != 1
        or len(survival_row) != 1
    ):
        raise RuntimeError(
            "Historical validation prediction missing or duplicated"
        )

    old = grade_row.iloc[0]

    expected_probs = np.asarray(
        [old.p_g2, old.p_g3, old.p_g4],
        dtype=float,
    )

    if not np.allclose(
        result["probabilities"],
        expected_probs,
        atol=2e-5,
        rtol=0,
    ):
        raise RuntimeError(
            "Locked grade probability parity failed"
        )

    if abs(
        result["log_risk"]
        - float(survival_row.iloc[0].log_risk)
    ) > 1e-4:
        raise RuntimeError(
            "Locked survival log-risk parity failed"
        )

    if abs(
        float(result["grade_alpha"][0])
        - float(old.alpha_mri)
    ) > 2e-5:
        raise RuntimeError(
            "Grade reliability gate parity failed"
        )

    if abs(
        float(result["survival_alpha"][0])
        - float(survival_row.iloc[0].alpha_mri)
    ) > 2e-5:
        raise RuntimeError(
            "Survival reliability gate parity failed"
        )


# ============================================================
# RESULTS DISPLAY
# ============================================================

def display_results(images, affine, result):

    seg = load_engine()[0]

    mask = result["mask"]
    regions = seg.regions(mask)

    if regions["WT"].any():
        axial = int(
            np.argmax(
                regions["WT"].sum(axis=(0, 1))
            )
        )
    else:
        axial = mask.shape[-1] // 2

    background = seg.image_2d(
        images[3],
        axial,
    )

    foreground = background[
        background != 0
    ]

    if foreground.size:
        low, high = np.percentile(
            foreground,
            [2, 98],
        )
    else:
        low, high = 0, 1

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(12, 4),
    )

    for ax, label in zip(
        axes,
        ("ET", "TC", "WT"),
    ):

        ax.imshow(
            background,
            cmap="gray",
            vmin=low,
            vmax=max(high, low + 1e-6),
        )

        region = seg.image_2d(
            regions[label],
            axial,
        )

        if region.any():
            ax.contour(
                region.astype(float),
                levels=[0.5],
                colors=[seg.COLORS[label]],
                linewidths=1.2,
            )

        ax.set_title(f"Predicted {label}")
        ax.axis("off")

    fig.suptitle(
        f"Locked Swin UNETR | FLAIR | axial slice {axial}"
    )

    fig.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    left, right = st.columns(2)

    with left:

        predicted_grade = (
            2 + int(
                np.argmax(result["probabilities"])
            )
        )

        st.metric(
            "Research grade prediction",
            f"G{predicted_grade}",
        )

        st.dataframe(
            pd.DataFrame([{
                "G2": float(result["probabilities"][0]),
                "G3": float(result["probabilities"][1]),
                "G4": float(result["probabilities"][2]),
            }]),
            hide_index=True,
            width="stretch",
        )

        st.caption(
            "These are uncalibrated grade-model probabilities. "
            "G3 recall is limited."
        )

    with right:

        st.metric(
            "Cox survival log-risk",
            f'{result["log_risk"]:.4f}',
        )

        st.caption(
            "Relative log-risk, not a survival probability "
            "or time-to-death estimate."
        )

    st.write(
        "Grade MRI / clinical reliability weights:",
        np.round(
            result["grade_alpha"],
            4,
        ).tolist(),
    )

    st.write(
        "Survival MRI / clinical reliability weights:",
        np.round(
            result["survival_alpha"],
            4,
        ).tolist(),
    )

    st.write(
        "Predicted tumor ROI [x0,x1,y0,y1,z0,z1]:",
        result["bbox"],
    )

    volume_per_voxel = abs(
        float(
            np.linalg.det(
                affine[:3, :3]
            )
        )
    ) / 1000

    st.dataframe(
        pd.DataFrame([
            {
                "Region": name,
                "Predicted volume (cm³)": round(
                    int(region_mask.sum())
                    * volume_per_voxel,
                    3,
                ),
            }
            for name, region_mask in regions.items()
        ]),
        hide_index=True,
        width="stretch",
    )

    nifti = nib.Nifti1Image(
        mask.astype(np.uint8),
        affine,
    )

    compressed = gzip.compress(
        nifti.to_bytes()
    )

    st.download_button(
        "Download predicted segmentation (.nii.gz)",
        data=compressed,
        file_name="research_predicted_SEG.nii.gz",
        mime="application/gzip",
    )

    st.caption(
        "Cohort-level SHAP/IG figures elsewhere in the "
        "dashboard are not patient-specific explanations "
        "for a new upload."
    )


# ============================================================
# STREAMLIT APPLICATION PAGE
# ============================================================

def render_page():

    st.header(
        "New MRI Case — Unified Locked Inference"
    )

    st.warning(
        "Research-only prototype, not a clinically validated "
        "diagnostic tool. Upload aligned, preprocessed MRI "
        "volumes and observed clinical/pathology data."
    )

    mode = st.radio(
        "Input mode",
        (
            "Known validation case (parity check)",
            "New preprocessed research case",
        ),
        horizontal=True,
    )

    # --------------------------------------------------------
    # MODE 1 — KNOWN VALIDATION CASE
    # --------------------------------------------------------

    if mode.startswith("Known"):

        seg = load_engine()[0]

        ids = seg.load_subject_ids(
            seg.VAL_SPLIT
        )

        subject = st.selectbox(
            "Frozen-validation subject",
            ids,
        )

        if st.button(
            "Run all three models and verify parity",
            type="primary",
        ):

            try:

                with st.spinner(
                    "Running segmentation, ROI, features, "
                    "grade and survival..."
                ):

                    images, _ = seg.load_case(
                        subject
                    )

                    affines = [
                        np.asarray(
                            nib.load(
                                str(
                                    seg.PREPROCESSED
                                    / subject
                                    / f"{name}.nii.gz"
                                )
                            ).affine
                        )
                        for name in MODALITIES
                    ]

                    clinical = clinical_for_validation(
                        subject
                    )

                    result = predict_case(
                        images,
                        affines,
                        clinical,
                    )

                    verify_validation(
                        subject,
                        result,
                    )

                st.success(
                    "Complete MRI → ROI → features → "
                    "grade/survival parity: PASSED"
                )

                display_results(
                    images,
                    affines[0],
                    result,
                )

            except Exception as exc:

                st.error(
                    f"Locked validation inference failed: {exc}"
                )

                st.exception(exc)

        return

    # --------------------------------------------------------
    # MODE 2 — NEW RESEARCH CASE
    # --------------------------------------------------------

    st.info(
        "Only NIfTI images produced by the original "
        "preprocessing pipeline are supported: canonical "
        "RAS orientation, registered modalities, zero "
        "background and nonzero z-score normalization. "
        "Raw scanner images must be processed first."
    )

    files = {}

    columns = st.columns(2)

    for index, name in enumerate(MODALITIES):

        with columns[index % 2]:

            files[name] = st.file_uploader(
                f"{name} NIfTI (.nii or .nii.gz)",
                type=["nii", "gz"],
                key=f"unified_upload_{name}",
            )

    (
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        gp,
        sp,
        _,
        _,
    ) = load_engine()

    required = list(
        dict.fromkeys(
            list(gp["clinical_numeric_features"])
            + list(gp["clinical_categorical_features"])
            + list(sp["clinical_numeric_features"])
            + list(sp["clinical_categorical_features"])
        )
    )

    st.subheader(
        "Observed clinical / pathology information"
    )

    st.caption(
        "Molecular markers, extent of resection and "
        "pathological grade may not be available at the "
        "initial MRI visit. Enter known values only."
    )

    clinical = {}

    inputs = st.columns(2)

    for index, field in enumerate(required):

        with inputs[index % 2]:

            numeric = (
                field in gp["clinical_numeric_features"]
                or field in sp["clinical_numeric_features"]
            )

            if field == "grade" and numeric:

                clinical[field] = st.selectbox(
                    "Known pathological grade (survival input)",
                    [2, 3, 4],
                    index=None,
                    placeholder="Select known grade",
                    key="newcase_known_grade",
                )

            elif numeric:

                clinical[field] = st.number_input(
                    field.replace("_", " ").title(),
                    min_value=0.0,
                    max_value=(
                        120.0
                        if field == "age"
                        else 100000.0
                    ),
                    value=None,
                    step=1.0,
                    placeholder="Enter observed value",
                    key=f"newcase_{field}",
                )

            else:

                clinical[field] = st.selectbox(
                    field.replace("_", " ").title(),
                    common_categories(
                        gp,
                        sp,
                        field,
                    ),
                    index=None,
                    placeholder="Select recorded value",
                    key=f"newcase_{field}",
                )

    ready = (
        all(files.values())
        and all(
            value is not None
            for value in clinical.values()
        )
    )

    if st.button(
        "Run complete locked inference",
        disabled=not ready,
        type="primary",
    ):

        try:

            with st.spinner(
                "Validating MRI and executing frozen models..."
            ):

                uploaded = [
                    read_uploaded_nifti(files[name])
                    for name in MODALITIES
                ]

                shapes = [
                    item[0].shape
                    for item in uploaded
                ]

                if len(set(shapes)) != 1:
                    raise ValueError(
                        f"Uploaded modality shapes differ: {shapes}"
                    )

                images = np.stack(
                    [
                        item[0]
                        for item in uploaded
                    ],
                    axis=0,
                )

                affines = [
                    item[1]
                    for item in uploaded
                ]

                result = predict_case(
                    images,
                    affines,
                    clinical,
                )

            st.success(
                "Complete locked research inference "
                "executed successfully"
            )

            display_results(
                images,
                affines[0],
                result,
            )

        except Exception as exc:

            st.error(
                f"Upload inference blocked: {exc}"
            )

            st.exception(exc)


if __name__ in ("new_case_component", "__main__"):
    render_page()
