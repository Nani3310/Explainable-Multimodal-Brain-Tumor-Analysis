
"""Notebook 47A: live, locked-model inference on frozen validation cases.

Segmentation is recomputed from existing preprocessed four-channel 3-D MRI.
Grade and survival are recomputed from the original, patient-matched MRI
feature caches and clinical records, using their locked preprocessing and weights.

The MRI feature encoders are NOT rerun here. This is a parity-gated integration,
not yet a general new-patient prediction service.
"""

from pathlib import Path
import importlib.util

import numpy as np
import pandas as pd
import joblib
import torch
import matplotlib.pyplot as plt
import streamlit as st


ROOT = Path.home() / "Desktop" / "Project_Brain_Tumor"
NOTEBOOKS = ROOT / "notebooks"
XAI = ROOT / "results" / "xai"

st.set_page_config(
    page_title="Live Locked Model Parity",
    page_icon="🧠",
    layout="wide",
)

st.title("🧠 Locked Brain Tumor Models — Live Validation-Case Inference")

st.warning(
    "Research demonstration only. Not a medical device; "
    "do not use for clinical decisions."
)

st.info(
    "Segmentation is computed now from preprocessed MRI. Grade and "
    "survival predictions are computed now from the original "
    "patient-matched, cached MRI representations and clinical records. "
    "This is NOT new-patient end-to-end inference."
)


# ============================================================================
# REUSE VERIFIED RESEARCH NOTEBOOK FUNCTIONS
# ============================================================================

def load_module(name, filename):
    path = NOTEBOOKS / filename

    if not path.is_file():
        raise FileNotFoundError(path)

    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


seg = load_module(
    "seg47_source",
    "41c_locked_swin_segmentation_xai.py",
)

grade = load_module(
    "grade47_source",
    "41a_locked_grade_xai.py",
)

surv = load_module(
    "surv47_source",
    "41b_locked_survival_xai.py",
)


# ============================================================================
# PATIENT-MATCHED FEATURE LOADING
# ============================================================================

def cache_row(path, patient_id, required):
    if not path.is_file():
        raise FileNotFoundError(path)

    with np.load(path, allow_pickle=True) as f:
        if not required.issubset(f.files):
            raise RuntimeError(
                f"Cache missing keys {required - set(f.files)}: {path}"
            )

        ids = [
            str(x).strip()
            for x in f["subject_id"]
        ]

        if (
            len(ids) != len(set(ids))
            or ids.count(patient_id) != 1
        ):
            raise RuntimeError(
                f"Patient ID absent or duplicated in {path}"
            )

        raw = np.asarray(
            f["features"][ids.index(patient_id)],
            dtype=np.float64,
        )[None, :]

        if not np.isfinite(raw).all():
            raise RuntimeError(
                f"Non-finite cached MRI features: {path}"
            )

        return raw


def prepare_features(
    bundle,
    clinical_helper,
    subject,
    raw_mri,
    master,
):
    numeric = list(
        bundle["clinical_numeric_features"]
    )

    categorical = list(
        bundle["clinical_categorical_features"]
    )

    clinical = clinical_helper(
        master,
        [subject],
        numeric,
        categorical,
    )

    mri = bundle["mri_pca"].transform(
        bundle["mri_scaler"].transform(raw_mri)
    )

    clinical_x = np.asarray(
        bundle["clinical_preprocessor"].transform(
            clinical[numeric + categorical]
        ),
        dtype=np.float64,
    )

    fused = bundle["fusion_scaler"].transform(
        np.concatenate(
            [mri, clinical_x],
            axis=1,
        )
    )

    if not np.isfinite(fused).all():
        raise RuntimeError(
            "Non-finite transformed clinical/MRI values"
        )

    mri_dim = mri.shape[1]

    return (
        np.asarray(
            fused[:, :mri_dim],
            dtype=np.float32,
        ),
        np.asarray(
            fused[:, mri_dim:],
            dtype=np.float32,
        ),
    )


# ============================================================================
# LOAD THE THREE LOCKED MODELS
# ============================================================================

@st.cache_resource(
    show_spinner="Loading the locked model weights..."
)
def locked_models():

    master = pd.read_excel(
        grade.MASTER,
        sheet_name="Patient_Master_495",
    )

    gp = joblib.load(
        grade.PREPROCESSOR
    )

    sp = joblib.load(
        surv.PREPROCESSOR
    )

    ids = seg.load_subject_ids(
        seg.VAL_SPLIT
    )

    # Derive exact feature dimensions from existing
    # fitted preprocessors and validation feature caches.

    gx, gc = prepare_features(
        gp,
        grade.clinical_data,
        ids[0],
        cache_row(
            grade.VAL_CACHE,
            ids[0],
            {"subject_id", "features"},
        ),
        master,
    )

    sx, sc = prepare_features(
        sp,
        surv.clinical_data,
        ids[0],
        cache_row(
            surv.VAL_CACHE,
            ids[0],
            {"subject_id", "features"},
        ),
        master,
    )

    # -----------------------------------------------------
    # GRADE MODEL
    # -----------------------------------------------------

    gm = grade.DegradationAwareReliabilityNet(
        gx.shape[1],
        gc.shape[1],
    )

    gck = torch.load(
        grade.CHECKPOINT,
        map_location="cpu",
        weights_only=False,
    )

    gm.load_state_dict(
        gck["model_state_dict"],
        strict=True,
    )

    gm.eval()

    # -----------------------------------------------------
    # SURVIVAL MODEL
    # -----------------------------------------------------

    sck = torch.load(
        surv.CHECKPOINT,
        map_location="cpu",
        weights_only=False,
    )

    if "cox_coefficients" in sck:
        beta = np.asarray(
            sck["cox_coefficients"]
        ).ravel()
    else:
        cox = next(
            (
                sp[k]
                for k in [
                    "cox_model",
                    "model",
                    "best_model",
                    "coxph_model",
                    "coxph",
                ]
                if k in sp
            ),
            None,
        )

        if cox is None:
            raise RuntimeError(
                "Locked Cox coefficients not found"
            )

        beta = np.asarray(
            cox.params_
        ).ravel()

    if beta.size != sx.shape[1] + sc.shape[1]:
        raise RuntimeError(
            "Survival Cox coefficient dimension mismatch"
        )

    sm = surv.ReliabilityCoxFusion(
        sx.shape[1],
        sc.shape[1],
        beta[:sx.shape[1]],
        beta[sx.shape[1]:],
    )

    historical = sck["model_state_dict"]

    expected = (
        set(sm.state_dict())
        - {"beta_mri", "beta_clinical"}
    )

    if set(historical) != expected:
        raise RuntimeError(
            "Survival checkpoint architecture does not "
            "match the locked Notebook 41B architecture"
        )

    sm.load_state_dict(
        {
            **historical,
            "beta_mri": sm.beta_mri,
            "beta_clinical": sm.beta_clinical,
        },
        strict=True,
    )

    sm.eval()

    # -----------------------------------------------------
    # SWIN UNETR SEGMENTATION
    # -----------------------------------------------------

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    segnet = seg.SwinUNETR(
        in_channels=4,
        out_channels=4,
        feature_size=24,
        use_checkpoint=False,
    )

    segck = torch.load(
        seg.CHECKPOINT,
        map_location="cpu",
        weights_only=False,
    )

    seg_state = (
        segck.get("model_state_dict", segck)
        if isinstance(segck, dict)
        else segck
    )

    segnet.load_state_dict(
        seg_state,
        strict=True,
    )

    segnet.to(device).eval()

    settings = seg.load_historical_settings(
        seg.EVALUATOR
    )

    return (
        master,
        gp,
        sp,
        gm,
        sm,
        segnet,
        settings,
        device,
    )


# ============================================================================
# ORIGINAL PREDICTION REPRODUCTION
# ============================================================================

def reference_record(path, subject):

    frame = pd.read_csv(path)

    frame["subject_id"] = (
        frame["subject_id"]
        .astype(str)
        .str.strip()
    )

    match = frame.loc[
        frame.subject_id == subject
    ]

    if len(match) != 1:
        raise RuntimeError(
            f"Expected exactly one historical row "
            f"for {subject} in {path}"
        )

    return match.iloc[0]


# ============================================================================
# MRI VISUALIZATION
# ============================================================================

def draw_segmentation(
    image,
    truth,
    prediction,
    patient_id,
):

    gt_regions = seg.regions(truth)
    pr_regions = seg.regions(prediction)

    counts = gt_regions["WT"].sum(
        axis=(0, 1)
    )

    z = (
        int(np.argmax(counts))
        if counts.any()
        else int(truth.shape[2] // 2)
    )

    bg = seg.image_2d(
        image[3],
        z,
    )

    nonzero = bg[
        np.isfinite(bg)
        & (bg != 0)
    ]

    low, high = (
        np.percentile(nonzero, [2, 98])
        if nonzero.size
        else (0.0, 1.0)
    )

    fig, axes = plt.subplots(
        1, 3,
        figsize=(13, 4.5),
    )

    displays = [
        ("FLAIR", None),
        ("Reference labels", gt_regions),
        ("Current Swin prediction", pr_regions),
    ]

    for ax, (name, masks) in zip(
        axes,
        displays,
    ):

        ax.imshow(
            bg,
            cmap="gray",
            vmin=low,
            vmax=max(
                low + 1e-6,
                high,
            ),
        )

        if masks is not None:
            for region, color in seg.COLORS.items():

                mask = seg.image_2d(
                    masks[region],
                    z,
                )

                if mask.any():
                    ax.contour(
                        mask.astype(float),
                        levels=[0.5],
                        colors=[color],
                        linewidths=1.1,
                    )

        ax.set_title(name)
        ax.axis("off")

    fig.suptitle(
        f"{patient_id} | axial z={z} | "
        "ET rose, TC amber, WT teal"
    )

    fig.tight_layout()

    return fig


# ============================================================================
# LIVE LOCKED INFERENCE
# ============================================================================

def execute(patient_id):

    (
        master,
        gp,
        sp,
        gm,
        sm,
        segnet,
        settings,
        device,
    ) = locked_models()

    # -----------------------------------------------------
    # 1. SEGMENTATION — RECOMPUTE FROM MRI VOLUMES
    # -----------------------------------------------------

    image, truth = seg.load_case(
        patient_id
    )

    predicted_seg = seg.infer(
        segnet,
        image,
        settings,
        device,
    )

    truth_regions = seg.regions(truth)
    pred_regions = seg.regions(predicted_seg)

    region_dice = {
        region: seg.dice(
            truth_regions[region],
            pred_regions[region],
        )
        for region in ("ET", "TC", "WT")
    }

    # Verify against Notebook 41C for any of its
    # previously evaluated validation subjects.

    seg_csv = (
        XAI
        / "segmentation_locked_41c"
        / "validation_case_metrics.csv"
    )

    if seg_csv.exists():

        old = pd.read_csv(
            seg_csv
        )

        candidate = old.loc[
            old.subject_id == patient_id
        ]

        if len(candidate) == 1:

            for region in ("ET", "TC", "WT"):

                previous = float(
                    candidate.iloc[0][
                        f"{region.lower()}_dice"
                    ]
                )

                delta = abs(
                    region_dice[region]
                    - previous
                )

                if delta > 0.002:
                    raise RuntimeError(
                        f"Segmentation parity FAILED "
                        f"for {region}: difference={delta:.5f}"
                    )

    # -----------------------------------------------------
    # 2. GRADE — RECOMPUTE FROM LOCKED FEATURES
    # -----------------------------------------------------

    raw_grade = cache_row(
        grade.VAL_CACHE,
        patient_id,
        {"subject_id", "features"},
    )

    gx, gc = prepare_features(
        gp,
        grade.clinical_data,
        patient_id,
        raw_grade,
        master,
    )

    probabilities, grade_gate = grade.infer(
        gm,
        gx,
        gc,
    )

    p = probabilities[0]

    gref = reference_record(
        XAI
        / "grade_locked_41a"
        / "grade_xai_validation_predictions.csv",
        patient_id,
    )

    expected_probs = [
        gref.p_g2,
        gref.p_g3,
        gref.p_g4,
    ]

    if not np.allclose(
        p,
        expected_probs,
        atol=2e-5,
        rtol=0,
    ):
        raise RuntimeError(
            "Locked grade probabilities FAILED "
            "parity check with Notebook 41A"
        )

    if abs(
        float(grade_gate[0, 0])
        - float(gref.alpha_mri)
    ) > 2e-5:
        raise RuntimeError(
            "Grade reliability gate FAILED "
            "parity check with Notebook 41A"
        )

    # -----------------------------------------------------
    # 3. SURVIVAL — RECOMPUTE LOCKED COX RISK
    # -----------------------------------------------------

    raw_survival = cache_row(
        surv.VAL_CACHE,
        patient_id,
        {"subject_id", "features"},
    )

    sx, sc = prepare_features(
        sp,
        surv.clinical_data,
        patient_id,
        raw_survival,
        master,
    )

    risk, survival_gate, *_ = surv.infer(
        sm,
        sx,
        sc,
    )

    sref = reference_record(
        XAI
        / "survival_locked_41b"
        / "survival_xai_validation_risk_decomposition.csv",
        patient_id,
    )

    if abs(
        float(risk[0])
        - float(sref.log_risk)
    ) > 1e-4:
        raise RuntimeError(
            "Locked survival risk FAILED "
            "parity check with Notebook 41B"
        )

    if abs(
        float(survival_gate[0, 0])
        - float(sref.alpha_mri)
    ) > 2e-5:
        raise RuntimeError(
            "Survival reliability gate FAILED "
            "parity check with Notebook 41B"
        )

    # -----------------------------------------------------
    # 4. VISUALIZATION
    # -----------------------------------------------------

    fig = draw_segmentation(
        image,
        truth,
        predicted_seg,
        patient_id,
    )

    return (
        region_dice,
        p,
        grade_gate[0],
        float(risk[0]),
        survival_gate[0],
        fig,
    )


# ============================================================================
# STREAMLIT USER INTERFACE
# ============================================================================

ids = seg.load_subject_ids(
    seg.VAL_SPLIT
)

patient = st.selectbox(
    "Select a frozen-validation research case",
    ids,
)

st.caption(
    "Runs locked predictions now. Uses preprocessed MRI "
    "and previously extracted MRI features from the same "
    "patient; never mixes patient identities."
)

if st.button(
    "Run locked inference and verify parity",
    type="primary",
):

    try:

        with st.spinner(
            "Running live inference and verifying "
            "historical results..."
        ):

            (
                region_dice,
                p,
                ga,
                risk,
                sa,
                figure,
            ) = execute(patient)

        st.success(
            "Grade and survival parity: PASSED. "
            "Segmentation parity checked where "
            "Notebook 41C baseline exists."
        )

        st.subheader(
            "1. Swin UNETR Segmentation"
        )

        col1, col2, col3 = st.columns(3)

        for c, key in zip(
            (col1, col2, col3),
            ("ET", "TC", "WT"),
        ):

            c.metric(
                f"{key} Dice — validation case",
                f"{region_dice[key]:.4f}",
            )

        st.pyplot(
            figure,
            clear_figure=True,
        )

        plt.close(figure)

        a, b = st.columns(2)

        with a:

            st.subheader(
                "2. Grade Classification"
            )

            st.metric(
                "Predicted grade",
                f"G{int(np.argmax(p) + 2)}",
            )

            st.bar_chart(
                pd.DataFrame(
                    {"probability": p},
                    index=["G2", "G3", "G4"],
                )
            )

            st.caption(
                f"Reliability gate: "
                f"MRI {ga[0]:.3f} | "
                f"Clinical {ga[1]:.3f}. "
                "Probabilities are not independently "
                "calibrated."
            )

        with b:

            st.subheader(
                "3. Survival Risk Prediction"
            )

            st.metric(
                "Locked Cox log-risk",
                f"{risk:.4f}",
            )

            st.caption(
                f"Reliability gate: "
                f"MRI {sa[0]:.3f} | "
                f"Clinical {sa[1]:.3f}. "
                "Cox log-risk is not an individual "
                "survival probability."
            )

        st.info(
            "All three networks used locked checkpoints. "
            "Grade and survival MRI features were cached "
            "by the original research pipelines; they "
            "were not re-extracted from this session's "
            "segmentation. New-patient inference "
            "is not yet enabled."
        )

    except Exception as exc:

        st.error(
            f"Inference or parity verification blocked: {exc}"
        )

        st.exception(exc)
