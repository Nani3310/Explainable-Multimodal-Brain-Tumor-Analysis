
"""Notebook 46: Local research dashboard for saved XAI validation outputs.

No patient uploads, test access, model inference or training.
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
XAI = ROOT / "results" / "xai"

DIR = {
    "grade": XAI / "grade_locked_41a",
    "grade_shap": XAI / "grade_locked_41e_shap",
    "survival": XAI / "survival_locked_41b",
    "survival_shap": XAI / "survival_locked_41f_shap",
    "seg": XAI / "segmentation_locked_41c",
    "cam": XAI / "segmentation_locked_41d_gradcam",
    "unified": XAI / "unified_locked_42",
    "grade_cal": XAI / "grade_locked_44a_calibration",
    "survival_cal": XAI / "survival_locked_44b_calibration",
    "audit": XAI / "final_locked_45_audit",
}

st.set_page_config(
    page_title="Brain Tumor | Research Dashboard",
    page_icon="🧠",
    layout="wide",
)

st.title("🧠 Explainable Multimodal Brain Tumor Analysis")

st.caption(
    "Research-only visualization · frozen validation cohort · "
    "no new predictions"
)

st.warning(
    "Research prototype — NOT a medical device. "
    "Do not use these outputs for diagnosis, treatment, "
    "or clinical decisions."
)


@st.cache_data(show_spinner=False)
def csv(path):
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def read_json(path):
    return json.loads(Path(path).read_text())


def table(folder, filename, required=True):
    path = DIR[folder] / filename

    if not path.is_file():
        if required:
            st.error(
                f"Required result missing: {path.relative_to(ROOT)}"
            )
            st.stop()
        return None

    return csv(str(path))


def photo(folder, filename, caption=None):
    path = DIR[folder] / filename

    if path.is_file():
        st.image(
            str(path),
            caption=caption or filename,
            width="stretch",
        )
    else:
        st.info(
            f"Image not available: {folder}/{filename}"
        )


def fmt(value, digits=4):
    return f"{float(value):.{digits}f}"


def check_unique(df, description, expected=74):
    if "subject_id" not in df.columns:
        st.error(
            f"Missing subject_id in {description}"
        )
        st.stop()

    ids = df.subject_id.astype(str).str.strip()

    if len(ids) != expected or ids.duplicated().any():
        st.error(
            f"Unexpected cohort in {description}: "
            f"{len(ids)} records"
        )
        st.stop()

    return ids.tolist()


# ============================================================
# LOAD VERIFIED SAVED RESULTS
# ============================================================

audit_path = (
    DIR["audit"]
    / "final_audit_summary.json"
)

if not audit_path.is_file():
    st.error(
        "Run Notebook 45 first; its audit summary is missing."
    )
    st.stop()

audit = read_json(str(audit_path))

if (
    audit.get("new_model_training") is not False
    or audit.get("new_test_set_evaluation") is not False
):
    st.error(
        "Saved audit provenance is inconsistent."
    )
    st.stop()

grade = table(
    "grade_cal",
    "validation_patient_uncertainty.csv",
)

survival = table(
    "survival_cal",
    "survival_validation_risk.csv",
)

grade_ids = check_unique(grade, "grade")
survival_ids = check_unique(survival, "survival")

if set(grade_ids) != set(survival_ids):
    st.error(
        "Grade and survival validation cohorts differ; "
        "cannot combine patient views."
    )
    st.stop()


# ============================================================
# SIDEBAR NAVIGATION
# ============================================================

sections = [
    "Overview",
    "Patient Explorer",
    "New MRI Case",
    "Live Case Analysis",
    "MRI Segmentation",
    "Explainability",
    "Calibration & Robustness",
    "Audit & Limitations",
]

page = st.sidebar.radio(
    "Explore results",
    sections,
)

st.sidebar.divider()

st.sidebar.caption(
    "Locked models · 74 validation patients · "
    "75 frozen test patients excluded"
)

st.sidebar.caption(
    "Running locally from saved research artifacts."
)


# ============================================================
# PAGE 1 — OVERVIEW
# ============================================================

if page == "Overview":

    st.subheader("Development Validation & XAI")

    st.caption(
        "Original development-validation cohort: 74 patients. "
        "Values below are loaded from Notebooks 44A, 44B and 45, "
        "not manually entered model scores."
    )

    grade_meta = read_json(
        str(DIR["grade_cal"] / "calibration_summary.json")
    )
    survival_meta = read_json(
        str(DIR["survival_cal"] / "run_configuration.json")
    )

    grade_metrics = grade_meta["metrics"]

    if grade_metrics["n"] != 74:
        st.error("Grade validation cohort size mismatch")
        st.stop()

    if survival_meta["validation_n"] != 74:
        st.error("Survival validation cohort size mismatch")
        st.stop()

    if (
        grade_meta.get("test_accessed") is not False
        or survival_meta.get("test_accessed") is not False
    ):
        st.error("Unexpected evaluation provenance")
        st.stop()

    grade_accuracy = float(grade_metrics["accuracy"])
    grade_f1 = float(grade_metrics["macro_f1"])
    grade_ece = float(grade_metrics["top_label_ece_5"])
    survival_c = float(survival_meta["harrell_cindex"])

    # Verify results independently against Notebook 45 audit.
    comparisons = {
        "Grade Macro-F1": (
            grade_f1,
            float(audit["grade_macro_f1"]),
        ),
        "Grade accuracy": (
            grade_accuracy,
            float(audit["grade_accuracy"]),
        ),
        "Grade ECE": (
            grade_ece,
            float(audit["grade_ece_5"]),
        ),
        "Survival C-index": (
            survival_c,
            float(audit["survival_cindex"]),
        ),
    }

    for label, (current, verified) in comparisons.items():
        if abs(current - verified) > 1e-6:
            st.error(
                f"{label}: Notebook 44 and 45 results disagree. "
                "Dashboard display blocked."
            )
            st.stop()

    a, b, c, d = st.columns(4)

    a.metric(
        "Grade accuracy · validation",
        f"{grade_accuracy * 100:.2f}%",
    )

    b.metric(
        "Grade Macro-F1 · validation",
        f"{grade_f1:.4f}",
    )

    c.metric(
        "Survival C-index · validation",
        f"{survival_c:.4f}",
    )

    d.metric(
        "Grade ECE · validation",
        f"{grade_ece:.4f}",
    )

    st.success(
        "All displayed grade and survival scores agree with "
        "the completed Notebook 45 audit."
    )

    st.divider()

    # ORIGINAL HELD-OUT TEST RESULTS — VERIFIED CSV SOURCES

    st.subheader("Final Held-Out Test Performance")

    st.caption(
        "Frozen test cohort: 75 patients. "
        "Results loaded directly from original final-model "
        "evaluation CSVs. No test inference is performed."
    )

    grade_test_file = (
        ROOT / "results/final_reliability_grade_test_summary.csv"
    )
    survival_test_file = (
        ROOT / "results/final_reliability_cox_survival_test_summary.csv"
    )
    segmentation_test_file = (
        ROOT / "results/swinunetr_test_summary.csv"
    )

    for source_file in (
        grade_test_file,
        survival_test_file,
        segmentation_test_file,
    ):
        if not source_file.is_file():
            st.error(f"Missing verified test summary: {source_file}")
            st.stop()

    gt = csv(str(grade_test_file))
    sv = csv(str(survival_test_file))
    sg = csv(str(segmentation_test_file))

    if len(gt) != 1 or len(sv) != 1:
        st.error("Unexpected final-model test summary structure")
        st.stop()

    if not {"Metric", "Value"}.issubset(sg.columns):
        st.error("Unexpected segmentation summary structure")
        st.stop()

    g = gt.iloc[0]
    s = sv.iloc[0]

    if (
        int(g["test_n"]) != 75
        or str(g["model"]) != "Degradation_Aware_Reliability_Fusion"
        or str(s["model"]) != "Final_Reliability_Gated_Cox_37B"
    ):
        st.error("Final test model identity or cohort mismatch")
        st.stop()

    def source_bool(value):
        return str(value).strip().lower() in ("true", "1")

    if (
        source_bool(g["test_used_for_training"])
        or source_bool(g["test_used_for_model_selection"])
        or not source_bool(g["model_locked_before_test"])
        or source_bool(s["post_test_tuning_allowed"])
    ):
        st.error("Locked-model provenance check failed")
        st.stop()

    seg = dict(
        zip(
            sg["Metric"].astype(str).str.strip(),
            pd.to_numeric(sg["Value"], errors="raise"),
        )
    )

    if int(seg["Test patients"]) != 75:
        st.error("Segmentation test cohort mismatch")
        st.stop()

    grade_accuracy_test = float(g["test_accuracy"])
    grade_f1_test = float(g["test_macro_f1"])
    grade_auc_test = float(g["test_macro_auc"])
    survival_c_test = float(s["test_clean_cindex"])
    wt_dice_test = float(seg["Mean Dice WT"])

    for value in (
        grade_accuracy_test,
        grade_f1_test,
        grade_auc_test,
        survival_c_test,
        wt_dice_test,
    ):
        if not np.isfinite(value) or not 0 <= value <= 1:
            st.error("Invalid stored final-model test metric")
            st.stop()

    st.markdown("#### Grade Classification — Locked Model 35B")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Test Accuracy", f"{100 * grade_accuracy_test:.2f}%")
    c2.metric("Test Macro-AUROC", f"{grade_auc_test:.4f}")
    c3.metric("Test Weighted F1", f"{float(g['test_weighted_f1']):.4f}")
    c4.metric("Test Macro-F1", f"{grade_f1_test:.4f}")

    st.caption(
        "Source: final_reliability_grade_test_summary.csv. "
        "Macro-F1 is lower because the minority G3 class "
        "remains difficult to classify."
    )

    st.markdown("#### Survival Prediction — Locked Model 37B")

    c1, c2 = st.columns(2)

    c1.metric("Test C-index", f"{survival_c_test:.4f}")
    c2.metric(
        "Test Robustness C-index",
        f"{float(s['test_robustness_cindex']):.4f}",
    )

    st.caption(
        "Source: final_reliability_cox_survival_test_summary.csv"
    )

    st.markdown("#### MRI Tumor Segmentation — Locked Swin UNETR")

    c1, c2, c3 = st.columns(3)

    c1.metric("ET Dice", f"{float(seg['Mean Dice ET']):.4f}")
    c2.metric("TC Dice", f"{float(seg['Mean Dice TC']):.4f}")
    c3.metric("WT Dice", f"{wt_dice_test:.4f}")

    st.caption("Source: swinunetr_test_summary.csv")

    st.divider()

    st.subheader("Validation vs Held-Out Test")

    comparison = pd.DataFrame([
        {
            "Model": "Grade classification",
            "Metric": "Macro-F1",
            "Validation": grade_f1,
            "Test": grade_f1_test,
        },
        {
            "Model": "Survival prediction",
            "Metric": "C-index",
            "Validation": survival_c,
            "Test": survival_c_test,
        },
    ])

    st.dataframe(
        comparison.style.format({
            "Validation": "{:.4f}",
            "Test": "{:.4f}",
        }),
        hide_index=True,
        width="stretch",
    )

    st.info(
        "All final test scores are read from their original "
        "evaluation summaries. Validation scores come from "
        "the independently checked Notebooks 44A, 44B and 45. "
        "No model was retrained or evaluated again."
    )

    st.divider()

    st.subheader("Swin UNETR segmentation")

    st.info(
        "The earlier segmentation evaluation report records "
        "best validation Dice = 0.8336 and held-out test "
        "Whole Tumor Dice = 0.8728. These are historical "
        "evaluation results, not recomputed by this dashboard."
    )

    st.caption(
        "The three Grad-CAM demonstration cases must not be "
        "used as an estimate of the full cohort's Dice score."
    )

    st.divider()

    st.subheader("Grade classification by class")

    grade_classes = table(
        "grade_cal",
        "classwise_grade_diagnostics.csv",
    )

    st.dataframe(
        grade_classes[
            [
                "grade",
                "true_n",
                "predicted_n",
                "recall",
                "precision",
            ]
        ],
        hide_index=True,
        width="stretch",
    )

    st.warning(
        "G3 remains challenging: 2/7 correctly classified "
        "in validation. Overall accuracy should not be "
        "interpreted as equal performance across grades."
    )

    st.divider()

    st.subheader("Explainability results")

    photo(
        "unified",
        "clinical_ig_vs_shap.png",
        "Locked grade and survival model feature attributions",
    )

    with st.expander(
        "Why are some previously displayed results different?"
    ):
        st.write(
            "The earlier Overview hard-coded 0.6269 as a "
            "grade held-out Macro-F1 and 0.7964 as a survival "
            "held-out C-index. Those are different evaluation "
            "splits from the 74-patient validation cohort."
        )
        st.write(
            "Those held-out figures are hidden from the "
            "headline until the original final-model "
            "test-summary artifacts are verified locally. "
            "They have not been replaced with validation "
            "scores or declared incorrect."
        )

    st.caption(
        "Data sources: grade calibration summary (44A), "
        "survival calibration configuration (44B), "
        "final audit summary (45)."
    )


elif page == "New MRI Case":

    import runpy

    runpy.run_path(
        str(ROOT / "app" / "brain_tumor_inference.py"),
        run_name="new_case_component",
    )


elif page == "Live Case Analysis":

    import runpy

    runpy.run_path(
        str(ROOT / "app" / "live_validation_embedded.py"),
        run_name="embedded_47a",
    )


elif page == "Patient Explorer":

    sid = st.selectbox(
        "Frozen-validation patient",
        sorted(grade_ids),
    )

    gr = grade.set_index("subject_id").loc[sid]

    su = survival.set_index("subject_id").loc[sid]

    st.subheader(
        f"Patient {sid} · saved validation outputs"
    )

    gtab, stab = st.tabs([
        "Grade classification",
        "Survival risk",
    ])

    with gtab:

        a, b, c = st.columns(3)

        a.metric(
            "Reference grade",
            f"G{int(gr.true_grade)}",
        )

        b.metric(
            "Predicted grade",
            f"G{int(gr.predicted_grade)}",
        )

        c.metric(
            "Maximum probability",
            f"{float(gr.confidence):.1%}",
        )

        probabilities = pd.DataFrame({
            "Grade": ["G2", "G3", "G4"],
            "Probability": [
                float(gr.p_g2),
                float(gr.p_g3),
                float(gr.p_g4),
            ],
        }).set_index("Grade")

        st.bar_chart(probabilities)

        st.write(
            "Normalized predictive entropy: "
            f"**{fmt(gr.normalized_entropy)}**"
        )

        st.write(
            "Correct prediction: "
            f"**{'Yes' if int(gr.correct) == 1 else 'No'}**"
        )

        photo(
            "grade_shap",
            (
                f"{sid}_pred_G"
                f"{int(gr.predicted_grade)}_waterfall.png"
            ),
            (
                "Predicted-grade logit SHAP explanation. "
                "Available for selected cases only."
            ),
        )

    with stab:

        a, b, c = st.columns(3)

        a.metric(
            "Locked Cox log-risk",
            fmt(su.locked_log_risk),
        )

        b.metric(
            "Observed follow-up",
            fmt(su.time, 1),
        )

        c.metric(
            "Observed event",
            "Yes" if int(su.event) == 1 else "Censored",
        )

        st.info(
            "Training-defined risk category: "
            f"{su.training_defined_risk_stratum}. "
            "Log-risk is a relative ranking, "
            "NOT an individual survival probability."
        )

        photo(
            "survival_shap",
            f"{sid}_survival_waterfall.png",
            (
                "Patient-level Cox log-risk explanation. "
                "Available for selected cases only."
            ),
        )


# ============================================================
# PAGE 3 — MRI SEGMENTATION
# ============================================================

elif page == "MRI Segmentation":

    seg = table(
        "seg",
        "validation_case_metrics.csv",
    )

    ids = check_unique(
        seg,
        "segmentation examples",
        expected=3,
    )

    sid = st.selectbox(
        "Validation MRI case",
        ids,
    )

    record = (
        seg.set_index("subject_id").loc[sid]
    )

    a, b, c = st.columns(3)

    a.metric(
        "ET Dice",
        fmt(record.et_dice),
    )

    b.metric(
        "TC Dice",
        fmt(record.tc_dice),
    )

    c.metric(
        "WT Dice",
        fmt(record.wt_dice),
    )

    photo(
        "seg",
        f"{sid}_regions.png",
        "Ground-truth and predicted tumor-region overlays",
    )

    photo(
        "cam",
        f"{sid}_gradcam.png",
        "Patch-level Grad-CAM",
    )

    photo(
        "seg",
        f"{sid}_ablation_wt.png",
        "T1C/FLAIR channel-ablation sensitivity",
    )

    st.caption(
        "Three illustrative validation cases only. "
        "Grad-CAM does not represent gradients "
        "of the full sliding-window inference."
    )


# ============================================================
# PAGE 4 — EXPLAINABILITY
# ============================================================

elif page == "Explainability":

    st.subheader(
        "Integrated Gradients vs Gradient-SHAP"
    )

    photo(
        "unified",
        "clinical_ig_vs_shap.png",
    )

    st.subheader(
        "MRI and clinical reliability weighting"
    )

    photo(
        "unified",
        "reliability_gate_comparison.png",
    )

    c1, c2 = st.columns(2)

    with c1:

        st.markdown(
            "**Grade SHAP: G3 clinical groups**"
        )

        df = table(
            "grade_shap",
            "grade_shap_clinical_group_importance.csv",
        )

        st.dataframe(
            df.loc[df.grade_logit == 3]
            .sort_values(
                "mean_abs_shap",
                ascending=False,
            ),
            hide_index=True,
        )

    with c2:

        st.markdown(
            "**Survival SHAP: clinical groups**"
        )

        df = table(
            "survival_shap",
            "survival_shap_clinical_group_importance.csv",
        )

        st.dataframe(
            df.sort_values(
                "mean_abs_shap",
                ascending=False,
            ),
            hide_index=True,
        )

    st.caption(
        "IG and SHAP use different reference methods. "
        "MRI PCA attribution is not a voxelwise heatmap."
    )


# ============================================================
# PAGE 5 — CALIBRATION & ROBUSTNESS
# ============================================================

elif page == "Calibration & Robustness":

    st.subheader(
        "Grade probability diagnostics"
    )

    photo(
        "grade_cal",
        "reliability_diagrams.png",
    )

    photo(
        "grade_cal",
        "confidence_and_g3_cases.png",
    )

    photo(
        "grade_cal",
        "risk_coverage.png",
    )

    st.subheader(
        "Survival calibration and discrimination"
    )

    photo(
        "survival_cal",
        "survival_km_and_calibration.png",
    )

    horizons = table(
        "survival_cal",
        "survival_horizon_diagnostics.csv",
    )

    st.dataframe(
        horizons,
        hide_index=True,
    )

    st.caption(
        "Time units must be verified against the "
        "original survival dataset. These are "
        "exploratory validation results."
    )

    st.subheader(
        "Missing-modality robustness"
    )

    photo(
        "audit",
        "final_gate_robustness.png",
    )

    shifts = table(
        "audit",
        "gate_weight_shifts.csv",
    )

    st.dataframe(
        shifts,
        hide_index=True,
    )


# ============================================================
# PAGE 6 — AUDIT
# ============================================================

else:

    st.subheader(
        "Reproducibility and scientific limitations"
    )

    a, b = st.columns(2)

    a.success(
        "Notebook 45 cohort and audit checks passed"
    )

    b.success(
        "No additional test evaluation or model retraining"
    )

    st.json(audit)

    st.markdown(
        """
**Interpretation constraints**

- The 74 validation patients were previously involved in model development.
- G3 contains only seven reference cases.
- Segmentation illustrations cover three validation patients.
- Grad-CAM explains local patch scores and may show boundary effects.
- Learned gate weights are not calibrated probabilities of modality correctness.
- Some clinical predictors may not be available at initial imaging.
- SHAP, IG and Grad-CAM do not establish clinical causality.
- This prototype displays saved historical predictions, not new-patient inference.
"""
    )


st.divider()

st.caption(
    "Offline research dashboard · "
    "verified saved artifacts · clinical use prohibited"
)
