
"""Notebook 42: Consolidate locked-model XAI outputs from 41A–41F.

Reads saved validation results only.
No training, checkpoint loading, MRI loading, or test-set access.
Requires Notebook 41F to finish successfully.
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import f1_score, confusion_matrix
from lifelines.utils import concordance_index


ROOT = Path.home() / "Desktop" / "Project_Brain_Tumor"
BASE = ROOT / "results" / "xai"

PATHS = {
    "grade_ig": BASE / "grade_locked_41a",
    "survival_ig": BASE / "survival_locked_41b",
    "segmentation": BASE / "segmentation_locked_41c",
    "gradcam": BASE / "segmentation_locked_41d_gradcam",
    "grade_shap": BASE / "grade_locked_41e_shap",
    "survival_shap": BASE / "survival_locked_41f_shap",
}

OUT = BASE / "unified_locked_42"


def read_csv(component, filename):
    path = PATHS[component] / filename

    if not path.is_file():
        raise FileNotFoundError(
            f"Missing XAI output: {path}"
        )

    return pd.read_csv(path)


def patient_ids(df):
    if "subject_id" not in df.columns:
        raise KeyError("Missing subject_id column")

    ids = df["subject_id"].astype(str).str.strip()

    if ids.duplicated().any():
        raise RuntimeError("Duplicate subject IDs found")

    return set(ids)


def importance_plot(
    ax, df, feature_col, value_col, title
):
    selected = (
        df.nlargest(7, value_col)
        .sort_values(value_col)
    )

    ax.barh(
        selected[feature_col].astype(str),
        selected[value_col].astype(float),
    )

    ax.set_title(title, fontsize=10)
    ax.set_xlabel("Mean absolute attribution", fontsize=8)
    ax.tick_params(labelsize=8)


def main():
    print("=" * 78)
    print("NOTEBOOK 42 — UNIFIED LOCKED XAI ANALYSIS")
    print("=" * 78)
    print("Validation data only. No retraining or test access.")

    # Ensure 41F has generated its final metadata.
    metadata_path = (
        PATHS["survival_shap"]
        / "run_configuration.json"
    )

    if not metadata_path.exists():
        raise RuntimeError(
            "Notebook 41F has not completed. "
            "Finish survival SHAP before Notebook 42."
        )

    survival_metadata = json.loads(
        metadata_path.read_text()
    )

    if (
        survival_metadata.get("test_accessed") is not False
        or survival_metadata.get("retraining") is not False
    ):
        raise RuntimeError(
            "Unable to verify 41F provenance"
        )

    # ------------------------------------------------------------------
    # LOAD THE EXISTING XAI TABLES
    # ------------------------------------------------------------------

    grade_predictions = read_csv(
        "grade_ig",
        "grade_xai_validation_predictions.csv",
    )

    survival_predictions = read_csv(
        "survival_ig",
        "survival_xai_validation_risk_decomposition.csv",
    )

    grade_ig = read_csv(
        "grade_ig",
        "grade_xai_global_clinical_ig.csv",
    )

    survival_ig = read_csv(
        "survival_ig",
        "survival_xai_global_clinical_ig.csv",
    )

    grade_shap = read_csv(
        "grade_shap",
        "grade_shap_clinical_group_importance.csv",
    )

    survival_shap = read_csv(
        "survival_shap",
        "survival_shap_clinical_group_importance.csv",
    )

    grade_gates = read_csv(
        "grade_ig",
        "grade_xai_condition_summary.csv",
    )

    survival_gates = read_csv(
        "survival_ig",
        "survival_xai_condition_summary.csv",
    )

    segmentation = read_csv(
        "segmentation",
        "validation_case_metrics.csv",
    )

    ablation = read_csv(
        "segmentation",
        "modality_ablation_sensitivity.csv",
    )

    gradcam = read_csv(
        "gradcam",
        "gradcam_region_summary.csv",
    )

    gradcam_cases = read_csv(
        "gradcam",
        "gradcam_case_summary.csv",
    )

    survival_shap_patients = read_csv(
        "survival_shap",
        "survival_shap_modality_contributions.csv",
    )

    # ------------------------------------------------------------------
    # VALIDATION AND REPRODUCIBILITY CHECKS
    # ------------------------------------------------------------------

    grade_ids = patient_ids(grade_predictions)
    survival_ids = patient_ids(survival_predictions)

    if len(grade_ids) != 74 or len(survival_ids) != 74:
        raise RuntimeError(
            "Expected 74 grade and 74 survival validation patients"
        )

    if grade_ids != survival_ids:
        raise RuntimeError(
            "Grade and survival validation cohorts differ"
        )

    if patient_ids(survival_shap_patients) != survival_ids:
        raise RuntimeError(
            "41F survival patients differ from Notebook 41B"
        )

    if len(segmentation) != 3:
        raise RuntimeError(
            "Expected three selected segmentation cases"
        )

    if not patient_ids(segmentation).issubset(grade_ids):
        raise RuntimeError(
            "Segmentation cases are outside validation"
        )

    if patient_ids(gradcam_cases) != patient_ids(segmentation):
        raise RuntimeError(
            "41C and 41D use different patients"
        )

    if set(gradcam["region"]) != {"ET", "TC", "WT"}:
        raise RuntimeError(
            "ET, TC or WT Grad-CAM region missing"
        )

    if not (gradcam["status"] == "ok").all():
        raise RuntimeError(
            "Some Grad-CAM calculations failed"
        )

    # Compare 41B and 41F predictions directly.
    risk_comparison = survival_predictions[
        ["subject_id", "log_risk"]
    ].merge(
        survival_shap_patients[
            ["subject_id", "log_risk"]
        ],
        on="subject_id",
        suffixes=("_41b", "_41f"),
        validate="one_to_one",
    )

    max_risk_difference = float(
        (
            risk_comparison["log_risk_41b"]
            - risk_comparison["log_risk_41f"]
        ).abs().max()
    )

    if (
        len(risk_comparison) != 74
        or max_risk_difference > 1e-4
    ):
        raise RuntimeError(
            "Survival predictions do not reproduce 41B"
        )

    # Confirm SHAP arrays exist.
    for component, name in [
        ("grade_shap", "grade_shap_values.npz"),
        ("survival_shap", "survival_shap_values.npz"),
    ]:
        path = PATHS[component] / name

        with np.load(path, allow_pickle=False) as cache:
            if cache["shap_values"].shape[0] != 74:
                raise RuntimeError(
                    f"Invalid patient count in {path}"
                )

    print("All XAI cohort checks: PASSED")

    # ------------------------------------------------------------------
    # PERFORMANCE ON VALIDATION DATA
    # ------------------------------------------------------------------

    grade_macro_f1 = float(
        f1_score(
            grade_predictions["true_grade"],
            grade_predictions["predicted_grade"],
            labels=[2, 3, 4],
            average="macro",
            zero_division=0,
        )
    )

    grade_confusion = confusion_matrix(
        grade_predictions["true_grade"],
        grade_predictions["predicted_grade"],
        labels=[2, 3, 4],
    )

    survival_cindex = float(
        concordance_index(
            survival_predictions["os"],
            -survival_predictions["log_risk"],
            survival_predictions["event"],
        )
    )

    segmentation_means = segmentation[
        ["et_dice", "tc_dice", "wt_dice"]
    ].mean().to_dict()

    OUT.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # FIGURE 1: INTEGRATED GRADIENTS VS GRADIENT-SHAP
    # ------------------------------------------------------------------

    grade_g3_shap = grade_shap[
        grade_shap["grade_logit"] == 3
    ]

    if grade_g3_shap.empty:
        raise RuntimeError("Missing Grade 3 SHAP results")

    fig, axes = plt.subplots(
        2, 2, figsize=(13, 9)
    )

    importance_plot(
        axes[0, 0],
        grade_ig,
        "feature",
        "mean_absolute_ig_g3_logit",
        "Grade G3 — Integrated Gradients",
    )

    importance_plot(
        axes[0, 1],
        grade_g3_shap,
        "feature_group",
        "mean_abs_shap",
        "Grade G3 — Gradient-SHAP",
    )

    importance_plot(
        axes[1, 0],
        survival_ig,
        "feature",
        "mean_abs_ig",
        "Survival — Integrated Gradients",
    )

    importance_plot(
        axes[1, 1],
        survival_shap,
        "feature",
        "mean_abs_shap",
        "Survival — Gradient-SHAP",
    )

    fig.suptitle(
        "Clinical Feature Attribution: Locked Models",
        fontsize=14,
    )

    fig.tight_layout(rect=[0, 0, 1, 0.96])

    fig.savefig(
        OUT / "clinical_ig_vs_shap.png",
        dpi=170,
    )

    plt.close(fig)

    # ------------------------------------------------------------------
    # FIGURE 2: RELIABILITY-GATE COMPARISON
    # ------------------------------------------------------------------

    conditions = [
        "clean",
        "mri_degraded",
        "clinical_degraded",
        "mri_missing",
        "clinical_missing",
    ]

    gate_rows = []

    for task, data in [
        ("Grade", grade_gates),
        ("Survival", survival_gates),
    ]:
        indexed = data.set_index("condition")

        for condition in conditions:
            row = indexed.loc[condition]

            gate_rows.append({
                "task": task,
                "condition": condition,
                "alpha_mri": float(
                    row["alpha_mri_mean"]
                ),
                "alpha_clinical": float(
                    row["alpha_clinical_mean"]
                ),
            })

    gate_df = pd.DataFrame(gate_rows)

    gate_df.to_csv(
        OUT / "reliability_gate_comparison.csv",
        index=False,
    )

    fig, ax = plt.subplots(figsize=(9, 4.5))

    for task in ["Grade", "Survival"]:
        selected = gate_df[
            gate_df["task"] == task
        ].set_index("condition").loc[conditions]

        ax.plot(
            range(len(conditions)),
            selected["alpha_mri"],
            marker="o",
            label=task,
        )

    ax.set_xticks(
        range(len(conditions)),
        [s.replace("_", "\n") for s in conditions],
    )

    ax.set_ylabel("Mean MRI reliability-gate weight")
    ax.set_ylim(0, 1)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        OUT / "reliability_gate_comparison.png",
        dpi=170,
    )

    plt.close(fig)

    # ------------------------------------------------------------------
    # FIGURE 3: SEGMENTATION VALIDATION CASES
    # ------------------------------------------------------------------

    dice_data = segmentation.set_index(
        "subject_id"
    )[
        ["et_dice", "tc_dice", "wt_dice"]
    ]

    ax = dice_data.plot.bar(
        figsize=(9, 4.5),
        rot=0,
    )

    ax.set_ylim(0, 1)
    ax.set_ylabel("Dice coefficient")

    ax.set_title(
        "Swin UNETR — Three Selected Validation Cases"
    )

    ax.figure.tight_layout()

    ax.figure.savefig(
        OUT / "selected_segmentation_dice.png",
        dpi=170,
    )

    plt.close(ax.figure)

    # Preserve existing ablation and Grad-CAM tables.
    ablation.to_csv(
        OUT / "selected_modality_ablation.csv",
        index=False,
    )

    gradcam.to_csv(
        OUT / "selected_gradcam_summary.csv",
        index=False,
    )

    # ------------------------------------------------------------------
    # SAVE UNIFIED SUMMARY
    # ------------------------------------------------------------------

    summary = {
        "grade_validation_patients": 74,
        "survival_validation_patients": 74,
        "grade_validation_macro_f1": grade_macro_f1,
        "grade_confusion_matrix_g2_g3_g4": (
            grade_confusion.tolist()
        ),
        "survival_validation_cindex": survival_cindex,
        "survival_validation_events": int(
            survival_predictions["event"].sum()
        ),
        "selected_segmentation_patients": 3,
        "selected_segmentation_dice_means": (
            segmentation_means
        ),
        "gradcam_regions_completed": len(gradcam),
        "survival_prediction_max_difference": (
            max_risk_difference
        ),
        "frozen_test_accessed": False,
        "retraining": False,
        "limitations": [
            "Validation cohorts previously informed model development.",
            "Segmentation Dice figures cover only three cases.",
            "Integrated Gradients and SHAP use different baselines.",
            "MRI PCA attributions are not voxelwise saliency.",
            "Grad-CAM explains local segmentation patches.",
            "Some clinical features may be post-imaging.",
            "XAI attributions are not causal effects.",
        ],
    }

    (
        OUT / "validation_xai_summary.json"
    ).write_text(
        json.dumps(summary, indent=2)
    )

    report = [
        "# Unified Locked-Model XAI Results",
        "",
        "All analysis uses frozen-validation outputs only.",
        "",
        f"Grade validation Macro-F1: {grade_macro_f1:.4f}",
        f"Survival validation C-index: {survival_cindex:.4f}",
        "",
        "Selected segmentation cases (N=3):",
        f"ET Dice: {segmentation_means['et_dice']:.4f}",
        f"TC Dice: {segmentation_means['tc_dice']:.4f}",
        f"WT Dice: {segmentation_means['wt_dice']:.4f}",
        "",
        "Explanations include Integrated Gradients, "
        "Gradient-SHAP, modality reliability gates, "
        "Grad-CAM and modality ablation.",
        "",
        "Limitations: validation data are not independent "
        "test estimates; segmentation is only a three-case "
        "illustration; SHAP and IG reference distributions "
        "differ; MRI PCA values are not anatomical heatmaps.",
    ]

    (
        OUT / "xai_results_notes.md"
    ).write_text(
        "\n".join(report) + "\n"
    )

    print()
    print("Grade validation Macro-F1:", round(grade_macro_f1, 4))
    print("Survival validation C-index:", round(survival_cindex, 4))
    print("Selected segmentation Dice:", segmentation_means)
    print()
    print("Saved:", OUT)
    print("Original frozen TEST accessed: NO")
    print("Notebook 42 completed")


if __name__ == "__main__":
    main()
