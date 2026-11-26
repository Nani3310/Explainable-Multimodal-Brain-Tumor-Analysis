
"""Notebook 45 — Final robustness, calibration and XAI audit.

Reads saved outputs only.
No MRI volumes, neural checkpoints, training, or frozen-test data.
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path.home() / "Desktop" / "Project_Brain_Tumor"
XAI = ROOT / "results/xai"
OUT = XAI / "final_locked_45_audit"

FILES = {
    "grade_cal": XAI / "grade_locked_44a_calibration/calibration_summary.json",
    "grade_class": XAI / "grade_locked_44a_calibration/classwise_grade_diagnostics.csv",
    "grade_patient": XAI / "grade_locked_44a_calibration/validation_patient_uncertainty.csv",
    "survival_cal": XAI / "survival_locked_44b_calibration/run_configuration.json",
    "survival_horizons": XAI / "survival_locked_44b_calibration/survival_horizon_diagnostics.csv",
    "survival_risk": XAI / "survival_locked_44b_calibration/survival_validation_risk.csv",
    "grade_gate": XAI / "grade_locked_41a/grade_xai_condition_summary.csv",
    "survival_gate": XAI / "survival_locked_41b/survival_xai_condition_summary.csv",
    "segmentation": XAI / "segmentation_locked_41c/validation_case_metrics.csv",
    "ablation": XAI / "segmentation_locked_41c/modality_ablation_sensitivity.csv",
    "gradcam_cases": XAI / "segmentation_locked_41d_gradcam/gradcam_case_summary.csv",
    "grade_shap": XAI / "grade_locked_41e_shap/grade_shap_values.npz",
    "survival_shap": XAI / "survival_locked_41f_shap/survival_shap_values.npz",
}

CONDITIONS = [
    "clean",
    "mri_degraded",
    "clinical_degraded",
    "mri_missing",
    "clinical_missing",
]


def load_json(path):
    return json.loads(path.read_text())


def ensure_unique_ids(df, name, expected_n=None):
    if "subject_id" not in df:
        raise RuntimeError(f"{name}: subject_id missing")

    ids = df.subject_id.astype(str).str.strip()

    if ids.duplicated().any():
        raise RuntimeError(f"{name}: duplicate patient IDs")

    if expected_n is not None and len(ids) != expected_n:
        raise RuntimeError(
            f"{name}: expected {expected_n}, got {len(ids)}"
        )

    return set(ids)


def gate_summary(df, task):
    needed = {
        "condition",
        "alpha_mri_mean",
        "alpha_clinical_mean",
    }
    if not needed.issubset(df.columns):
        raise RuntimeError(
            f"{task} gate columns missing: {needed - set(df.columns)}"
        )

    if df.condition.duplicated().any():
        raise RuntimeError(f"{task}: duplicate gate conditions")

    if not set(CONDITIONS).issubset(set(df.condition)):
        raise RuntimeError(f"{task}: missing gate conditions")

    df = df.set_index("condition").loc[CONDITIONS]

    result = []
    for condition, row in df.iterrows():
        am = float(row.alpha_mri_mean)
        ac = float(row.alpha_clinical_mean)

        if not (
            np.isfinite(am)
            and np.isfinite(ac)
            and 0 <= am <= 1
            and 0 <= ac <= 1
            and abs(am + ac - 1) < 0.002
        ):
            raise RuntimeError(
                f"{task}: invalid reliability weights"
            )

        result.append({
            "task": task,
            "condition": condition,
            "alpha_mri": am,
            "alpha_clinical": ac,
            "delta_mri_from_clean": (
                am - float(df.loc["clean", "alpha_mri_mean"])
            ),
        })

    return pd.DataFrame(result)


def main():
    print("=" * 80)
    print("NOTEBOOK 45 — FINAL ROBUSTNESS AND CALIBRATION AUDIT")
    print("=" * 80)
    print("Saved validation outputs only. No inference, fitting or test access.")

    for name, path in FILES.items():
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {name}: {path}"
            )

    grade = load_json(FILES["grade_cal"])
    survival = load_json(FILES["survival_cal"])

    if grade.get("test_accessed") is not False:
        raise RuntimeError("Grade provenance check failed")
    if grade.get("model_retrained") is not False:
        raise RuntimeError("Grade retraining flag mismatch")

    if survival.get("test_accessed") is not False:
        raise RuntimeError("Survival provenance check failed")
    if survival.get("locked_risk_model_retrained") is not False:
        raise RuntimeError("Survival model flag mismatch")

    class_df = pd.read_csv(FILES["grade_class"])
    grade_df = pd.read_csv(FILES["grade_patient"])
    risk_df = pd.read_csv(FILES["survival_risk"])
    horizon_df = pd.read_csv(FILES["survival_horizons"])

    grade_ids = ensure_unique_ids(grade_df, "Grade", 74)
    survival_ids = ensure_unique_ids(risk_df, "Survival", 74)

    if grade_ids != survival_ids:
        raise RuntimeError("Grade/survival validation IDs differ")

    seg_df = pd.read_csv(FILES["segmentation"])
    cam_df = pd.read_csv(FILES["gradcam_cases"])
    ablation_df = pd.read_csv(FILES["ablation"])

    seg_ids = ensure_unique_ids(seg_df, "Segmentation", 3)
    cam_ids = ensure_unique_ids(cam_df, "Grad-CAM", 3)

    if seg_ids != cam_ids or not seg_ids.issubset(grade_ids):
        raise RuntimeError("41C and 41D cohorts do not match validation")

    for name in ["grade_shap", "survival_shap"]:
        with np.load(FILES[name], allow_pickle=False) as cache:
            if cache["shap_values"].shape[0] != 74:
                raise RuntimeError(f"Invalid {name} patient count")

    metrics = grade["metrics"]
    cindex = float(survival["harrell_cindex"])
    interval = survival["cindex_percentile_95_interval"]

    if abs(float(metrics["macro_f1"]) - 0.751852) > 0.0002:
        raise RuntimeError("Unexpected grade validation Macro-F1")

    if abs(cindex - 0.765743) > 0.0002:
        raise RuntimeError("Unexpected survival validation C-index")

    g3 = class_df.loc[class_df.grade == 3]
    if len(g3) != 1:
        raise RuntimeError("Missing G3 class diagnostics")

    if int(g3.iloc[0]["true_n"]) != 7:
        raise RuntimeError("Unexpected G3 count")

    if int(g3.iloc[0]["true_positive"]) != 2:
        raise RuntimeError("Unexpected G3 true positives")

    # Reliability gate shifts
    gates = pd.concat([
        gate_summary(
            pd.read_csv(FILES["grade_gate"]), "Grade"
        ),
        gate_summary(
            pd.read_csv(FILES["survival_gate"]), "Survival"
        ),
    ], ignore_index=True)

    # Survival horizon diagnostics
    necessary = {
        "horizon_original_time_units",
        "mean_predicted_event_probability",
        "observed_event_probability_KM",
        "IPCW_brier",
    }

    if not necessary.issubset(horizon_df.columns):
        raise RuntimeError("Missing survival horizon metrics")

    horizon_df["prediction_minus_observed"] = (
        horizon_df["mean_predicted_event_probability"]
        - horizon_df["observed_event_probability_KM"]
    )

    if len(horizon_df) != 3:
        raise RuntimeError("Expected three training-defined horizons")

    if (
        (horizon_df["mean_predicted_event_probability"] < 0).any()
        or (horizon_df["mean_predicted_event_probability"] > 1).any()
    ):
        raise RuntimeError("Invalid predicted event probabilities")

    if (
        (horizon_df["observed_event_probability_KM"] < 0).any()
        or (horizon_df["observed_event_probability_KM"] > 1).any()
    ):
        raise RuntimeError("Invalid KM event probabilities")

    # Save the consolidated numerical evidence
    OUT.mkdir(parents=True, exist_ok=True)
    gates.to_csv(OUT / "gate_weight_shifts.csv", index=False)
    horizon_df.to_csv(
        OUT / "survival_calibration_differences.csv",
        index=False
    )
    class_df.to_csv(
        OUT / "grade_classwise_metrics.csv",
        index=False
    )
    seg_df.to_csv(
        OUT / "three_case_segmentation_metrics.csv",
        index=False
    )
    ablation_df.to_csv(
        OUT / "three_case_modality_ablation.csv",
        index=False
    )

    # Figure 1: reliability gate shifts
    fig, ax = plt.subplots(figsize=(9, 4.6))

    for task in ("Grade", "Survival"):
        g = gates[gates.task == task].set_index("condition")
        ax.plot(
            range(len(CONDITIONS)),
            g.loc[CONDITIONS, "alpha_mri"],
            marker="o",
            label=task,
        )

    ax.set_xticks(
        range(len(CONDITIONS)),
        [c.replace("_", "\n") for c in CONDITIONS],
    )
    ax.set_ylim(0, 1)
    ax.set_ylabel("Mean MRI gate weight")
    ax.set_title("Adaptation to degraded and missing modality inputs")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUT / "final_gate_robustness.png", dpi=180)
    plt.close(fig)

    # Figure 2: survival predicted versus observed event risk
    fig, ax = plt.subplots(figsize=(8, 4.6))
    positions = np.arange(len(horizon_df))
    width = 0.36

    ax.bar(
        positions - width / 2,
        horizon_df["mean_predicted_event_probability"],
        width,
        label="Model prediction",
    )
    ax.bar(
        positions + width / 2,
        horizon_df["observed_event_probability_KM"],
        width,
        label="Observed (KM)",
    )

    ax.set_xticks(
        positions,
        [
            f"{x:g}"
            for x in horizon_df["horizon_original_time_units"]
        ],
    )
    ax.set_xlabel("Horizon (original dataset time units)")
    ax.set_ylabel("Event probability")
    ax.set_ylim(0, 1)
    ax.set_title("Exploratory survival calibration")
    ax.legend()
    fig.tight_layout()
    fig.savefig(
        OUT / "final_survival_calibration.png",
        dpi=180,
    )
    plt.close(fig)

    # Figure 3: grade classwise recall
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(
        [f"G{g}" for g in class_df.grade],
        class_df.recall.astype(float),
    )
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Recall")
    ax.set_title("Validation recall by tumor grade")
    for i, r in enumerate(class_df.itertuples()):
        ax.text(
            i,
            float(r.recall) + 0.025,
            f"{r.true_positive}/{r.true_n}",
            ha="center",
        )
    fig.tight_layout()
    fig.savefig(OUT / "final_grade_recall.png", dpi=180)
    plt.close(fig)

    summary = {
        "grade_validation_n": 74,
        "grade_accuracy": metrics["accuracy"],
        "grade_macro_f1": metrics["macro_f1"],
        "grade_ece_5": metrics["top_label_ece_5"],
        "grade_multiclass_brier": metrics["multiclass_brier_sum"],
        "g3_recall": float(g3.iloc[0].recall),
        "survival_validation_n": 74,
        "survival_validation_events": int(survival["validation_events"]),
        "survival_cindex": cindex,
        "survival_bootstrap_interval": interval,
        "survival_horizons": (
            horizon_df["horizon_original_time_units"].tolist()
        ),
        "segmentation_visualization_cases": 3,
        "segmentation_selected_means": {
            c: float(seg_df[c].mean())
            for c in ["et_dice", "tc_dice", "wt_dice"]
        },
        "limitations": [
            "Validation set participated in model development.",
            "G3 has seven positive validation examples.",
            "The segmentation explanation subset contains three patients.",
            "Survival calibration assumes a Cox-type baseline hazard.",
            "Bootstrap intervals do not remove selection bias.",
            "The full test cohort was not used for new model selection.",
            "Clinical predictor availability depends on prediction timing.",
        ],
        "new_model_training": False,
        "new_test_set_evaluation": False,
    }

    (OUT / "final_audit_summary.json").write_text(
        json.dumps(summary, indent=2)
    )

    report = [
        "# Final Robustness and Calibration Audit",
        "",
        "## Grade classification",
        f"- Validation Macro-F1: {metrics['macro_f1']:.4f}",
        f"- Accuracy: {metrics['accuracy']:.4f}",
        f"- ECE (5 bins): {metrics['top_label_ece_5']:.4f}",
        f"- Multiclass Brier: {metrics['multiclass_brier_sum']:.4f}",
        f"- G3 recall: {float(g3.iloc[0].recall):.4f}",
        "",
        "## Survival prediction",
        f"- Validation C-index: {cindex:.4f}",
        (
            f"- Bootstrap 95% interval: "
            f"[{interval[0]:.4f}, {interval[1]:.4f}]"
        ),
        "",
        "| Horizon | Predicted event | Observed KM event | IPCW Brier |",
        "|---:|---:|---:|---:|",
    ]

    for r in horizon_df.itertuples():
        report.append(
            f"| {r.horizon_original_time_units:g} "
            f"| {r.mean_predicted_event_probability:.4f} "
            f"| {r.observed_event_probability_KM:.4f} "
            f"| {r.IPCW_brier:.4f} |"
        )

    report.extend([
        "",
        "## Interpretation",
        "The gates shift modality weights under controlled input suppression.",
        "G3 remains the principal grade-classification weakness.",
        "Survival probabilities show horizon-dependent aggregate discrepancies.",
        "The three segmentation cases are illustrative, not population estimates.",
        "No locked neural model was retrained or evaluated on the test set.",
        "",
        "## Limitations",
        "Validation results are descriptive and are not independent test estimates.",
        "No external cohort was used in this audit.",
        "Grad-CAM localization and realistic missingness remain limitations.",
    ])

    (OUT / "final_audit_notes.md").write_text(
        "\n".join(report) + "\n"
    )

    print("All audit checks: PASSED")
    print(f"Grade Macro-F1: {metrics['macro_f1']:.4f}")
    print(f"Grade ECE: {metrics['top_label_ece_5']:.4f}")
    print(f"G3 recall: {float(g3.iloc[0].recall):.4f}")
    print(f"Survival C-index: {cindex:.4f}")
    print("Survival calibration differences:")
    print(
        horizon_df[
            [
                "horizon_original_time_units",
                "prediction_minus_observed",
                "IPCW_brier",
            ]
        ].to_string(index=False)
    )
    print("Output:", OUT)
    print("NO retraining. NO test access.")


if __name__ == "__main__":
    main()
