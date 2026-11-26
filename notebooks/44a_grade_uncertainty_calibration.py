
"""44A — Retrospective uncertainty/calibration audit of the LOCKED grade model.

Reads only saved, previously reproduced 41A validation probabilities.
No calibration fitting, checkpoint updates, training, MRI volumes, or test access.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, f1_score, confusion_matrix,
                             log_loss, balanced_accuracy_score)

ROOT = Path.home() / "Desktop" / "Project_Brain_Tumor"
SOURCE = ROOT / "results/xai/grade_locked_41a/grade_xai_validation_predictions.csv"
SOURCE_METADATA = ROOT / "results/xai/grade_locked_41a/grade_xai_metadata.json"
FROZEN_SPLIT = ROOT / "splits/validation_FROZEN.csv"
CHECKPOINT = ROOT / "models/mri_clinical_grade_degradation_aware_reliability_best.pth"
OUT = ROOT / "results/xai/grade_locked_44a_calibration"
GRADES = np.array([2, 3, 4])
SEED = 44
N_BOOT = 1000
EPS = 1e-12


def ece_bins(y, p, n_bins=5, kind="top_label"):
    """Equal-width bins; include the right-most value in final bin."""
    if kind == "top_label":
        confidence = p.max(axis=1)
        outcome = (p.argmax(axis=1) == y).astype(float)
    else:
        j = GRADES.tolist().index(int(kind))
        confidence = p[:, j]
        outcome = (y == j).astype(float)
    idx = np.minimum((confidence * n_bins).astype(int), n_bins - 1)
    rows = []
    total = len(y)
    weighted_error = 0.0
    for b in range(n_bins):
        sel = idx == b
        n = int(sel.sum())
        mean_conf = float(confidence[sel].mean()) if n else np.nan
        empirical = float(outcome[sel].mean()) if n else np.nan
        if n:
            weighted_error += (n / total) * abs(mean_conf - empirical)
        rows.append({
            "bin": b + 1,
            "lower_inclusive": b / n_bins,
            "upper_inclusive_only_last": (b + 1) / n_bins,
            "n": n,
            "mean_predicted_probability": mean_conf,
            "observed_frequency": empirical,
            "absolute_gap": abs(mean_conf - empirical) if n else np.nan,
        })
    return float(weighted_error), pd.DataFrame(rows)


def metrics(y, p):
    pred = p.argmax(axis=1)
    onehot = np.eye(3, dtype=float)[y]
    conf = p.max(axis=1)
    ece5, _ = ece_bins(y, p, 5)
    ece10, _ = ece_bins(y, p, 10)
    g3_ece, _ = ece_bins(y, p, 5, kind=3)
    return {
        "n": len(y),
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, labels=[0, 1, 2], average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "multiclass_brier_sum": float(np.mean(np.sum((p - onehot) ** 2, axis=1))),
        "multiclass_brier_mean_per_class": float(np.mean((p - onehot) ** 2)),
        "negative_log_likelihood": float(log_loss(y, p, labels=[0, 1, 2])),
        "top_label_ece_5": ece5,
        "top_label_ece_10": ece10,
        "g3_one_vs_rest_ece_5": g3_ece,
        "mean_confidence": float(conf.mean()),
        "mean_accuracy_minus_confidence": float((pred == y).mean() - conf.mean()),
    }


def bootstrap(y, p, repeats=N_BOOT):
    rng = np.random.default_rng(SEED)
    keys = ("accuracy", "macro_f1", "multiclass_brier_sum",
            "negative_log_likelihood", "top_label_ece_5")
    sample = {k: [] for k in keys}
    for _ in range(repeats):
        ids = rng.integers(0, len(y), len(y))
        m = metrics(y[ids], p[ids])
        for k in keys:
            sample[k].append(m[k])
    return {
        k: {"percentile_2_5": float(np.percentile(v, 2.5)),
            "percentile_97_5": float(np.percentile(v, 97.5))}
        for k, v in sample.items()
    }


def plot_reliability(ax, table, name):
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")
    shown = table[table.n > 0]
    ax.scatter(shown.mean_predicted_probability,
               shown.observed_frequency,
               s=shown.n.to_numpy() * 13 + 30, label="Nonempty bins")
    for r in shown.itertuples():
        ax.annotate(str(r.n), (r.mean_predicted_probability, r.observed_frequency),
                    xytext=(4, 5), textcoords="offset points", fontsize=8)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Average predicted probability")
    ax.set_ylabel("Observed frequency")
    ax.set_title(name)
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(alpha=.2)


def main():
    print("=" * 78)
    print("NOTEBOOK 44A — LOCKED GRADE UNCERTAINTY / CALIBRATION AUDIT")
    print("=" * 78)
    print("Reads previously verified 41A validation probabilities. No fitting or test access.")
    for item in [SOURCE, SOURCE_METADATA, FROZEN_SPLIT, CHECKPOINT]:
        if not item.exists():
            raise FileNotFoundError(item)
    provenance = json.loads(SOURCE_METADATA.read_text())
    if provenance.get("held_out_test_accessed") is not False or provenance.get("model_retrained") is not False:
        raise RuntimeError("41A provenance flags not validated")

    df = pd.read_csv(SOURCE)
    required = {"subject_id", "true_grade", "predicted_grade", "p_g2", "p_g3", "p_g4"}
    if not required.issubset(df.columns):
        raise RuntimeError(f"Missing columns: {required - set(df.columns)}")
    df["subject_id"] = df.subject_id.astype(str).str.strip()
    if len(df) != 74 or df.subject_id.duplicated().any():
        raise RuntimeError("Validation predictions are not 74 unique subjects")
    if not set(df.true_grade).issubset(set(GRADES)):
        raise RuntimeError("Unexpected true grade label")

    split = pd.read_csv(FROZEN_SPLIT)
    id_col = next((c for c in split.columns
                   if c.lower().replace(" ", "_").strip() in ("subject_id", "patient_id")), None)
    if id_col is None:
        raise RuntimeError("Frozen split missing patient ID column")
    frozen_ids = split[id_col].astype(str).str.strip().tolist()
    if len(frozen_ids) != 74 or set(frozen_ids) != set(df.subject_id):
        raise RuntimeError("The predictions do not exactly match the original frozen validation IDs")

    p = df[["p_g2", "p_g3", "p_g4"]].to_numpy(dtype=float)
    if not np.isfinite(p).all() or (p < -1e-7).any() or (p > 1 + 1e-7).any():
        raise RuntimeError("Invalid probability values")
    if not np.allclose(p.sum(axis=1), 1, atol=2e-5):
        raise RuntimeError("Saved class probabilities do not sum to one")
    p = np.clip(p, EPS, 1)
    p /= p.sum(axis=1, keepdims=True)
    y = df.true_grade.to_numpy(dtype=int) - 2
    predicted_grade = GRADES[p.argmax(axis=1)]
    if not np.array_equal(predicted_grade, df.predicted_grade.to_numpy(dtype=int)):
        raise RuntimeError("Saved predicted grades and probabilities disagree")
    score = metrics(y, p)
    if abs(score["macro_f1"] - 0.7519) > 0.00015:
        raise RuntimeError("Historical 41A Macro-F1 did not reproduce")
    print("Locked grade validation reproduction: PASSED (74/74)")

    OUT.mkdir(parents=True, exist_ok=True)
    b5, top5 = ece_bins(y, p, n_bins=5)
    _, top10 = ece_bins(y, p, n_bins=10)
    _, g3_bins = ece_bins(y, p, n_bins=5, kind=3)
    top5.to_csv(OUT / "top_label_reliability_5_bins.csv", index=False)
    top10.to_csv(OUT / "top_label_reliability_10_bins.csv", index=False)
    g3_bins.to_csv(OUT / "g3_one_vs_rest_reliability_5_bins.csv", index=False)

    confidence = p.max(axis=1)
    predicted = p.argmax(axis=1)
    true_p = p[np.arange(len(y)), y]
    entropy = -np.sum(p * np.log(p), axis=1) / np.log(3)
    sorted_p = np.sort(p, axis=1)
    margin = sorted_p[:, -1] - sorted_p[:, -2]
    onehot = np.eye(3)[y]
    per_case_brier = np.sum((p - onehot)**2, axis=1)
    out_patient = df[["subject_id", "true_grade", "predicted_grade", "p_g2", "p_g3", "p_g4"]].copy()
    out_patient["correct"] = (predicted == y).astype(int)
    out_patient["confidence"] = confidence
    out_patient["probability_of_true_grade"] = true_p
    out_patient["normalized_entropy"] = entropy
    out_patient["top_two_probability_margin"] = margin
    out_patient["case_multiclass_brier"] = per_case_brier
    out_patient.to_csv(OUT / "validation_patient_uncertainty.csv", index=False)

    class_rows = []
    for j, grade in enumerate(GRADES):
        actual = (y == j)
        predicted_this = (predicted == j)
        onevsrest_ece, _ = ece_bins(y, p, 5, kind=int(grade))
        class_rows.append({
            "grade": int(grade), "true_n": int(actual.sum()),
            "predicted_n": int(predicted_this.sum()),
            "true_positive": int((actual & predicted_this).sum()),
            "recall": float((actual & predicted_this).sum() / max(1, actual.sum())),
            "precision": float((actual & predicted_this).sum() / max(1, predicted_this.sum())),
            "mean_p_grade_for_actual_grade": float(p[actual, j].mean()),
            "one_vs_rest_brier": float(np.mean((p[:, j] - actual.astype(float)) ** 2)),
            "one_vs_rest_ece_5": float(onevsrest_ece),
        })
    classes = pd.DataFrame(class_rows)
    classes.to_csv(OUT / "classwise_grade_diagnostics.csv", index=False)

    # Highest-confidence retained patients; this does not define a clinically approved referral threshold.
    order = np.argsort(-confidence, kind="stable")
    coverage_rows = []
    for keep in [10, 20, 30, 40, 50, 60, 70, 74]:
        chosen = order[:keep]
        coverage_rows.append({
            "retained_n": keep, "coverage": keep/len(y),
            "minimum_retained_confidence": float(confidence[chosen].min()),
            "retained_accuracy": float((predicted[chosen] == y[chosen]).mean()),
            "retained_macro_f1": float(f1_score(y[chosen], predicted[chosen], labels=[0, 1, 2], average="macro", zero_division=0)),
            "retained_g3_n": int((y[chosen] == 1).sum()),
        })
    selective = pd.DataFrame(coverage_rows)
    selective.to_csv(OUT / "confidence_coverage_diagnostics.csv", index=False)

    ci = bootstrap(y, p)
    cm = confusion_matrix(y, predicted, labels=[0, 1, 2])
    pd.DataFrame(cm, index=["actual_G2", "actual_G3", "actual_G4"],
                 columns=["pred_G2", "pred_G3", "pred_G4"]).to_csv(OUT / "confusion_matrix.csv")

    fig, axs = plt.subplots(1, 2, figsize=(11, 4.7))
    plot_reliability(axs[0], top5, "Top-label reliability (5 equal-width bins)")
    plot_reliability(axs[1], g3_bins, "G3 vs rest reliability (5 bins)")
    fig.suptitle("Locked grade model | 74 frozen-validation patients", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "reliability_diagrams.png", dpi=180)
    plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(11, 4.5))
    axs[0].hist(confidence[predicted == y], bins=np.linspace(0,1,11), alpha=.7, label="Correct")
    axs[0].hist(confidence[predicted != y], bins=np.linspace(0,1,11), alpha=.65, label="Incorrect")
    axs[0].set_xlabel("Maximum predicted grade probability")
    axs[0].set_ylabel("Patient count")
    axs[0].set_title("Prediction confidence and correctness")
    axs[0].legend()
    axs[1].scatter(out_patient.loc[df.true_grade == 3, "p_g3"],
                   out_patient.loc[df.true_grade == 3, "confidence"],
                   marker="o", s=60)
    for row in out_patient[df.true_grade == 3].itertuples():
        axs[1].annotate(row.subject_id.split("-")[-1],
                        (row.p_g3, row.confidence), fontsize=8, xytext=(4,3), textcoords="offset points")
    axs[1].set_xlim(0,1)
    axs[1].set_ylim(0,1)
    axs[1].set_xlabel("Assigned G3 probability")
    axs[1].set_ylabel("Highest assigned probability")
    axs[1].set_title("Seven true G3 cases (labeled by patient suffix)")
    fig.tight_layout()
    fig.savefig(OUT / "confidence_and_g3_cases.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(selective.coverage, 1 - selective.retained_accuracy, marker="o")
    ax.set_xlabel("Fraction of patients retained (highest confidence first)")
    ax.set_ylabel("Observed error fraction")
    ax.set_title("Exploratory risk–coverage curve (no threshold fitted)")
    ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(OUT / "risk_coverage.png", dpi=180)
    plt.close(fig)

    meta = {
        "analysis": "Retrospective diagnostics only; no calibration parameters fitted",
        "cohort": "Original frozen development validation (n=74)",
        "source": str(SOURCE),
        "checkpoint_exists": CHECKPOINT.is_file(),
        "reproduced_41a_predictions": True,
        "metrics": score,
        "bootstrap_95_percentile_intervals": ci,
        "bootstrap_resamples": N_BOOT,
        "reliability_bin_warning": "5/10 bins with 74 cases can have sparse/empty cells",
        "g3_warning": "Only seven true G3 cases; subgroup metrics unstable",
        "brier_definition": "Mean per-patient sum over 3 squared probability errors; range 0 to 2",
        "test_accessed": False,
        "model_retrained": False,
        "calibration_fit_performed": False,
        "interpretation": "Descriptive in-sample validation audit; prior model selection used validation set; bootstrap does not remove this bias",
    }
    (OUT / "calibration_summary.json").write_text(json.dumps(meta, indent=2))
    print("Validation N:", len(y), "| class counts G2,G3,G4:", np.bincount(y, minlength=3).tolist())
    print("Confusion matrix G2,G3,G4:\n", cm)
    for k in ["accuracy", "macro_f1", "balanced_accuracy", "multiclass_brier_sum",
              "negative_log_likelihood", "top_label_ece_5", "top_label_ece_10", "g3_one_vs_rest_ece_5"]:
        print(f"{k}: {score[k]:.6f}")
    print("Classwise results:\n", classes.to_string(index=False))
    print("Saved:", OUT)
    print("NO model refitting. Original frozen TEST accessed: NO")


if __name__ == "__main__":
    main()
