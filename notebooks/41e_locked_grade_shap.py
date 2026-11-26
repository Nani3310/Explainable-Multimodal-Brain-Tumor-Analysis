
"""41E: Gradient-SHAP for the locked 35B grade model.

Uses the verified architecture and preprocessing from Notebook 41A.
No retraining, no test-set access, and no surrogate classifier.
"""

from pathlib import Path
import importlib.util
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import torch


ROOT = Path.home() / "Desktop" / "Project_Brain_Tumor"

OUT = ROOT / "results/xai/grade_locked_41e_shap"
OUT.mkdir(parents=True, exist_ok=True)

TRAIN_CACHE = ROOT / "results/mri_clinical_grade_train_mri_features.npz"
VAL_CACHE = ROOT / "results/mri_clinical_grade_validation_mri_features.npz"

PREPROCESSOR = ROOT / "models/mri_clinical_grade_simple_fusion_best.pkl"

CHECKPOINT = (
    ROOT
    / "models/mri_clinical_grade_degradation_aware_reliability_best.pth"
)

MASTER = ROOT / "clinical/UCSF_PDGM_Clean_495_Patient_Master.xlsx"

CHECK_41A = (
    ROOT
    / "results/xai/grade_locked_41a/grade_xai_validation_predictions.csv"
)

SEED = 42
N_BACKGROUND = 48
SHAP_SAMPLES = 200

np.random.seed(SEED)
torch.manual_seed(SEED)


# =============================================================================
# REUSE THE EXACT VERIFIED MODEL AND PREPROCESSING FROM NOTEBOOK 41A
# =============================================================================

source_41a = Path(__file__).with_name("41a_locked_grade_xai.py")

spec = importlib.util.spec_from_file_location("grade_41a", source_41a)
ref = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ref)


def read_cache(path, expected_count):
    with np.load(path, allow_pickle=True) as f:
        assert {"subject_id", "features", "grade"}.issubset(f.files)

        subjects = [str(s).strip() for s in f["subject_id"]]
        mri = np.asarray(f["features"], dtype=np.float64)
        grade = np.asarray(f["grade"], dtype=int)

    if len(subjects) != expected_count:
        raise RuntimeError(f"Unexpected patient count in {path}")

    if len(set(subjects)) != expected_count:
        raise RuntimeError(f"Duplicate subject IDs in {path}")

    return subjects, mri, grade


def make_inputs(pack, master, subjects, raw_mri, numeric, categorical):
    clinical = ref.clinical_data(
        master, subjects, numeric, categorical
    )

    mri = pack["mri_pca"].transform(
        pack["mri_scaler"].transform(raw_mri)
    )

    clinical_encoded = np.asarray(
        pack["clinical_preprocessor"].transform(
            clinical[numeric + categorical]
        ),
        dtype=np.float64,
    )

    mri_dim = mri.shape[1]

    joined = pack["fusion_scaler"].transform(
        np.concatenate([mri, clinical_encoded], axis=1)
    )

    return np.asarray(joined, dtype=np.float32), mri_dim


# =============================================================================
# WRAPPER: RETURN GRADE LOGITS FOR SHAP
# =============================================================================

class LogitWrapper(torch.nn.Module):
    def __init__(self, locked_model, mri_dim):
        super().__init__()
        self.model = locked_model
        self.mri_dim = mri_dim

    def forward(self, x):
        logits, _, _, _ = self.model(
            x[:, :self.mri_dim],
            x[:, self.mri_dim:],
        )
        return logits


def normalize_shap_output(values, n, p):
    # Older SHAP versions may return one array per output class.
    if isinstance(values, list):
        if len(values) != 3:
            raise RuntimeError("Unexpected SHAP output list")

        values = np.stack(values, axis=-1)

    values = np.asarray(values, dtype=np.float64)

    if values.shape != (n, p, 3):
        raise RuntimeError(
            f"Unexpected SHAP shape {values.shape}; expected {(n, p, 3)}"
        )

    if not np.isfinite(values).all():
        raise RuntimeError("SHAP returned NaN or infinite values")

    return values


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("=" * 88)
    print("NOTEBOOK 41E — LOCKED GRADE MODEL GRADIENT-SHAP")
    print("=" * 88)
    print("No retraining. Original frozen TEST untouched.")

    required = [
        TRAIN_CACHE, VAL_CACHE, PREPROCESSOR,
        CHECKPOINT, MASTER, source_41a, CHECK_41A,
    ]

    for path in required:
        if not path.exists():
            raise FileNotFoundError(path)

    pack = joblib.load(PREPROCESSOR)

    numeric = list(pack["clinical_numeric_features"])
    categorical = list(pack["clinical_categorical_features"])

    master = pd.read_excel(
        MASTER, sheet_name="Patient_Master_495"
    )

    train_ids, train_raw, _ = read_cache(TRAIN_CACHE, 346)
    val_ids, val_raw, val_grades = read_cache(VAL_CACHE, 74)

    if set(train_ids) & set(val_ids):
        raise RuntimeError("Training and validation patients overlap")

    X_train, mri_dim = make_inputs(
        pack, master, train_ids, train_raw, numeric, categorical
    )

    X_val, mri_dim2 = make_inputs(
        pack, master, val_ids, val_raw, numeric, categorical
    )

    assert mri_dim == mri_dim2

    clinical_dim = X_val.shape[1] - mri_dim

    groups = ref.clinical_groups(
        pack["clinical_preprocessor"],
        numeric,
        categorical,
        clinical_dim,
    )

    # -------------------------------------------------------------------------
    # LOAD LOCKED CHECKPOINT
    # -------------------------------------------------------------------------

    ckpt = torch.load(
        CHECKPOINT, map_location="cpu", weights_only=False
    )

    model = ref.DegradationAwareReliabilityNet(
        mri_dim, clinical_dim
    )

    model.load_state_dict(
        ckpt["model_state_dict"], strict=True
    )
    model.eval()

    wrapped = LogitWrapper(model, mri_dim).eval()

    # -------------------------------------------------------------------------
    # VERIFY AGAINST NOTEBOOK 41A
    # -------------------------------------------------------------------------

    with torch.no_grad():
        logits = wrapped(torch.from_numpy(X_val)).numpy()
        predicted = logits.argmax(axis=1) + 2

    prior = (
        pd.read_csv(CHECK_41A)
        .set_index("subject_id")
        .reindex(val_ids)
    )

    if prior.predicted_grade.isna().any():
        raise RuntimeError("41A saved predictions missing subjects")

    if not np.array_equal(
        predicted,
        prior.predicted_grade.to_numpy().astype(int),
    ):
        raise RuntimeError(
            "Notebook 41E predictions do not reproduce Notebook 41A"
        )

    print("Locked prediction reproduction: PASSED (74/74)")

    # -------------------------------------------------------------------------
    # TRAINING BACKGROUND FOR SHAP
    # -------------------------------------------------------------------------

    rng = np.random.default_rng(SEED)

    background_idx = np.sort(
        rng.choice(
            len(train_ids),
            size=N_BACKGROUND,
            replace=False,
        )
    )

    background = torch.from_numpy(X_train[background_idx])
    explained = torch.from_numpy(X_val)

    print(
        f"Background: {len(background)} training patients"
    )
    print(
        f"Explaining: {len(explained)} validation patients"
    )

    # -------------------------------------------------------------------------
    # SHAP
    # -------------------------------------------------------------------------

    print("Computing Gradient-SHAP for G2, G3, G4 logits...")

    explainer = shap.GradientExplainer(
        wrapped,
        background,
        batch_size=32,
    )

    values = explainer.shap_values(
        explained,
        nsamples=SHAP_SAMPLES,
        rseed=SEED,
    )

    phi = normalize_shap_output(
        values,
        len(val_ids),
        X_val.shape[1],
    )

    with torch.no_grad():
        base_logits = (
            wrapped(background)
            .mean(dim=0)
            .numpy()
        )

    completeness = np.abs(
        base_logits[None, :]
        + phi.sum(axis=1)
        - logits
    )

    print(
        "Approximate mean absolute additivity residual:",
        round(float(completeness.mean()), 5),
    )

    # -------------------------------------------------------------------------
    # FEATURE NAMES
    # -------------------------------------------------------------------------

    try:
        clinical_names = list(
            pack["clinical_preprocessor"].get_feature_names_out()
        )
    except Exception:
        clinical_names = [
            f"clinical_encoded_{i:02d}"
            for i in range(clinical_dim)
        ]

    feature_names = (
        [f"MRI_PC_{i + 1:02d}" for i in range(mri_dim)]
        + clinical_names
    )

    assert len(feature_names) == X_val.shape[1]

    # Save all SHAP values compactly.
    np.savez_compressed(
        OUT / "grade_shap_values.npz",
        subject_id=np.asarray(val_ids),
        shap_values=phi.astype(np.float32),
        input_features=X_val,
        base_logits=base_logits,
    )

    # -------------------------------------------------------------------------
    # GROUPED CLINICAL SHAP
    # -------------------------------------------------------------------------

    clinical_rows = []

    for class_index, grade in enumerate([2, 3, 4]):
        for name, indices in groups.items():

            # Sum signed SHAP contributions across one-hot columns
            # belonging to the same original clinical feature.
            grouped = phi[
                :,
                mri_dim + np.asarray(indices),
                class_index,
            ].sum(axis=1)

            clinical_rows.append({
                "grade_logit": grade,
                "feature_group": name,
                "mean_abs_shap": float(np.abs(grouped).mean()),
                "mean_signed_shap": float(grouped.mean()),
            })

    clinical_importance = pd.DataFrame(clinical_rows)

    clinical_importance.to_csv(
        OUT / "grade_shap_clinical_group_importance.csv",
        index=False,
    )

    # -------------------------------------------------------------------------
    # MRI PCA IMPORTANCE
    # -------------------------------------------------------------------------

    mri_rows = []

    for j in range(mri_dim):
        for k, grade in enumerate([2, 3, 4]):
            mri_rows.append({
                "grade_logit": grade,
                "feature": feature_names[j],
                "mean_abs_shap": float(
                    np.abs(phi[:, j, k]).mean()
                ),
            })

    pd.DataFrame(mri_rows).to_csv(
        OUT / "grade_shap_mri_pca_importance.csv",
        index=False,
    )

    # -------------------------------------------------------------------------
    # GLOBAL SHAP FIGURES
    # -------------------------------------------------------------------------

    for k, grade in enumerate([2, 3, 4]):

        data = clinical_importance[
            clinical_importance.grade_logit == grade
        ].sort_values("mean_abs_shap")

        fig, ax = plt.subplots(figsize=(8, 4.5))

        ax.barh(
            data.feature_group,
            data.mean_abs_shap,
        )

        ax.set_xlabel(
            "Mean |grouped Gradient-SHAP| (logit units)"
        )

        ax.set_title(
            f"Clinical SHAP — G{grade} logit | Validation N=74"
        )

        fig.tight_layout()

        fig.savefig(
            OUT / f"grade_g{grade}_clinical_shap_bar.png",
            dpi=170,
        )

        plt.close(fig)

        # Beeswarm for transformed clinical coordinates.
        # Interpret original categorical features using grouped bars.
        shap.summary_plot(
            phi[:, mri_dim:, k],
            X_val[:, mri_dim:],
            feature_names=clinical_names,
            max_display=15,
            show=False,
        )

        plt.title(
            f"G{grade} — Transformed Clinical SHAP"
        )

        plt.tight_layout()

        plt.savefig(
            OUT / f"grade_g{grade}_clinical_beeswarm.png",
            dpi=170,
            bbox_inches="tight",
        )

        plt.close("all")

    # -------------------------------------------------------------------------
    # LOCAL WATERFALL EXPLANATIONS
    # -------------------------------------------------------------------------

    chosen = []

    for grade in [2, 3, 4]:
        candidates = np.where(
            (val_grades == grade)
            & (predicted == grade)
        )[0]

        if candidates.size:
            chosen.append(int(candidates[0]))

    incorrect_g3 = np.where(
        (val_grades == 3)
        & (predicted != 3)
    )[0]

    if incorrect_g3.size:
        chosen.append(int(incorrect_g3[0]))

    local_rows = []

    for i in dict.fromkeys(chosen):
        k = int(predicted[i] - 2)

        explanation = shap.Explanation(
            values=phi[i, :, k],
            base_values=float(base_logits[k]),
            data=X_val[i],
            feature_names=feature_names,
        )

        shap.plots.waterfall(
            explanation,
            max_display=16,
            show=False,
        )

        plt.tight_layout()

        plt.savefig(
            OUT
            / f"{val_ids[i]}_pred_G{predicted[i]}_waterfall.png",
            dpi=170,
            bbox_inches="tight",
        )

        plt.close("all")

        local_rows.append({
            "subject_id": val_ids[i],
            "true_grade": int(val_grades[i]),
            "predicted_grade": int(predicted[i]),
            "target_logit": float(logits[i, k]),
        })

    pd.DataFrame(local_rows).to_csv(
        OUT / "grade_shap_representative_cases.csv",
        index=False,
    )

    # -------------------------------------------------------------------------
    # METADATA
    # -------------------------------------------------------------------------

    metadata = {
        "checkpoint": str(CHECKPOINT),
        "explainer": (
            "shap.GradientExplainer, expected gradients, "
            "approximate SHAP"
        ),
        "output": "Raw G2/G3/G4 logits, not probabilities",
        "background": (
            f"{N_BACKGROUND} randomly selected frozen "
            f"training patients; seed={SEED}"
        ),
        "explained": "All 74 frozen validation subjects",
        "shap_samples": SHAP_SAMPLES,
        "mean_abs_additivity_residual_logit": float(
            completeness.mean()
        ),
        "test_accessed": False,
        "model_retrained": False,
        "caveats": [
            "SHAP depends on the training-background distribution.",
            "MRI PCA features are not spatial tumor voxels.",
            "Categorical one-hot SHAP values are grouped by signed sum.",
            "Correlated features can share attribution.",
            "SHAP contributions do not establish causality.",
            "Validation subjects participated in earlier model selection.",
        ],
    }

    (
        OUT / "run_configuration.json"
    ).write_text(json.dumps(metadata, indent=2))

    print()
    print("Top grouped clinical SHAP features for G3:")

    print(
        clinical_importance[
            clinical_importance.grade_logit == 3
        ]
        .sort_values(
            "mean_abs_shap",
            ascending=False,
        )
        .to_string(index=False)
    )

    print()
    print("Saved:", OUT)
    print("Original frozen TEST accessed: NO")
    print("Model retraining: NO")
    print("NOTEBOOK 41E COMPLETE")


if __name__ == "__main__":
    main()
