
"""Notebook 41F: Gradient-SHAP for the locked reliability-gated Cox model.

Reuses the exact architecture and preprocessing from Notebook 41B.
Uses frozen training patients as the SHAP reference background.
Explains the original 74 validation patients only.
No retraining. No original frozen-test access.
"""

from pathlib import Path
import importlib.util
import json
import warnings

import joblib
import numpy as np
import pandas as pd
import torch
import shap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from lifelines.utils import concordance_index


# =============================================================================
# CONFIGURATION
# =============================================================================

ROOT = Path.home() / "Desktop/Project_Brain_Tumor"

SOURCE_41B = ROOT / "notebooks/41b_locked_survival_xai.py"

VAL_CACHE = (
    ROOT / "results/mri_survival_validation_swin_roi_features.npz"
)

TRAIN_CACHE = (
    ROOT / "results/mri_survival_train_swin_roi_features.npz"
)

MASTER = (
    ROOT / "clinical/UCSF_PDGM_Clean_495_Patient_Master.xlsx"
)

PREPROCESSOR = (
    ROOT / "models/mri_clinical_survival_simple_fusion_best.pkl"
)

CHECKPOINT = (
    ROOT / "models/mri_clinical_survival_reliability_cox_best.pth"
)

PRIOR_41B = (
    ROOT
    / "results/xai/survival_locked_41b"
    / "survival_xai_validation_risk_decomposition.csv"
)

OUT = ROOT / "results/xai/survival_locked_41f_shap"

SEED = 42
BACKGROUND_N = 48
SHAP_SAMPLES = 200


# =============================================================================
# LOAD TRAINING REFERENCE CACHE
# =============================================================================

def get_train_cache():

    if TRAIN_CACHE.exists():
        return TRAIN_CACHE

    candidates = sorted(set(
        ROOT.glob("results/*survival*train*features*.npz")
    ))

    candidates = [
        p for p in candidates
        if "test" not in p.name.lower()
        and "val" not in p.name.lower()
    ]

    if len(candidates) != 1:
        raise FileNotFoundError(
            f"Expected training cache: {TRAIN_CACHE}\n"
            f"Alternative candidates: {candidates}\n"
            "Set TRAIN_CACHE to the original training feature cache."
        )

    return candidates[0]



def load_cache(path, expected=None):
    with np.load(path, allow_pickle=True) as f:
        required = {"subject_id", "features"}
        if not required.issubset(f.files):
            raise KeyError(
                f"{path} missing {required - set(f.files)}"
            )

        subjects = [
            str(v).strip() for v in f["subject_id"]
        ]

        features = np.asarray(
            f["features"], dtype=np.float64
        )

        outcomes = None
        if {"os", "event"}.issubset(f.files):
            outcomes = (
                np.asarray(f["os"], dtype=float),
                np.asarray(f["event"], dtype=int),
            )

    if len(set(subjects)) != len(subjects):
        raise RuntimeError(
            f"Duplicate patients found in {path}"
        )

    if expected is not None and len(subjects) != expected:
        raise RuntimeError(
            f"Expected {expected}, found {len(subjects)} in {path}"
        )

    if features.shape[0] != len(subjects):
        raise RuntimeError(
            "Feature/patient count mismatch"
        )

    if not np.isfinite(features).all():
        raise RuntimeError("Non-finite MRI features")

    return subjects, features, outcomes



def check_split_file(path, ids):
    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)

    names = {
        c.lower().replace(" ", "_"): c
        for c in df.columns
    }

    column = names.get(
        "subject_id", names.get("patient_id")
    )

    if column is None:
        raise KeyError(
            f"No subject ID column in {path}"
        )

    frozen = set(
        df[column].astype(str).str.strip()
    )

    extra = set(ids) - frozen

    if extra:
        raise RuntimeError(
            f"{len(extra)} patients are outside frozen split: "
            f"{sorted(extra)[:5]}"
        )


def fuse_inputs(
    bundle,
    master,
    subjects,
    raw_features,
    numeric,
    categorical,
    ref,
):

    clinical = ref.clinical_data(
        master,
        subjects,
        numeric,
        categorical,
    )

    mri = bundle["mri_pca"].transform(
        bundle["mri_scaler"].transform(raw_features)
    )

    clinical_features = np.asarray(
        bundle["clinical_preprocessor"].transform(
            clinical[numeric + categorical]
        ),
        dtype=np.float64,
    )

    combined = np.concatenate(
        [mri, clinical_features],
        axis=1,
    )

    combined = bundle["fusion_scaler"].transform(
        combined
    )

    if not np.isfinite(combined).all():
        raise RuntimeError(
            "Transformed inputs contain NaN or infinity."
        )

    return (
        np.asarray(combined, dtype=np.float32),
        mri.shape[1],
        clinical_features.shape[1],
    )


# =============================================================================
# EXACT LOCKED COX RISK AS SHAP OUTPUT
# =============================================================================

class LockedCoxLogRisk(torch.nn.Module):

    def __init__(self, model, mri_dim):
        super().__init__()

        self.model = model
        self.mri_dim = mri_dim

    def forward(self, combined):

        risk, *_ = self.model(
            combined[:, :self.mri_dim],
            combined[:, self.mri_dim:],
        )

        return risk.unsqueeze(1)


def normalize_shap(values, n, p):

    if isinstance(values, list):

        if len(values) != 1:
            raise RuntimeError(
                "Expected one Cox log-risk output."
            )

        values = values[0]

    values = np.asarray(
        values,
        dtype=np.float64,
    )

    if values.shape == (n, p, 1):
        values = values[:, :, 0]

    if values.shape != (n, p):
        raise RuntimeError(
            f"Unexpected SHAP dimensions: {values.shape}"
        )

    if not np.isfinite(values).all():
        raise RuntimeError(
            "SHAP returned non-finite values."
        )

    return values


# =============================================================================
# VISUALIZATION HELPERS
# =============================================================================

def save_bar(
    df,
    feature_column,
    filename,
    title,
):

    selected = (
        df.sort_values(
            "mean_abs_shap",
            ascending=False,
        )
        .head(14)
        .sort_values("mean_abs_shap")
    )

    fig, ax = plt.subplots(
        figsize=(
            9,
            max(4.0, 0.43 * len(selected) + 1.2),
        )
    )

    ax.barh(
        selected[feature_column].astype(str),
        selected["mean_abs_shap"],
    )

    ax.set_xlabel(
        "Mean |Gradient-SHAP| (Cox log-risk units)"
    )

    ax.set_title(title)

    fig.tight_layout()

    fig.savefig(
        OUT / filename,
        dpi=170,
    )

    plt.close(fig)


def save_beeswarm(
    shap_values,
    inputs,
    feature_names,
    filename,
    title,
):

    with warnings.catch_warnings():

        warnings.filterwarnings(
            "ignore",
            message="The NumPy global RNG was seeded.*",
            category=FutureWarning,
        )

        shap.summary_plot(
            shap_values,
            inputs,
            feature_names=feature_names,
            max_display=15,
            show=False,
        )

    plt.title(title)
    plt.tight_layout()

    plt.savefig(
        OUT / filename,
        dpi=170,
        bbox_inches="tight",
    )

    plt.close("all")


# =============================================================================
# MAIN
# =============================================================================

def main():

    print("=" * 86)
    print(
        "NOTEBOOK 41F — LOCKED COX SURVIVAL GRADIENT-SHAP"
    )
    print("=" * 86)

    print(
        "No retraining | No original frozen TEST | "
        "74 validation subjects"
    )

    required_files = [
        SOURCE_41B,
        VAL_CACHE,
        PREPROCESSOR,
        MASTER,
        CHECKPOINT,
        PRIOR_41B,
    ]

    for path in required_files:
        if not path.exists():
            raise FileNotFoundError(path)

    train_path = get_train_cache()

    print(
        "Training MRI reference cache:",
        train_path,
    )

    # -------------------------------------------------------------------------
    # IMPORT VERIFIED NOTEBOOK 41B ARCHITECTURE
    # -------------------------------------------------------------------------

    spec = importlib.util.spec_from_file_location(
        "locked_survival_41b",
        SOURCE_41B,
    )

    ref = importlib.util.module_from_spec(spec)

    spec.loader.exec_module(ref)

    # -------------------------------------------------------------------------
    # LOAD TRAINING AND VALIDATION COHORTS
    # -------------------------------------------------------------------------


    # Use the exact survival cohort from locked Notebook 37B.
    survival_index_path = (
        ROOT / "clinical_processed/mri_survival_index.csv"
    )

    survival_index = pd.read_csv(survival_index_path)

    survival_index["subject_id"] = (
        survival_index["subject_id"]
        .astype(str).str.strip()
    )

    expected_train = (
        survival_index.loc[
            survival_index["split"] == "train",
            "subject_id",
        ].tolist()
    )

    expected_val = (
        survival_index.loc[
            survival_index["split"] == "validation",
            "subject_id",
        ].tolist()
    )

    train_ids, train_raw, _ = load_cache(
        train_path, expected=len(expected_train)
    )

    val_ids, val_raw, validation_outcomes = load_cache(
        VAL_CACHE, expected=len(expected_val)
    )

    print("Survival train patients:", len(train_ids))
    print("Survival validation patients:", len(val_ids))

    if train_ids != expected_train:
        raise RuntimeError(
            "Training cache differs from locked "
            "Notebook 37B survival index"
        )

    if val_ids != expected_val:
        raise RuntimeError(
            "Validation cache differs from locked "
            "Notebook 37B survival index"
        )

    if len(val_ids) != 74:
        raise RuntimeError(
            "Expected 74 validation patients"
        )

    if set(train_ids) & set(val_ids):
        raise RuntimeError("Train/validation overlap")

    # Also verify membership in original frozen MRI splits.
    check_split_file(
        ROOT / "splits/train_FROZEN.csv", train_ids
    )

    check_split_file(
        ROOT / "splits/validation_FROZEN.csv", val_ids
    )

    print("Locked survival cohort verification: PASSED")

    # -------------------------------------------------------------------------
    # LOAD PREPROCESSOR
    # -------------------------------------------------------------------------

    bundle = joblib.load(PREPROCESSOR)

    numeric = list(
        bundle["clinical_numeric_features"]
    )

    categorical = list(
        bundle["clinical_categorical_features"]
    )

    master = pd.read_excel(
        MASTER,
        sheet_name="Patient_Master_495",
    )

    train_x, mri_dim, clin_dim = fuse_inputs(
        bundle,
        master,
        train_ids,
        train_raw,
        numeric,
        categorical,
        ref,
    )

    val_x, mri_dim2, clin_dim2 = fuse_inputs(
        bundle,
        master,
        val_ids,
        val_raw,
        numeric,
        categorical,
        ref,
    )

    assert (mri_dim, clin_dim) == (
        mri_dim2,
        clin_dim2,
    )

    # -------------------------------------------------------------------------
    # LOAD LOCKED RELIABILITY-GATED COX MODEL
    # -------------------------------------------------------------------------

    checkpoint = torch.load(
        CHECKPOINT,
        map_location="cpu",
        weights_only=False,
    )

    if "cox_coefficients" in checkpoint:

        beta = np.asarray(
            checkpoint["cox_coefficients"]
        ).ravel()

    else:

        cox = next(
            (
                bundle[k]
                for k in [
                    "cox_model",
                    "model",
                    "best_model",
                    "coxph_model",
                    "coxph",
                ]
                if k in bundle
            ),
            None,
        )

        if cox is None:
            raise RuntimeError(
                "Locked Cox coefficients not found."
            )

        beta = np.asarray(cox.params_).ravel()

    if len(beta) != mri_dim + clin_dim:
        raise RuntimeError(
            "Cox coefficient dimension mismatch."
        )

    model = ref.ReliabilityCoxFusion(
        mri_dim,
        clin_dim,
        beta[:mri_dim],
        beta[mri_dim:],
    )

    historical = checkpoint["model_state_dict"]

    expected_keys = (
        set(model.state_dict())
        - {"beta_mri", "beta_clinical"}
    )

    if set(historical) != expected_keys:
        raise RuntimeError(
            "Locked model architecture does not match 41B."
        )

    model.load_state_dict(
        {
            **historical,
            "beta_mri": model.beta_mri,
            "beta_clinical": model.beta_clinical,
        },
        strict=True,
    )

    model.eval()

    wrapped = LockedCoxLogRisk(
        model,
        mri_dim,
    ).eval()

    # -------------------------------------------------------------------------
    # VALIDATE AGAINST NOTEBOOK 41B
    # -------------------------------------------------------------------------

    with torch.no_grad():

        val_risk = (
            wrapped(torch.from_numpy(val_x))
            .squeeze(1)
            .numpy()
        )

    prior = pd.read_csv(PRIOR_41B)

    prior["subject_id"] = (
        prior["subject_id"]
        .astype(str)
        .str.strip()
    )

    prior = (
        prior.set_index("subject_id")
        .reindex(val_ids)
    )

    if prior["log_risk"].isna().any():
        raise RuntimeError(
            "41B reference predictions missing."
        )

    difference = float(
        np.max(
            np.abs(
                prior["log_risk"].to_numpy()
                - val_risk
            )
        )
    )

    if difference > 1e-4:
        raise RuntimeError(
            f"Historical model mismatch: {difference}"
        )

    print(
        "41B prediction reproduction: PASSED (74/74)"
    )

    print(
        f"Maximum risk difference: {difference:.8f}"
    )


    # Recover survival outcomes from the verified validation cache.
    if validation_outcomes is None:
        raise RuntimeError(
            "Validation cache does not contain os/event outcomes."
        )

    os_time, events = validation_outcomes

    if len(os_time) != len(val_ids):
        raise RuntimeError("Survival outcome length mismatch")

    if not np.isfinite(os_time).all():
        raise RuntimeError("Invalid survival times")

    if not np.isin(events, [0, 1]).all():
        raise RuntimeError("Invalid survival event labels")

    cindex = concordance_index(
        os_time,
        -val_risk,
        events,
    )

    print(
        f"Validation C-index: {cindex:.4f}"
    )

    print(
        f"Observed events: {int(events.sum())}"
    )

    # -------------------------------------------------------------------------
    # SELECT TRAINING-ONLY SHAP BACKGROUND
    # -------------------------------------------------------------------------

    OUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    rng = np.random.default_rng(SEED)

    background_indices = np.sort(
        rng.choice(
            len(train_ids),
            size=BACKGROUND_N,
            replace=False,
        )
    )

    background = torch.from_numpy(
        train_x[background_indices]
    )

    explained = torch.from_numpy(val_x)

    # -------------------------------------------------------------------------
    # COMPUTE SHAP
    # -------------------------------------------------------------------------

    print()
    print(
        "Computing Gradient-SHAP for Cox log-risk..."
    )

    print(
        f"Background: {BACKGROUND_N} training patients"
    )

    print(
        f"Explained: {len(val_ids)} validation patients"
    )

    explainer = shap.GradientExplainer(
        wrapped,
        background,
        batch_size=32,
    )

    with warnings.catch_warnings():

        warnings.filterwarnings(
            "ignore",
            message="The NumPy global RNG was seeded.*",
            category=FutureWarning,
        )

        raw_phi = explainer.shap_values(
            explained,
            nsamples=SHAP_SAMPLES,
            rseed=SEED,
        )

    phi = normalize_shap(
        raw_phi,
        len(val_ids),
        val_x.shape[1],
    )

    # -------------------------------------------------------------------------
    # APPROXIMATE ADDITIVITY CHECK
    # -------------------------------------------------------------------------

    with torch.no_grad():

        base_risk = float(
            wrapped(background).mean().item()
        )

    residual = np.abs(
        base_risk
        + phi.sum(axis=1)
        - val_risk
    )

    print(
        "Mean absolute SHAP additivity residual:",
        round(float(residual.mean()), 6),
    )

    print(
        "Maximum absolute SHAP additivity residual:",
        round(float(residual.max()), 6),
    )

    # -------------------------------------------------------------------------
    # FEATURE NAMES
    # -------------------------------------------------------------------------

    try:

        clinical_names = list(
            bundle[
                "clinical_preprocessor"
            ].get_feature_names_out()
        )

    except Exception:

        clinical_names = [
            f"clinical_encoded_{j:02d}"
            for j in range(clin_dim)
        ]

    feature_names = (
        [
            f"MRI_PC_{j+1:02d}"
            for j in range(mri_dim)
        ]
        + clinical_names
    )

    if len(feature_names) != val_x.shape[1]:
        raise RuntimeError(
            "Feature-name dimension mismatch."
        )

    # -------------------------------------------------------------------------
    # GROUP ONE-HOT CLINICAL FEATURES
    # -------------------------------------------------------------------------

    groups = ref.clinical_groups(
        bundle["clinical_preprocessor"],
        numeric,
        categorical,
        clin_dim,
    )

    clinical_rows = []
    patient_rows = []

    for feature, indices in groups.items():

        grouped = phi[
            :,
            mri_dim + np.asarray(indices),
        ].sum(axis=1)

        clinical_rows.append({
            "feature": feature,
            "mean_abs_shap": float(
                np.abs(grouped).mean()
            ),
            "mean_signed_shap": float(
                grouped.mean()
            ),
        })

        for i, sid in enumerate(val_ids):

            patient_rows.append({
                "subject_id": sid,
                "modality": "clinical",
                "feature": feature,
                "shap_log_risk": float(
                    grouped[i]
                ),
            })

    clinical_df = (
        pd.DataFrame(clinical_rows)
        .sort_values(
            "mean_abs_shap",
            ascending=False,
        )
    )

    clinical_df.to_csv(
        OUT
        / "survival_shap_clinical_group_importance.csv",
        index=False,
    )

    # -------------------------------------------------------------------------
    # MRI PCA SHAP
    # -------------------------------------------------------------------------

    mri_df = pd.DataFrame({
        "feature": feature_names[:mri_dim],
        "mean_abs_shap": np.abs(
            phi[:, :mri_dim]
        ).mean(axis=0),
        "mean_signed_shap": (
            phi[:, :mri_dim].mean(axis=0)
        ),
    })

    mri_df.sort_values(
        "mean_abs_shap",
        ascending=False,
    ).to_csv(
        OUT / "survival_shap_mri_pca_importance.csv",
        index=False,
    )

    for i, sid in enumerate(val_ids):

        for j in range(mri_dim):

            patient_rows.append({
                "subject_id": sid,
                "modality": "mri_pca",
                "feature": feature_names[j],
                "shap_log_risk": float(
                    phi[i, j]
                ),
            })

    pd.DataFrame(patient_rows).to_csv(
        OUT / "survival_shap_patient_features.csv",
        index=False,
    )

    # -------------------------------------------------------------------------
    # MRI VS CLINICAL CONTRIBUTION
    # -------------------------------------------------------------------------

    modality_df = pd.DataFrame({
        "subject_id": val_ids,
        "os": os_time,
        "event": events,
        "log_risk": val_risk,
        "shap_mri_signed_sum": (
            phi[:, :mri_dim].sum(axis=1)
        ),
        "shap_clinical_signed_sum": (
            phi[:, mri_dim:].sum(axis=1)
        ),
        "approximate_reconstruction_residual": residual,
    })

    modality_df.to_csv(
        OUT / "survival_shap_modality_contributions.csv",
        index=False,
    )

    np.savez_compressed(
        OUT / "survival_shap_values.npz",
        subject_id=np.asarray(val_ids),
        shap_values=phi.astype(np.float32),
        input_features=val_x,
        base_log_risk=np.asarray(
            base_risk,
            dtype=np.float32,
        ),
    )

    # -------------------------------------------------------------------------
    # GLOBAL FIGURES
    # -------------------------------------------------------------------------

    save_bar(
        clinical_df,
        "feature",
        "survival_shap_clinical_importance.png",
        "Survival — Clinical Gradient-SHAP",
    )

    save_bar(
        mri_df,
        "feature",
        "survival_shap_mri_pca_importance.png",
        "Survival — MRI PCA Gradient-SHAP",
    )

    save_beeswarm(
        phi[:, mri_dim:],
        val_x[:, mri_dim:],
        clinical_names,
        "survival_shap_clinical_beeswarm.png",
        "Survival — Transformed Clinical Features",
    )

    save_beeswarm(
        phi[:, :mri_dim],
        val_x[:, :mri_dim],
        feature_names[:mri_dim],
        "survival_shap_mri_pca_beeswarm.png",
        "Survival — MRI PCA Components",
    )

    # -------------------------------------------------------------------------
    # INDIVIDUAL PATIENT EXPLANATIONS
    # -------------------------------------------------------------------------

    selected = (
        list(np.argsort(val_risk)[:2])
        + list(np.argsort(val_risk)[-2:])
    )

    for i in dict.fromkeys(
        int(v) for v in selected
    ):

        explanation = shap.Explanation(
            values=phi[i],
            base_values=base_risk,
            data=val_x[i],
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
            / f"{val_ids[i]}_survival_waterfall.png",
            dpi=170,
            bbox_inches="tight",
        )

        plt.close("all")

    # -------------------------------------------------------------------------
    # RUN METADATA
    # -------------------------------------------------------------------------

    metadata = {
        "model": (
            "Locked reliability-gated Cox Notebook 37B"
        ),
        "checkpoint": str(CHECKPOINT),
        "reference_script": str(SOURCE_41B),
        "training_reference_cache": str(
            train_path
        ),
        "reference_background": (
            f"{BACKGROUND_N} frozen training patients, "
            f"seed {SEED}"
        ),
        "explanation_cohort": (
            "74 frozen validation patients"
        ),
        "shap_samples": SHAP_SAMPLES,
        "explainer": (
            "SHAP GradientExplainer — expected gradients"
        ),
        "target": (
            "Fused Cox log-risk score"
        ),
        "mean_abs_residual": float(
            residual.mean()
        ),
        "max_abs_residual": float(
            residual.max()
        ),
        "test_accessed": False,
        "retraining": False,
        "limitations": [
            "SHAP depends on its reference background.",
            "SHAP attributions are not causal.",
            "MRI PCA features are not anatomical voxels.",
            "The learned reliability gate is included in the explained prediction function.",
            "Signed one-hot attributions are summed before grouping.",
            "Cox log-risk is not an absolute survival probability.",
            "The validation cohort was used during model development.",
            "Some clinical inputs may be unavailable at initial imaging.",
        ],
    }

    (
        OUT / "run_configuration.json"
    ).write_text(
        json.dumps(
            metadata,
            indent=2,
        )
    )

    # -------------------------------------------------------------------------
    # TERMINAL SUMMARY
    # -------------------------------------------------------------------------

    print()
    print("Top clinical SHAP groups:")

    print(
        clinical_df.head(8).to_string(
            index=False
        )
    )

    print()
    print(
        "Mean absolute MRI modality contribution:",
        round(
            float(
                np.abs(
                    phi[:, :mri_dim].sum(axis=1)
                ).mean()
            ),
            6,
        ),
    )

    print(
        "Mean absolute clinical modality contribution:",
        round(
            float(
                np.abs(
                    phi[:, mri_dim:].sum(axis=1)
                ).mean()
            ),
            6,
        ),
    )

    print()
    print("Saved:", OUT)
    print("Original frozen TEST accessed: NO")
    print("Retraining: NO")
    print("NOTEBOOK 41F COMPLETE")


if __name__ == "__main__":
    main()
