
"""44B: Locked survival risk discrimination and time-horizon calibration.

Uses Notebook 41F's verified feature processing and model architecture.
Estimates a Breslow baseline hazard using training outcomes ONLY.

No main model retraining. No original frozen TEST access.
"""

from pathlib import Path
import importlib.util
import json

import numpy as np
import pandas as pd
import torch
import joblib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from lifelines import KaplanMeierFitter
from lifelines.utils import concordance_index


ROOT = Path.home() / "Desktop/Project_Brain_Tumor"

OUT = (
    ROOT
    / "results/xai/survival_locked_44b_calibration"
)

SEED = 44
BOOTSTRAPS = 1000


# ============================================================================
# LOAD PREVIOUSLY VERIFIED NOTEBOOK COMPONENTS
# ============================================================================

def module_from_file(name, file):
    spec = importlib.util.spec_from_file_location(
        name, file
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ============================================================================
# CONCORDANCE INDEX UNCERTAINTY
# ============================================================================

def bootstrap_cindex(
    times, events, risk, iterations=BOOTSTRAPS
):
    rng = np.random.default_rng(SEED)
    scores = []
    n = len(times)

    for _ in range(iterations):
        ids = rng.integers(0, n, n)

        if not np.any(events[ids]):
            continue

        try:
            result = concordance_index(
                times[ids],
                -risk[ids],
                events[ids],
            )

            if np.isfinite(result):
                scores.append(float(result))

        except (ValueError, ZeroDivisionError):
            continue

    if len(scores) < iterations // 2:
        raise RuntimeError(
            "Insufficient comparable bootstrap samples"
        )

    return (
        len(scores),
        np.quantile(scores, [0.025, 0.975]).tolist(),
    )


# ============================================================================
# BRESLOW BASELINE HAZARD
# ============================================================================

def breslow_baseline(times, events, log_risk):

    # Center risk scores for numerical stability.
    # This changes the baseline scale consistently,
    # without changing the predicted survival probabilities.
    offset = float(np.median(log_risk))

    relative_risk = np.exp(
        np.clip(log_risk - offset, -60, 60)
    )

    event_times = np.unique(
        times[events == 1]
    )

    increments = []

    for t in event_times:
        deaths = int(
            np.sum(
                (times == t) & (events == 1)
            )
        )

        risk_sum = relative_risk[
            times >= t
        ].sum()

        if risk_sum <= 0:
            raise RuntimeError(
                "Invalid Breslow risk set"
            )

        increments.append(
            deaths / risk_sum
        )

    cumulative_hazard = np.cumsum(
        increments
    )

    return event_times, cumulative_hazard, offset


def baseline_at(times, cumulative_hazard, horizon):

    idx = (
        np.searchsorted(
            times, horizon, side="right"
        ) - 1
    )

    if idx < 0:
        return 0.0

    return float(
        cumulative_hazard[idx]
    )


def predict_survival(
    log_risk, horizon,
    baseline_times, baseline_hazard,
    offset,
):

    h0 = baseline_at(
        baseline_times,
        baseline_hazard,
        horizon,
    )

    relative_risk = np.exp(
        np.clip(log_risk - offset, -60, 60)
    )

    return np.exp(
        -h0 * relative_risk
    )


# ============================================================================
# KAPLAN-MEIER AND IPCW BRIER SCORE
# ============================================================================

def km_survival_at(times, events, horizon):

    km = KaplanMeierFitter()

    km.fit(
        times,
        event_observed=events,
    )

    return float(
        km.predict(horizon)
    )


def ipcw_brier(
    val_times,
    val_events,
    predicted_survival,
    horizon,
    censoring_km,
):

    g_horizon = float(
        censoring_km.predict(float(horizon))
    )

    if g_horizon < 0.10:
        return np.nan, g_horizon

    # Censoring survival just before each observed time.
    previous_times = np.nextafter(
        val_times, -np.inf
    )

    g_previous = np.asarray(
        censoring_km.predict(previous_times),
        dtype=float,
    )

    observed_event = (
        (val_times <= horizon)
        & (val_events == 1)
    )

    observed_survival = (
        val_times > horizon
    )

    if np.any(
        g_previous[observed_event] < 0.10
    ):
        return np.nan, g_horizon

    weights = np.zeros(
        len(val_times),
        dtype=float,
    )

    weights[observed_event] = (
        1.0 / g_previous[observed_event]
    )

    weights[observed_survival] = (
        1.0 / g_horizon
    )

    observed_status = (
        observed_survival.astype(float)
    )

    score = np.mean(
        weights
        * (
            observed_status
            - predicted_survival
        ) ** 2
    )

    return float(score), g_horizon


# ============================================================================
# MAIN EXPERIMENT
# ============================================================================

def main():

    print("=" * 80)
    print(
        "NOTEBOOK 44B — LOCKED SURVIVAL "
        "UNCERTAINTY & CALIBRATION"
    )
    print("=" * 80)

    print(
        "No model retraining. "
        "Training-only Breslow baseline. "
        "Frozen TEST not loaded."
    )

    # ------------------------------------------------------------------------
    # REUSE 41F AND 41B IMPLEMENTATIONS
    # ------------------------------------------------------------------------

    f = module_from_file(
        "survival_41f",
        ROOT
        / "notebooks/41f_locked_survival_shap.py",
    )

    r = module_from_file(
        "survival_41b",
        ROOT
        / "notebooks/41b_locked_survival_xai.py",
    )

    # ------------------------------------------------------------------------
    # LOAD FROZEN COHORTS
    # ------------------------------------------------------------------------

    train_ids, train_mri, train_outcomes = (
        f.load_cache(
            f.get_train_cache(),
            345,
        )
    )

    val_ids, val_mri, val_outcomes = (
        f.load_cache(
            f.VAL_CACHE,
            74,
        )
    )

    if (
        train_outcomes is None
        or val_outcomes is None
    ):
        raise RuntimeError(
            "OS/event outcomes are missing from "
            "survival caches. Do not invent them."
        )

    train_t, train_e = train_outcomes
    val_t, val_e = val_outcomes

    train_t = np.asarray(
        train_t, dtype=float
    )

    val_t = np.asarray(
        val_t, dtype=float
    )

    train_e = np.asarray(
        train_e, dtype=int
    )

    val_e = np.asarray(
        val_e, dtype=int
    )

    if not (
        np.all(train_t > 0)
        and np.all(val_t > 0)
        and np.isfinite(train_t).all()
        and np.isfinite(val_t).all()
        and np.isin(train_e, [0, 1]).all()
        and np.isin(val_e, [0, 1]).all()
    ):
        raise RuntimeError(
            "Survival outcome validation failed"
        )

    # ------------------------------------------------------------------------
    # VERIFY LOCKED PATIENT COHORTS
    # ------------------------------------------------------------------------

    index = pd.read_csv(
        ROOT
        / "clinical_processed/mri_survival_index.csv"
    )

    index["subject_id"] = (
        index["subject_id"]
        .astype(str)
        .str.strip()
    )

    expected_train = index.loc[
        index["split"] == "train",
        "subject_id",
    ].tolist()

    expected_val = index.loc[
        index["split"] == "validation",
        "subject_id",
    ].tolist()

    if (
        train_ids != expected_train
        or val_ids != expected_val
    ):
        raise RuntimeError(
            "Feature caches differ from locked "
            "survival cohorts"
        )

    f.check_split_file(
        ROOT / "splits/train_FROZEN.csv",
        train_ids,
    )

    f.check_split_file(
        ROOT / "splits/validation_FROZEN.csv",
        val_ids,
    )

    if set(train_ids) & set(val_ids):
        raise RuntimeError(
            "Train/validation overlap"
        )

    # ------------------------------------------------------------------------
    # REPRODUCE LOCKED PREPROCESSING
    # ------------------------------------------------------------------------

    bundle = joblib.load(
        f.PREPROCESSOR
    )

    numeric = list(
        bundle["clinical_numeric_features"]
    )

    categorical = list(
        bundle["clinical_categorical_features"]
    )

    master = pd.read_excel(
        f.MASTER,
        sheet_name="Patient_Master_495",
    )

    train_x, mri_dim, clinical_dim = (
        f.fuse_inputs(
            bundle,
            master,
            train_ids,
            train_mri,
            numeric,
            categorical,
            r,
        )
    )

    val_x, mri_dim_v, clinical_dim_v = (
        f.fuse_inputs(
            bundle,
            master,
            val_ids,
            val_mri,
            numeric,
            categorical,
            r,
        )
    )

    if (
        (mri_dim, clinical_dim)
        != (mri_dim_v, clinical_dim_v)
    ):
        raise RuntimeError(
            "Feature dimensionality mismatch"
        )

    # ------------------------------------------------------------------------
    # LOAD THE ORIGINAL LOCKED COX MODEL
    # ------------------------------------------------------------------------

    ckpt = torch.load(
        f.CHECKPOINT,
        map_location="cpu",
        weights_only=False,
    )

    if "cox_coefficients" in ckpt:
        beta = np.asarray(
            ckpt["cox_coefficients"]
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
                "Locked Cox coefficients unavailable"
            )

        beta = np.asarray(
            cox.params_
        ).ravel()

    if len(beta) != mri_dim + clinical_dim:
        raise RuntimeError(
            "Cox coefficient dimension mismatch"
        )

    model = r.ReliabilityCoxFusion(
        mri_dim,
        clinical_dim,
        beta[:mri_dim],
        beta[mri_dim:],
    )

    saved = ckpt["model_state_dict"]

    expected = (
        set(model.state_dict())
        - {"beta_mri", "beta_clinical"}
    )

    if set(saved) != expected:
        raise RuntimeError(
            "Checkpoint architecture mismatch"
        )

    model.load_state_dict(
        {
            **saved,
            "beta_mri": model.beta_mri,
            "beta_clinical": model.beta_clinical,
        },
        strict=True,
    )

    model.eval()

    predictor = f.LockedCoxLogRisk(
        model,
        mri_dim,
    ).eval()

    with torch.no_grad():

        train_risk = (
            predictor(
                torch.from_numpy(train_x)
            )
            .squeeze(1)
            .numpy()
        )

        val_risk = (
            predictor(
                torch.from_numpy(val_x)
            )
            .squeeze(1)
            .numpy()
        )

    # ------------------------------------------------------------------------
    # REPRODUCE NOTEBOOKS 41B AND 41F
    # ------------------------------------------------------------------------

    prior = (
        pd.read_csv(f.PRIOR_41B)
        .set_index("subject_id")
        .reindex(val_ids)
    )

    if (
        prior["log_risk"].isna().any()
        or np.max(
            np.abs(
                prior["log_risk"].to_numpy()
                - val_risk
            )
        ) > 1e-4
    ):
        raise RuntimeError(
            "41B predictions do not reproduce"
        )

    shap_file = (
        ROOT
        / "results/xai/survival_locked_41f_shap"
        / "survival_shap_modality_contributions.csv"
    )

    shap_saved = (
        pd.read_csv(shap_file)
        .set_index("subject_id")
        .reindex(val_ids)
    )

    if (
        shap_saved["log_risk"].isna().any()
        or np.max(
            np.abs(
                shap_saved["log_risk"].to_numpy()
                - val_risk
            )
        ) > 1e-4
    ):
        raise RuntimeError(
            "41F risk predictions do not reproduce"
        )

    if (
        not np.allclose(
            shap_saved["os"], val_t
        )
        or not np.array_equal(
            shap_saved["event"].to_numpy(dtype=int),
            val_e,
        )
    ):
        raise RuntimeError(
            "41F outcomes differ from survival cache"
        )

    print(
        "Historical risk reproduction: PASSED (74/74)"
    )

    print(
        f"Training patients: {len(train_t)}, "
        f"events: {train_e.sum()}"
    )

    print(
        f"Validation patients: {len(val_t)}, "
        f"events: {val_e.sum()}"
    )

    # ------------------------------------------------------------------------
    # HARRELL CONCORDANCE INDEX
    # ------------------------------------------------------------------------

    cindex = float(
        concordance_index(
            val_t,
            -val_risk,
            val_e,
        )
    )

    bootstrap_n, cindex_interval = (
        bootstrap_cindex(
            val_t,
            val_e,
            val_risk,
        )
    )

    print(
        f"Validation C-index: {cindex:.4f}"
    )

    print(
        "Bootstrap 95% percentile interval:",
        cindex_interval,
    )

    # ------------------------------------------------------------------------
    # TRAINING-ONLY BRESLOW BASELINE
    # ------------------------------------------------------------------------

    base_t, base_h, offset = (
        breslow_baseline(
            train_t,
            train_e,
            train_risk,
        )
    )

    # Define horizons using TRAINING event times.
    # Do not infer days/months without verifying dataset units.
    horizons = np.unique(
        np.quantile(
            train_t[train_e == 1],
            [0.25, 0.50, 0.75],
        )
    )

    censor_km = KaplanMeierFitter()

    censor_km.fit(
        train_t,
        event_observed=1 - train_e,
    )

    # Also define risk strata using TRAINING risk quantiles.
    cuts = np.quantile(
        train_risk,
        [1/3, 2/3],
    )

    val_band = np.searchsorted(
        cuts,
        val_risk,
        side="right",
    )

    names = [
        "Lower relative risk",
        "Middle relative risk",
        "Higher relative risk",
    ]

    OUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    pd.DataFrame({
        "subject_id": val_ids,
        "time": val_t,
        "event": val_e,
        "locked_log_risk": val_risk,
        "training_defined_risk_stratum": [
            names[i] for i in val_band
        ],
    }).to_csv(
        OUT / "survival_validation_risk.csv",
        index=False,
    )

    # ------------------------------------------------------------------------
    # TIME-HORIZON CALIBRATION AND IPCW BRIER
    # ------------------------------------------------------------------------

    horizon_rows = []
    calibration_rows = []

    for horizon in horizons:

        predicted_s = predict_survival(
            val_risk,
            horizon,
            base_t,
            base_h,
            offset,
        )

        brier, censor_survival = ipcw_brier(
            val_t,
            val_e,
            predicted_s,
            horizon,
            censor_km,
        )

        observed_event_prob = (
            1
            - km_survival_at(
                val_t,
                val_e,
                horizon,
            )
        )

        horizon_rows.append({
            "horizon_original_time_units":
                float(horizon),
            "mean_predicted_event_probability":
                float((1 - predicted_s).mean()),
            "observed_event_probability_KM":
                float(observed_event_prob),
            "IPCW_brier": brier,
            "training_censor_survival_at_horizon":
                censor_survival,
        })

        for band, name in enumerate(names):

            mask = (
                val_band == band
            )

            if not np.any(mask):
                continue

            observed = (
                1
                - km_survival_at(
                    val_t[mask],
                    val_e[mask],
                    horizon,
                )
            )

            calibration_rows.append({
                "horizon_original_time_units":
                    float(horizon),
                "stratum": name,
                "n": int(mask.sum()),
                "predicted_event_probability":
                    float(
                        (1 - predicted_s[mask]).mean()
                    ),
                "observed_event_probability_KM":
                    float(observed),
            })

    horizon_df = pd.DataFrame(
        horizon_rows
    )

    calibration_df = pd.DataFrame(
        calibration_rows
    )

    horizon_df.to_csv(
        OUT / "survival_horizon_diagnostics.csv",
        index=False,
    )

    calibration_df.to_csv(
        OUT
        / "survival_horizon_stratum_calibration.csv",
        index=False,
    )

    # ------------------------------------------------------------------------
    # SURVIVAL FIGURES
    # ------------------------------------------------------------------------

    fig, axes = plt.subplots(
        1, 2, figsize=(13, 5)
    )

    km = KaplanMeierFitter()

    for band, name in enumerate(names):

        mask = val_band == band

        if not np.any(mask):
            continue

        km.fit(
            val_t[mask],
            val_e[mask],
            label=(
                f"{name} (n={mask.sum()})"
            ),
        )

        km.plot_survival_function(
            ax=axes[0],
            ci_show=False,
        )

    axes[0].set_title(
        "Validation Kaplan-Meier by training risk tertile"
    )

    axes[0].set_xlabel(
        "Follow-up time (original dataset units)"
    )

    axes[0].set_ylabel(
        "Observed Kaplan-Meier survival"
    )

    axes[0].set_ylim(0, 1)

    axes[1].plot(
        [0, 1],
        [0, 1],
        "--",
        color="gray",
        label="Perfect calibration",
    )

    for horizon, subset in calibration_df.groupby(
        "horizon_original_time_units"
    ):

        axes[1].scatter(
            subset["predicted_event_probability"],
            subset["observed_event_probability_KM"],
            label=f"Horizon {horizon:g}",
            s=55,
        )

    axes[1].set_title(
        "Exploratory event-probability calibration"
    )

    axes[1].set_xlabel(
        "Mean predicted event probability"
    )

    axes[1].set_ylabel(
        "Observed event probability (KM)"
    )

    axes[1].set_xlim(0, 1)
    axes[1].set_ylim(0, 1)
    axes[1].legend(fontsize=8)

    fig.tight_layout()

    fig.savefig(
        OUT / "survival_km_and_calibration.png",
        dpi=180,
    )

    plt.close(fig)

    # ------------------------------------------------------------------------
    # RISK VS OBSERVED FOLLOW-UP
    # ------------------------------------------------------------------------

    fig, ax = plt.subplots(
        figsize=(8, 4.4)
    )

    ax.scatter(
        val_risk,
        val_t,
        c=np.where(
            val_e == 1,
            "tab:red",
            "tab:blue",
        ),
        alpha=0.75,
    )

    ax.set_xlabel(
        "Locked Cox log-risk (higher = greater risk)"
    )

    ax.set_ylabel(
        "Observed follow-up (original dataset units)"
    )

    ax.set_title(
        "Risk vs follow-up: red = event, blue = censored"
    )

    fig.tight_layout()

    fig.savefig(
        OUT / "risk_vs_followup.png",
        dpi=180,
    )

    plt.close(fig)

    # ------------------------------------------------------------------------
    # METADATA
    # ------------------------------------------------------------------------

    metadata = {
        "analysis": (
            "Locked survival discrimination and "
            "training-baseline time-horizon calibration"
        ),
        "training_n": len(train_t),
        "training_events": int(train_e.sum()),
        "validation_n": len(val_t),
        "validation_events": int(val_e.sum()),
        "harrell_cindex": cindex,
        "bootstrap_valid_replicates": bootstrap_n,
        "cindex_percentile_95_interval":
            cindex_interval,
        "baseline": (
            "Breslow cumulative baseline hazard estimated "
            "using frozen training outcomes and fixed locked "
            "Cox log-risk predictions"
        ),
        "time_units": (
            "Original survival cache units; verify before "
            "labeling as days or months"
        ),
        "horizons": horizons.tolist(),
        "calibration_note": (
            "Exploratory validation. This validation cohort "
            "was previously used during model development."
        ),
        "ipcw_note": (
            "Training censoring Kaplan-Meier used for "
            "IPCW; Brier omitted where censor-survival "
            "support is insufficient."
        ),
        "limitations": [
            "Validation includes only 33 observed events.",
            "Risk groups may be small.",
            "Baseline estimation assumes a Cox-type relative risk model.",
            "Bootstrap does not correct prior validation selection.",
            "No external calibration validation.",
            "Absolute survival probabilities depend on training baseline.",
            "Training-only baseline fitting is post-hoc estimation.",
        ],
        "test_accessed": False,
        "locked_risk_model_retrained": False,
    }

    (
        OUT / "run_configuration.json"
    ).write_text(
        json.dumps(metadata, indent=2)
    )

    print()
    print("Time-horizon diagnostics:")
    print(
        horizon_df.to_string(index=False)
    )

    print()
    print("Saved:", OUT)
    print("Original frozen TEST accessed: NO")
    print("Locked risk model retrained: NO")


if __name__ == "__main__":
    main()
