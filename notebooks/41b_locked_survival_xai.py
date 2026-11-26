"""Notebook 41B: low-disk XAI for locked 37B reliability-gated Cox.

Uses saved model, saved preprocessing, 74 validation feature vectors only.
Writes patient-level Cox risk decomposition, IG, reliability audit and figures.
"""
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from lifelines.utils import concordance_index
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path.home() / 'Desktop/Project_Brain_Tumor'
VAL_CACHE = ROOT / 'results/mri_survival_validation_swin_roi_features.npz'
MASTER = ROOT / 'clinical/UCSF_PDGM_Clean_495_Patient_Master.xlsx'
PREPROCESSOR = ROOT / 'models/mri_clinical_survival_simple_fusion_best.pkl'
CHECKPOINT = ROOT / 'models/mri_clinical_survival_reliability_cox_best.pth'
ORIGINAL_PREDICTIONS = ROOT / 'results/mri_clinical_survival_reliability_cox_validation_predictions.csv'
OUT = ROOT / 'results/xai/survival_locked_41b'
OUT.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device('cpu')
SEED = 42
IG_STEPS = 48


def norm_name(value):
    return (str(value).strip().lower().replace(' ', '_').replace('-', '_')
            .replace('/', '_').replace('(', '').replace(')', '').replace('.', ''))


def col(df, choices):
    lookup = {norm_name(x): x for x in df.columns}
    for name in choices:
        if norm_name(name) in lookup:
            return lookup[norm_name(name)]
    raise KeyError(f'Missing column {choices}, available {list(df.columns)}')


class ReliabilityCoxFusion(nn.Module):
    """Exact architecture of Notebook 37B with explicit fixed Cox coefficients."""
    def __init__(self, mri_dim, clinical_dim, beta_mri, beta_clinical):
        super().__init__()
        self.mri_quality = nn.Sequential(nn.Linear(mri_dim, 16), nn.LayerNorm(16), nn.GELU())
        self.clinical_quality = nn.Sequential(nn.Linear(clinical_dim, 16), nn.LayerNorm(16), nn.GELU())
        self.gate = nn.Sequential(nn.Linear(32, 16), nn.LayerNorm(16), nn.GELU(),
                                  nn.Dropout(.10), nn.Linear(16, 2))
        self.register_buffer('beta_mri', torch.as_tensor(beta_mri, dtype=torch.float32))
        self.register_buffer('beta_clinical', torch.as_tensor(beta_clinical, dtype=torch.float32))

    def forward(self, mri, clinical):
        quality = torch.cat([self.mri_quality(mri), self.clinical_quality(clinical)], dim=1)
        alpha = torch.softmax(self.gate(quality), dim=1)
        mri_risk = (mri * self.beta_mri).sum(1)
        clinical_risk = (clinical * self.beta_clinical).sum(1)
        risk = 2 * alpha[:, 0] * mri_risk + 2 * alpha[:, 1] * clinical_risk
        return risk, alpha, mri_risk, clinical_risk


def corrupt(x, mask_rate, noise_std, seed):
    rng = np.random.default_rng(seed)
    mask = rng.random(x.shape) < mask_rate
    noise = rng.normal(0.0, noise_std, x.shape).astype(np.float32)
    return np.where(mask, 0, x.astype(np.float32) + noise).astype(np.float32)


def infer(model, mri, clin):
    with torch.no_grad():
        risk, alpha, r_mri, r_clinical = model(torch.as_tensor(mri, dtype=torch.float32),
                                                torch.as_tensor(clin, dtype=torch.float32))
    return [v.cpu().numpy() for v in (risk, alpha, r_mri, r_clinical)]


def clinical_data(master, subjects, numeric, categorical):
    names = {
        'age': ['age', 'age_at_mri', 'age at mri', 'age_at_diagnosis'],
        'grade': ['grade', 'tumor_grade', 'tumour_grade'],
        'sex': ['sex', 'gender'],
        'mgmt': ['mgmt', 'mgmt_status', 'mgmt status'],
        'idh': ['idh', 'idh_status', 'idh status'],
        'one_p_19q': ['one_p_19q', '1p_19q', '1p/19q', '1p19q', '1p_19q_status'],
        'eor': ['eor', 'extent_of_resection', 'extent of resection'],
        'biopsy_prior_to_imaging': ['biopsy_prior_to_imaging', 'biopsy prior to imaging', 'prior_biopsy', 'biopsy_prior'],
    }
    features = list(dict.fromkeys(numeric + categorical))
    subject_col = col(master, ['subject_id', 'subject id', 'patient_id'])
    selected = [col(master, names.get(f, [f])) for f in features]
    df = master[[subject_col] + selected].copy()
    df.columns = ['subject_id'] + features
    df.subject_id = df.subject_id.astype(str).str.strip()
    if df[df.subject_id.isin(subjects)].subject_id.duplicated().any():
        raise RuntimeError('Duplicate requested subject IDs in master')
    df = df.set_index('subject_id').reindex(subjects)
    if df.isna().all(axis=1).any():
        raise RuntimeError('Missing subjects in master')
    for f in numeric:
        df[f] = pd.to_numeric(df[f], errors='coerce')
    for f in categorical:
        df[f] = df[f].map(lambda v: str(v).strip() if pd.notna(v) else np.nan)
    return df.reset_index()


def clinical_groups(preprocessor, numeric, categorical, expected_dim):
    groups = {}; pos = 0
    for f in numeric:
        groups[f] = [pos]; pos += 1
    encoder = preprocessor.named_transformers_['categorical'].named_steps['onehot']
    for j, (f, cats) in enumerate(zip(categorical, encoder.categories_)):
        n = len(cats)
        if getattr(encoder, 'drop_idx_', None) is not None:
            n -= int(encoder.drop_idx_[j] is not None)
        groups[f] = list(range(pos, pos + n))
        pos += n
    if pos != expected_dim:
        raise RuntimeError(f'Clinical groups cover {pos} columns, but feature matrix has {expected_dim}')
    return groups


def integrated_gradients(model, mri, clin, steps):
    mri_t = torch.as_tensor(mri, dtype=torch.float32)
    clinical_t = torch.as_tensor(clin, dtype=torch.float32)
    X = torch.cat([mri_t, clinical_t], dim=1)
    mri_dim = mri.shape[1]
    total = torch.zeros_like(X)
    for k in range(steps):
        z = (X * ((k + .5) / steps)).detach().requires_grad_(True)
        risk, *_ = model(z[:, :mri_dim], z[:, mri_dim:])
        derivative = torch.autograd.grad(risk.sum(), z, retain_graph=False)[0]
        total += derivative.detach()
    return (X * total / steps).detach().numpy()


def bar(df, key, title, filename, number=14):
    temp = df.sort_values('mean_abs_ig', ascending=False).head(number).sort_values('mean_abs_ig')
    fig, ax = plt.subplots(figsize=(9, max(3.5, .42 * len(temp) + 1)))
    ax.barh(temp[key], temp['mean_abs_ig'])
    ax.set_title(title)
    ax.set_xlabel('Mean absolute integrated-gradient attribution (log-risk units)')
    fig.tight_layout(); fig.savefig(OUT / filename, dpi=170); plt.close(fig)


def main():
    print('=' * 82)
    print('NOTEBOOK 41B — LOCKED RELIABILITY-GATED COX SURVIVAL XAI')
    print('=' * 82)
    print('No retraining. No 3D volumes. Original frozen TEST not evaluated.')
    for path in [VAL_CACHE, MASTER, PREPROCESSOR, CHECKPOINT]:
        if not path.exists():
            raise FileNotFoundError(f'Missing required file: {path}')

    bundle = joblib.load(PREPROCESSOR)
    for name in ['mri_scaler', 'mri_pca', 'clinical_preprocessor', 'fusion_scaler',
                 'clinical_numeric_features', 'clinical_categorical_features']:
        if name not in bundle:
            raise KeyError(f'Missing locked preprocessing key: {name}')
    numeric = list(bundle['clinical_numeric_features'])
    categorical = list(bundle['clinical_categorical_features'])

    with np.load(VAL_CACHE, allow_pickle=True) as cache:
        if not {'features', 'subject_id', 'os', 'event'}.issubset(cache.files):
            raise RuntimeError(f'Validation MRI survival cache missing fields {cache.files}')
        subjects = [str(x).strip() for x in cache['subject_id']]
        raw_mri = cache['features'].astype(np.float64)
        os_time = cache['os'].astype(float)
        event = cache['event'].astype(int)
    if len(subjects) != 74 or len(set(subjects)) != 74:
        raise RuntimeError('Expected original 74 unique validation survival patients')
    if not np.all(np.isfinite(os_time)) or not np.all(os_time > 0) or not set(event).issubset({0, 1}):
        raise RuntimeError('Invalid OS or censoring indicator')

    clinical = clinical_data(pd.read_excel(MASTER, sheet_name='Patient_Master_495'),
                             subjects, numeric, categorical)
    Xm_pca = bundle['mri_pca'].transform(bundle['mri_scaler'].transform(raw_mri))
    Xc_prep = np.asarray(bundle['clinical_preprocessor'].transform(
        clinical[numeric + categorical]), dtype=np.float64)
    mri_dim = Xm_pca.shape[1]; clin_dim = Xc_prep.shape[1]
    fused = bundle['fusion_scaler'].transform(np.concatenate([Xm_pca, Xc_prep], axis=1))
    Xm = fused[:, :mri_dim].astype(np.float32)
    Xc = fused[:, mri_dim:].astype(np.float32)

    checkpoint = torch.load(CHECKPOINT, map_location='cpu', weights_only=False)
    if 'cox_coefficients' in checkpoint:
        beta = np.asarray(checkpoint['cox_coefficients']).ravel()
    else:
        cox_model = next((bundle[k] for k in ['cox_model', 'model', 'best_model', 'coxph_model', 'coxph']
                          if k in bundle), None)
        if cox_model is None:
            raise RuntimeError('No locked Cox coefficients in checkpoint or bundle')
        beta = np.asarray(cox_model.params_).ravel()
    if len(beta) != mri_dim + clin_dim:
        raise RuntimeError(f'Cox coefficients {len(beta)} != input dimensions {mri_dim + clin_dim}')
    model = ReliabilityCoxFusion(mri_dim, clin_dim, beta[:mri_dim], beta[mri_dim:])
    # Exclude class buffers from state load: the historical 37B kept coefficients
    # as globals, not nn.Module buffers. Gate module keys load strictly.
    historical_state = checkpoint['model_state_dict']
    expected_gate_names = set(model.state_dict()) - {'beta_mri', 'beta_clinical'}
    if set(historical_state) != expected_gate_names:
        raise RuntimeError('Unexpected locked 37B gate parameter keys; inspect architecture before proceeding.\n'
                           f'Historical keys: {list(historical_state)}\nExpected gate: {sorted(expected_gate_names)}')
    model.load_state_dict({**historical_state,
                           'beta_mri': model.beta_mri,
                           'beta_clinical': model.beta_clinical}, strict=True)
    model.eval()

    risk, alpha, mri_risk, clinical_risk = infer(model, Xm, Xc)
    reconstructed = 2 * alpha[:, 0] * mri_risk + 2 * alpha[:, 1] * clinical_risk
    if np.max(np.abs(reconstructed - risk)) > 1e-5:
        raise RuntimeError('Cox risk decomposition mismatch')

    if ORIGINAL_PREDICTIONS.exists():
        original = pd.read_csv(ORIGINAL_PREDICTIONS)
        columns = {'condition', 'subject_id', 'fused_log_risk', 'alpha_mri'}
        if columns.issubset(original.columns):
            original = original[original.condition == 'clean'].copy()
            original.subject_id = original.subject_id.astype(str).str.strip()
            original = original.set_index('subject_id').reindex(subjects)
            if original.fused_log_risk.isna().any():
                raise RuntimeError('Original locked predictions missing some patients')
            diff = float(np.max(np.abs(original.fused_log_risk.to_numpy() - risk)))
            alpha_diff = float(np.max(np.abs(original.alpha_mri.to_numpy() - alpha[:, 0])))
            print(f'Historical reproduction max |risk difference|={diff:.7f}, alpha={alpha_diff:.7f}')
            if diff > .005 or alpha_diff > .003:
                raise RuntimeError('Loaded locked survival model does not reproduce historical validation predictions')

    ci = float(concordance_index(os_time, -risk, event))
    pred_df = pd.DataFrame({
        'subject_id': subjects, 'os': os_time, 'event': event,
        'log_risk': risk, 'mri_risk_contribution': mri_risk,
        'clinical_risk_contribution': clinical_risk,
        'weighted_mri_risk': 2 * alpha[:, 0] * mri_risk,
        'weighted_clinical_risk': 2 * alpha[:, 1] * clinical_risk,
        'alpha_mri': alpha[:, 0], 'alpha_clinical': alpha[:, 1],
    })
    pred_df.to_csv(OUT / 'survival_xai_validation_risk_decomposition.csv', index=False)

    conditions = {
        'clean': (Xm, Xc),
        'mri_degraded': (corrupt(Xm, .35, .75, SEED + 101), Xc),
        'clinical_degraded': (Xm, corrupt(Xc, .30, .50, SEED + 202)),
        'mri_missing': (np.zeros_like(Xm), Xc),
        'clinical_missing': (Xm, np.zeros_like(Xc)),
    }
    cond_rows = []
    case_conditions = []
    for name, (m, c) in conditions.items():
        r, a, r_m, r_c = infer(model, m, c)
        cond_rows.append({
            'condition': name, 'cindex': float(concordance_index(os_time, -r, event)),
            'alpha_mri_mean': float(a[:, 0].mean()),
            'alpha_clinical_mean': float(a[:, 1].mean()),
            'mean_mri_risk': float(r_m.mean()),
            'mean_clinical_risk': float(r_c.mean()),
        })
        for sid, rr, aa in zip(subjects, r, a):
            case_conditions.append({'subject_id': sid, 'condition': name,
                                    'log_risk': float(rr), 'alpha_mri': float(aa[0]),
                                    'alpha_clinical': float(aa[1])})
    condition_df = pd.DataFrame(cond_rows)
    condition_df.to_csv(OUT / 'survival_xai_condition_summary.csv', index=False)
    pd.DataFrame(case_conditions).to_csv(OUT / 'survival_xai_case_conditions.csv', index=False)

    print('Integrated gradients for log-risk ...')
    ig = integrated_gradients(model, Xm, Xc, IG_STEPS)
    with torch.no_grad():
        output, *_ = model(torch.as_tensor(Xm), torch.as_tensor(Xc))
        origin, *_ = model(torch.zeros_like(torch.as_tensor(Xm)),
                           torch.zeros_like(torch.as_tensor(Xc)))
        completeness = np.abs(ig.sum(axis=1) - (output - origin).numpy())

    groups = clinical_groups(bundle['clinical_preprocessor'], numeric, categorical, clin_dim)
    rows = []
    details = []
    for feature, positions in groups.items():
        values = ig[:, mri_dim + np.asarray(positions)]
        signed_sum = values.sum(axis=1)
        magnitude = np.abs(values).sum(axis=1)
        rows.append({'feature': feature, 'mean_abs_ig': float(magnitude.mean()),
                     'mean_signed_ig': float(signed_sum.mean())})
        for i, sid in enumerate(subjects):
            details.append({'subject_id': sid, 'feature': feature, 'modality': 'clinical',
                            'ig_signed': float(signed_sum[i]), 'ig_abs': float(magnitude[i])})
    feature_df = pd.DataFrame(rows).sort_values('mean_abs_ig', ascending=False)
    feature_df.to_csv(OUT / 'survival_xai_global_clinical_ig.csv', index=False)
    mri_df = pd.DataFrame({
        'feature': [f'MRI_PCA_{i + 1:02d}' for i in range(mri_dim)],
        'mean_abs_ig': np.abs(ig[:, :mri_dim]).mean(axis=0),
        'mean_signed_ig': ig[:, :mri_dim].mean(axis=0),
    }).sort_values('mean_abs_ig', ascending=False)
    mri_df.to_csv(OUT / 'survival_xai_global_mri_pca_ig.csv', index=False)
    for i, sid in enumerate(subjects):
        for j in range(mri_dim):
            details.append({'subject_id': sid, 'feature': f'MRI_PCA_{j + 1:02d}',
                            'modality': 'mri_pca', 'ig_signed': float(ig[i, j]),
                            'ig_abs': float(abs(ig[i, j]))})
    pd.DataFrame(details).to_csv(OUT / 'survival_xai_patient_attributions.csv', index=False)

    bar(feature_df, 'feature', 'Survival log-risk: clinical input attributions',
        'survival_xai_clinical_importance.png', 10)
    bar(mri_df, 'feature', 'Survival log-risk: MRI PCA attributions (not voxels)',
        'survival_xai_mri_pca_importance.png', 12)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ids = np.arange(len(condition_df))
    ax.bar(ids, condition_df.alpha_mri_mean, label='MRI gate weight')
    ax.bar(ids, condition_df.alpha_clinical_mean, bottom=condition_df.alpha_mri_mean,
           label='Clinical gate weight')
    ax.set_xticks(ids, condition_df.condition, rotation=22, ha='right')
    ax.set_ylim(0, 1.06)
    ax.set_ylabel('Mean reliability gate weight')
    ax.set_title('Locked survival model: reliability under missing/degraded modalities')
    ax.legend(); fig.tight_layout()
    fig.savefig(OUT / 'survival_xai_gate_conditions.png', dpi=170)
    plt.close(fig)

    # Patient-level high/low risk case descriptions without asserting a prognosis.
    selected = list(np.argsort(risk)[:2]) + list(np.argsort(risk)[-2:])
    case_rows = []
    for i in dict.fromkeys(selected):
        case_rows.append({
            'subject_id': subjects[i], 'observed_os': float(os_time[i]),
            'event': int(event[i]), 'log_risk': float(risk[i]),
            'alpha_mri': float(alpha[i, 0]), 'alpha_clinical': float(alpha[i, 1]),
            'weighted_mri_risk': float(pred_df.weighted_mri_risk.iloc[i]),
            'weighted_clinical_risk': float(pred_df.weighted_clinical_risk.iloc[i]),
        })
    pd.DataFrame(case_rows).to_csv(OUT / 'survival_xai_representative_cases.csv', index=False)

    info = {
        'model': 'Locked Notebook 37B degradation-aware reliability Cox',
        'checkpoint_epoch': int(checkpoint.get('epoch', -1)),
        'validation_patients': len(subjects), 'validation_events': int(event.sum()),
        'validation_cindex': ci, 'retrained': False, 'held_out_test_used': False,
        'integrated_gradients_target': 'unscaled Cox log-risk score (higher = greater hazard)',
        'ig_baseline': 'zero vector in standardized input space',
        'ig_steps': IG_STEPS,
        'ig_mean_completeness_error': float(completeness.mean()),
        'caveats': [
            'Cox coefficient hazard ratios are conditional on the standardized input scale and must not be interpreted as causal effects.',
            'Clinical group attributions include feature changes to the learned reliability gate.',
            'MRI PCA attributions cannot be localized to physical voxels.',
            'The mixing weights alpha are not automatically equivalent to fractions of causal influence.',
            'The 74-patient validation cohort was previously used for model selection; the XAI findings are descriptive.',
            'Observed survival time and event status are used only for evaluation, not prediction.',
        ],
    }
    (OUT / 'survival_xai_metadata.json').write_text(json.dumps(info, indent=2))

    print(f'Validation N: {len(subjects)}, events: {int(event.sum())}')
    print(f'C-index: {ci:.4f}')
    print(f'IG mean |completeness error|: {completeness.mean():.6f}')
    print('Conditions:\n', condition_df[['condition', 'cindex', 'alpha_mri_mean', 'alpha_clinical_mean']].to_string(index=False))
    print('Top clinical groups:\n', feature_df.head(8).to_string(index=False))
    print('Output directory:', OUT)
    print('Original frozen TEST accessed: NO')


if __name__ == '__main__':
    main()
