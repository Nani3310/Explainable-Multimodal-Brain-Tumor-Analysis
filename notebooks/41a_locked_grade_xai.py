"""Notebook 41A: lightweight XAI for the locked Notebook-35B grade classifier.

Uses the same checkpoint and preprocessing; validation only; no training/test access.
Produces: gated modality audits, integrated-gradients, compact figures, CSVs.
"""
from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path.home() / 'Desktop' / 'Project_Brain_Tumor'
VAL_CACHE = ROOT / 'results/mri_clinical_grade_validation_mri_features.npz'
MASTER = ROOT / 'clinical/UCSF_PDGM_Clean_495_Patient_Master.xlsx'
PREPROCESSOR = ROOT / 'models/mri_clinical_grade_simple_fusion_best.pkl'
CHECKPOINT = ROOT / 'models/mri_clinical_grade_degradation_aware_reliability_best.pth'
ORIGINAL_PREDICTIONS = ROOT / 'results/mri_clinical_grade_degradation_aware_validation_predictions.csv'
OUT = ROOT / 'results/xai/grade_locked_41a'
OUT.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device('cpu')  # small feature model: no GPU memory required
SEED = 42
IG_STEPS = 48
CLASS_TO_GRADE = {0: 2, 1: 3, 2: 4}
GRADE_TO_CLASS = {2: 0, 3: 1, 4: 2}


def norm_name(value):
    return (str(value).strip().lower().replace(' ', '_').replace('-', '_')
            .replace('/', '_').replace('(', '').replace(')', '').replace('.', ''))


def col(df, choices):
    lookup = {norm_name(x): x for x in df.columns}
    for candidate in choices:
        if norm_name(candidate) in lookup:
            return lookup[norm_name(candidate)]
    raise KeyError(f'Missing column {choices}. Available: {list(df.columns)}')


# The EXACT inference architecture from Notebook 35B. Constructor weights
# initialize arbitrarily; checkpoint below fully overrides them.
class DegradationAwareReliabilityNet(nn.Module):
    def __init__(self, mri_input_dim, clinical_input_dim):
        super().__init__()
        self.mri_branch = nn.Sequential(
            nn.Linear(mri_input_dim, 128), nn.LayerNorm(128), nn.GELU(),
            nn.Dropout(0.25), nn.Linear(128, 64), nn.LayerNorm(64), nn.GELU())
        self.clinical_branch = nn.Sequential(
            nn.Linear(clinical_input_dim, 64), nn.LayerNorm(64), nn.GELU(),
            nn.Dropout(0.20), nn.Linear(64, 64), nn.LayerNorm(64), nn.GELU())
        self.fusion_head = nn.Sequential(
            nn.Linear(128, 64), nn.LayerNorm(64), nn.GELU(),
            nn.Dropout(0.30), nn.Linear(64, 3))
        self.reliability_gate = nn.Sequential(
            nn.Linear(128, 64), nn.LayerNorm(64), nn.GELU(),
            nn.Dropout(0.10), nn.Linear(64, 2))

    def forward(self, mri, clinical):
        mri_embedding = self.mri_branch(mri)
        clinical_embedding = self.clinical_branch(clinical)
        alpha = torch.softmax(self.reliability_gate(
            torch.cat([mri_embedding, clinical_embedding], dim=1)), dim=1)
        logits = self.fusion_head(torch.cat([
            2.0 * alpha[:, 0:1] * mri_embedding,
            2.0 * alpha[:, 1:2] * clinical_embedding], dim=1))
        return logits, alpha, mri_embedding, clinical_embedding


def corrupt(x, mask_rate, noise_std, seed):
    rng = np.random.default_rng(seed)
    mask = rng.random(x.shape) < mask_rate
    noise = rng.normal(0.0, noise_std, x.shape).astype(np.float32)
    return np.where(mask, 0, x.astype(np.float32) + noise).astype(np.float32)


def infer(model, mri, clin):
    with torch.no_grad():
        logits, alpha, *_ = model(
            torch.as_tensor(mri, dtype=torch.float32, device=DEVICE),
            torch.as_tensor(clin, dtype=torch.float32, device=DEVICE))
        p = torch.softmax(logits, dim=1).cpu().numpy()
    return p, alpha.cpu().numpy()


def integrated_gradients(model, mri, clinical, target, steps=48):
    """IG in transformed model-input space, zero reference (~train mean).

    Targets refer to raw grade logits, not probabilities.
    Computes entire validation cohort at once. Returns N x (mri+clinical).
    """
    mri = torch.as_tensor(mri, dtype=torch.float32, device=DEVICE)
    clinical = torch.as_tensor(clinical, dtype=torch.float32, device=DEVICE)
    target = torch.as_tensor(target, dtype=torch.int64, device=DEVICE)
    all_input = torch.cat([mri, clinical], dim=1)
    total_grad = torch.zeros_like(all_input)
    mri_dim = mri.shape[1]
    # Midpoint Riemann rule; baseline is zero in standardized model feature space.
    for k in range(steps):
        fractional = (k + .5) / steps
        x = (all_input * fractional).detach().requires_grad_(True)
        model.zero_grad(set_to_none=True)
        logits, *_ = model(x[:, :mri_dim], x[:, mri_dim:])
        selected = logits.gather(1, target[:, None]).sum()
        grad = torch.autograd.grad(selected, x, retain_graph=False)[0]
        total_grad += grad.detach()
    return (all_input * (total_grad / steps)).detach().cpu().numpy()


def clinical_groups(preprocessor, numeric, categorical, expected_dimension):
    """Recover contiguous transformed indices from a fitted ColumnTransformer.

    Avoid name-prefix heuristics that can accidentally combine one-hot groups.
    """
    groups = {}
    idx = 0
    for feature in numeric:
        groups[feature] = [idx]
        idx += 1
    cat_pipeline = preprocessor.named_transformers_['categorical']
    onehot = cat_pipeline.named_steps['onehot']
    for feature, cats in zip(categorical, onehot.categories_):
        # handle possible infrequent categories if encoder groups them
        # for this locked pipeline, unknown values were ignored, no drop used.
        n_cols = len(cats)
        if getattr(onehot, 'drop_idx_', None) is not None:
            drop_idx = onehot.drop_idx_[len(groups) - len(numeric)]
            n_cols -= int(drop_idx is not None)
        groups[feature] = list(range(idx, idx + n_cols))
        idx += n_cols
    if idx != expected_dimension:
        raise RuntimeError(
            f'Clinical feature grouping dimension {idx} != actual {expected_dimension}. '
            'Do not use incorrectly mapped attributions; inspect fitted encoder.')
    return groups


def clinical_data(master, subjects, numeric, categorical):
    id_col = col(master, ['subject_id', 'subject id', 'patient_id'])
    candidates = {
        'age': ['age', 'age_at_mri', 'age at mri', 'age_at_diagnosis'],
        'sex': ['sex', 'gender'],
        'mgmt': ['mgmt', 'mgmt_status', 'mgmt status'],
        'idh': ['idh', 'idh_status', 'idh status'],
        'one_p_19q': ['one_p_19q', '1p_19q', '1p/19q', '1p19q', '1p_19q_status'],
        'eor': ['eor', 'extent_of_resection', 'extent of resection'],
        'biopsy_prior_to_imaging': ['biopsy_prior_to_imaging', 'biopsy prior to imaging', 'prior_biopsy', 'biopsy_prior'],
    }
    fields = list(dict.fromkeys(numeric + categorical))
    selected = [col(master, candidates.get(f, [f])) for f in fields]
    df = master[[id_col] + selected].copy()
    df.columns = ['subject_id'] + fields
    df['subject_id'] = df['subject_id'].astype(str).str.strip()
    if df['subject_id'].duplicated().any():
        # master may contain unrelated follow-ups, but duplicate requested IDs
        if df[df.subject_id.isin(subjects)].subject_id.duplicated().any():
            raise RuntimeError('Duplicate selected subjects in clinical master')
    df = df.set_index('subject_id').reindex(subjects)
    if df.isna().all(axis=1).any():
        raise RuntimeError('Some validation subject IDs absent from clinical master')
    for f in numeric:
        df[f] = pd.to_numeric(df[f], errors='coerce')
    for f in categorical:
        df[f] = df[f].map(lambda v: str(v).strip() if pd.notna(v) else np.nan)
    return df.reset_index()


def save_bar(dataframe, name, column, title, filename, top=12):
    plot = dataframe.sort_values(column, ascending=False).head(top).sort_values(column)
    fig, ax = plt.subplots(figsize=(9, max(3.5, .38 * len(plot) + 1)))
    ax.barh(plot[name].astype(str), plot[column].astype(float))
    ax.set_xlabel('Mean absolute integrated-gradient attribution (logit units)')
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(OUT / filename, dpi=170)
    plt.close(fig)


def main():
    print('=' * 82)
    print('NOTEBOOK 41A — LOCKED DEGRADATION-AWARE GRADE XAI')
    print('=' * 82)
    print('No retraining. No segmentation volumes. Original frozen TEST not loaded.')

    required = [VAL_CACHE, MASTER, PREPROCESSOR, CHECKPOINT]
    for fp in required:
        if not fp.exists():
            raise FileNotFoundError(f'Required artifact not found: {fp}')

    pack = joblib.load(PREPROCESSOR)
    expected_keys = ['mri_scaler', 'mri_pca', 'clinical_preprocessor',
                     'fusion_scaler', 'clinical_numeric_features',
                     'clinical_categorical_features']
    for key in expected_keys:
        if key not in pack:
            raise KeyError(f'Missing key in locked preprocessing: {key}')
    numeric = list(pack['clinical_numeric_features'])
    categorical = list(pack['clinical_categorical_features'])

    with np.load(VAL_CACHE, allow_pickle=True) as cache:
        if not {'subject_id', 'features', 'grade'}.issubset(cache.files):
            raise RuntimeError(f'Missing expected validation cache keys {cache.files}')
        subjects = [str(x).strip() for x in cache['subject_id']]
        raw_mri = cache['features'].astype(np.float64)
        true_grade = cache['grade'].astype(int)

    if len(subjects) != 74 or len(set(subjects)) != 74:
        raise RuntimeError('Validation cache should contain exactly 74 distinct subjects')
    if not set(true_grade).issubset({2, 3, 4}):
        raise RuntimeError('Invalid grade in validation cache')

    master = pd.read_excel(MASTER, sheet_name='Patient_Master_495')
    clinical = clinical_data(master, subjects, numeric, categorical)
    X_mri = pack['mri_pca'].transform(pack['mri_scaler'].transform(raw_mri))
    X_clinical = pack['clinical_preprocessor'].transform(
        clinical[numeric + categorical])
    X_clinical = np.asarray(X_clinical, dtype=np.float64)
    mri_dim = X_mri.shape[1]
    clin_dim = X_clinical.shape[1]
    joint = pack['fusion_scaler'].transform(np.concatenate([X_mri, X_clinical], 1))
    X_mri = np.asarray(joint[:, :mri_dim], dtype=np.float32)
    X_clinical = np.asarray(joint[:, mri_dim:], dtype=np.float32)

    checkpoint = torch.load(CHECKPOINT, map_location='cpu', weights_only=False)
    model = DegradationAwareReliabilityNet(mri_dim, clin_dim).to(DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    model.eval()

    y = np.array([GRADE_TO_CLASS[int(g)] for g in true_grade], dtype=int)
    prob, alpha = infer(model, X_mri, X_clinical)
    pred = prob.argmax(axis=1)
    pred_grade = np.array([CLASS_TO_GRADE[i] for i in pred])

    # Verify against the original Notebook 35B validation predictions whenever present.
    if ORIGINAL_PREDICTIONS.exists():
        ref = pd.read_csv(ORIGINAL_PREDICTIONS)
        needed = {'condition', 'subject_id', 'predicted_grade', 'alpha_mri'}
        if needed.issubset(ref.columns):
            ref = ref[ref.condition == 'clean'].copy()
            ref['subject_id'] = ref['subject_id'].astype(str).str.strip()
            ref = ref.set_index('subject_id').reindex(subjects)
            if ref.predicted_grade.isna().any():
                raise RuntimeError('Original locked predictions missing validation patients')
            discrepancies = (ref.predicted_grade.to_numpy().astype(int) != pred_grade).sum()
            if discrepancies:
                raise RuntimeError(f'Loaded model differs from saved original predictions for {discrepancies} patients')
            max_alpha_diff = np.max(np.abs(ref.alpha_mri.to_numpy() - alpha[:, 0]))
            if max_alpha_diff > 0.003:
                raise RuntimeError(f'Original alpha differs > tolerance: {max_alpha_diff:.6f}')
            print('Locked prediction reproduction: PASSED (74/74)')
        else:
            print('Original prediction file has different schema; exact reproduction audit skipped.')
    else:
        print('Original 35B predictions absent; relying on strict checkpoint load.')

    pred_df = pd.DataFrame({
        'subject_id': subjects, 'true_grade': true_grade, 'predicted_grade': pred_grade,
        'correct': (true_grade == pred_grade).astype(int),
        'p_g2': prob[:, 0], 'p_g3': prob[:, 1], 'p_g4': prob[:, 2],
        'alpha_mri': alpha[:, 0], 'alpha_clinical': alpha[:, 1],
    })
    pred_df.to_csv(OUT / 'grade_xai_validation_predictions.csv', index=False)

    conditions = {
        'clean': (X_mri, X_clinical),
        'mri_degraded': (corrupt(X_mri, .35, .75, SEED + 101), X_clinical),
        'clinical_degraded': (X_mri, corrupt(X_clinical, .30, .50, SEED + 202)),
        'mri_missing': (np.zeros_like(X_mri), X_clinical),
        'clinical_missing': (X_mri, np.zeros_like(X_clinical)),
    }
    cond_rows = []
    per_patient_gates = []
    for name, (mri, clin) in conditions.items():
        probs, gates = infer(model, mri, clin)
        guess = probs.argmax(axis=1)
        cond_rows.append({
            'condition': name,
            'macro_f1': float(f1_score(y, guess, average='macro', zero_division=0)),
            'accuracy': float(accuracy_score(y, guess)),
            'alpha_mri_mean': float(gates[:, 0].mean()),
            'alpha_mri_std': float(gates[:, 0].std(ddof=1)),
            'alpha_clinical_mean': float(gates[:, 1].mean()),
            'alpha_clinical_std': float(gates[:, 1].std(ddof=1)),
        })
        for sid, pair in zip(subjects, gates):
            per_patient_gates.append({'subject_id': sid, 'condition': name,
                                      'alpha_mri': float(pair[0]),
                                      'alpha_clinical': float(pair[1])})
    condition_df = pd.DataFrame(cond_rows)
    condition_df.to_csv(OUT / 'grade_xai_condition_summary.csv', index=False)
    pd.DataFrame(per_patient_gates).to_csv(OUT / 'grade_xai_gate_patient_conditions.csv', index=False)

    clean_alpha = condition_df.set_index('condition').loc['clean']
    shift = {
        'mri_degraded_down': condition_df.set_index('condition').loc['mri_degraded', 'alpha_mri_mean'] < clean_alpha.alpha_mri_mean,
        'clinical_degraded_down': condition_df.set_index('condition').loc['clinical_degraded', 'alpha_clinical_mean'] < clean_alpha.alpha_clinical_mean,
        'mri_missing_down': condition_df.set_index('condition').loc['mri_missing', 'alpha_mri_mean'] < clean_alpha.alpha_mri_mean,
        'clinical_missing_down': condition_df.set_index('condition').loc['clinical_missing', 'alpha_clinical_mean'] < clean_alpha.alpha_clinical_mean,
    }
    print('Reliability direction checks:', shift)

    # Integrated gradients: target the predicted class logit for each patient,
    # and separately target G3 logit for the challenging minority grade.
    print('Computing input-level IG, target=predicted grade and target=G3 ...')
    ig_pred = integrated_gradients(model, X_mri, X_clinical, pred, IG_STEPS)
    ig_g3 = integrated_gradients(model, X_mri, X_clinical, np.ones(len(y), dtype=int), IG_STEPS)

    # Ensure basic IG completeness against model logits at input and zero baseline.
    with torch.no_grad():
        lg, *_ = model(torch.from_numpy(X_mri), torch.from_numpy(X_clinical))
        zeros_lg, *_ = model(torch.zeros_like(torch.from_numpy(X_mri)),
                             torch.zeros_like(torch.from_numpy(X_clinical)))
        deltas = (lg - zeros_lg).gather(1, torch.from_numpy(pred).long()[:, None]).numpy().ravel()
    approx = ig_pred.sum(axis=1)
    completeness_err = np.abs(deltas - approx)
    print('IG completeness mean absolute error (logit):', round(float(completeness_err.mean()), 5))

    groups = clinical_groups(pack['clinical_preprocessor'], numeric, categorical, clin_dim)
    group_names = list(groups)
    group_signed = np.stack([ig_pred[:, mri_dim + np.asarray(groups[k])].sum(axis=1)
                             for k in group_names], axis=1)
    group_abs = np.stack([np.abs(ig_pred[:, mri_dim + np.asarray(groups[k])]).sum(axis=1)
                          for k in group_names], axis=1)
    g3_group_abs = np.stack([np.abs(ig_g3[:, mri_dim + np.asarray(groups[k])]).sum(axis=1)
                             for k in group_names], axis=1)

    clinical_summary = pd.DataFrame({
        'feature': group_names,
        'mean_absolute_ig_predicted_class': group_abs.mean(axis=0),
        'mean_signed_ig_predicted_class': group_signed.mean(axis=0),
        'mean_absolute_ig_g3_logit': g3_group_abs.mean(axis=0),
    }).sort_values('mean_absolute_ig_predicted_class', ascending=False)
    clinical_summary.to_csv(OUT / 'grade_xai_global_clinical_ig.csv', index=False)

    mri_summary = pd.DataFrame({
        'feature': [f'MRI_PCA_{i + 1:02d}' for i in range(mri_dim)],
        'mean_absolute_ig_predicted_class': np.abs(ig_pred[:, :mri_dim]).mean(axis=0),
        'mean_absolute_ig_g3_logit': np.abs(ig_g3[:, :mri_dim]).mean(axis=0),
    }).sort_values('mean_absolute_ig_predicted_class', ascending=False)
    mri_summary.to_csv(OUT / 'grade_xai_global_mri_pca_ig.csv', index=False)

    detail_rows = []
    for i, sid in enumerate(subjects):
        for j, name in enumerate(group_names):
            detail_rows.append({
                'subject_id': sid, 'true_grade': int(true_grade[i]),
                'predicted_grade': int(pred_grade[i]), 'modality': 'clinical',
                'feature': name, 'ig_predicted_logit_signed': float(group_signed[i, j]),
                'ig_predicted_logit_magnitude': float(group_abs[i, j]),
                'ig_g3_logit_magnitude': float(g3_group_abs[i, j]),
            })
        for j in range(mri_dim):
            detail_rows.append({
                'subject_id': sid, 'true_grade': int(true_grade[i]),
                'predicted_grade': int(pred_grade[i]), 'modality': 'mri_pca',
                'feature': f'MRI_PCA_{j + 1:02d}',
                'ig_predicted_logit_signed': float(ig_pred[i, j]),
                'ig_predicted_logit_magnitude': float(abs(ig_pred[i, j])),
                'ig_g3_logit_magnitude': float(abs(ig_g3[i, j])),
            })
    pd.DataFrame(detail_rows).to_csv(OUT / 'grade_xai_patient_feature_attributions.csv', index=False)

    # Pick illustrative validation cases, never choose on the held-out test.
    # One correct patient per grade, plus one G3 misclassification if present.
    chosen = []
    for grade in [2, 3, 4]:
        candidate = np.where((true_grade == grade) & (pred_grade == grade))[0]
        if len(candidate):
            chosen.append(int(candidate[np.argmax(prob[candidate, GRADE_TO_CLASS[grade]])]))
    bad_g3 = np.where((true_grade == 3) & (pred_grade != 3))[0]
    if len(bad_g3):
        chosen.append(int(bad_g3[np.argmax(prob[bad_g3].max(axis=1))]))
    sample_cases = []
    for i in dict.fromkeys(chosen):
        top_c = sorted(zip(group_names, group_signed[i], group_abs[i]),
                       key=lambda v: abs(v[2]), reverse=True)[:3]
        top_m = np.argsort(np.abs(ig_pred[i, :mri_dim]))[::-1][:3]
        sample_cases.append({
            'subject_id': subjects[i], 'true_grade': int(true_grade[i]),
            'predicted_grade': int(pred_grade[i]), 'alpha_mri': float(alpha[i, 0]),
            'alpha_clinical': float(alpha[i, 1]),
            'top_3_clinical_features': '; '.join(f'{k} ({signed:+.3f})' for k, signed, _ in top_c),
            'top_3_mri_components': '; '.join(f'MRI_PCA_{j+1:02d} ({ig_pred[i,j]:+.3f})' for j in top_m),
        })
    pd.DataFrame(sample_cases).to_csv(OUT / 'grade_xai_representative_cases.csv', index=False)

    save_bar(clinical_summary, 'feature', 'mean_absolute_ig_predicted_class',
             'Grade XAI — clinical input groups (development validation)',
             'grade_xai_clinical_importance.png')
    save_bar(mri_summary, 'feature', 'mean_absolute_ig_predicted_class',
             'Grade XAI — MRI PCA components (not voxel locations)',
             'grade_xai_mri_pca_importance.png', top=12)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    arr = condition_df[['alpha_mri_mean', 'alpha_clinical_mean']].to_numpy()
    xs = np.arange(len(condition_df))
    ax.bar(xs, arr[:, 0], label='MRI reliability weight')
    ax.bar(xs, arr[:, 1], bottom=arr[:, 0], label='Clinical reliability weight')
    ax.set_xticks(xs, condition_df.condition, rotation=22, ha='right')
    ax.set_ylabel('Mean gate weight (sums to 1)')
    ax.set_ylim(0, 1.07)
    ax.legend(loc='upper right')
    ax.set_title('Locked grade model: gate weights under missing/degraded inputs')
    fig.tight_layout()
    fig.savefig(OUT / 'grade_xai_gate_conditions.png', dpi=170)
    plt.close(fig)

    cm = confusion_matrix(true_grade, pred_grade, labels=[2, 3, 4])
    pd.DataFrame(cm, index=['true_G2', 'true_G3', 'true_G4'],
                 columns=['pred_G2', 'pred_G3', 'pred_G4']).to_csv(
                     OUT / 'grade_xai_confusion_matrix.csv')

    metadata = {
        'model': 'Locked 35B degradation-aware reliability grade',
        'checkpoint_epoch': int(checkpoint.get('epoch', -1)),
        'cohort': 'Original frozen 74-patient validation cohort',
        'held_out_test_accessed': False,
        'model_retrained': False,
        'ig_steps': IG_STEPS,
        'ig_baseline': 'zero in jointly standardized input coordinates',
        'integrated_gradients_target': 'class logit',
        'ig_mean_absolute_completeness_error_logit': float(completeness_err.mean()),
        'clean_macro_f1': float(f1_score(y, pred, average='macro', zero_division=0)),
        'clinical_feature_groups': group_names,
        'mri_input_dimension': mri_dim,
        'clinical_input_dimension': clin_dim,
        'gate_shift_checks': {key: bool(val) for key, val in shift.items()},
        'interpretation_notes': [
            'MRI attribution is to PCA features extracted from a frozen Swin representation, not to image voxels.',
            'Reliability gate alpha is a learned mixing weight, not a causal contribution percentage.',
            'Integrated gradients depends on baseline choice and should be interpreted as sensitivity of logits.',
            'The validation cohort was used in earlier model selection; these are descriptive XAI results, not external evidence.',
        ],
    }
    (OUT / 'grade_xai_metadata.json').write_text(json.dumps(metadata, indent=2))

    print('Original validation N:', len(subjects))
    print('Validation Macro-F1:', round(metadata['clean_macro_f1'], 4))
    print('Confusion matrix G2,G3,G4:\n', cm)
    print('Gate condition means:\n', condition_df[['condition', 'alpha_mri_mean', 'alpha_clinical_mean']].to_string(index=False))
    print('Top clinical groups:\n', clinical_summary[['feature', 'mean_absolute_ig_predicted_class']].head(7).to_string(index=False))
    print('Saved XAI outputs:', OUT)
    print('Frozen original TEST used: NO')


if __name__ == '__main__':
    main()
