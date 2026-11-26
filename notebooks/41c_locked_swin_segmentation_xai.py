#!/usr/bin/env python3
"""Notebook 41C: validation-only, disk-light Swin UNETR segmentation diagnostics.

Produces honest anatomical overlays and channel-ablation sensitivity summaries.
This is NOT a voxel attribution/causal explanation technique, and does not access test.
Never imports/executes historical Notebook 22: it parses it with Python AST.
"""
from pathlib import Path
import argparse
import ast
import csv
import json
import os
import time

# Headless images; no pyplot cache of MRI volumes.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import nibabel as nib
import pandas as pd
import torch
from monai.inferers import sliding_window_inference
from monai.networks.nets import SwinUNETR

ROOT = Path.home() / "Desktop" / "Project_Brain_Tumor"
EVALUATOR = ROOT / "notebooks" / "22_evaluate_swinunetr_test.py"
VAL_SPLIT = ROOT / "splits" / "validation_FROZEN.csv"
PREPROCESSED = ROOT / "preprocessed"
CHECKPOINT = ROOT / "models" / "swinunetr_best.pth"
OUT = ROOT / "results" / "xai" / "segmentation_locked_41c"
MODALITIES = ["T1", "T1C", "T2", "FLAIR"]
COLORS = {"ET": "#E75A71", "TC": "#F8B84E", "WT": "#24C5AE"}


def resolve_node(node, constants):
    if node is None:
        return None
    try:
        return ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError, RecursionError):
        if isinstance(node, ast.Name):
            return constants.get(node.id)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            v = resolve_node(node.operand, constants)
            return -v if isinstance(v, (int, float)) else None
    return None


def load_historical_settings(path):
    """Read constants and sliding-window function-call kwargs without executing old code."""
    if not path.exists():
        raise FileNotFoundError(f"Need historical evaluator: {path}")
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    constants = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            v = resolve_node(node.value, constants)
            if v is not None:
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        constants[target.id] = v
    calls = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and ((isinstance(node.func, ast.Name) and node.func.id == 'sliding_window_inference') or (isinstance(node.func, ast.Attribute) and node.func.attr == 'sliding_window_inference')):
            args = {k.arg: resolve_node(k.value, constants) for k in node.keywords if k.arg}
            # infer call positional arguments by function signature inputs, roi_size, sw_batch_size, predictor
            for i, key in enumerate(('inputs', 'roi_size', 'sw_batch_size', 'predictor')):
                if i < len(node.args) and key not in args:
                    args[key] = resolve_node(node.args[i], constants)
            calls.append((getattr(node, 'lineno', None), args))
    if not calls:
        raise RuntimeError(f"No sliding_window_inference call found in {path}. Refusing to guess evaluation configuration.")
    # Prioritize the last call in a main loop if multiple calls exist.
    line, kw = calls[-1]
    patch = kw.get('roi_size') or constants.get('PATCH_SIZE')
    overlap = kw.get('overlap')
    sw_batch = kw.get('sw_batch_size') or 1
    blend_mode = kw.get('mode') or 'constant'
    sigma_scale = kw.get('sigma_scale') or 0.125
    if not isinstance(patch, (list, tuple)) or len(patch) != 3 or not all(isinstance(x, int) for x in patch):
        raise RuntimeError('Could not extract exact roi_size from Notebook 22. Print the original sliding_window_inference call and adjust parser.')
    if overlap is None:
        raise RuntimeError('Could not extract overlap from Notebook 22. Refusing to silently assume overlap. Please print lines 340-365 of Notebook 22.')
    if not (isinstance(overlap, (float, int)) and 0 <= overlap < 1):
        raise RuntimeError(f'Invalid overlap parsed from Notebook 22: {overlap!r}')
    if not isinstance(sw_batch, int):
        raise RuntimeError(f'Unresolved sw_batch_size in Notebook 22: {sw_batch!r}')
    return {
        'source': str(path), 'source_line': line, 'roi_size': tuple(patch),
        'overlap': float(overlap), 'sw_batch_size': sw_batch,
        'mode': blend_mode, 'sigma_scale': sigma_scale,
    }


def load_subject_ids(path):
    df = pd.read_csv(path)
    names = {c.strip().lower().replace(' ', '_'): c for c in df.columns}
    col = next((names[x] for x in ('subject_id','subject','patient_id') if x in names), None)
    if col is None:
        raise RuntimeError(f'Cannot find subject ID in {list(df.columns)}')
    vals = df[col].astype(str).str.strip().tolist()
    if len(set(vals)) != len(vals):
        raise RuntimeError('Duplicate validation IDs')
    if len(vals) != 74:
        raise RuntimeError(f'Unexpected validation N={len(vals)}, expected 74')
    return vals


def load_case(subject):
    folder = PREPROCESSED / subject
    paths = [folder / f'{m}.nii.gz' for m in MODALITIES]
    paths.append(folder / 'SEG.nii.gz')
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    images = [np.asarray(nib.load(str(p)).dataobj, dtype=np.float32) for p in paths[:-1]]
    seg = np.asarray(nib.load(str(paths[-1])).dataobj, dtype=np.uint8)
    if len(set(x.shape for x in images + [seg])) != 1:
        raise RuntimeError(f'Image/label mismatch for {subject}: {[x.shape for x in images]} vs {seg.shape}')
    if not set(np.unique(seg).tolist()).issubset({0,1,2,4}):
        raise RuntimeError(f'Invalid raw labels for {subject}: {np.unique(seg)}')
    img = np.stack(images, axis=0)
    if not np.isfinite(img).all():
        raise RuntimeError(f'NaN/Inf in MRI for {subject}')
    return img, seg


def regions(label):
    return {'ET': label == 4, 'TC': np.isin(label, (1,4)), 'WT': np.isin(label, (1,2,4))}


def dice(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    denom = int(a.sum() + b.sum())
    return 1.0 if denom == 0 else float(2 * np.logical_and(a,b).sum() / denom)


def iou(a, b):
    union = int(np.logical_or(a,b).sum())
    return 1.0 if union == 0 else float(np.logical_and(a,b).sum() / union)


def infer(model, image, config, device):
    input_t = torch.from_numpy(np.ascontiguousarray(image)).unsqueeze(0).to(device)
    with torch.no_grad():
        with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=device.type=='cuda'):
            logits = sliding_window_inference(
                inputs=input_t, roi_size=config['roi_size'],
                sw_batch_size=config['sw_batch_size'], predictor=model,
                overlap=config['overlap'], mode=config['mode'],
                sigma_scale=config['sigma_scale'],
                sw_device=device, device=torch.device('cpu'),
                # CPU aggregation saves VRAM on 16 GB cards, preserves outputs up to rounding.
            )
    lab = logits.argmax(dim=1)[0].cpu().numpy().astype(np.uint8)
    del logits, input_t
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    # Network class index 3 maps to original BraTS class 4.
    lab[lab == 3] = 4
    return lab


def image_2d(vol, z):
    # Preprocessed RAS data; show anatomical 2D orthogonal slice without rescaling spatial coordinates.
    # Rotating for display does not change region overlap calculations.
    return np.rot90(vol[:, :, z])


def overlay(ax, anatomical, masks, title, region=None):
    bg = image_2d(anatomical, 0) if anatomical.ndim == 3 and anatomical.shape[-1] == 1 else anatomical
    valid = np.isfinite(bg) & (bg != 0)
    vmin, vmax = np.percentile(bg[valid], [2, 98]) if valid.any() else (0,1)
    ax.imshow(bg, cmap='gray', vmin=vmin, vmax=max(vmax, vmin+1e-6), interpolation='nearest')
    if region is None:
        regions_to_show = ('WT', 'TC', 'ET')
    else:
        regions_to_show = (region,)
    for key in regions_to_show:
        mask = masks[key]
        if mask.any():
            ax.contour(mask.astype(np.uint8), levels=[0.5], colors=[COLORS[key]], linewidths=1.5)
    ax.set_title(title, fontsize=10)
    ax.axis('off')


def figure_for_subject(subject, image, gt, pred, out_file):
    rgt, rpd = regions(gt), regions(pred)
    # Choose axial slice using GT WT extent; no outcome-based patient cherry-picking.
    score = rgt['WT'].sum(axis=(0,1))
    z = int(np.argmax(score)) if score.any() else gt.shape[-1] // 2
    backdrop = image_2d(image[3], z)
    fig, axes = plt.subplots(2, 3, figsize=(12, 8), constrained_layout=True)
    for j, key in enumerate(('WT','TC','ET')):
        overlay(axes[0,j], backdrop, {key:image_2d(rgt[key],z)}, f'{key} — ground truth',region=key)
        overlay(axes[1,j], backdrop, {key:image_2d(rpd[key],z)}, f'{key} — Swin prediction | Dice={dice(rgt[key],rpd[key]):.3f}',region=key)
    fig.suptitle(f'{subject} | FLAIR | axial slice index {z} | contours: WT=teal, TC=gold, ET=rose',fontsize=12)
    fig.savefig(out_file, dpi=150, bbox_inches='tight')
    plt.close(fig)


def figure_ablation(subject, image, gt, clean, ablation_preds, out_file):
    z = int(np.argmax(regions(gt)['WT'].sum(axis=(0,1))))
    bg = image_2d(image[3],z)
    items = [('GT', gt), ('Clean',clean)] + list(ablation_preds.items())
    fig, axs = plt.subplots(1,len(items), figsize=(4.25*len(items),4.5),constrained_layout=True)
    for ax,(title,lab) in zip(axs,items):
        overlay(ax, bg, {'WT':image_2d(regions(lab)['WT'],z)},title,region='WT')
    fig.suptitle(f'{subject} | WT boundary sensitivity to channel suppression (not a saliency map)')
    fig.savefig(out_file,dpi=140,bbox_inches='tight')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cases',type=int,default=3,help='First N cases in frozen validation split (default 3)')
    parser.add_argument('--ablate',nargs='*',default=['T1C','FLAIR'],choices=MODALITIES,
                        help='Modality channels set to zero; use --ablate with no names to disable')
    args = parser.parse_args()
    if not (1 <= args.cases <= 10):
        raise RuntimeError('Use 1 to 10 cases only: this is a small XAI case-series, not re-evaluation.')
    print('='*90)
    print('NOTEBOOK 41C — LOCKED SWIN SEGMENTATION: VALIDATION OVERLAYS & ABLATION')
    print('Original frozen TEST accessed: NO | checkpoint training: NO')
    print('='*90)
    config = load_historical_settings(EVALUATOR)
    print('Original evaluator settings (AST, not executing old evaluator):',config)
    if tuple(config['roi_size']) != (128,128,96):
        print('NOTE: evaluator ROI differs from documented 128x128x96; using original evaluator values')
    subjects = load_subject_ids(VAL_SPLIT)[:args.cases]
    if not CHECKPOINT.exists():
        raise FileNotFoundError(CHECKPOINT)
    OUT.mkdir(parents=True,exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = SwinUNETR(in_channels=4,out_channels=4,feature_size=24,use_checkpoint=False)
    checkpoint = torch.load(CHECKPOINT,map_location='cpu',weights_only=False)
    state = checkpoint.get('model_state_dict',checkpoint) if isinstance(checkpoint,dict) else checkpoint
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    print('Checkpoint weights loaded strictly; device:',device)
    print('Selected frozen-validation subjects:',subjects)
    print('Ablations:',args.ablate)
    rows=[]; ablation_rows=[]
    for n,subject in enumerate(subjects,1):
        start=time.monotonic()
        image,truth=load_case(subject)
        clean=infer(model,image,config,device)
        r_gt, r_clean=regions(truth),regions(clean)
        row={'subject_id':subject, 'split':'validation', 'shape':str(truth.shape)}
        for k in ('ET','TC','WT'):
            row[f'{k.lower()}_dice']=dice(r_gt[k],r_clean[k])
            row[f'{k.lower()}_iou']=iou(r_gt[k],r_clean[k])
            row[f'{k.lower()}_gt_voxels']=int(r_gt[k].sum())
            row[f'{k.lower()}_pred_voxels']=int(r_clean[k].sum())
        rows.append(row)
        figure_for_subject(subject,image,truth,clean,OUT/f'{subject}_regions.png')
        ablation_preds={}
        for modality in args.ablate:
            changed=image.copy()
            changed[MODALITIES.index(modality)] = 0.0
            pert=infer(model,changed,config,device)
            ablation_preds[f'{modality} absent']=pert
            rp=regions(pert)
            abr={'subject_id':subject,'ablated_modality':modality,'split':'validation'}
            for k in ('ET','TC','WT'):
                abr[f'{k.lower()}_dice_vs_clean']=dice(r_clean[k],rp[k])
                abr[f'{k.lower()}_dice_vs_gt']=dice(r_gt[k],rp[k])
                abr[f'{k.lower()}_dice_change_vs_gt']=abr[f'{k.lower()}_dice_vs_gt']-row[f'{k.lower()}_dice']
            ablation_rows.append(abr)
            del changed,pert
        if ablation_preds:
            figure_ablation(subject,image,truth,clean,ablation_preds,OUT/f'{subject}_ablation_wt.png')
        print(f'[{n}/{len(subjects)}] {subject} ET={row["et_dice"]:.4f}, TC={row["tc_dice"]:.4f}, WT={row["wt_dice"]:.4f} | {time.monotonic()-start:.1f}s')
        del image,truth,clean,ablation_preds
    pd.DataFrame(rows).to_csv(OUT/'validation_case_metrics.csv',index=False)
    if ablation_rows:
        pd.DataFrame(ablation_rows).to_csv(OUT/'modality_ablation_sensitivity.csv',index=False)
    (OUT/'run_configuration.json').write_text(json.dumps({
        **config, 'roi_size':list(config['roi_size']), 'subjects':subjects,
        'ablated_modalities':args.ablate,'original_test_accessed':False,
        'description':'Only a small deterministic validation subset; channel ablation is sensitivity, not causal attribution; logits assembled on CPU for VRAM safety.'
    },indent=2,default=str))
    print('\nMean per-region Dice over selected validation cases only:')
    print(pd.DataFrame(rows)[['et_dice','tc_dice','wt_dice']].mean().to_string())
    print('\nSaved:',OUT)
    print('DO NOT report subset means as full-validation or test metrics.')
    print('DO NOT interpret modality-ablation sensitivity as voxelwise saliency.')
    print('Original test accessed: NO')

if __name__=='__main__':
    main()
