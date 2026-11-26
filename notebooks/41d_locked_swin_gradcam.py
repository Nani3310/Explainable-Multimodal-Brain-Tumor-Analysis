#!/usr/bin/env python3
"""Notebook 41D: Grad-CAM for locked Swin UNETR segmentation (validation-only).

Uses the exact full-volume prediction routine from Notebook 41C, then performs
Grad-CAM on ONE 3D patch centered on the predicted whole tumor. The gradient
is for the local patch forward pass, NOT for the entire stitched sliding-window
prediction. Outputs are exploratory visual explanations, not lesion localization
accuracy, clinical validation, or causal explanations.

Usage:
  python notebooks/41d_locked_swin_gradcam.py
  python notebooks/41d_locked_swin_gradcam.py --cases 1
  python notebooks/41d_locked_swin_gradcam.py --cases 2 --patch-size 96 96 96
  python notebooks/41d_locked_swin_gradcam.py --layer decoder3
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from monai.networks.nets import SwinUNETR

ROOT = Path.home() / 'Desktop' / 'Project_Brain_Tumor'
HELPER = ROOT / 'notebooks' / '41c_locked_swin_segmentation_xai.py'
OUT_DIR = ROOT / 'results' / 'xai' / 'segmentation_locked_41d_gradcam'
REGION_NAMES = ('ET', 'TC', 'WT')
REGION_COLORS = {'ET': '#E75A71', 'TC': '#F8B84E', 'WT': '#24C5AE'}


def load_41c():
    """Reuse verified 41C: patient IDs, loading, AST config and inference."""
    if not HELPER.exists():
        raise FileNotFoundError(
            f'Notebook 41C required at {HELPER}. '
            'Keep 41C in notebooks/ alongside 41D.'
        )
    spec = importlib.util.spec_from_file_location('locked_segmentation_41c', HELPER)
    if spec is None or spec.loader is None:
        raise RuntimeError(f'Could not import helper {HELPER}')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def get_layer(model, layer_name):
    layers = dict(model.named_modules())
    if layer_name not in layers:
        candidates = sorted(k for k in layers if k.startswith('decoder'))
        raise RuntimeError(f'Layer {layer_name!r} not found. Decoder names: {candidates[:25]}')
    return layers[layer_name]


def crop_with_padding(arr, center, size):
    """Crop [C,X,Y,Z] or [X,Y,Z], pad zeros symmetrically if needed."""
    arr = np.asarray(arr)
    if arr.ndim not in (3, 4):
        raise ValueError(f'Unexpected volume shape: {arr.shape}')
    shape = arr.shape[-3:]
    starts = [int(np.round(c - s / 2)) for c, s in zip(center, size)]
    # Center crop within valid bounds when the volume is bigger than patch.
    starts = [max(0, min(st, max(0, n - s))) for st, n, s in zip(starts, shape, size)]
    ends = [min(n, st + s) for st, n, s in zip(starts, shape, size)]
    sliced = arr[(slice(None),) * (arr.ndim-3) + tuple(slice(a,b) for a,b in zip(starts,ends))]
    pad = [(0,0)] * (arr.ndim-3) + [(0, s - (b-a)) for a,b,s in zip(starts,ends,size)]
    result = np.pad(sliced, pad, mode='constant', constant_values=0)
    assert result.shape[-3:] == tuple(size)
    return np.ascontiguousarray(result), {'starts': starts, 'ends': ends, 'patch_size': list(size), 'source_shape': list(shape)}


def normalize_cam(cam):
    cam = np.nan_to_num(cam, nan=0.0, posinf=0.0, neginf=0.0)
    positive = cam[cam > 0]
    if positive.size == 0:
        return np.zeros_like(cam, dtype=np.float32), 'all_zero', 0.0
    scale = float(np.percentile(positive, 99.5))
    if scale <= 1e-12:
        return np.zeros_like(cam, dtype=np.float32), 'near_zero', scale
    return np.clip(cam / scale, 0, 1).astype(np.float32), 'ok', scale


def region_margin(logits, region):
    """Differentiable region-vs-rest logit margin [1,X,Y,Z].

    Network classes: 0=background, 1=NCR/NET, 2=edema, 3=ET.
    Regions: WT=(1,2,3); TC=(1,3); ET=(3).
    """
    x = logits.float()
    if region == 'ET':
        return x[:, 3] - torch.logsumexp(x[:, [0, 1, 2]], dim=1)
    if region == 'TC':
        return torch.logsumexp(x[:, [1, 3]], dim=1) - torch.logsumexp(x[:, [0, 2]], dim=1)
    if region == 'WT':
        return torch.logsumexp(x[:, [1, 2, 3]], dim=1) - x[:, 0]
    raise ValueError(region)


def patch_gradcam(model, layer, patch_img, patch_support, region, device):
    """One local patch forward/backward, Grad-CAM on decoder feature map."""
    if not patch_support.any():
        return None, {'status': 'empty_predicted_region', 'support_voxels': 0}
    stash = {}

    def hook(_module, _inp, output):
        tensor = output if isinstance(output, torch.Tensor) else output[0]
        if tensor.ndim != 5:
            raise RuntimeError(f'Hooked layer produced {tuple(tensor.shape)}; expected [B,C,X,Y,Z]')
        stash['activation'] = tensor
        tensor.register_hook(lambda grad: stash.__setitem__('gradient', grad))

    handle = layer.register_forward_hook(hook)
    input_tensor = torch.from_numpy(patch_img).unsqueeze(0).to(device=device, dtype=torch.float32)
    support = torch.from_numpy(patch_support.astype(np.float32)).unsqueeze(0).to(device)
    try:
        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=device.type == 'cuda'):
                logits = model(input_tensor)
                margin = region_margin(logits, region)
                target = (margin * support).sum() / support.sum().clamp_min(1)
            # No retain_graph: each target has a separate forward pass.
            target.backward()
        if 'gradient' not in stash or 'activation' not in stash:
            raise RuntimeError('Activation/gradient hook did not fire')
        activ = stash['activation'].detach().float()
        grad = stash['gradient'].detach().float()
        weights = grad.mean(dim=(2, 3, 4), keepdim=True)
        cam = torch.relu((weights * activ).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=patch_support.shape, mode='trilinear', align_corners=False)
        raw = cam[0, 0].detach().cpu().numpy()
        normalized, status, scale = normalize_cam(raw)
        return normalized, {
            'status': status, 'support_voxels': int(patch_support.sum()),
            'target_score': float(target.detach().cpu()),
            'activation_shape': list(activ.shape),
            'normalization_p995_positive': scale,
        }
    finally:
        handle.remove()
        model.zero_grad(set_to_none=True)
        del input_tensor, support
        stash.clear()
        if device.type == 'cuda':
            torch.cuda.empty_cache()


def rot2d(v, z):
    return np.rot90(v[:, :, z])


def show_base(ax, vol, z):
    img = rot2d(vol, z)
    good = img[np.isfinite(img) & (img != 0)]
    low, high = (np.percentile(good, [2, 98]) if good.size else (0., 1.))
    ax.imshow(img, cmap='gray', vmin=float(low), vmax=max(float(high), float(low)+1e-5))
    ax.axis('off')


def maybe_contour(ax, mask, z, color):
    m = rot2d(mask, z)
    if m.any() and not m.all():
        ax.contour(m.astype('uint8'), levels=[.5], colors=[color], linewidths=1.3)


def save_case_figure(subject, patch_img, gt_patch, pred_patch, cams, notes, target_z, out_file):
    fig, axs = plt.subplots(3, 4, figsize=(16, 11), constrained_layout=True)
    ref_regions = {
        'WT': np.isin(gt_patch, (1,2,4)),
        'TC': np.isin(gt_patch, (1,4)),
        'ET': gt_patch == 4,
    }
    pred_regions = {
        'WT': np.isin(pred_patch, (1,2,4)),
        'TC': np.isin(pred_patch, (1,4)),
        'ET': pred_patch == 4,
    }
    for i, region in enumerate(REGION_NAMES):
        for j in range(4):
            show_base(axs[i, j], patch_img[3], target_z)
        maybe_contour(axs[i, 1], ref_regions[region], target_z, REGION_COLORS[region])
        maybe_contour(axs[i, 2], pred_regions[region], target_z, REGION_COLORS[region])
        axs[i, 0].set_title(f'{region} | FLAIR', fontsize=10)
        axs[i, 1].set_title(f'{region} | GT contour', fontsize=10)
        axs[i, 2].set_title(f'{region} | predicted contour', fontsize=10)
        cam = cams.get(region)
        if cam is not None and np.any(cam > 0):
            rgba_cam = rot2d(cam, target_z)
            axs[i, 3].imshow(rgba_cam, cmap='inferno', vmin=0, vmax=1,
                             alpha=np.clip(rgba_cam * 0.75, 0, 0.75), interpolation='bilinear')
        maybe_contour(axs[i, 3], pred_regions[region], target_z, REGION_COLORS[region])
        axs[i, 3].set_title(f'{region} | Grad-CAM ({notes[region]["status"]})', fontsize=10)
    fig.suptitle(
        f'{subject} | frozen-validation | patch-wise Swin decoder Grad-CAM\n'
        'Gradients from local patch score, not the full sliding-window prediction', fontsize=13
    )
    fig.savefig(out_file, dpi=125, bbox_inches='tight')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', type=int, default=3, help='First N frozen-validation subjects (1-5)')
    parser.add_argument('--patch-size', nargs=3, type=int, default=[128,128,96], metavar=('X','Y','Z'))
    parser.add_argument('--layer', type=str, default='decoder2', help='MONAI SwinUNETR named decoder layer')
    parser.add_argument('--no-amp', action='store_true', help='Reserved: not currently needed; AMP is used on CUDA for memory')
    args = parser.parse_args()
    if not 1 <= args.cases <= 5:
        parser.error('--cases must be 1-5')
    if any(d <= 0 or d % 32 != 0 for d in args.patch_size):
        parser.error('Every patch dimension must be a positive multiple of 32, e.g. 128 128 96 or 96 96 96')
    if args.no_amp:
        print('NOTE: --no-amp requested, but AMP remains enabled on CUDA for memory safety.')
    print('='*90)
    print('NOTEBOOK 41D — LOCKED SWIN UNETR PATCH-LEVEL GRAD-CAM')
    print('NO TRAINING | NO FROZEN TEST | NO NEW MRI COPIES')
    print('='*90)
    helper = load_41c()
    cfg = helper.load_historical_settings(helper.EVALUATOR)
    print('Full-volume inference settings from 41C:', cfg)
    subjects = helper.load_subject_ids(helper.VAL_SPLIT)[:args.cases]
    print('Validation subjects:', subjects)
    print('Grad-CAM patch size:', args.patch_size, '| hook:', args.layer)
    if not helper.CHECKPOINT.is_file():
        raise FileNotFoundError(helper.CHECKPOINT)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = SwinUNETR(in_channels=4, out_channels=4, feature_size=24, use_checkpoint=False)
    checkpoint = torch.load(helper.CHECKPOINT, map_location='cpu', weights_only=False)
    state = checkpoint.get('model_state_dict', checkpoint) if isinstance(checkpoint, dict) else checkpoint
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    layer = get_layer(model, args.layer)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print('Weights loaded strictly. Device:', device)
    rows = []
    case_rows = []
    for i, subject in enumerate(subjects, 1):
        t0 = time.monotonic()
        image, gt = helper.load_case(subject)
        pred = helper.infer(model, image, cfg, device)
        wt = np.isin(pred, (1,2,4))
        if not wt.any():
            # Explain failure; center on GT for selecting image patch only.
            gt_wt = np.isin(gt, (1,2,4))
            voxels = np.argwhere(gt_wt)
            selection_source = 'GT WT center fallback (empty predicted WT)'
        else:
            voxels = np.argwhere(wt)
            selection_source = 'predicted WT center'
        center = np.median(voxels, axis=0).astype(int).tolist() if len(voxels) else [v//2 for v in gt.shape]
        patch_img, crop = crop_with_padding(image, center, args.patch_size)
        patch_gt, _ = crop_with_padding(gt, center, args.patch_size)
        patch_pred, _ = crop_with_padding(pred, center, args.patch_size)
        region_support = helper.regions(patch_pred)
        if region_support['WT'].any():
            z = int(np.argmax(region_support['WT'].sum(axis=(0,1))))
        else:
            z = int(np.argmax(helper.regions(patch_gt)['WT'].sum(axis=(0,1)))) if np.any(patch_gt) else args.patch_size[2]//2
        cams, notes = {}, {}
        for region in REGION_NAMES:
            try:
                cam, info = patch_gradcam(model, layer, patch_img, region_support[region], region, device)
            except torch.cuda.OutOfMemoryError as err:
                raise RuntimeError(
                    'GPU OOM during Grad-CAM. Rerun with --patch-size 96 96 96 --cases 1 '
                    '(smaller attribution context; full-volume segmentation prediction unchanged).'
                ) from err
            cams[region], notes[region] = cam, info
            rows.append({
                'subject_id':subject, 'split':'validation', 'region':region,
                'status': info['status'], 'target_score':info.get('target_score',np.nan),
                'support_voxels':info['support_voxels'], 'hook_layer':args.layer,
                'grad_patch_size':str(args.patch_size), 'target_slice_z_patch':z,
                'cam_max':float(cam.max()) if cam is not None else np.nan,
                'cam_mean_in_support':float(cam[region_support[region]].mean()) if cam is not None and region_support[region].any() else np.nan,
                'cam_mean_outside_support':float(cam[~region_support[region]].mean()) if cam is not None and (~region_support[region]).any() else np.nan,
            })
        png_file = OUT_DIR / f'{subject}_gradcam.png'
        save_case_figure(subject, patch_img, patch_gt, patch_pred, cams, notes, z, png_file)
        dice_per_region = {region:helper.dice(helper.regions(gt)[region],helper.regions(pred)[region]) for region in REGION_NAMES}
        case_rows.append({'subject_id':subject, 'split':'validation', **{f'{k.lower()}_full_volume_dice':v for k,v in dice_per_region.items()}, 'patch_center_source':selection_source, 'crop_start_xyz':str(crop['starts']), 'slice_index_full_z': int(crop['starts'][2] + z), 'heatmap_file': png_file.name})
        print(f'[{i}/{len(subjects)}] {subject}: ' + ' | '.join(f'{reg}={notes[reg]["status"]}' for reg in REGION_NAMES) + f' | {time.monotonic()-t0:.1f}s')
        del image, gt, pred, patch_img, patch_gt, patch_pred, cams, notes
    pd.DataFrame(rows).to_csv(OUT_DIR/'gradcam_region_summary.csv', index=False)
    pd.DataFrame(case_rows).to_csv(OUT_DIR/'gradcam_case_summary.csv', index=False)
    (OUT_DIR/'run_configuration.json').write_text(json.dumps({
        'checkpoint':str(helper.CHECKPOINT), 'historical_inference_settings':cfg,
        'gradcam_layer':args.layer, 'gradcam_patch_size':args.patch_size,
        'subjects':subjects, 'target':'mean region-vs-rest logit margin over detached full-volume predicted-region mask cropped to the XAI patch',
        'local_patch_gradient_not_stitched_output_gradient':True,
        'original_test_accessed':False, 'model_trained':False,
        'notes':'Grad-CAM is a local patch explanation of the segmentation model. Not an explanation of downstream grade/survival, and not causal validation.'
    }, indent=2, default=str))
    print('\nSaved:', OUT_DIR)
    print('Original frozen TEST accessed: NO. Model retraining: NO.')
    print('WARNING: per-case heatmaps are qualitative; the 3-patient subset is not population-level evidence.')


if __name__ == '__main__':
    main()
