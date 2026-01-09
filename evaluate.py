"""
Evaluation Script - Compare PSNR across 3 denoiser models

Usage:
    python evaluate.py --num_images 100
"""

import os
import sys
import argparse
import random
from pathlib import Path

import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from tqdm import tqdm

# Add project paths
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / 'models' / 'denoiser'))
sys.path.insert(0, str(PROJECT_ROOT / 'models' / 'modified'))

from network_unet import UNetRes
from dsc_unet import UNetResDSC
from fpn_unet import UNetResFPN
from unet_attention import UNetAttention
from plain_unet import PlainUNet as UNetPlain
from residual_unet import ResUNet as ResidualUNet
from drunet_crossfield import DualTaskDRUNet
import torch

# Device
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def compute_psnr(pred, target):
    """Compute PSNR between two numpy arrays (0-1 range)."""
    mse = np.mean((pred - target) ** 2)
    if mse == 0:
        return float('inf')
    return 20 * np.log10(1.0) - 10 * np.log10(mse)


def load_models():
    """Load all models."""
    models = {}
    # Helper: load checkpoint into model with filtering/adaptation
    def load_checkpoint_to_model(model, weight_path):
        model.to(DEVICE).eval() 
        
        if not (weight_path and Path(weight_path).exists()):
            print(f"⚠️ Warning: Checkpoint not found at {weight_path}")
            return False, []

        try:
            raw = torch.load(weight_path, map_location=DEVICE)
        except Exception as e:
            print(f"⚠️ Error loading file: {e}")
            return False, []

        raw = torch.load(weight_path, map_location=DEVICE)
        if isinstance(raw, dict):
            if 'params' in raw:
                state_dict = raw['params']
            elif 'model_state_dict' in raw:
                state_dict = raw['model_state_dict']
            elif 'state_dict' in raw:
                state_dict = raw['state_dict']
            else:
                state_dict = raw
        else:
            state_dict = raw

        model_state = model.state_dict()
        filtered = {}

        def try_adapt(ck, target_shape):
            try:
                ts = tuple(target_shape)
                if ck.ndim == 4 and len(ts) == 4:
                    # conv weights: [out, in, kh, kw]
                    if ck.shape[0] == ts[0] and ck.shape[2:] == ts[2:]:
                        if ck.shape[1] == 1 and ts[1] > 1:
                            return ck.repeat(1, ts[1], 1, 1)
                if ck.ndim == 1 and len(ts) == 1:
                    if ck.shape[0] == 1 and ts[0] > 1:
                        return ck.repeat(ts[0])
            except Exception:
                return None
            return None

        for k, v in model_state.items():
            if k in state_dict and state_dict[k].shape == v.shape:
                filtered[k] = state_dict[k]
            elif k in state_dict:
                adapted = try_adapt(state_dict[k], v.shape)
                if adapted is not None:
                    filtered[k] = adapted

        missing, unexpected = model.load_state_dict(filtered, strict=False)
        model.to(DEVICE).eval()
        return (len(missing) == 0), list(missing)

    # Load models using compilation weights
    compilation = PROJECT_ROOT / 'weights' / 'compilation'

    # Baseline (DRUNet)
    print('Loading Baseline...')
    baseline = UNetRes(in_nc=2, out_nc=1, nc=[64, 128, 256, 512], nb=4, act_mode='R')
    # Prefer original denoiser weights if present (better match)
    denoiser_path = PROJECT_ROOT / 'weights' / 'denoiser' / 'drunet_gray.pth'
    if denoiser_path.exists():
        ok, missing = load_checkpoint_to_model(baseline, denoiser_path)
        print(f"  Baseline loaded from denoiser/ (missing: {len(missing)})")
    else:
        ok, missing = load_checkpoint_to_model(baseline, compilation / 'model_drunet_final.pth')
        print(f"  Baseline loaded from compilation (missing: {len(missing)})")
    models['Baseline'] = baseline

    # DSC
    print('Loading DSC...')
    dsc = UNetResDSC(in_nc=2, out_nc=1, nc=[64,128,256,512], nb=4, act_mode='R')
    ok, missing = load_checkpoint_to_model(dsc, compilation / 'dsc_best.pth')
    print(f"  DSC loaded - missing: {len(missing)}")
    models['DSC'] = dsc

    # FPN
    print('Loading FPN...')
    fpn = UNetResFPN(in_nc=2, out_nc=1, nc=[64,128,256,512], nb=4, act_mode='R')
    ok, missing = load_checkpoint_to_model(fpn, compilation / 'fpn_best.pth')
    print(f"  FPN loaded - missing: {len(missing)}")
    models['FPN'] = fpn

    # FPN Phase1
    print('Loading FPN-Phase1...')
    fpn1 = UNetResFPN(in_nc=2, out_nc=1, nc=[64,128,256,512], nb=4, act_mode='R')
    ok, missing = load_checkpoint_to_model(fpn1, compilation / 'fpn_phase1_best.pth')
    print(f"  FPN-Phase1 loaded - missing: {len(missing)}")
    models['FPN-Phase1'] = fpn1

    # Attention
    print('Loading Attention...')
    att = UNetAttention(in_nc=2, out_nc=1, nc=[64,128,256,512], nb=4, act_mode='R')
    ok, missing = load_checkpoint_to_model(att, compilation / 'att_best_final.pth')
    print(f"  Attention loaded - missing: {len(missing)}")
    models['Attention'] = att

    # Plain
    print('Loading Plain...')
    plain = UNetPlain(in_nc=1, out_nc=1)
    ok, missing = load_checkpoint_to_model(plain, compilation / 'plain_denoiser_epoch20.pth')
    print(f"  Plain loaded - missing: {len(missing)}")
    models['Plain'] = plain

    # Residual
    print('Loading Residual...')
    residual = ResidualUNet(in_nc=1, out_nc=1)
    ok, missing = load_checkpoint_to_model(residual, compilation / 'residual_denoiser_epoch20.pth')
    print(f"  Residual loaded - missing: {len(missing)}")
    models['Residual'] = residual

    # DRUNet CrossField (dual-task)
    print('Loading DRUNet-CF...')
    drunet_cf = DualTaskDRUNet()
    ok, missing = load_checkpoint_to_model(drunet_cf, compilation / 'cross_field-controlled.pth')
    print(f"  DRUNet-CF loaded - missing: {len(missing)}")
    models['DRUNet-CF'] = drunet_cf

    return models


@torch.no_grad()
def denoise_image(model, noisy, noise_level):
    """Denoise a single image."""
    h, w = noisy.shape
    
    # Pad to divisible by 8
    pad_h = (8 - h % 8) % 8
    pad_w = (8 - w % 8) % 8
    if pad_h > 0 or pad_w > 0:
        noisy = np.pad(noisy, ((0, pad_h), (0, pad_w)), mode='reflect')
    
    # Create input according to model's expected input channels.
    # Infer expected input channels by finding the first conv weight in model parameters.
    expected_in = 1
    for name, param in model.named_parameters():
        if param.ndim == 4:  # conv weight
            expected_in = param.shape[1]
            break

    noise_map = np.full_like(noisy, noise_level / 255.0)
    if expected_in == 2:
        input_tensor = np.stack([noisy, noise_map], axis=0)
        input_tensor = torch.from_numpy(input_tensor).float().unsqueeze(0).to(DEVICE)
    elif expected_in == 1:
        input_tensor = torch.from_numpy(noisy.astype(np.float32)).float().unsqueeze(0).unsqueeze(0).to(DEVICE)
    else:
        # Fallback: if model expects 3 channels, replicate grayscale into 3 channels
        if expected_in == 3:
            stacked = np.stack([noisy, noisy, noisy], axis=0)
            input_tensor = torch.from_numpy(stacked).float().unsqueeze(0).to(DEVICE)
        else:
            # Generic: pad or truncate channels as needed (use noisy + noise_map then repeat)
            base = np.stack([noisy, noise_map], axis=0)
            if expected_in > 2:
                reps = (expected_in + 1) // 2
                tiled = np.tile(base, (reps, 1, 1))[:expected_in]
                input_tensor = torch.from_numpy(tiled).float().unsqueeze(0).to(DEVICE)
            else:
                input_tensor = torch.from_numpy(base[:expected_in].astype(np.float32)).float().unsqueeze(0).to(DEVICE)
    
    # Denoise
    output = model(input_tensor)
    # If model returns tuple (denoised, colorized), take first
    if isinstance(output, (tuple, list)):
        output = output[0]
    result = output.squeeze().cpu().numpy()
    
    # Crop
    result = result[:h, :w]
    return np.clip(result, 0, 1)


def evaluate(test_dir, models, num_images=100, noise_levels=[15, 25, 50]):
    """Evaluate all models on test images."""
    
    # Get image paths
    image_paths = list(Path(test_dir).glob('*.jpg'))
    if len(image_paths) > num_images:
        image_paths = random.sample(image_paths, num_images)
    
    print(f"\nEvaluating on {len(image_paths)} images...")
    
    results = {name: {nl: [] for nl in noise_levels} for name in models.keys()}
    
    for img_path in tqdm(image_paths, desc="Evaluating"):
        # Load image
        img = Image.open(img_path).convert('L')
        clean = np.array(img).astype(np.float32) / 255.0
        
        # Resize if too large
        if clean.shape[0] > 256 or clean.shape[1] > 256:
            img = img.resize((256, 256), Image.BILINEAR)
            clean = np.array(img).astype(np.float32) / 255.0
        
        for noise_level in noise_levels:
            # Add noise
            sigma = noise_level / 255.0
            noise = np.random.randn(*clean.shape).astype(np.float32) * sigma
            noisy = np.clip(clean + noise, 0, 1)
            
            for name, model in models.items():
                denoised = denoise_image(model, noisy, noise_level)
                psnr = compute_psnr(denoised, clean)
                results[name][noise_level].append(psnr)
    
    return results


def print_results(results, noise_levels):
    """Print results table."""
    print("\n" + "="*60)
    print("PSNR Results (dB) - Higher is Better")
    print("="*60)
    
    # Header
    header = f"{'Model':<15}"
    for nl in noise_levels:
        header += f" | σ={nl:<4}"
    header += " | Average"
    print(header)
    print("-"*60)
    
    # Data rows
    for name, nl_results in results.items():
        row = f"{name:<15}"
        avg_all = []
        for nl in noise_levels:
            avg = np.mean(nl_results[nl])
            avg_all.append(avg)
            row += f" | {avg:>5.2f}"
        row += f" | {np.mean(avg_all):>5.2f}"
        print(row)
    
    print("="*60)


def main():
    parser = argparse.ArgumentParser(description='Evaluate denoiser models')
    parser.add_argument('--test_dir', type=str, default='data_filtered/test',
                        help='Directory with test images')
    parser.add_argument('--num_images', type=int, default=100)
    parser.add_argument('--noise_levels', type=int, nargs='+', default=[15, 25, 50])
    args = parser.parse_args()
    
    print(f"Using device: {DEVICE}")
    
    # Load models
    models = load_models()
    
    # Evaluate
    results = evaluate(args.test_dir, models, args.num_images, args.noise_levels)
    
    # Print results
    print_results(results, args.noise_levels)


if __name__ == '__main__':
    main()