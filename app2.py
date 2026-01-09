"""
Gradio UI for Image Denoiser & Colorizer
Features: Comparison of ALL Compilation Weights (DSC, FPN, FPN-Phase1, Attention, Plain, Residual, Baseline).

Usage:
    python app.py
"""

import gradio as gr
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image
import os
import sys
import importlib

# Add project root and models directory to path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'models', 'denoiser'))
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'models', 'colorizer'))
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'models', 'modified'))

# ================= 1. KONFIGURASI CUDA & OPTIMASI =================
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
USE_FP16 = True if torch.cuda.is_available() else False

print(f"🚀 Using device: {DEVICE}")
if torch.cuda.is_available():
    print(f"  - GPU: {torch.cuda.get_device_name(0)}")
    print(f"  - FP16 Mode: {'Enabled' if USE_FP16 else 'Disabled'}")
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

# ================= 1. KONFIGURASI PATH WEIGHTS (LENGKAP) =================
WEIGHTS_PATHS = {
    'baseline':   os.path.join(PROJECT_ROOT, "weights/compilation/model_drunet_final.pth"),
    'dsc':        os.path.join(PROJECT_ROOT, "weights/compilation/dsc_best.pth"),
    'fpn':        os.path.join(PROJECT_ROOT, "weights/compilation/fpn_best.pth"),
    'fpn_phase1': os.path.join(PROJECT_ROOT, "weights/compilation/fpn_phase1_best.pth"), # Tambahan 1
    'attention':  os.path.join(PROJECT_ROOT, "weights/compilation/att_best_final.pth"),
    'plain':      os.path.join(PROJECT_ROOT, "weights/compilation/plain_denoiser_epoch20.pth"),
    'residual':   os.path.join(PROJECT_ROOT, "weights/residualblocks/residual_denoiser_epoch20.pth"), # Tambahan 2
    'drunet_crossfield': os.path.join(PROJECT_ROOT, "weights/compilation/cross_field-controlled.pth"),
    'colorizer':  os.path.join(PROJECT_ROOT, "weights/colorizer/ddcolor_paper.pth")
}

class ModelManager:
    """Manages loading and inference for multiple denoiser architectures."""
    
    def __init__(self):
        self.models = {} 
        self.colorizer = None
    
    def _load_single_model(self, model_key, module_name, class_name, weight_path, **kwargs):
        """Helper dynamic loader."""
        print(f"Loading {model_key}...")
        try:
            # Import module secara dinamis
            module = importlib.import_module(f"models.modified.{module_name}")
            model_class = getattr(module, class_name)
            # Inisialisasi Model
            default_kwargs = {'in_nc': 2, 'out_nc': 1, 'nc': [64, 128, 256, 512], 'nb': 4, 'act_mode': 'R'}
            default_kwargs.update(kwargs)
            try:
                model = model_class(**default_kwargs)
            except TypeError:
                # Some model constructors don't accept these kwargs (e.g., DualTaskDRUNet)
                model = model_class()
            
            # Load Weights
            if os.path.exists(weight_path):
                raw = torch.load(weight_path, map_location=DEVICE)
                # common wrapping keys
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

                # Filter out mismatched shapes to avoid RuntimeError on load
                model_state = model.state_dict()
                filtered_state = {}
                adapted_keys = []

                def try_adapt_tensor(ckpt_tensor, target_shape, key_name):
                    # Attempt to adapt tensor when mismatch is only in channel dimension.
                    try:
                        ck = ckpt_tensor
                        ts = tuple(target_shape)
                        # Conv weights: [out, in, kh, kw]
                        if ck.ndim == 4 and len(ts) == 4:
                            if ck.shape[0] == ts[0] and ck.shape[2:] == ts[2:]:
                                # expand input channels if checkpoint has 1 and model expects >1
                                if ck.shape[1] == 1 and ts[1] > 1:
                                    return ck.repeat(1, ts[1], 1, 1)
                        # BatchNorm / bias: 1D tensors
                        if ck.ndim == 1 and len(ts) == 1:
                            if ck.shape[0] == 1 and ts[0] > 1:
                                return ck.repeat(ts[0])
                    except Exception:
                        return None
                    return None

                for k, v in model_state.items():
                    if k in state_dict and state_dict[k].shape == v.shape:
                        filtered_state[k] = state_dict[k]
                    elif k in state_dict:
                        adapted = try_adapt_tensor(state_dict[k], v.shape, k)
                        if adapted is not None:
                            filtered_state[k] = adapted
                            adapted_keys.append(k)

                missing_keys, unexpected_keys = model.load_state_dict(filtered_state, strict=False)
                model.to(DEVICE).eval()
                self.models[model_key] = model
                # Print counts and a short sample of missing/unexpected keys for debugging
                print(f"  ✓ {model_key} Loaded Successfully (matched: {len(filtered_state)}, missing: {len(missing_keys)}, unexpected: {len(unexpected_keys)})")
                if missing_keys:
                    sample_missing = missing_keys[:50]
                    print(f"    - Missing keys (sample {len(sample_missing)}): {sample_missing}")
                if unexpected_keys:
                    sample_unexp = unexpected_keys[:50]
                    print(f"    - Unexpected keys (sample {len(sample_unexp)}): {sample_unexp}")
            else:
                print(f"  ✗ Weight not found: {weight_path}")
                
        except AttributeError:
            print(f"  ✗ Class '{class_name}' tidak ditemukan di '{module_name}.py'.")
        except ImportError as e:
            print(f"  ✗ Gagal import '{module_name}': {e}")
        except Exception as e:
            print(f"  ✗ Error loading {model_key}: {e}")

    def load_denoisers(self):
        print("\n" + "="*50)
        print("Loading Denoiser Models...")

        # 1. Baseline (DRUNet)
        try:
            # Use DRUNet implementation from the denoiser directory
            from models.denoiser.network_unet import UNetRes
            model = UNetRes(in_nc=2, out_nc=1, nc=[64, 128, 256, 512], nb=4, act_mode='R')
            path = WEIGHTS_PATHS['baseline']
            if os.path.exists(path):
                model.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=True), strict=False)
                model.to(DEVICE).eval()
                self.models['Baseline'] = model
                print("  ✓ Baseline Loaded")
        except Exception as e:
            print(f"  ✗ Failed Baseline: {e}")

        # 2. DSC Model (Depthwise Separable)
        self._load_single_model('DSC', 'dsc_unet', 'UNetResDSC', WEIGHTS_PATHS['dsc'])

        # 3. FPN Model (Feature Pyramid - Best)
        self._load_single_model('FPN', 'fpn_unet', 'UNetResFPN', WEIGHTS_PATHS['fpn']) 

        # 4. FPN Phase 1 (Feature Pyramid - Phase 1) -> Menggunakan arsitektur FPN yang sama
        self._load_single_model('FPN-Phase1', 'fpn_unet', 'UNetResFPN', WEIGHTS_PATHS['fpn_phase1'])

        # 5. Attention Model
        self._load_single_model('Attention', 'unet_attention', 'UNetAttention', WEIGHTS_PATHS['attention'])

        # 6. Plain Model (Tanpa Residual)
        # Use default constructor for Plain (most checkpoints expect 1-channel input)
        self._load_single_model('Plain', 'plain_unet', 'PlainUNet', WEIGHTS_PATHS['plain'])

        # 7. Residual Model (Standard Residual, bukan DSC) -> Asumsi file residual_unet.py ada
        # Cek residual_unet.py, nama class biasanya UNetRes atau UNetResidual. Saya coba UNetRes.
        # 7. Residual Model (Standard Residual)
        # Use default constructor (checkpoint likely for 1-channel input)
        self._load_single_model('Residual', 'residual_unet', 'ResUNet', WEIGHTS_PATHS['residual'])

        # 8. DRUNet Cross-Field (Dual-task DRUNet: returns (denoised, colorized)).
        # We'll load it but handle its outputs during inference.
        self._load_single_model('DRUNet-CF', 'drunet_crossfield', 'DualTaskDRUNet', WEIGHTS_PATHS['drunet_crossfield'])

        print("="*50 + "\n")

    def load_colorizer(self):
        try:
            from ddcolor import DDColor
            model = DDColor(
                encoder_name='convnext-l',
                decoder_name='MultiScaleColorDecoder',
                input_size=[256, 256],
                num_output_channels=2,
                last_norm='Spectral',
                do_normalize=False,
                num_queries=100,
                num_scales=3,
                dec_layers=9,
            )
            path = WEIGHTS_PATHS['colorizer']
            if os.path.exists(path):
                state_dict = torch.load(path, map_location=DEVICE, weights_only=True)
                if 'params' in state_dict: state_dict = state_dict['params']
                model_state = model.state_dict()
                filtered_state = {k: v for k, v in state_dict.items() if k in model_state and v.shape == model_state[k].shape}
                model.load_state_dict(filtered_state, strict=False)
                model.to(DEVICE).eval()
                self.colorizer = model
                print(f"✓ Loaded colorizer")
            else:
                print(f"✗ Colorizer weights missing at {path}")
        except Exception as e:
            print(f"✗ Failed to load colorizer: {e}")

model_manager = ModelManager()

# ============== IMAGE PROCESSING ==============

def add_gaussian_noise(image: np.ndarray, sigma: float) -> np.ndarray:
    noise = np.random.randn(*image.shape) * sigma
    noisy = image + noise
    return np.clip(noisy, 0, 1)

def to_grayscale(image: np.ndarray) -> np.ndarray:
    if len(image.shape) == 3 and image.shape[2] == 3:
        return 0.299 * image[:,:,0] + 0.587 * image[:,:,1] + 0.114 * image[:,:,2]
    return image

@torch.no_grad()
def run_denoiser(noisy_gray: np.ndarray, noise_level: float, model) -> np.ndarray:
    if model is None: return noisy_gray
    
    original_h, original_w = noisy_gray.shape
    pad_h = (8 - original_h % 8) % 8
    pad_w = (8 - original_w % 8) % 8
    
    if pad_h > 0 or pad_w > 0:
        noisy_padded = np.pad(noisy_gray, ((0, pad_h), (0, pad_w)), mode='reflect')
    else:
        noisy_padded = noisy_gray
    
    h, w = noisy_padded.shape
    noise_map = np.full((h, w), noise_level / 255.0, dtype=np.float32)
    
    # Default: feed 2-channel tensor (grayscale + noise_map)
    input_tensor = np.stack([noisy_padded.astype(np.float32), noise_map], axis=0)
    input_tensor = torch.from_numpy(input_tensor).float().unsqueeze(0).to(DEVICE)

    try:
        output = model(input_tensor)
    except RuntimeError:
        # Some models expect single-channel input (e.g., cross-field DRUNet).
        # Retry with single-channel input (only noisy image).
        input_tensor_single = torch.from_numpy(noisy_padded.astype(np.float32)).float().unsqueeze(0).unsqueeze(0).to(DEVICE)
        output = model(input_tensor_single)

    # Handle models that return tuples (e.g., DualTaskDRUNet returns (denoised, colorized))
    if isinstance(output, (tuple, list)):
        output = output[0]

    result = output.squeeze().cpu().numpy()

    if len(result.shape) == 3: result = result[0]
    result = result[:original_h, :original_w]

    return np.clip(result, 0, 1)

def process_comparison(input_image, noise_level, add_noise: bool):
    """
    Run inference on ALL 8 possibilities (Noisy + 7 Models).
    """
    if input_image is None:
        return [None] * 9 
    
    image = np.array(input_image)
    if image.max() > 1: image = image.astype(np.float32) / 255.0
    gray = to_grayscale(image)
    
    if add_noise:
        noisy = add_gaussian_noise(gray, noise_level / 255.0)
    else:
        noisy = gray
    
    noisy_uint8 = (noisy * 255).astype(np.uint8)
    
    # DAFTAR URUTAN MODEL (Sesuai output UI)
    target_models = [
        'Baseline', 
        'DSC', 
        'FPN', 
        'FPN-Phase1',
        'residual_unet',   
        'Attention', 
        'Plain',
        'DRUNet-CF'
    ]
    
    results = [noisy_uint8] # Output 1: Noisy
    
    for key in target_models:
        model = model_manager.models.get(key)
        if model:
            res = run_denoiser(noisy, noise_level, model)
            res_uint8 = (res * 255).astype(np.uint8)
            results.append(res_uint8)
        else:
            results.append(noisy_uint8) # Fallback
            
    return results # Total 9 images

# ============== COLORIZER ==============
@torch.no_grad()
def run_colorizer(img: np.ndarray, model) -> np.ndarray:
    import cv2
    target_size = 256
    height, width = img.shape[:2]
    if img.max() > 1: img = (img / 255.0).astype(np.float32)
    else: img = img.astype(np.float32)
    
    if len(img.shape) == 2: img = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR) / 255.0
    elif img.shape[2] == 1: img = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR) / 255.0
    
    orig_l = cv2.cvtColor(img.astype(np.float32), cv2.COLOR_RGB2Lab)[:, :, :1]
    img_resized = cv2.resize(img, (target_size, target_size))
    img_l = cv2.cvtColor(img_resized.astype(np.float32), cv2.COLOR_RGB2Lab)[:, :, :1]
    img_gray_lab = np.concatenate((img_l, np.zeros_like(img_l), np.zeros_like(img_l)), axis=-1)
    img_gray_rgb = cv2.cvtColor(img_gray_lab, cv2.COLOR_LAB2RGB)
    
    tensor_gray_rgb = torch.from_numpy(img_gray_rgb.transpose((2, 0, 1))).float().unsqueeze(0).to(DEVICE)
    output_ab = model(tensor_gray_rgb).cpu()
    
    output_ab_resized = F.interpolate(output_ab, size=(height, width))[0].float().numpy().transpose(1, 2, 0)
    output_lab = np.concatenate((orig_l, output_ab_resized), axis=-1)
    output_rgb = cv2.cvtColor(output_lab.astype(np.float32), cv2.COLOR_LAB2RGB)
    return np.clip(output_rgb, 0, 1)

def process_colorizer(input_image):
    if input_image is None: return None
    image = np.array(input_image)
    if model_manager.colorizer: colorized = run_colorizer(image, model_manager.colorizer)
    else: colorized = image.astype(np.float32) / 255.0 if image.max() > 1 else image
    return (colorized * 255).astype(np.uint8)

# ============== UI ==============

def create_ui():
    """Create the Gradio interface."""
    
    with gr.Blocks(title="Complete Model Analysis", theme=gr.themes.Soft()) as demo:
        gr.Markdown("# 🔬 Complete Denoising & Colorization Analysis")
        gr.Markdown("Comparing **8 Different Models** (+ Noisy Input)")
        
        with gr.Tabs():
            # ============== DENOISER TAB ==============
            with gr.TabItem("📊 Denoiser Comparison"):
                
                with gr.Row():
                    with gr.Column(scale=1):
                        denoise_input = gr.Image(label="📷 Input Image", type="pil", height=200)
                        noise_slider = gr.Slider(5, 75, 25, step=5, label="Noise Level (σ)")
                        add_noise_cb = gr.Checkbox(value=True, label="Add Noise to Input")
                        denoise_btn = gr.Button("🚀 Run All Models", variant="primary", size="lg")
                
                gr.Markdown("### Results")
                
                # Layout: 3x3 grid (Noisy + 8 models)
                with gr.Row():
                    out_noisy = gr.Image(label="1. Noisy Input", height=220)
                    out_baseline = gr.Image(label="2. Baseline (DRUNet)", height=220)
                    out_dsc = gr.Image(label="3. DSC (Best)", height=220)

                with gr.Row():
                    out_fpn = gr.Image(label="4. FPN (Best)", height=220)
                    out_fpn1 = gr.Image(label="5. FPN (Phase 1)", height=220)
                    out_residual = gr.Image(label="6. Residual (Standard)", height=220)

                with gr.Row():
                    out_att = gr.Image(label="7. Attention", height=220)
                    out_plain = gr.Image(label="8. Plain", height=220)
                    out_drunet_cf = gr.Image(label="9. DRUNet (CrossField)", height=220)

                with gr.Row():
                    send_to_colorizer_btn = gr.Button("📤 Send DSC Result to Colorizer →", variant="secondary")
            
            # ============== COLORIZER TAB ==============
            with gr.TabItem("🎨 Colorizer"):
                with gr.Row():
                    with gr.Column(scale=1):
                        colorize_input = gr.Image(label="📷 Grayscale Input", type="pil", height=300)
                        colorize_btn = gr.Button("🎨 Colorize Image", variant="primary", size="lg")
                with gr.Row():
                    colorize_output = gr.Image(label="🎨 Colorized Output", height=400)
        
        # ============== EVENT HANDLERS ==============
        
        denoise_btn.click(
            fn=process_comparison,
            inputs=[denoise_input, noise_slider, add_noise_cb],
            outputs=[out_noisy, out_baseline, out_dsc, out_fpn, out_fpn1, out_residual, out_att, out_plain, out_drunet_cf]
        )
        
        colorize_btn.click(
            fn=process_colorizer,
            inputs=[colorize_input],
            outputs=[colorize_output]
        )
        
        send_to_colorizer_btn.click(lambda x: x, inputs=[out_dsc], outputs=[colorize_input])
    
    return demo


if __name__ == "__main__":
    print("Initializing Application...")
    model_manager.load_denoisers()
    model_manager.load_colorizer()
    
    demo = create_ui()
    demo.launch(server_name="127.0.0.1", server_port=7862, share=False)