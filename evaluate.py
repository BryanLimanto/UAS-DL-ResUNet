import os
import sys
import argparse
import random
from pathlib import Path

import torch
import numpy as np
from PIL import Image
from tqdm import tqdm

# --- 1. SETUP PATHS ---
# Mendapatkan direktori root project
PROJECT_ROOT = Path(__file__).resolve().parent

# Menambahkan path folder model agar Python bisa import class modelnya
sys.path.insert(0, str(PROJECT_ROOT / 'models' / 'modified'))  # Untuk Plain & Res
sys.path.insert(0, str(PROJECT_ROOT / 'models' / 'denoiser'))  # Untuk DRUNet

# --- 2. IMPORT MODEL ARCHITECTURES ---
try:
    from plain_unet import PlainUNet
    from residual_unet import ResUNet
    # DRUNet biasanya bernama UNetRes di dalam network_unet.py
    from network_unet import UNetRes as DRUNet 
except ImportError as e:
    print(f"❌ Error Importing Models: {e}")
    print("Pastikan file plain_unet.py, residual_unet.py, dan network_unet.py ada di folder models/")
    sys.exit(1)

# Device configuration
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def compute_psnr(pred, target):
    """Menghitung PSNR antara dua gambar numpy (range 0-1)."""
    mse = np.mean((pred - target) ** 2)
    if mse == 0:
        return float('inf')
    return 20 * np.log10(1.0) - 10 * np.log10(mse)

def load_specific_models():
    """
    Memuat hanya 3 model spesifik yang diminta.
    """
    models = {}
    
    # --- DEFINISI PATH WEIGHTS ---
    path_plain = PROJECT_ROOT / 'weights' / 'plain' / 'plain_denoiser_epoch20.pth'
    path_res   = PROJECT_ROOT / 'weights' / 'residualblocks' / 'residual_denoiser_epoch20.pth'
    path_drunet= PROJECT_ROOT / 'weights' / 'denoiser' / 'drunet_gray.pth'

    print(f"Using Device: {DEVICE}")

    # 1. LOAD PLAIN UNET (Epoch 20)
    if path_plain.exists():
        try:
            model = PlainUNet(in_nc=1, out_nc=1)
            model.load_state_dict(torch.load(path_plain, map_location=DEVICE))
            model.to(DEVICE).eval()
            models['Plain (Ep 20)'] = {'model': model, 'type': 'simple'}
            print(f"✅ Loaded: Plain (Ep 20)")
        except Exception as e:
            print(f"❌ Gagal Load Plain: {e}")
    else:
        print(f"⚠️ File tidak ditemukan: {path_plain}")

    # 2. LOAD RESIDUAL UNET (Epoch 20)
    if path_res.exists():
        try:
            model = ResUNet(in_nc=1, out_nc=1)
            model.load_state_dict(torch.load(path_res, map_location=DEVICE))
            model.to(DEVICE).eval()
            models['Residual (Ep 20)'] = {'model': model, 'type': 'simple'}
            print(f"✅ Loaded: Residual (Ep 20)")
        except Exception as e:
            print(f"❌ Gagal Load Residual: {e}")
    else:
        print(f"⚠️ File tidak ditemukan: {path_res}")

    # 3. LOAD DRUNET (Baseline)
    if path_drunet.exists():
        try:
            # DRUNet biasanya in_nc=2 (Image + Noise Map)
            model = DRUNet(in_nc=2, out_nc=1) 
            state_dict = torch.load(path_drunet, map_location=DEVICE)
            # Handle jika state_dict dibungkus dalam 'params'
            if 'params' in state_dict: state_dict = state_dict['params']
            
            model.load_state_dict(state_dict, strict=True)
            model.to(DEVICE).eval()
            models['DRUNet (Baseline)'] = {'model': model, 'type': 'drunet'}
            print(f"✅ Loaded: DRUNet (Baseline)")
        except Exception as e:
            print(f"❌ Gagal Load DRUNet: {e}")
    else:
        print(f"⚠️ File tidak ditemukan: {path_drunet}")

    return models

@torch.no_grad()
def denoise(model_info, noisy_np, sigma_val):
    """
    Fungsi inferensi yang menangani perbedaan input antara model biasa dan DRUNet.
    """
    model = model_info['model']
    model_type = model_info['type']
    
    # Pre-process image: (H,W) -> (1,1,H,W) Tensor
    noisy_tensor = torch.from_numpy(noisy_np).float().unsqueeze(0).unsqueeze(0).to(DEVICE)

    if model_type == 'drunet':
        # DRUNet butuh Noise Map channel tambahan
        # Membuat map konstan berisi nilai sigma
        sigma_map = torch.full_like(noisy_tensor, sigma_val).to(DEVICE)
        inputs = torch.cat([noisy_tensor, sigma_map], dim=1) # Concat channel -> (1, 2, H, W)
    else:
        # Plain & Residual cuma butuh gambar
        inputs = noisy_tensor

    # Pad jika dimensi tidak habis dibagi 8 (Opsional, untuk keamanan U-Net)
    h, w = inputs.shape[2], inputs.shape[3]
    pad_h = (8 - h % 8) % 8
    pad_w = (8 - w % 8) % 8
    if pad_h or pad_w:
        inputs = torch.nn.functional.pad(inputs, (0, pad_w, 0, pad_h), mode='reflect')

    # Inference
    output = model(inputs)

    # Unpad & Convert kembali ke Numpy
    if isinstance(output, list): output = output[0] # Handle jika output list
    output = output[:, :, :h, :w]
    
    return output.squeeze().cpu().numpy().clip(0, 1)

def evaluate(test_dir, models, num_images, noise_levels):
    # Cari gambar
    exts = ['*.png', '*.jpg', '*.jpeg', '*.bmp']
    image_paths = []
    for ext in exts:
        image_paths.extend(list(Path(test_dir).glob(ext)))
    
    if not image_paths:
        print("❌ Tidak ada gambar di folder test.")
        return {}

    # Ambil sampel acak jika gambar terlalu banyak
    if len(image_paths) > num_images:
        image_paths = random.sample(image_paths, num_images)

    print(f"\n🚀 Memulai Evaluasi pada {len(image_paths)} gambar...")
    
    # Struktur data hasil: results[Model][Sigma] = [psnr1, psnr2, ...]
    results = {name: {sigma: [] for sigma in noise_levels} for name in models.keys()}
    results['Noisy'] = {sigma: [] for sigma in noise_levels} # Baseline Noisy

    for img_path in tqdm(image_paths, desc="Processing"):
        # Load Image & Convert Gray
        img_pil = Image.open(img_path).convert('L')
        img_np = np.array(img_pil).astype(np.float32) / 255.0
        
        # Resize jika terlalu besar (opsional, untuk mempercepat evaluasi)
        if img_np.shape[0] > 512:
            img_pil = img_pil.resize((512, 512))
            img_np = np.array(img_pil).astype(np.float32) / 255.0

        for sigma in noise_levels:
            sigma_val = sigma / 255.0
            
            # Tambah Noise
            noise = np.random.randn(*img_np.shape).astype(np.float32) * sigma_val
            noisy_np = np.clip(img_np + noise, 0, 1)
            
            # 1. Hitung PSNR Noisy (Tanpa Denoising)
            psnr_noisy = compute_psnr(noisy_np, img_np)
            results['Noisy'][sigma].append(psnr_noisy)
            
            # 2. Evaluasi Setiap Model
            for name, model_info in models.items():
                denoised = denoise(model_info, noisy_np, sigma_val)
                psnr = compute_psnr(denoised, img_np)
                results[name][sigma].append(psnr)

    return results

def print_table(results, noise_levels):
    if not results: return

    print("\n" + "="*70)
    print(f"{'MODEL COMPARISON':^70}")
    print("="*70)
    
    # Header
    header = f"{'Model Name':<25} |"
    for sigma in noise_levels:
        header += f"  σ={sigma:<3} |"
    print(header)
    print("-" * 70)
    
    # Helper print row
    def print_row(name, data):
        row = f"{name:<25} |"
        for sigma in noise_levels:
            avg_psnr = np.mean(data[sigma])
            row += f" {avg_psnr:.2f} |"
        print(row)


    # 2. Print Model Saya (Plain & Res)
    if 'Plain (Ep 20)' in results:
        print_row("Plain U-Net (Ep 20)", results['Plain (Ep 20)'])
    if 'Residual (Ep 20)' in results:
        print_row("Residual U-Net (Ep 20)", results['Residual (Ep 20)'])

    # 3. Print DRUNet
    print("-" * 70)
    if 'DRUNet (Baseline)' in results:
        print_row("DRUNet (Baseline)", results['DRUNet (Baseline)'])
    

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--test_dir', type=str, default='data_filtered/test', help='Path folder gambar test')
    parser.add_argument('--num_images', type=int, default=100, help='Jumlah gambar yang dites')
    parser.add_argument('--noise_levels', type=int, nargs='+', default=[15, 25, 50], help='Level noise (sigma)')
    args = parser.parse_args()

    # 1. Load 3 Model Spesifik
    models = load_specific_models()
    
    if len(models) == 0:
        print("❌ Tidak ada model yang berhasil dimuat. Cek path weights.")
        return

    # 2. Jalankan Evaluasi
    results = evaluate(args.test_dir, models, args.num_images, args.noise_levels)

    # 3. Tampilkan Tabel
    print_table(results, args.noise_levels)

if __name__ == "__main__":
    main()