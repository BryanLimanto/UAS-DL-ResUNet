import matplotlib.pyplot as plt
import re
import numpy as np
from scipy.interpolate import make_interp_spline

# --- DATA LOG (Data Epoch 1-50 Anda) ---
LOG_DATA = """
Epoch 1/50 - loss=0.0397 - Val PSNR=25.01
Epoch 2/50 - loss=0.0297 - Val PSNR=25.83
Epoch 3/50 - loss=0.0266 - Val PSNR=26.54
Epoch 4/50 - loss=0.0443 - Val PSNR=17.95
Epoch 5/50 - loss=0.0441 - Val PSNR=26.76
Epoch 6/50 - loss=0.0402 - Val PSNR=26.97
Epoch 7/50 - loss=0.0285 - Val PSNR=27.10
Epoch 8/50 - loss=0.0251 - Val PSNR=26.93
Epoch 9/50 - loss=0.0298 - Val PSNR=27.04
Epoch 10/50 - loss=0.0313 - Val PSNR=27.02
Epoch 11/50 - loss=0.0210 - Val PSNR=26.93
Epoch 12/50 - loss=0.0253 - Val PSNR=26.68
Epoch 13/50 - loss=0.0276 - Val PSNR=26.85
Epoch 14/50 - loss=0.0318 - Val PSNR=27.12
Epoch 15/50 - loss=0.0267 - Val PSNR=27.05
Epoch 16/50 - loss=0.0331 - Val PSNR=27.43
Epoch 17/50 - loss=0.0218 - Val PSNR=27.34
Epoch 18/50 - loss=0.0325 - Val PSNR=27.36
Epoch 19/50 - loss=0.0333 - Val PSNR=27.10
Epoch 20/50 - loss=0.0271 - Val PSNR=27.19
Epoch 21/50 - loss=0.0342 - Val PSNR=27.29
Epoch 22/50 - loss=0.0309 - Val PSNR=27.22
Epoch 23/50 - loss=0.0354 - Val PSNR=27.40
Epoch 24/50 - loss=0.0379 - Val PSNR=27.42
Epoch 25/50 - loss=0.0380 - Val PSNR=27.60
Epoch 26/50 - loss=0.0277 - Val PSNR=27.47
Epoch 27/50 - loss=0.0231 - Val PSNR=27.45
Epoch 28/50 - loss=0.0367 - Val PSNR=27.23
Epoch 29/50 - loss=0.0258 - Val PSNR=27.56
Epoch 30/50 - loss=0.0217 - Val PSNR=27.55
Epoch 31/50 - loss=0.0273 - Val PSNR=27.46
Epoch 32/50 - loss=0.0309 - Val PSNR=27.60
Epoch 33/50 - loss=0.0258 - Val PSNR=27.60
Epoch 34/50 - loss=0.0318 - Val PSNR=27.46
Epoch 35/50 - loss=0.0295 - Val PSNR=27.55
Epoch 36/50 - loss=0.0219 - Val PSNR=27.59
Epoch 37/50 - loss=0.0220 - Val PSNR=27.65
Epoch 38/50 - loss=0.0293 - Val PSNR=27.63
Epoch 39/50 - loss=0.0213 - Val PSNR=27.61
Epoch 40/50 - loss=0.0318 - Val PSNR=27.59
Epoch 41/50 - loss=0.0347 - Val PSNR=27.73
Epoch 42/50 - loss=0.0237 - Val PSNR=27.67
Epoch 43/50 - loss=0.0260 - Val PSNR=27.64
Epoch 44/50 - loss=0.0201 - Val PSNR=27.64
Epoch 45/50 - loss=0.0216 - Val PSNR=27.66
Epoch 46/50 - loss=0.0354 - Val PSNR=27.60
Epoch 47/50 - loss=0.0318 - Val PSNR=27.62
Epoch 48/50 - loss=0.0321 - Val PSNR=27.73
Epoch 49/50 - loss=0.0292 - Val PSNR=27.61
Epoch 50/50 - loss=0.0243 - Val PSNR=27.66
"""

def parse_log(log_text):
    epochs, losses, val_psnrs = [], [], []
    lines = log_text.strip().split('\n')
    for line in lines:
        try:
            ep = int(re.search(r"Epoch (\d+)", line).group(1))
            loss = float(re.search(r"loss=([\d\.]+)", line).group(1))
            val = float(re.search(r"Val PSNR=([\d\.]+)", line).group(1))
            epochs.append(ep)
            losses.append(loss)
            val_psnrs.append(val)
        except: pass
    return epochs, losses, val_psnrs

# Fungsi Penghalus Kurva (Moving Average)
def smooth_curve(points, factor=0.8):
    smoothed_points = []
    for point in points:
        if smoothed_points:
            previous = smoothed_points[-1]
            smoothed_points.append(previous * factor + point * (1 - factor))
        else:
            smoothed_points.append(point)
    return smoothed_points

def plot_beautiful_loss(epochs, losses):
    # Setup Style Modern
    plt.style.use('seaborn-v0_8-whitegrid')
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # 1. Plot Data Asli (Tipis & Transparan) - Supaya jujur datanya
    ax.plot(epochs, losses, color='orange', alpha=0.3, linewidth=1, label='Raw Loss')
    
    # 2. Plot Data Halus (Tebal & Tegas) - Untuk keindahan
    losses_smooth = smooth_curve(losses, factor=0.6) # Factor 0.6 = Cukup halus
    ax.plot(epochs, losses_smooth, color='#d35400', linewidth=3, label='Smoothed Loss')
    
    # 3. Fill Area (Warna gradasi di bawah kurva)
    ax.fill_between(epochs, losses_smooth, 0, color='#d35400', alpha=0.1)

    # 4. Atur Sumbu Y (Scale) agar rapi
    # Data loss Anda berkisar 0.020 - 0.045
    # Kita set ticks per 0.005 agar rapi
    y_ticks = np.arange(0.015, 0.055, 0.005) 
    ax.set_yticks(y_ticks)
    ax.set_ylim(0.015, 0.050) # Batas atas bawah agar grafik tidak "gepeng"

    # Label & Judul
    ax.set_title("Training Loss Convergence (Smoothed)", fontsize=16, fontweight='bold', pad=15)
    ax.set_xlabel("Epochs", fontsize=12)
    ax.set_ylabel("Loss Value (MSE)", fontsize=12)
    
    # Grid & Legend
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.legend(fontsize=11, loc='upper right', frameon=True, shadow=True)

    # Simpan
    plt.tight_layout()
    plt.savefig('grafik_loss_bagus.png', dpi=300)
    print("✅ Grafik Loss Cantik tersimpan: grafik_loss_bagus.png")
    plt.show()

if __name__ == "__main__":
    epochs, losses, _ = parse_log(LOG_DATA)
    plot_beautiful_loss(epochs, losses)