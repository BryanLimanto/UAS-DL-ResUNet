import matplotlib.pyplot as plt

# --- 1. Data dari Log Anda ---
epochs = range(1, 21)

# Data Plain U-Net (20 Epochs)
plain_train_psnr = [
    21.62, 23.30, 24.04, 24.65, 24.86, 25.24, 25.34, 25.62, 25.85, 25.98,
    26.16, 26.27, 26.41, 26.43, 26.53, 26.65, 26.63, 26.69, 26.68, 26.73
]
plain_val_psnr = [
    21.99, 24.31, 25.92, 25.72, 25.49, 26.13, 26.25, 25.54, 26.41, 26.50,
    26.45, 26.68, 26.63, 26.75, 26.64, 26.74, 26.78, 26.72, 26.86, 26.77
]

# Data Res U-Net (20 Epochs yang diberikan)
res_train_psnr = [
    22.83, 25.41, 26.14, 26.22, 26.28, 26.75, 26.87, 26.95, 27.04, 27.08,
    27.09, 27.18, 27.10, 27.22, 27.10, 27.33, 27.35, 27.29, 27.30, 27.37
]
res_val_psnr = [
    25.01, 25.83, 26.54, 17.95, 26.76, 26.97, 27.10, 26.93, 27.04, 27.02,
    26.93, 26.68, 26.85, 27.12, 27.05, 27.43, 27.34, 27.36, 27.10, 27.19
]

# --- 2. Membuat Plot ---
fig, axes = plt.subplots(1, 2, figsize=(15, 6))

# Grafik 1: Perbandingan Training
axes[0].plot(epochs, plain_train_psnr, marker='o', label='Plain U-Net', color='blue', linewidth=2)
axes[0].plot(epochs, res_train_psnr, marker='s', label='Res U-Net', color='red', linewidth=2)
axes[0].set_title('Training PSNR Comparison', fontsize=14)
axes[0].set_xlabel('Epoch', fontsize=12)
axes[0].set_ylabel('PSNR (dB)', fontsize=12)
axes[0].grid(True, linestyle='--', alpha=0.7)
axes[0].legend(fontsize=11)

# Grafik 2: Perbandingan Validation
axes[1].plot(epochs, plain_val_psnr, marker='o', label='Plain U-Net', color='blue', linewidth=2)
axes[1].plot(epochs, res_val_psnr, marker='s', label='Res U-Net', color='red', linewidth=2)
axes[1].set_title('Validation PSNR Comparison', fontsize=14)
axes[1].set_xlabel('Epoch', fontsize=12)
axes[1].set_ylabel('PSNR (dB)', fontsize=12)
axes[1].grid(True, linestyle='--', alpha=0.7)
axes[1].legend(fontsize=11)


# Menampilkan plot
# Simpan
plt.tight_layout()
plt.savefig('grafik_train_val_compare.png', dpi=300)
print("✅ Grafik tersimpan: grafik_train_val_compare.png")
plt.show()