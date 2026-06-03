"""Phase 4C plots: overparameterisation ratio and matrix size vs worst_mae."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Data from TSV (128³ experiments)
matrix_sizes = [16, 32, 64, 128]
weights_per_matrix = [s*s for s in matrix_sizes]
volume_voxels_128 = 128**3  # 2,097,152
overparam_128 = [volume_voxels_128 / w for w in weights_per_matrix]
worst_mae_128 = [0.039311, 0.073927, 0.096134, 0.117108]

# 256³ data point
volume_voxels_256 = 256**3
overparam_256_128x128 = volume_voxels_256 / (128*128)
worst_mae_256_128x128 = 0.161150

# ── Plot 1: worst_mae vs overparameterisation ratio (KEY FIGURE) ──
fig, ax = plt.subplots(figsize=(8, 5))

ax.plot(overparam_128, worst_mae_128, 'o-', color='#2563eb', markersize=8, linewidth=2,
        label='128³ volume', zorder=5)

# Label each point with matrix size
for i, (op, mae, ms) in enumerate(zip(overparam_128, worst_mae_128, matrix_sizes)):
    ax.annotate(f'{ms}×{ms}', (op, mae), textcoords="offset points",
                xytext=(0, 12), ha='center', fontsize=9, color='#2563eb')

# 256³ data point
ax.plot(overparam_256_128x128, worst_mae_256_128x128, 's', color='#dc2626',
        markersize=10, zorder=5, label='256³ volume')
ax.annotate('128×128\n(256³)', (overparam_256_128x128, worst_mae_256_128x128),
            textcoords="offset points", xytext=(15, -5), ha='left', fontsize=9, color='#dc2626')

# 0.1 gate line
ax.axhline(y=0.1, color='#9ca3af', linestyle='--', linewidth=1, alpha=0.7)
ax.text(ax.get_xlim()[0] * 1.5 if ax.get_xlim()[0] > 0 else 100, 0.103,
        'gate = 0.1', color='#9ca3af', fontsize=9)

ax.set_xscale('log')
ax.set_xlabel('Overparameterisation Ratio (voxels / weights)', fontsize=11)
ax.set_ylabel('Worst Cumulative MAE', fontsize=11)
ax.set_title('Phase 4C: Precision vs Overparameterisation', fontsize=13)
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
ax.set_ylim(0, 0.20)

plt.tight_layout()
plt.savefig('results/phase4/phase4c_overparam.png', dpi=150)
print("Saved: results/phase4/phase4c_overparam.png")
plt.close()

# ── Plot 2: worst_mae vs matrix size ──
fig, ax = plt.subplots(figsize=(8, 5))

ax.plot(matrix_sizes, worst_mae_128, 'o-', color='#2563eb', markersize=8, linewidth=2,
        label='128³ volume')

# 256³ point
ax.plot(128, worst_mae_256_128x128, 's', color='#dc2626', markersize=10,
        label='256³ volume')

# Gate line
ax.axhline(y=0.1, color='#9ca3af', linestyle='--', linewidth=1, alpha=0.7)
ax.text(18, 0.103, 'gate = 0.1', color='#9ca3af', fontsize=9)

ax.set_xlabel('Matrix Size (N×N)', fontsize=11)
ax.set_ylabel('Worst Cumulative MAE', fontsize=11)
ax.set_title('Phase 4C: Precision vs Matrix Size', fontsize=13)
ax.set_xticks(matrix_sizes)
ax.set_xticklabels([f'{s}×{s}' for s in matrix_sizes])
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
ax.set_ylim(0, 0.20)

plt.tight_layout()
plt.savefig('results/phase4/phase4c_matrix_size.png', dpi=150)
print("Saved: results/phase4/phase4c_matrix_size.png")
plt.close()
