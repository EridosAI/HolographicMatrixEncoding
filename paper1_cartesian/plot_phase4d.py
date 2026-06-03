"""Phase 4D plot: per-matrix cumulative MAE vs round number."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import json
import numpy as np

# Load 4D-2 (500 round) history
with open("results/phase4/4D-2_history.json") as f:
    data = json.load(f)

hist = data["cum_mae_history"]
rounds = np.arange(len(hist[0]))
m0 = np.array(hist[0])
m1 = np.array(hist[1])
worst = np.maximum(m0, m1)

fig, ax = plt.subplots(figsize=(10, 5))

ax.plot(rounds, m0, color='#2563eb', linewidth=1, alpha=0.7, label='M0 (−2.5°)')
ax.plot(rounds, m1, color='#16a34a', linewidth=1, alpha=0.7, label='M1 (+2.5°)')
ax.plot(rounds, worst, color='#dc2626', linewidth=1.5, alpha=0.9, label='worst')

# Smoothed trend (rolling average over 20 rounds)
if len(worst) >= 20:
    kernel = np.ones(20) / 20
    worst_smooth = np.convolve(worst, kernel, mode='valid')
    ax.plot(np.arange(10, 10 + len(worst_smooth)), worst_smooth,
            color='#dc2626', linewidth=2.5, linestyle='--', label='worst (20-round avg)')

# Gate line
ax.axhline(y=0.1, color='#9ca3af', linestyle='--', linewidth=1, alpha=0.7)
ax.text(10, 0.102, 'gate = 0.1', color='#9ca3af', fontsize=9)

# Initial encoding MAE
init_worst = max(data["init_maes"])
ax.axhline(y=init_worst, color='#f59e0b', linestyle=':', linewidth=1, alpha=0.5)
ax.text(10, init_worst + 0.002, f'initial encoding = {init_worst:.3f}', color='#f59e0b', fontsize=8)

ax.set_xlabel('Round', fontsize=11)
ax.set_ylabel('Cumulative MAE', fontsize=11)
ax.set_title('Phase 4D: Long-Run Stability (32×32, N=2, 500 rounds)', fontsize=13)
ax.legend(fontsize=9, loc='upper right')
ax.grid(True, alpha=0.3)
ax.set_xlim(0, 500)
ax.set_ylim(0, 0.15)

plt.tight_layout()
plt.savefig('results/phase4/phase4d_stability.png', dpi=150)
print("Saved: results/phase4/phase4d_stability.png")
plt.close()
