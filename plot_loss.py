import matplotlib.pyplot as plt
import numpy as np

# Load losses
with open('losses_clean.txt', 'r') as f:
    losses = [float(line.strip()) for line in f if line.strip()]

print(f"Total steps: {len(losses)}")
print(f"Initial loss: {losses[0]:.4f}")
print(f"Final loss: {losses[-1]:.4f}")
print(f"Min loss: {min(losses):.6f}")

# Smooth the curve with moving average
window = 100
smoothed = np.convolve(losses, np.ones(window)/window, mode='valid')

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Plot 1: Full loss curve
axes[0].plot(losses, alpha=0.3, label='Raw', color='blue')
axes[0].plot(range(window-1, len(losses)), smoothed, label=f'Smoothed (window={window})', color='red', linewidth=2)
axes[0].set_xlabel('Step')
axes[0].set_ylabel('Loss')
axes[0].set_title('DiT Training Loss - Full')
axes[0].legend()
axes[0].grid(True, alpha=0.3)
axes[0].set_yscale('log')

# Plot 2: Zoomed in (after initial drop)
start_idx = 500
axes[1].plot(range(start_idx, len(losses)), losses[start_idx:], alpha=0.3, label='Raw', color='blue')
axes[1].plot(range(max(window-1, start_idx), len(losses)), smoothed[max(0, start_idx-window+1):], label=f'Smoothed', color='red', linewidth=2)
axes[1].set_xlabel('Step')
axes[1].set_ylabel('Loss')
axes[1].set_title('DiT Training Loss - Zoomed (after step 500)')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('loss_curve.png', dpi=150)
plt.show()
print("Saved to loss_curve.png")


