from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.size'] = 16

REPO_ROOT = Path(__file__).resolve().parents[2]
df = pd.read_csv(REPO_ROOT / "pytorch_memory" / "b1" / "combined_step_trace.csv")

# Configuration: model_key -> (display label, color)
models = {
    'llama3':         ('LLaMA 3-8B',                '#1f77b4'),
    'llada':          ('LLaDA 8B',          '#2ca02c'),
    'dream':          ('Dream 7B',          '#d62728'),
    'llada2.1-mini':  ('LLaDA2.1-mini','#9467bd'),
}

# 2x2 layout: top-left LLaMA3, top-right LLaDA, bottom-left Dream, bottom-right LLaDA2.1
layout = [
    ('llama3',        (0, 0)),
    ('llada',         (0, 1)),
    ('dream',         (1, 0)),
    ('llada2.1-mini', (1, 1)),
]

fig, axes = plt.subplots(2, 2, figsize=(12, 6.0))

for key, (r, c) in layout:
    ax = axes[r, c]
    label, color = models[key]
    sub = df[df['model'] == key].sort_values('step')
    x = sub['step'].values
    y = sub['memory_allocated_gb'].values

    lw = 3.0 if key in ('dream', 'llada') else 2.0
    ax.plot(x, y, color=color, linewidth=lw)
    ax.set_title(label, fontsize=22, fontweight='bold')
    # ax.set_xlabel('Forward Pass Index', fontsize=18)
    # ax.set_ylabel('Memory Allocated (GB)', fontsize=18)
    # Only bottom row gets the x-label
    if r == 1:
        ax.set_xlabel('Forward Pass Index', fontsize=22)
    else:
        ax.set_xlabel('')

    ax.set_ylabel('')

    ax.set_xlim(x.min(), x.max())

    # Per-model y-limits with a small pad so flat lines aren't squashed
    span = y.max() - y.min()
    if span < 1e-4:  # essentially flat (LLaDA case)
        center = y.mean()
        ax.set_ylim(center - 0.2, center + 0.2)
    else:
        pad = span * 0.20
        ax.set_ylim(y.min() - pad, y.max() + pad)

    ax.grid(True, alpha=0.3, linestyle='--')
    ax.tick_params(labelsize=15)

    # ---- Annotations ----
    if key == 'llama3':
        # KV cache: linear growth — point at a mid-to-late step on the slope
        idx = int(len(x) * 0.65)
        ax.annotate('KV cache growth',
                    xy=(x[idx], y[idx]),
                    xytext=(x[idx] + 20, y[idx] - 0.08),
                    fontsize=17, fontweight='bold',
                    ha='center',
                    arrowprops=dict(arrowstyle='->', color='black', lw=1.4),
                    bbox=dict(boxstyle='round,pad=0.3', fc='#fff7d6', ec='gray', lw=0.8))

    elif key == 'llada':
        # Flat line — point at the middle of the flat trace
        idx = len(x) // 2
        y_mid = y[idx]
        ax.annotate('No KV cache',
                    xy=(x[idx], y_mid),
                    xytext=(x[idx] - 350, y_mid + 0.10),
                    fontsize=17, fontweight='bold',
                    arrowprops=dict(arrowstyle='->', color='black', lw=1.4),
                    bbox=dict(boxstyle='round,pad=0.3', fc='#fff7d6', ec='gray', lw=0.8))

    elif key == 'dream':
        # Transient buffers — point somewhere on the descending trend, label below
        idx = int(len(x) * 0.55)
        ax.annotate('No KV cache',
                    xy=(x[idx], y[idx]),
                    xytext=(x[idx] - 150, y[idx] - 0.10),
                    fontsize=17, fontweight='bold',
                    ha='center',
                    arrowprops=dict(arrowstyle='->', color='black', lw=1.4),
                    bbox=dict(boxstyle='round,pad=0.3', fc='#fff7d6', ec='gray', lw=0.8))

    elif key == 'llada2.1-mini':
        # Block-boundary jumps come as pairs of ~0.018 GB at every ~33 steps,
        # totaling ~0.036 GB per boundary. Pick a representative mid-run boundary.
        dy = np.diff(y)
        # Find paired jumps: positions i where dy[i] and dy[i+1] are both > 0.01
        # and i is past the warmup region.
        pair_starts = [i for i in range(20, len(dy) - 1)
                       if dy[i] > 0.01 and dy[i + 1] > 0.01]
        # Choose one in the middle of the run for visibility
        target = pair_starts[len(pair_starts) // 2]
        jump_idx = target + 2  # post-pair point
        combined = dy[target] + dy[target + 1]
        # ax.annotate(f'Block boundary\n(+{combined:.3f} GB)',
        ax.annotate(f'Block boundary\n(+0.037 GB)',
                    xy=(x[jump_idx], y[jump_idx]),
                    xytext=(x[jump_idx] - 100, y[jump_idx] - 0.7),
                    fontsize=17, fontweight='bold',
                    arrowprops=dict(arrowstyle='->', color='black', lw=1.4),
                    bbox=dict(boxstyle='round,pad=0.3', fc='#fff7d6', ec='gray', lw=0.8))

axes[0, 0].set_ylim(15.10, 15.25)   # LLaMA3
axes[1, 1].set_ylim(31.20, 32.80)  # LLaDA2.1-mini

# fig.suptitle('HBM Memory Capacity over Inference Steps',
#              fontsize=18, fontweight='bold', y=0.995)
fig.supylabel('Memory Allocated (GB)', fontsize=20)
plt.tight_layout(rect=[0, 0, 1, 0.97])

plt.savefig('memory_capacity_over_steps.png', dpi=300, bbox_inches='tight')
plt.savefig('memory_capacity_over_steps.pdf', dpi=300, bbox_inches='tight')
print(f"Saved")