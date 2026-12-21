import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

plt.rcParams['font.family'] = 'serif'

# ---- Load data ----
df1 = pd.read_csv('./results/results_tp1_rank0.csv')
df2 = pd.read_csv('./results/results_tp2_rank0.csv')

CATS = ['compute_ms', 'memory_ms', 'nccl_ms', 'sync_other_ms']
CAT_LABELS = ['Compute', 'Memory', 'NCCL', 'Sync/Other']
COLORS = ['#4C72B0', '#DD8452', '#C44E52', '#8172B2']  # blue, amber, red, purple

BLOCK_LENGTHS = [4, 64]
SEQ_LENS = [256, 1024, 4096]

def prep(df):
    # order rows as block_length -> seq_len
    df = df.set_index(['block_length', 'seq_len'])
    rows = []
    for bl in BLOCK_LENGTHS:
        for sl in SEQ_LENS:
            r = df.loc[(bl, sl)]
            rows.append(r)
    out = pd.DataFrame(rows)
    return out

d1 = prep(df1)
d2 = prep(df2)

# ---- Figure layout ----
fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), sharey=True)

bar_width = 0.6
cluster_gap = 0.6  # extra gap (in bar-width units) between the two block_length clusters
n_per_cluster = len(SEQ_LENS)

def cluster_positions():
    # positions for cluster 1 (block_length=4): 0,1,2
    pos1 = np.arange(n_per_cluster)
    # positions for cluster 2 (block_length=64): shifted by gap
    pos2 = np.arange(n_per_cluster) + n_per_cluster + cluster_gap
    return np.concatenate([pos1, pos2])

positions = cluster_positions()

def plot_panel(ax, data, title):
    wallclock = data['wallclock_ms'].values
    pct = np.zeros((len(data), len(CATS)))
    for i, cat in enumerate(CATS):
        pct[:, i] = data[cat].values / wallclock * 100.0

    bottoms = np.zeros(len(data))
    bars_by_cat = []
    for i, (cat, label, color) in enumerate(zip(CATS, CAT_LABELS, COLORS)):
        b = ax.bar(positions, pct[:, i], bottom=bottoms, width=bar_width,
                   color=color, label=label, edgecolor='white', linewidth=0.5,
                   zorder=3)
        bars_by_cat.append(b)
        bottoms += pct[:, i]

    # ms labels above each bar
    for x, wc, top in zip(positions, wallclock, bottoms):
        ax.text(x, top + 3, f"{wc:.1f}", ha='center', va='bottom',
                 fontsize=13, rotation=0)

    # x-ticks: seq_len labels only
    ax.set_xticks(positions)
    ax.set_xticklabels([str(s) for s in SEQ_LENS] * len(BLOCK_LENGTHS), fontsize=13)

    # block_length cluster labels below axis
    cluster_centers = [np.mean(positions[:n_per_cluster]), np.mean(positions[n_per_cluster:])]
    for cx, bl in zip(cluster_centers, BLOCK_LENGTHS):
        ax.text(cx, -0.15, f"block length = {bl}", transform=ax.get_xaxis_transform(),
                ha='center', va='top', fontsize=13, fontweight='bold')

    ax.set_title(title, fontsize=14, fontweight='bold', pad=0)
    ax.set_ylim(0, 118)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(decimals=0))
    ax.tick_params(axis='y', labelsize=13)
    ax.set_axisbelow(True)

    return bars_by_cat

_ = plot_panel(axes[0], d1, "TP = 1 (control)")
bars_legend = plot_panel(axes[1], d2, "TP = 2")

axes[0].set_ylabel("% of step time", fontsize=13)

# Shared x-axis label
fig.text(0.5, 0.06, "Sequence length (L)", ha='center', va='top', fontsize=13)

# Shared legend at top, horizontal, no frame
handles = [b[0] for b in bars_legend]
fig.legend(handles, CAT_LABELS, loc='upper center', ncol=4, frameon=False,
           bbox_to_anchor=(0.5, 1.02), fontsize=13, handlelength=1.5,
           columnspacing=1.5, handletextpad=0.6)

plt.tight_layout(rect=[0, 0.02, 1, 0.94])

fig.savefig('./tp_wallclock_breakdown.png', dpi=300, bbox_inches='tight')
fig.savefig('./tp_wallclock_breakdown.pdf', bbox_inches='tight')
print("done")