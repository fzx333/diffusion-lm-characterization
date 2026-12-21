"""
Plot DRAM and compute throughput vs block size for LLaDA models on H100.
Output: publication-quality side-by-side figure for IISWC paper.
"""
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl

# ---- Load data ----
df = pd.read_csv('./block_sweep_in1024_combined.csv')

# Pretty names for legend
model_display = {
    'llada': 'LLaDA 8B',
    'llada21_mini': 'LLaDA2.1-mini',
}
# Distinct markers/colors that work in print and grayscale
style = {
    'llada':         {'color': '#1f77b4', 'marker': 'o', 'ls': '-',  'lw': 2.0, 'ms': 8},
    'llada21_mini':  {'color': '#d62728', 'marker': 's', 'ls': '--', 'lw': 2.0, 'ms': 8},
}

# ---- Matplotlib rc settings for a clean conference-paper look ----
mpl.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['DejaVu Serif', 'Times New Roman', 'Times'],
    'font.size': 15,
    'axes.labelsize': 14,
    'axes.titlesize': 13,
    'legend.fontsize': 11,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'axes.linewidth': 0.9,
    'axes.grid': True,
    'grid.linestyle': ':',
    'grid.linewidth': 0.6,
    'grid.alpha': 0.7,
    'pdf.fonttype': 42,   # embed TrueType — required by most camera-ready checkers
    'ps.fonttype': 42,
})

# ---- Build the figure ----
fig, (ax_compute, ax_dram) = plt.subplots(
    1, 2, figsize=(9.0, 3.2), sharex=True
)

block_sizes = sorted(df['block_size'].unique())

ax_l2 = ax_dram.twinx()

# Style for L2 hit rate lines: same marker family but muted green, dotted
l2_style = {
    'llada':        {'color': '#2ca02c', 'marker': '^', 'ls': ':',  'lw': 1.8, 'ms': 7},
    'llada21_mini': {'color': '#9467bd', 'marker': 'D', 'ls': '-.', 'lw': 1.8, 'ms': 7},
}

for model, sub in df.groupby('model'):
    sub = sub.sort_values('block_size')
    s = style[model]
    label = model_display[model]
    ax_compute.plot(sub['block_size'], sub['compute_throughput_pct'],
                    label=label, **s)
    ax_dram.plot(sub['block_size'], sub['dram_throughput_pct'],
                 label=label, **s)
    ax_l2.plot(sub['block_size'], sub['l2_hit_rate_pct'],
               label=f'{label} (L2)', **l2_style[model])

for ax in (ax_compute, ax_dram):
    ax.set_xscale('log', base=2)
    ax.set_xticks(block_sizes)
    ax.set_xticklabels([str(b) for b in block_sizes])
    ax.set_xlabel('Block size')
    ax.set_ylim(0, 100)
    ax.set_yticks(range(0, 101, 20))
    # Minor ticks off on log axis for clarity
    ax.tick_params(axis='x', which='minor', bottom=False)

ax_l2.set_ylim(0, 100)
ax_l2.set_ylabel('L2 hit rate (%)', color='#444444')
ax_l2.tick_params(axis='y', labelsize=11)

ax_compute.set_ylabel('Compute throughput (%)')
# ax_compute.set_title('(a) Compute throughput')

ax_dram.set_ylabel('DRAM BW utilization (%)')
# ax_dram.set_title('(b) DRAM BW utilization & L2 hit rate')

# Combine model lines and L2 lines into a single top legend
compute_handles, compute_labels = ax_compute.get_legend_handles_labels()
l2_handles, l2_labels = ax_l2.get_legend_handles_labels()
all_handles = compute_handles + l2_handles
all_labels  = compute_labels  + l2_labels

fig.legend(all_handles, all_labels, loc='upper center',
           ncol=len(all_labels), frameon=False,
           columnspacing=1.0,
           bbox_to_anchor=(0.5, 1.02), fontsize=14)

fig.tight_layout(rect=[0, 0, 1, 0.93])

# Save both PDF (for the paper) and PNG (for quick preview)
out_pdf = './block_size_sweep_with_L2.pdf'
out_png = './block_size_sweep_with_L2.png'
fig.savefig(out_pdf, bbox_inches='tight')
fig.savefig(out_png, bbox_inches='tight', dpi=300)
print('Saved:', out_pdf)
print('Saved:', out_png)