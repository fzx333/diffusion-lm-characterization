import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.size'] = 16

# Load data
df = pd.read_csv('memory_utilization_table.csv')

# Define order of groups (5 groups) and kernel categories (3 bars per group)
group_order = ['Llama3-Prefill', 'Dream', 'LLaDA', 'Llama3-Decode', 'LLaDA-2.1-mini']
kernel_order = ['GEMM', 'Attention', 'Elementwise']

# Display names shown in the figure — edit values here without touching group_order
display_names = {
    'Llama3-Prefill':   'Llama prefill',
    'Llama3-Decode':    'Llama decode',
    'Dream':            'Dream-7B',
    'LLaDA':            'LLaDA-8B',
    'LLaDA-2.1-mini':  'LLaDA2.1-mini',
}

# Pivot for easy access
l2 = df.pivot(index='case', columns='kernel_category', values='L2_hit_rate_pct')
hbm = df.pivot(index='case', columns='kernel_category', values='DRAM_throughput_pct')
l2 = l2.reindex(group_order)[kernel_order]
hbm = hbm.reindex(group_order)[kernel_order]

# Plotting
fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)

x = np.arange(len(group_order))
width = 0.26

# Colors - distinct, professional palette
colors = {'GEMM': '#3B6FB4', 'Attention': '#E08B3C', 'Elementwise': '#5BA85B'}
hatches = {'GEMM': '', 'Attention': '//', 'Elementwise': 'xx'}

def plot_panel(ax, data, ylabel, title):
    for i, kernel in enumerate(kernel_order):
        offset = (i - 1) * width
        bars = ax.bar(x + offset, data[kernel].values, width,
                      label=kernel, color=colors[kernel],
                      edgecolor='black', linewidth=0.7,
                      hatch=hatches[kernel])
        # Annotate values on top of bars
        for b, v in zip(bars, data[kernel].values):
            ax.text(b.get_x() + b.get_width()/2, v + 1.2, f'{v:.1f}',
                    ha='center', va='bottom', fontsize=15)

    ax.set_ylabel(ylabel, fontsize=16)
    # ax.set_title(title, fontsize=12, fontweight='bold')
    ax.set_ylim(0, 110)
    ax.yaxis.set_major_locator(plt.MultipleLocator(20))
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    ax.set_axisbelow(True)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

plot_panel(axes[0], l2, 'L2 Hit Rate (%)', 'L2 Cache Hit Rate by Kernel Category')
plot_panel(axes[1], hbm, 'HBM BW Utilization (%)',
           'HBM Bandwidth Utilization by Kernel Category')

axes[1].set_xticks(x)
axes[1].set_xticklabels([display_names[g] for g in group_order], fontsize=18)

# Single shared legend at the top
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='upper center', ncol=3,
           bbox_to_anchor=(0.5, 0.99), frameon=False, fontsize=16)

plt.tight_layout(rect=[0, 0, 1, 0.95])
out_path = 'memory_utilization.png'
plt.savefig(out_path, dpi=200, bbox_inches='tight')
plt.savefig('memory_utilization.pdf', bbox_inches='tight')
print(f'Saved to {out_path}')