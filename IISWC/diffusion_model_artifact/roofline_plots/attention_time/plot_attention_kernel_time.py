import csv
import re
from pathlib import Path
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.size'] = 16

REPO_ROOT = Path(__file__).resolve().parents[2]

# ---- parse CSV ----
rows = []
with open(REPO_ROOT / "memory_plots" / "l1_cache" / "l1_cache_hit_rate_table.csv") as f:
    for r in csv.DictReader(f):
        rows.append(r)

def parse_in_out(case):
    i = int(re.search(r'in(\d+)', case).group(1))
    o = int(re.search(r'out(\d+)', case).group(1))
    return i, o

# Build series:
#   Dream / LLaDA / LLaDA 2.1 Mini / Llama 3 decode  -> seq = in + out
#   Llama 3 prefill                                  -> seq = in (the prefill length)
series = {
    'Dream':            {},
    'LLaDA':            {},
    'LLaDA 2.1 Mini':   {},
    'Llama 3 (prefill)':{},
    'Llama 3 (decode)': {},
}

for r in rows:
    case = r['case']
    dur_ms = float(r['total_duration_us']) / 1000.0
    in_v, out_v = parse_in_out(case)

    if case.startswith('dream'):
        if 'in32_out2016' in case:
            pass  # use in1024+out1024 for seq=2048 instead
        else:
            seq = in_v + out_v
            series['Dream'][seq] = dur_ms
    elif case.startswith('llada21_mini'):
        seq = in_v + out_v
        series['LLaDA 2.1 Mini'][seq] = dur_ms
    elif case.startswith('llada_'):
        seq = in_v + out_v
        series['LLaDA'][seq] = dur_ms
    elif case.startswith('llama3') and 'prefill' in case:
        # For prefill, the in-value is the prefill sequence length being measured.
        # The out=2016 is just the configured max-output and is not what the kernel processed.
        seq = in_v
        series['Llama 3 (prefill)'][seq] = dur_ms
    elif case.startswith('llama3') and 'decode' in case:
        seq = in_v + out_v
        series['Llama 3 (decode)'][seq] = dur_ms

target_seqs = [64, 128, 256, 512, 1024, 2048]

# ---- display names (edit here to rename legend labels) ----
DISPLAY_NAMES = {
    'Llama 3 (prefill)': 'LLaMA 3 (prefill)',
    'Llama 3 (decode)':  'LLaMA 3 (decode)',
    'Dream':             'Dream 7B',
    'LLaDA':             'LLaDA 8B',
    'LLaDA 2.1 Mini':    'LLaDA2.1 mini',
}

# ---- plot ----
plt.rcParams.update({
    'font.family': 'DejaVu Serif',
    'font.size': 11,
    'axes.titlesize': 13,
    'axes.labelsize': 12,
    'axes.edgecolor': '#333333',
    'axes.linewidth': 0.9,
    'xtick.color': '#333333',
    'ytick.color': '#333333',
    'axes.spines.top': False,
    'axes.spines.right': False,
})

fig, ax = plt.subplots(figsize=(8.5, 4.2), dpi=140)

styles = {
    'Llama 3 (prefill)': dict(color='#1f4e79', marker='o', linestyle='-',  linewidth=2.5),
    'Llama 3 (decode)':  dict(color='#1f4e79', marker='s', linestyle='--', linewidth=2.5),
    'Dream':             dict(color='#c0392b', marker='^', linestyle='-',  linewidth=2.5),
    'LLaDA':             dict(color='#27773b', marker='D', linestyle='-',  linewidth=2.5),
    'LLaDA 2.1 Mini':    dict(color='#b5651d', marker='v', linestyle='-',  linewidth=2.5),
}

# Plot in a deliberate order so legend reads cleanly
plot_order = ['Llama 3 (prefill)', 'Llama 3 (decode)', 'Dream', 'LLaDA', 'LLaDA 2.1 Mini']

for name in plot_order:
    pts = series[name]
    xs = [s for s in target_seqs if s in pts]
    ys = [pts[s] for s in xs]
    ax.plot(xs, ys, label=DISPLAY_NAMES[name], markersize=12, markeredgecolor='white',
            markeredgewidth=0.6, alpha=0.75, **styles[name])

ax.set_xscale('log', base=2)
ax.set_yscale('log')

ax.set_xticks(target_seqs)
ax.set_xticklabels([str(s) for s in target_seqs])
ax.tick_params(axis='both', labelsize=15)
ax.minorticks_off()

ax.set_xlabel('Sequence length', fontsize=17)
ax.set_ylabel('Attention duration (ms)', fontsize=17)
# ax.set_title('Attention kernel time vs. sequence length',
#              loc='left', pad=12, fontweight='bold', fontsize=17)

ax.grid(True, which='major', axis='both', linestyle=':', linewidth=0.6,
        color='#888888', alpha=0.55)

leg = ax.legend(frameon=False, loc='upper left', fontsize=17,
                handlelength=2.4, labelspacing=0.5)

plt.tight_layout()
out_path = './attention_kernel_time_vs_seqlen.pdf'
import os
os.makedirs(os.path.dirname(out_path), exist_ok=True)
plt.savefig(out_path, dpi=180, bbox_inches='tight', facecolor='white')
print('saved', out_path)

# Also print the underlying table for sanity
print()
print(f"{'seq':>6} | " + " | ".join(f"{DISPLAY_NAMES[n]:>18}" for n in plot_order))
for s in target_seqs:
    cells = []
    for n in plot_order:
        v = series[n].get(s)
        cells.append(f"{v:>18.4f}" if v is not None else f"{'—':>18}")
    print(f"{s:>6} | " + " | ".join(cells))