"""Figure 1: Model-level roofline.
One point per (model, sequence_length). The y-axis = total achieved TFLOPS
(time-weighted across all kernels). The x-axis = aggregate arithmetic intensity
(total FLOPS / total DRAM bytes). Tensor-core ridge as the only ceiling.
"""
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.cm as cm
from matplotlib.lines import Line2D
import pandas as pd

plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.size'] = 17

# ---- Hardware reference (H100 94GB) ----
TC_PEAK_DENSE = 836.0          # TFLOPS, dense BF16 tensor core (the real ceiling)
HBM_BW_TBs   = 3.938           # TB/s, HBM bandwidth
# Ridge: 836 / 3.938 ≈ 212 FLOPs/byte (dense)
TC_RIDGE_AI  = TC_PEAK_DENSE / HBM_BW_TBs

# ---- Load data ----
overall = pd.read_csv("overall.csv")

# For Figure 1, drop the diffusion 1024+1024 redundant points
# (they have same total seq len 2048 as the in32+out2016 points and tell the same story).
# Keep llama3 1024+1024 prefill & decode (those are *the* informative points for AR).
def keep_for_fig1(row):
    model = row["model"]
    if model.startswith("llama3"):
        return True
    # diffusion: drop the 1024+1024 entries
    return not (row["in_len"] == 1024 and row["out_len"] == 1024)

fig1_df = overall[overall.apply(keep_for_fig1, axis=1)].copy()

# Define a "context size" for color: total seq len for diffusion,
# and prefill / decoded tokens for llama3
def context_label(row):
    if row["model"] == "llama3-8b prefill":
        return row["in_len"]
    return row["total_seq_len"]

fig1_df["seq"] = fig1_df.apply(context_label, axis=1)

# ---- Style: marker per model, color per sequence-length ----
MODEL_DISPLAY = {
    "dream-7b":          "Dream 7B",
    "llada-7b":          "LLaDA 8B",
    "llada2.1-mini":     "LLaDA2.1 mini",
    "llama3-8b prefill": "LLaMA 3-8B (prefill)",
    "llama3-8b decode":  "LLaMA 3-8B (decode)",
}

MODEL_MARKERS = {
    "dream-7b":          "o",
    "llada-7b":          "s",
    "llada2.1-mini":     "D",
    "llama3-8b prefill": "^",
    "llama3-8b decode":  "v",
}
MODEL_ORDER = ["dream-7b", "llada-7b", "llada2.1-mini",
               "llama3-8b prefill", "llama3-8b decode"]

# Color: log-scale on total sequence length (64 -> 2048)
seq_min, seq_max = 64, 2048
norm = mcolors.LogNorm(vmin=seq_min, vmax=seq_max)
cmap = cm.viridis

# ---- Figure ----
fig, ax = plt.subplots(figsize=(11, 6))

# Roofline curves
ai = np.logspace(-2, 4, 400)        # arithmetic intensity range
mem_bound  = ai * HBM_BW_TBs        # TFLOPS = AI * BW (TB/s)
tc_dense   = np.minimum(mem_bound, TC_PEAK_DENSE)

# Primary ceiling: dense BF16 tensor core
ax.plot(ai, tc_dense, color="black", lw=2.0)

# Annotate the HBM slope (along the slope, free of point clutter)
ax.text(3.55, 3.55 * HBM_BW_TBs * 1.15, f"HBM {HBM_BW_TBs} TB/s",
        rotation=32, fontsize=16, color="dimgray")

# Plot points
for model in MODEL_ORDER:
    sub = fig1_df[fig1_df["model"] == model]
    if sub.empty:
        continue
    for _, r in sub.iterrows():
        ax.scatter(r["arith_intensity"], r["achieved_tflops"],
                   marker=MODEL_MARKERS[model],
                   s=300,
                   c=[cmap(norm(r["seq"]))],
                   edgecolors="black", linewidths=0.9,
                   alpha=0.6,
                   zorder=4)

# ---- Special-case labels for llama3 ----
def label_point(row, text, dx=10, dy=0, ha="left"):
    ax.annotate(text,
                (row["arith_intensity"], row["achieved_tflops"]),
                xytext=(dx, dy), textcoords="offset points",
                fontsize=16, ha=ha,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="0.6", lw=0.5, alpha=0.9))

llama_pref_short = fig1_df.query("model=='llama3-8b prefill' and in_len==32").iloc[0]
llama_pref_long  = fig1_df.query("model=='llama3-8b prefill' and in_len==2048 and out_len==2016").iloc[0]
llama_dec_short  = fig1_df.query("model=='llama3-8b decode' and total_seq_len==64").iloc[0]
llama_dec_long   = fig1_df.query("model=='llama3-8b decode' and total_seq_len==2048").iloc[0]

# label_point(llama_pref_short, "prefill\nin=32, out=32",   dx=-12, dy=10, ha="right")
# label_point(llama_pref_long,  "prefill\nin=1024, out=1024", dx=12,  dy=-18, ha="left")
# label_point(llama_dec_short,  "decode\nin=32\nstep=32",     dx=10, dy=-50, ha="right")
# label_point(llama_dec_long,   "decode\nin=1024\nstep=512",  dx=12,  dy=-12, ha="left")
label_point(llama_pref_short, "AR prefill\nL=32",   dx=-50, dy=20, ha="left")
label_point(llama_pref_long,  "AR prefill\nL=2048", dx=10,  dy=-35, ha="left")
label_point(llama_dec_short,  "AR decode\nL=64",     dx=10, dy=-40, ha="right")
label_point(llama_dec_long,   "AR decode\nL=2048",  dx=12,  dy=-12, ha="left")



# ---- Axes ----
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(2, 5e3/4)
ax.set_ylim(4, 1500)
ax.set_xlabel("Arithmetic intensity  (FLOP / byte)", fontsize=18)
ax.set_ylabel("Achieved throughput  (TFLOPS)", fontsize=18)
# ax.set_title("Model-level roofline on H100 94GB\n(one point per [model, sequence length], time-weighted across all kernels)")

ax.grid(True, which="major", linestyle=":", alpha=0.4)

# ---- Two legends ----
model_handles = [
    Line2D([0], [0], marker=MODEL_MARKERS[m], color="white",
           markerfacecolor="lightgray", markeredgecolor="black",
           markersize=10, label=MODEL_DISPLAY[m])
    for m in MODEL_ORDER if m in fig1_df["model"].values
]

leg1 = ax.legend(handles=model_handles, loc="lower right",
                 bbox_to_anchor=(1.01, -0.01),
                 fontsize=16, frameon=True)
ax.add_artist(leg1)

# Legend 2: roofline curve (top-left)
roof_handles = [
    Line2D([0],[0], color="black", lw=2.0,
           label=f"Tensor Core BF16 dense ({TC_PEAK_DENSE:.0f} TFLOPS, ridge {TC_RIDGE_AI:.0f} FLOP/B)"),
]
leg2 = ax.legend(handles=roof_handles, loc="upper left",
                 fontsize=16, frameon=False)
ax.add_artist(leg2)

# Legend 3: colorbar for sequence length
sm = cm.ScalarMappable(norm=norm, cmap=cmap)
sm.set_array([])
cbar = fig.colorbar(sm, ax=ax, fraction=0.04, pad=0.02)
cbar.set_label("Sequence length (L)")
# Show actual ticks at the configured points
ticks = [64, 128, 256, 512, 1024, 2048]
cbar.set_ticks(ticks)
cbar.set_ticklabels([str(t) for t in ticks])

plt.tight_layout()
out = "figure1_model_roofline.png"
plt.savefig(out, dpi=170, bbox_inches="tight")
plt.savefig("figure1_model_roofline.pdf", bbox_inches="tight")
print("Saved:", out)