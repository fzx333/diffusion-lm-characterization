"""Figure 2: per-kernel scatter at fixed sequence length (in1024 + out1024).
Color = kernel category. Marker shape = model. Dot size proportional to
percentage of total time. Two roof ceilings: tensor-core BF16 and CUDA-core FP32.
"""
import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.lines import Line2D

plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.size'] = 16

# ---- Hardware reference ----
TC_PEAK_DENSE = 836.0     # tensor core BF16 dense peak (TFLOPS)
CC_PEAK_FP32 = 56.0       # CUDA core FP32 peak (TFLOPS)
HBM_BW_TBs   = 3.938

# ---- Load per-kernel data ----
df = pd.read_csv("kernels.csv")

# Keep only the 1024+1024 reports (llama3-8b prefill uses in2048 instead)
mask_base         = (df["in_len"] == 1024) & (df["out_len"] == 1024)
mask_llama_prefill = (df["model"] == "llama3-8b prefill") & (df["in_len"] == 2048) & (df["out_len"] == 1024)
df = df[mask_base | mask_llama_prefill].copy()

# For llada-7b, keep only files with block size 1024
is_llada = df["model"] == "llada-7b"
df = df[~is_llada | df["filename"].str.contains("block1024")].copy()
print("Files used:", df["filename"].unique())
print("Models:", df["model"].unique())
print("Rows:", len(df))

# ---- Group raw kernel names into 6 categories ----
def categorise(row):
    name = row["kernel"]
    if name == "gemm_linear":
        return "GEMM"
    if name == "attention_fwd":
        return "Attention"
    if name == "memory_cat":
        return "Concat"
    if "reduce" in name.lower():
        return "Reduce"
    if "topk" in name or "sampling" in name.lower():
        return "Sampling"
    if "gather" in name.lower() or "indexSelect" in name:
        return "Gather / Index"
    # everything else is elementwise (incl. native::*_elementwise_kernel,
    # elementwise_*, <unnamed>::elementwise_kernel_with_index, etc.)
    return "Elementwise"

df["category"] = df.apply(categorise, axis=1)

# Skip points with non-positive AI/throughput (rare safety guard)
df = df[(df["arith_intensity"] > 0) & (df["achieved_tflops"] > 0)].copy()

# ---- Aggregate kernels of the same category PER MODEL ----
# Several rows may share the same category (e.g. several elementwise ops
# in one file). Aggregate by:
#   total_flops = sum, total_bytes = sum, time = sum, pct = sum
# Then re-derive AI = sum_flops / sum_bytes, TFLOPS = sum_flops / sum_time.
# We need flops & bytes; recompute from achieved_tflops*time and AI*flops.
df["flops"] = df["achieved_tflops"] * 1e12 * df["duration_s"]
df["bytes"] = np.where(df["arith_intensity"] > 0, df["flops"] / df["arith_intensity"], 0)

agg = df.groupby(["model", "category"]).agg(
    flops=("flops", "sum"),
    bytes_=("bytes", "sum"),
    time=("duration_s", "sum"),
    pct=("pct_time", "sum"),
).reset_index()
agg["arith_intensity"] = agg["flops"] / agg["bytes_"]
agg["achieved_tflops"] = agg["flops"] / agg["time"] / 1e12
agg = agg[(agg["pct"] > 0.05)].copy()  # drop sub-0.05% noise
print(agg.sort_values(["model", "pct"], ascending=[True, False]).to_string())

# ---- Style ----
MODEL_DISPLAY = {
    "dream-7b":          "Dream 7B",
    "llada-7b":          "LLaDA 8B",
    "llada2.1-mini":     "LLaDA2.1-mini",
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

CAT_COLORS = {
    "GEMM":   "#d62728",   # red
    "Attention":       "#1f77b4",   # blue
    "Elementwise":     "#2ca02c",   # green
    "Reduce":          "#9467bd",   # purple
    "Concat":          "#ff7f0e",   # orange
    "Gather / Index":  "#8c564b",   # brown
    "Sampling":        "#e377c2",   # pink
}
CAT_ORDER = ["GEMM", "Attention", "Elementwise",
             "Reduce", "Concat", "Gather / Index", "Sampling"]

# ---- Figure ----
fig, ax = plt.subplots(figsize=(11, 6))

# Roofline curves
ai = np.logspace(-3, 4, 600)
mem = ai * HBM_BW_TBs                          # TFLOPS limited by HBM
tc_dense  = np.minimum(mem, TC_PEAK_DENSE)
cc_roof   = np.minimum(mem, CC_PEAK_FP32)

# Two ceilings: BF16 dense tensor core (solid) and FP32 CUDA core (dashed)
ax.plot(ai, tc_dense, color="black", lw=2.0)
ax.plot(ai, cc_roof,  color="0.45",  lw=1.5, linestyle="--")

# Labels for ceilings
ax.text(2200, TC_PEAK_DENSE * 0.90, f"Tensor Core BF16 dense — {TC_PEAK_DENSE:.0f} TFLOPS",
        ha="right", va="bottom", fontsize=17)
ax.text(8, CC_PEAK_FP32 * 0.95, f"CUDA Core FP32 — {CC_PEAK_FP32:.0f} TFLOPS",
        ha="left", va="bottom", fontsize=17)
# HBM slope label
ax.text(0.04, 0.04 * HBM_BW_TBs * 0.5, f"HBM {HBM_BW_TBs} TB/s",
        rotation=30, fontsize=17, color="dimgray")

# Dot-size scaling: pct time -> area
# Using sqrt-ish scaling so visual area roughly tracks pct of time, while
# small kernels stay visible. pct in [0..100].
def size_fn(pct):
    return 25 + (pct ** 0.95) * 28

for _, r in agg.iterrows():
    ax.scatter(
        r["arith_intensity"], r["achieved_tflops"],
        marker=MODEL_MARKERS[r["model"]],
        s=size_fn(r["pct"]),
        color=CAT_COLORS[r["category"]],
        edgecolors="black", linewidths=0.7,
        alpha=0.78, zorder=4,
    )

# Highlight a few informative outliers
def _annot(row, txt, dx, dy, ha="left"):
    ax.annotate(txt,
                (row["arith_intensity"], row["achieved_tflops"]),
                xytext=(dx, dy), textcoords="offset points",
                fontsize=17, ha=ha,
                arrowprops=dict(arrowstyle="-", color="0.4", lw=0.6,
                                shrinkA=0, shrinkB=4),
                bbox=dict(boxstyle="round,pad=0.25", fc="white",
                          ec="0.55", lw=0.5, alpha=0.9))

# Llama3 decode GEMM: weight-streaming-bound -> stays at HBM slope
dec_gemm = agg.query("model=='llama3-8b decode' and category=='GEMM'").iloc[0]
# _annot(dec_gemm, "decode GEMM\n(memory-bound)", dx=22, dy=22, ha="left")

# Llama3 decode Attention
dec_attn = agg.query("model=='llama3-8b decode' and category=='Attention'").iloc[0]
# _annot(dec_attn, "decode\nattention", dx=22, dy=-25, ha="left")

# llada2.1-mini GEMM (smaller model, lower throughput than 7B GEMMs)
mini_gemm = agg.query("model=='llada2.1-mini' and category=='GEMM'").iloc[0]
# _annot(mini_gemm, "llada2.1-mini\nGEMM", dx=-40, dy=8, ha="right")

# ---- Axes ----
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(1e-3, 5e3)
ax.set_ylim(1e-3, 1500)
ax.set_xlabel("Arithmetic intensity  (FLOP / byte)", fontsize=18)
ax.set_ylabel("Achieved throughput  (TFLOPS)", fontsize=18)
# ax.set_title("Per-kernel roofline on H100 94GB at in=1024, out=1024\n"
#              "(dot size ∝ % of total runtime)")
ax.grid(True, which="major", linestyle=":", alpha=0.4)

# ---- Legends ----
# Legend 1: kernel category color
cat_handles = [
    Line2D([0], [0], marker="o", color="white",
           markerfacecolor=CAT_COLORS[c], markeredgecolor="black",
           markersize=15, label=c)
    for c in CAT_ORDER if c in agg["category"].values
]
leg1 = ax.legend(handles=cat_handles, title="Kernel category",
                 bbox_to_anchor=(1.01, -0.02),
                 loc="lower right", fontsize=17, title_fontsize=17, frameon=True)
ax.add_artist(leg1)

# Legend 2: model marker shape
model_handles = [
    Line2D([0], [0], marker=MODEL_MARKERS[m], color="white",
           markerfacecolor="lightgray", markeredgecolor="black",
           markersize=10, label=MODEL_DISPLAY[m])
    for m in MODEL_ORDER if m in agg["model"].values
]
leg2 = ax.legend(handles=model_handles, title="Model",
                 loc="upper left", fontsize=17, title_fontsize=17, frameon=True)
ax.add_artist(leg2)

# Size legend
# size_handles = [
#     Line2D([0], [0], marker="o", color="white",
#            markerfacecolor="lightgray", markeredgecolor="black",
#            markersize=np.sqrt(size_fn(p)) * 0.6, label=f"{p:g}% time")
#     for p in [1, 10, 50]
# ]
# leg3 = ax.legend(handles=size_handles, title="Runtime share",
#                  loc="lower left", fontsize=17, title_fontsize=17,
#                  frameon=True, labelspacing=1.2, borderpad=0.9)
# ax.add_artist(leg3)

plt.tight_layout()
plt.savefig("figure2_kernel_roofline.png", dpi=170, bbox_inches="tight")
plt.savefig("figure2_kernel_roofline.pdf", bbox_inches="tight")
print("Saved figure 2.")