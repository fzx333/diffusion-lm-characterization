"""
Roofline analysis of LLaDA, LLaDA2.1-mini, Dream-7B, and LLaMA3-8B
profiles on H100 SXM (94 GB).

Two figures:
  1. Model-level operating points. Marker shape = model. Color = sequence length.
  2. Per-kernel-type scatter at L=1024, dot size ~ % of total time.
"""
import os
import re
import glob
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.lines import Line2D

plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.size'] = 16

# ---- H100 SXM peaks --------------------------------------------------------
PEAK_FLOPS = 989e12
PEAK_BW    = 3.0e12

UPLOADS = Path("/bigtemp/fjy3ws/diffusion_models/NCUProfiling/roofline_aggregated/")

# ---- File parsing ----------------------------------------------------------
def parse_filename(fname):
    base = os.path.basename(fname)
    m_in   = re.search(r"_in(\d+)_",  base)
    m_out  = re.search(r"_out(\d+)_", base)
    m_step = re.search(r"_step(\d+)", base)
    in_len  = int(m_in.group(1))   if m_in   else None
    out_len = int(m_out.group(1))  if m_out  else None
    step    = int(m_step.group(1)) if m_step else None
    seq_len = (in_len or 0) + (out_len or 0)

    if base.startswith("llama3_"):
        if "prefill" in base:
            model = "LLaMA3-8B (prefill)"
            seq_len = in_len
        else:
            model = "LLaMA3-8B (decode)"
    elif base.startswith("llada21_mini_"):
        model = "LLaDA2.1-mini (block diff.)"
    elif base.startswith("llada_"):
        model = "LLaDA-7B (diff.)"
    elif base.startswith("dream_"):
        model = "Dream-7B (diff.)"
    else:
        model = "unknown"
    return dict(model=model, seq_len=seq_len, in_len=in_len,
                out_len=out_len, step=step)


def add_kernel_metrics(df):
    df = df.copy()
    df["compute_frac"] = df["SOL::Compute (SM) Throughput [%] | weighted_mean"] / 100.0
    df["dram_frac"]    = df["SOL::DRAM Throughput [%] | weighted_mean"]          / 100.0
    df["duration_s"]   = df["SOL::Duration [s] | sum"]
    df["pct_time"]     = df["pct_of_total_time [%]"]
    df["achieved_flops"] = df["compute_frac"] * PEAK_FLOPS
    df["achieved_bw"]    = df["dram_frac"]    * PEAK_BW
    df["flops_total"]    = df["achieved_flops"] * df["duration_s"]
    df["bytes_total"]    = df["achieved_bw"]    * df["duration_s"]
    df["ai"] = np.where(df["achieved_bw"] > 0,
                        df["achieved_flops"] / df["achieved_bw"], np.nan)
    return df


def model_level_point(df):
    total_flops = df["flops_total"].sum()
    total_bytes = df["bytes_total"].sum()
    total_dur   = df["duration_s"].sum()
    ai   = total_flops / total_bytes if total_bytes > 0 else np.nan
    perf = total_flops / total_dur   if total_dur   > 0 else np.nan
    return ai, perf, total_dur


def kernel_group(name):
    n = name.lower()
    if "gemm" in n or "matmul" in n:                    return "GEMM"
    if "attention" in n or "flash" in n or "sdpa" in n: return "Attention"
    if "topk" in n or "sampling" in n or "argmax" in n or "multinomial" in n:
        return "Sampling"
    if n.startswith("elementwise_") or "elementwise" in n: return "Elementwise"
    if "reduce" in n:                                   return "Reduce"
    if "memory_cat" in n or n.startswith("cat") or "copy" in n or "gather" in n or "scatter" in n:
        return "Memory/copy"
    if "softmax" in n: return "Softmax"
    if "norm" in n:    return "Norm"
    return "Other"


# ---- Load --------------------------------------------------------------------
records_model, records_kernel = [], []
for csv_path in sorted(glob.glob(str(UPLOADS / "*.csv"))):
    info = parse_filename(csv_path)
    df = add_kernel_metrics(pd.read_csv(csv_path))
    df["model"]   = info["model"]
    df["seq_len"] = info["seq_len"]
    ai, perf, dur = model_level_point(df)
    records_model.append(dict(model=info["model"], seq_len=info["seq_len"],
                              ai=ai, perf=perf, total_dur=dur,
                              in_len=info["in_len"], out_len=info["out_len"],
                              step=info["step"]))
    records_kernel.append(df)

model_df = pd.DataFrame(records_model)

# Collapse LLaMA3 prefill in=32 duplicates
mask = (model_df["model"] == "LLaMA3-8B (prefill)") & (model_df["in_len"] == 32)
if mask.sum() > 1:
    rep = model_df.loc[mask].iloc[0].copy()
    rep["ai"]   = model_df.loc[mask, "ai"].mean()
    rep["perf"] = model_df.loc[mask, "perf"].mean()
    model_df = pd.concat([model_df.loc[~mask], pd.DataFrame([rep])], ignore_index=True)

# Collapse LLaMA3 decode in=32 duplicates
mask = (model_df["model"] == "LLaMA3-8B (decode)") & (model_df["in_len"] == 32)
if mask.sum() > 1:
    rep = model_df.loc[mask].iloc[0].copy()
    rep["ai"]   = model_df.loc[mask, "ai"].mean()
    rep["perf"] = model_df.loc[mask, "perf"].mean()
    model_df = pd.concat([model_df.loc[~mask], pd.DataFrame([rep])], ignore_index=True)

model_df = model_df.sort_values(["model", "seq_len", "in_len"]).reset_index(drop=True)
kernel_df = pd.concat(records_kernel, ignore_index=True)
kernel_df["group"] = kernel_df["short_name"].apply(kernel_group)


# ---- Styling ---------------------------------------------------------------
MODEL_ORDER = [
    "LLaMA3-8B (prefill)",
    "LLaMA3-8B (decode)",
    "LLaDA-7B (diff.)",
    "LLaDA2.1-mini (block diff.)",
    "Dream-7B (diff.)",
]
MARKERS = {
    "LLaMA3-8B (prefill)":         "s",
    "LLaMA3-8B (decode)":          "D",
    "LLaDA-7B (diff.)":            "o",
    "LLaDA2.1-mini (block diff.)": "^",
    "Dream-7B (diff.)":            "v",
}
GROUP_COLORS = {
    "GEMM":        "#d62728",
    "Attention":   "#ff7f0e",
    "Elementwise": "#1f77b4",
    "Reduce":      "#9467bd",
    "Memory/copy": "#2ca02c",
    "Sampling":    "#e377c2",
    "Softmax":     "#bcbd22",
    "Norm":        "#8c564b",
    "Other":       "#7f7f7f",
}

# Sequence-length colormap. Powers of 2 from 32 to 2048.
SEQ_LEVELS = [32, 64, 128, 256, 512, 1024, 2048]
SEQ_CMAP = cm.get_cmap("viridis")
def seq_color(seq):
    if seq is None or pd.isna(seq):
        return "#888888"
    log_min = np.log2(SEQ_LEVELS[0])
    log_max = np.log2(SEQ_LEVELS[-1])
    t = (np.log2(seq) - log_min) / (log_max - log_min)
    t = np.clip(t, 0.0, 1.0)
    return SEQ_CMAP(t)

# Decode points get a neutral gray since their position doesn't really track
# seq_len (one decode step is one decode step).
DECODE_COLOR = "#888888"


def draw_roofline(ax, ai_min, ai_max, perf_min, perf_max, ramp_rotation=38):
    ai = np.logspace(np.log10(ai_min), np.log10(ai_max), 400)
    roof = np.minimum(PEAK_BW * ai, PEAK_FLOPS)
    ax.plot(ai, roof, color="black", lw=2, zorder=3)
    ridge = PEAK_FLOPS / PEAK_BW
    ax.axvline(ridge, color="black", lw=0.8, ls=":", alpha=0.5, zorder=2)
    ax.text(ridge*1.08, perf_min*2.2, f"ridge ≈ {ridge:.0f} FLOP/B",
            fontsize=16, color="black", alpha=0.7, rotation=90,
            verticalalignment="bottom")
    ax.axhline(PEAK_FLOPS, color="black", lw=0.6, ls="--", alpha=0.4, zorder=1)
    label_x = ridge * 1.6 if ridge * 1.6 < ai_max else ai_max * 0.4
    ax.text(label_x, PEAK_FLOPS*1.18,
            f"H100 peak BF16 tensor: {PEAK_FLOPS/1e12:.0f} TFLOP/s",
            fontsize=16, color="black", alpha=0.7)
    ai_lbl = max(ai_min * 1.6, 30)
    perf_lbl = PEAK_BW * ai_lbl
    if perf_lbl < perf_max:
        ax.text(ai_lbl, perf_lbl*1.20,
                f"HBM3 ramp: {PEAK_BW/1e12:.1f} TB/s",
                fontsize=16, color="black", alpha=0.75,
                rotation=ramp_rotation, rotation_mode="anchor")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(ai_min, ai_max)
    ax.set_ylim(perf_min, perf_max)
    ax.set_xlabel("Arithmetic intensity (FLOP / byte)")
    ax.set_ylabel("Achieved performance (FLOP/s)")
    ax.grid(True, which="both", alpha=0.25, zorder=0)


# =============================================================================
# Figure 1: shape = model, color = seq_len. Drop (1k+1k) duplicates.
# =============================================================================
fig, ax = plt.subplots(figsize=(11.5, 7.2))
draw_roofline(ax, ai_min=20, ai_max=5000, perf_min=2e13, perf_max=2e15,
              ramp_rotation=38)

def keep_for_fig1(r):
    if r["model"] == "LLaMA3-8B (prefill)":
        return True   # in=32 (collapsed) and in=1024 are both interesting
    if r["model"] == "LLaMA3-8B (decode)":
        return True   # collapsed in=32 + in=1024 are both meaningful
    return r["in_len"] == 32   # diffusion: drop the (1k+1k) overlap

fig1_df = model_df[model_df.apply(keep_for_fig1, axis=1)].copy()

for model in MODEL_ORDER:
    sub = fig1_df[fig1_df["model"] == model].sort_values(["seq_len", "in_len"])
    if sub.empty:
        continue
    marker = MARKERS[model]
    # Decode points sit close to (and partially behind) the prefill in=32 square.
    # Lower their zorder so prefill draws on top.
    z = 4 if model == "LLaMA3-8B (decode)" else 5
    for _, r in sub.iterrows():
        if model == "LLaMA3-8B (decode)":
            color = DECODE_COLOR
        else:
            color = seq_color(r["seq_len"])
        ax.scatter(r["ai"], r["perf"], s=140,
                   c=[color], marker=marker, edgecolors="black", lw=0.8,
                   zorder=z)

# Annotate the LLaMA3 cases (color alone doesn't disambiguate prefill ctx,
# and decode points share the gray "flat" color).
for _, r in fig1_df.iterrows():
    if r["model"] == "LLaMA3-8B (decode)":
        ctx = "1536 ctx" if r["in_len"] == 1024 else "64 ctx"
        label = f"decode\n({ctx})" if pd.notna(r["step"]) else "decode"
        offset = (-70, -5) if r["in_len"] == 32 else (-70, 10)  # 1k-ctx label below the dot
        ax.annotate(label, (r["ai"], r["perf"]),
                    textcoords="offset points", xytext=offset,
                    fontsize=14, color="#333333", alpha=0.95)
    elif r["model"] == "LLaMA3-8B (prefill)":
        ctx = "in=1024" if r["in_len"] == 1024 else "in=32"
        label = f"prefill\n({ctx})"
        offset = (10, 6) if r["in_len"] == 32 else (10, 6)
        ax.annotate(label, (r["ai"], r["perf"]),
                    textcoords="offset points", xytext=offset,
                    fontsize=14, color="#333333", alpha=0.95)

# Two legends: shape -> model, color -> seq_len.
shape_handles = [
    Line2D([0],[0], marker=MARKERS[m], color="w", markerfacecolor="lightgray",
           markeredgecolor="black", markersize=11, label=m)
    for m in MODEL_ORDER
]
seq_handles = [
    Line2D([0],[0], marker="o", color="w", markerfacecolor=seq_color(L),
           markeredgecolor="black", markersize=11, label=f"L={L}")
    for L in SEQ_LEVELS
]

leg1 = ax.legend(handles=shape_handles, loc="lower right",
                 title="Model", fontsize=14, title_fontsize=14,
                 framealpha=0.95, bbox_to_anchor=(1.0, 0.0))
ax.add_artist(leg1)
ax.legend(handles=seq_handles, loc="lower right",
          title="Sequence length", fontsize=14, title_fontsize=14,
          framealpha=0.95, bbox_to_anchor=(1.0, 0.3))

ax.set_title("Model-level roofline on H100 SXM — single forward-pass operating points\n"
             "(time-weighted across all kernels; diffusion configs are in=32, out=L−32)",
             fontsize=16)
fig.tight_layout()
fig.savefig("fig1_model_level_roofline.png", dpi=160)
plt.close(fig)


# =============================================================================
# Figure 2 (unchanged from before).
# =============================================================================
def is_target(row_model, in_len, out_len):
    if row_model == "LLaMA3-8B (prefill)":
        return in_len == 1024
    return (in_len == 1024 and out_len == 1024)

sub_files = []
for csv_path in sorted(glob.glob(str(UPLOADS / "*.csv"))):
    info = parse_filename(csv_path)
    if is_target(info["model"], info["in_len"], info["out_len"]):
        df = add_kernel_metrics(pd.read_csv(csv_path))
        df["model"] = info["model"]
        sub_files.append(df)

big = pd.concat(sub_files, ignore_index=True)
big["group"] = big["short_name"].apply(kernel_group)

agg = (big.groupby(["model", "group"])
          .agg(flops_total=("flops_total", "sum"),
               bytes_total=("bytes_total", "sum"),
               duration_s=("duration_s", "sum"),
               pct_time   =("pct_time",    "sum"))
          .reset_index())
agg["ai"]   = agg["flops_total"] / agg["bytes_total"].replace(0, np.nan)
agg["perf"] = agg["flops_total"] / agg["duration_s"].replace(0, np.nan)
agg = agg.dropna(subset=["ai", "perf"])

fig, ax = plt.subplots(figsize=(12, 7.5))
draw_roofline(ax, ai_min=1e1, ai_max=1e4, perf_min=1e11, perf_max=2e15,
              ramp_rotation=24)

size_scale = 0.4
for model in MODEL_ORDER:
    sub = agg[agg["model"] == model]
    if sub.empty:
        continue
    marker = MARKERS[model]
    for _, r in sub.iterrows():
        gcolor = GROUP_COLORS.get(r["group"], "#777")
        s = size_scale * max(40, 40 * np.sqrt(r["pct_time"]) * 8)
        ax.scatter(r["ai"], r["perf"], s=s,
                   c=gcolor, marker=marker, edgecolors="black", lw=0.7,
                   alpha=0.85, zorder=5)

shape_handles = [
    Line2D([0],[0], marker=MARKERS[m], color="w", markerfacecolor="lightgray",
           markeredgecolor="black", markersize=10, label=m)
    for m in MODEL_ORDER if m in agg["model"].unique()
]
color_handles = [
    Line2D([0],[0], marker="o", color="w", markerfacecolor=c,
           markeredgecolor="black", markersize=10, label=g)
    for g, c in GROUP_COLORS.items() if g in agg["group"].unique()
]
leg1 = ax.legend(handles=shape_handles, loc="lower left",
                 title="Model (marker shape)", fontsize=16, title_fontsize=16,
                 framealpha=0.95)
ax.add_artist(leg1)
ax.legend(handles=color_handles, loc="lower right",
          title="Kernel group (color)", fontsize=16, title_fontsize=16,
          framealpha=0.95)
ax.set_title("Per-kernel-group roofline at L=1024 on H100 SXM\n"
             "(dot area ∝ % of total forward-pass time)",
             fontsize=16)
fig.tight_layout()
fig.savefig("fig2_per_kernel_roofline.png", dpi=160)
plt.close(fig)

print("Done.")