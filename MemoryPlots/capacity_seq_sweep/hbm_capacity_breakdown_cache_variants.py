"""
Plot a 2x2 grid of stacked area charts showing peak HBM breakdown
(weights / KV cache / activations) vs. sequence length for LLaDA
running with three different KV-cache approximation schemes, plus
LLaDA2.1-mini's analytical KV-cache estimate for reference.

Layout:
    LLaDA + Fast-dLLM (prefix cache)   LLaDA + Fast-dLLM (dual cache)
    LLaDA + dLLM-Cache                 LLaDA2.1-mini with KV cache (analytical)
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.size'] = 16

PREFIXCACHE_CSV = "/u/fjy3ws/diffusion_model/PytorchMemory/profile_out/llada_fastdllm_prefixcache_seq_sweep.csv"
DUALCACHE_CSV   = "/u/fjy3ws/diffusion_model/PytorchMemory/profile_out/llada_fastdllm_dualcache_seq_sweep.csv"
DLLMCACHE_CSV   = "/u/fjy3ws/diffusion_model/PytorchMemory/profile_out/llada_dllmcache_seq_sweep.csv"
ANALYTICAL_CSV  = "/u/fjy3ws/diffusion_model/PytorchMemory/profile_out/combined_seq_sweep.csv"

OUT_PATH = "hbm_breakdown_cache_variants_seq_sweep.pdf"

LAYOUT = [
    [("llada_fastdllm_prefixcache", "LLaDA + Fast-dLLM\n(prefix cache)"),
     ("llada_fastdllm_dualcache",   "LLaDA + Fast-dLLM\n(dual cache)")],
    [("llada_dllmcache",            "LLaDA + dLLM-Cache"),
     ("llada2.1-mini-analytical",   "LLaDA2.1-mini + KV cache\n(analytical)")],
]

COLORS = {
    "weights_gb":     "#4C72B0",
    "kv_cache_gb":    "#DD8452",
    "activations_gb": "#55A467",
}
LABELS = {
    "weights_gb":     "Weights",
    "kv_cache_gb":    "KV Cache",
    "activations_gb": "Activations",
}

BAND_FRAC = 0.15
HEADROOM  = 0.05
FIGSIZE   = (10, 5)
DPI       = 180


def y_range(weights_gb: float, peak_max_gb: float) -> tuple[float, float]:
    """
    Compute (y_min, y_max) so the weights band occupies BAND_FRAC of the
    visible panel height and there's HEADROOM above the peak.
    """
    var = peak_max_gb - weights_gb
    y_max = peak_max_gb + var * HEADROOM
    y_min = (weights_gb - BAND_FRAC * y_max) / (1 - BAND_FRAC)
    return y_min, y_max


def main() -> None:
    analytical = pd.read_csv(ANALYTICAL_CSV)
    analytical = analytical[analytical["model"] == "llada2.1-mini-analytical"]

    df = pd.concat([
        pd.read_csv(PREFIXCACHE_CSV),
        pd.read_csv(DUALCACHE_CSV),
        pd.read_csv(DLLMCACHE_CSV),
        analytical,
    ], ignore_index=True)

    y_ranges = {}
    for model in df["model"].unique():
        sub = df[df["model"] == model]
        y_ranges[model] = y_range(
            weights_gb=sub["weights_gb"].iloc[0],
            peak_max_gb=sub["peak_total_gb"].max(),
        )

    all_seq = sorted(df["seq_len"].unique())
    x_min, x_max = min(all_seq), max(all_seq)

    fig = plt.figure(figsize=FIGSIZE)
    gs = GridSpec(2, 2, figure=fig, wspace=0.25, hspace=0.65)

    all_axes = [
        [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])],
        [fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])],
    ]

    for r, row_layout in enumerate(LAYOUT):
        for c, (model_key, title) in enumerate(row_layout):
            ax = all_axes[r][c]
            sub = df[df["model"] == model_key].sort_values("seq_len")

            x = sub["seq_len"].values
            w = sub["weights_gb"].values
            k = sub["kv_cache_gb"].values
            a = sub["activations_gb"].values

            ax.stackplot(
                x, w, k, a,
                labels=[LABELS["weights_gb"],
                        LABELS["kv_cache_gb"],
                        LABELS["activations_gb"]],
                colors=[COLORS["weights_gb"],
                        COLORS["kv_cache_gb"],
                        COLORS["activations_gb"]],
                alpha=0.9,
                edgecolor="white",
                linewidth=0.5,
            )

            ax.set_title(title, fontsize=16, fontweight="bold")
            ax.set_xscale("log", base=2)
            ax.set_ylim(*y_ranges[model_key])
            ax.grid(True, which="both", linestyle="--", alpha=0.3)
            ax.minorticks_off()

            ax.set_xlim(x_min, x_max)
            ax.set_xticks(all_seq)
            ax.set_xticklabels([str(s) for s in all_seq], rotation=30, ha="right", fontsize=13)

            # "Sequence length" axis label only on bottom row
            if r == 1:
                ax.set_xlabel("Sequence length (L)", fontsize=16)

    fig.supylabel("HBM allocated (GB)", fontsize=22)

    handles, leg_labels = all_axes[0][0].get_legend_handles_labels()
    fig.legend(
        handles, leg_labels,
        loc="upper center", ncol=3,
        bbox_to_anchor=(0.5, 1.10),
        frameon=False, fontsize=20,
    )

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    os.makedirs(os.path.dirname(OUT_PATH) or ".", exist_ok=True)
    plt.savefig(OUT_PATH, dpi=DPI, bbox_inches="tight")
    print(f"Saved: {OUT_PATH}")


if __name__ == "__main__":
    main()
