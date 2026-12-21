"""
Publication-quality 1x2 scatter plot for IISWC paper motivation.
Compares AR vs diffusion language models on MMLU and HumanEval.
Two-column IEEE-style figure.
"""
import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 9,
    "axes.labelsize": 10,
    "axes.titlesize": 10,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 9,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "lines.linewidth": 0.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# (name, type, x, MMLU, GSM8K, HumanEval, highlighted, label_override, short_label)
# short_label is used when override is None and we want a compact form for non-highlighted models.
models = [
    ("LLaMA3 8B Instruct",     "AR", 8.0, 68.4, 78.3, 59.8, True,  "LLaMA3 8B",                    "LLaMA3 8B"),
    ("Mistral 7B Instruct",    "AR", 7.0, 60.1, 36.2, 30.5, False, None,                           "Mistral 7B"),
    ("Qwen2.5 7B Instruct",    "AR", 7.0, 76.6, 91.6, 84.8, False, None,                           "Qwen2.5 7B"),
    ("Qwen3-8B (no_think)",    "AR", 8.0, 80.94, 93.63, 84.76, False, None,                        "Qwen3 8B"),
    ("DeepSeek 7B Instruct",   "AR", 7.0, 49.4, 63.0, 48.2, False, None,                           "DeepSeek 7B"),
    ("Dream 7B Instruct",      "diffusion", 7.0, 67.0, 81.0, 55.5, True,  "Dream 7B",              "Dream 7B"),
    ("LLaDA 8B Instruct",      "diffusion", 8.0, 65.5, 78.6, 49.4, True,  "LLaDA 8B",              "LLaDA 8B"),
    ("LLaDA 1.5 (8B)",         "diffusion", 8.0, 66.0, 83.3, 52.4, False, None,                    "LLaDA 1.5"),
    ("LLaDA-MoE-7B-A1B",       "diffusion", 1.4, 67.18, 82.41, 61.59, False, "LLaDA-MoE", "LLaDA-MoE"),
    ("LLaDA2.0-mini",          "diffusion", 1.4, 80.53, 94.24, 86.59, True,  "LLaDA2.0-mini", "LLaDA2.0-mini"),
    ("SDAR-1.7B-Chat",         "diffusion", 1.7, 62.9, 80.1, 61.6, False, None,                    "SDAR 1.7B"),
    ("SDAR-30B-A3B-Chat",      "diffusion", 3.0, 82.8, 91.4, 87.2, False, "SDAR-30B",  "SDAR-30B"),
]

COLOR_AR   = "#1f4e79"
COLOR_DIFF = "#a6373f"
AR_MARKER   = "o"
DIFF_MARKER = "^"
HL_SIZE = 110
BG_SIZE = 75
HL_EDGE = 1.0
BG_EDGE = 0.7

xmin, xmax = 0.3, 9.7

# Manual label offsets keyed by (panel_idx, model_name).
# Tuple: (dx, dy, ha, va, use_leader)
# Coordinates are in *data* units. dy is in the y-axis units of that panel.
label_offsets = {
    # =================================================================
    # MMLU panel (y range 45-90). Each y unit ≈ 1 percentage point.
    # =================================================================
    # Left/lower-x region (x=1.4-3): SDAR-1.7B (1.7,62.9), LLaDA-MoE (1.4,67.2),
    # LLaDA2.0-mini (1.4,80.5), SDAR-30B (3,82.8)
    (0, "SDAR-1.7B-Chat"):      (+0.25,  0.0, "left",  "center", False),
    (0, "LLaDA-MoE-7B-A1B"):    (+0.25,  0.0, "left",  "center", False),
    # LLaDA2.0-mini long label fits above the marker now that ylim is 92.
    (0, "LLaDA2.0-mini"):       (-1.0, -4.6, "left",  "bottom", False),
    # SDAR-30B at (3, 82.8): push label below marker to avoid LLaDA2.0-mini label above.
    (0, "SDAR-30B-A3B-Chat"):   (-0.5, 4.0, "left",  "top",    False),
    # x=7 cluster: Mistral (60.1), Dream (67), Qwen2.5 (76.6), DeepSeek (49.4)
    (0, "Mistral 7B Instruct"): (-0.25,  -1.0, "right", "center", False),
    (0, "DeepSeek 7B Instruct"):(-0.25,  0.0, "right", "center", False),
    (0, "Qwen2.5 7B Instruct"): (-0.15,  1.5, "right", "center", False),
    (0, "Dream 7B Instruct"):   (-0.10, +0.0, "right", "bottom", False),
    # x=8 cluster: LLaDA 8B (65.5), LLaDA 1.5 (66), LLaMA3 (68.4), Qwen3 (80.94)
    # LLaDA 8B and LLaDA 1.5 are nearly coincident in y. Use leaders to spread.
    (0, "LLaDA 8B Instruct"):   (-0.70, -3.5, "left",  "top",    True),
    (0, "LLaDA 1.5 (8B)"):      (-2.8, -3.0, "left",  "center", True),
    (0, "LLaMA3 8B Instruct"):  (-1.5, +2.5, "left",  "bottom", True),
    (0, "Qwen3-8B (no_think)"): (-1.0,  3.0, "left",  "center", False),

    # =================================================================
    # GSM8K panel (y range 30-100). Each y unit ≈ 1 percentage point.
    # =================================================================
    # Left/lower-x region: SDAR-1.7B (1.7,80.1), LLaDA-MoE (1.4,82.4),
    # LLaDA2.0-mini (1.4,94.2), SDAR-30B (3,91.4)
    # LLaDA2.0-mini's long label can't fit right (hits SDAR-30B). Drop a leader
    # to the empty region around y=68-72.
    (1, "SDAR-1.7B-Chat"):      (+0.25, -1.5, "left",  "top",    False),
    (1, "LLaDA-MoE-7B-A1B"):    (-0.25, +0.0, "right", "center", False),
    # LLaDA2.0-mini long label fits above the marker (ylim raised to 105).
    (1, "LLaDA2.0-mini"):       (+0.10, +2.5, "left",  "bottom", False),
    (1, "SDAR-30B-A3B-Chat"):   (+0.30, -0.5, "left",  "center", False),
    # x=7 cluster: Mistral (36.2), DeepSeek (63), Dream (81), Qwen2.5 (91.6)
    (1, "Mistral 7B Instruct"): (-0.25,  0.0, "right", "center", False),
    (1, "DeepSeek 7B Instruct"):(-0.25,  0.0, "right", "center", False),
    (1, "Qwen2.5 7B Instruct"): (-0.25, -1.8, "right", "top",    False),
    (1, "Dream 7B Instruct"):   (-0.25, +2.0, "right", "bottom", False),
    # x=8 cluster: LLaMA3 (78.3) and LLaDA 8B (78.6) almost coincident.
    # LLaDA 1.5 (83.3), Qwen3 (93.63)
    (1, "LLaMA3 8B Instruct"):  (+0.40, +3.5, "left",  "bottom", True),   # leader up-right
    (1, "LLaDA 8B Instruct"):   (+0.40, -4.5, "left",  "top",    True),   # leader down-right
    (1, "LLaDA 1.5 (8B)"):      (+0.25, +1.5, "left",  "bottom", False),  # above-right of marker
    (1, "Qwen3-8B (no_think)"): (+0.25, -1.5, "left",  "top",    False),

    # =================================================================
    # HumanEval panel (y range 25-98). Each y unit ≈ 1 percentage point.
    # =================================================================
    # Left/lower-x region: SDAR-1.7B (1.7,61.6), LLaDA-MoE (1.4,61.59) coincident!
    # LLaDA2.0-mini (1.4, 86.6), SDAR-30B (3, 87.2) close horizontally
    (2, "SDAR-1.7B-Chat"):      (-0.75, -3.0, "left",  "top",    False),
    (2, "LLaDA-MoE-7B-A1B"):    (+1.7, +6.0, "right", "center", True),
    # LLaDA2.0-mini long label fits above marker (ylim 105) and above Gemini line.
    (2, "LLaDA2.0-mini"):       (-1.00, +4.5, "left",  "bottom", False),
    (2, "SDAR-30B-A3B-Chat"):   (+0.20, -0.6, "left",  "center", False),
    # x=7 cluster: Mistral (30.5), DeepSeek (48.2), Dream (55.5), Qwen2.5 (84.8)
    (2, "Mistral 7B Instruct"): (-0.25,  0.0, "right", "center", False),
    (2, "DeepSeek 7B Instruct"):(-0.25,  0.0, "right", "center", False),
    (2, "Qwen2.5 7B Instruct"): (-0.25, -1.8, "right", "top",    False),  # below-left
    (2, "Dream 7B Instruct"):   (-0.25, +2.0, "right", "bottom", False),
    # x=8 cluster: LLaDA 8B (49.4), LLaDA 1.5 (52.4), LLaMA3 (59.8), Qwen3 (84.76)
    (2, "LLaDA 8B Instruct"):   (-0.75, -4.0, "left",  "top",    False),
    (2, "LLaDA 1.5 (8B)"):      (-0.80, +1.0, "left",  "bottom", False),  # above-right of marker
    (2, "LLaMA3 8B Instruct"):  (-1.25, +3.0, "left",  "bottom", False),
    (2, "Qwen3-8B (no_think)"): (-0.75, -1.8, "left",  "top",    False),  # below-right (avoid Gemini text)
}


def plot_panel(ax, score_idx, ylabel, panel_idx, ylim):
    if panel_idx == 2:
        ax.axhline(89.6, color="black", linewidth=0.7, linestyle=(0, (3, 2)),
                   alpha=0.7, zorder=1)
        # Place text just above the line at upper-right (empty region)
        ax.text(0.99, 0.82, "Gemini Diffusion: 89.6",
                transform=ax.transAxes, ha="right", va="bottom",
                fontsize=9, style="italic", alpha=0.85,
                linespacing=1.0,
                bbox=dict(facecolor="white", edgecolor="none", pad=1.2, alpha=0.75))

    for m in models:
        name, mtype, x, _, _, _, hl, override, short = m
        y = m[score_idx]
        if y is None:
            continue
        marker = AR_MARKER if mtype == "AR" else DIFF_MARKER
        color  = COLOR_AR  if mtype == "AR" else COLOR_DIFF
        if hl:
            ax.scatter(x, y, marker=marker, s=HL_SIZE,
                       facecolor=color, edgecolor="black",
                       linewidth=HL_EDGE, zorder=4)
        else:
            ax.scatter(x, y, marker=marker, s=BG_SIZE,
                       facecolor="white", edgecolor=color,
                       linewidth=BG_EDGE, alpha=0.9, zorder=3)

        # Label every model. Highlighted: black; others: gray, smaller.
        lbl = override if (hl and override is not None) else short
        entry = label_offsets.get(
            (panel_idx, name), (0.25, 0.0, "left", "center", False))
        dx, dy, ha, va, use_leader = entry
        if hl:
            txt_kwargs = dict(fontsize=10, color="black", zorder=6,
                              linespacing=0.95)
        else:
            txt_kwargs = dict(fontsize=10, color="#666666", zorder=5,
                              linespacing=0.95)
        if use_leader:
            ax.annotate(
                lbl, xy=(x, y), xytext=(x + dx, y + dy),
                ha=ha, va=va,
                arrowprops=dict(arrowstyle="-", color="black",
                                lw=0.4, alpha=0.6,
                                shrinkA=0, shrinkB=2),
                **txt_kwargs,
            )
        else:
            ax.annotate(
                lbl, xy=(x, y), xytext=(x + dx, y + dy),
                ha=ha, va=va,
                **txt_kwargs,
            )

    ax.set_xlim(xmin, xmax)
    ax.set_ylim(*ylim)
    ax.set_xlabel("Active parameters (B)")
    ax.set_ylabel(ylabel)
    ax.grid(True, which="major", linestyle=":", linewidth=0.4, alpha=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(direction="out")
    ax.set_xticks([1, 2, 3, 4, 5, 6, 7, 8, 9])


fig, axes = plt.subplots(1, 2, figsize=(7.16, 3.2))

plot_panel(axes[0], 3, "MMLU acc. (%)",        0, (45, 92))
plot_panel(axes[1], 5, "HumanEval pass@1 (%)", 2, (25, 105))

from matplotlib.lines import Line2D
legend_handles = [
    Line2D([0], [0], marker=AR_MARKER, color="none",
           markerfacecolor=COLOR_AR, markeredgecolor="black",
           markersize=10, markeredgewidth=0.9, label="AR (this paper)"),
    Line2D([0], [0], marker=AR_MARKER, color="none",
           markerfacecolor="white", markeredgecolor=COLOR_AR,
           markersize=9, markeredgewidth=0.9, label="AR (other)"),
    Line2D([0], [0], marker=DIFF_MARKER, color="none",
           markerfacecolor=COLOR_DIFF, markeredgecolor="black",
           markersize=10, markeredgewidth=0.9, label="Diffusion (this paper)"),
    Line2D([0], [0], marker=DIFF_MARKER, color="none",
           markerfacecolor="white", markeredgecolor=COLOR_DIFF,
           markersize=9, markeredgewidth=0.9, label="Diffusion (other)"),
]
# 4-column legend above the plots
fig.legend(handles=legend_handles, loc="upper center",
           bbox_to_anchor=(0.5, 1.00), ncol=4, frameon=False,
           handletextpad=0.4, columnspacing=1.3, fontsize=10)

plt.tight_layout(rect=[0, 0, 1, 0.92])
plt.subplots_adjust(wspace=0.28)

out_pdf = "diffusion_vs_ar_scatter.pdf"
out_png = "diffusion_vs_ar_scatter.png"
plt.savefig(out_pdf, bbox_inches="tight", pad_inches=0.02)
plt.savefig(out_png, bbox_inches="tight", pad_inches=0.02, dpi=300)
print(f"Saved: {out_pdf}")
print(f"Saved: {out_png}")