import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# ---- Palette (validated, from dataviz skill reference palette.md) ----
INK = "#0b0b0b"
INK_SEC = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
SURFACE = "#fcfcfb"
BLUE = "#2a78d6"     # AR — categorical slot 1
ORANGE = "#eb6834"   # Diffusion — categorical slot 2

# Data: MMLU accuracy (%) at comparable active-parameter scale,
# read from the paper's own Fig. 1 (left panel), which cites prior reported
# work [9],[11],[38],[47],[63],[64],[69] for the non-this-paper points.
# (approximate — for an at-a-glance motivation figure, not a data figure)
# Gemini Diffusion is closed-source with undisclosed parameter count; its
# reported "MMLU" number is the multilingual Global MMLU-Lite variant, not
# the standard 5-shot MMLU the other models report (DeepMind model card,
# deepmind.google/models/gemini-diffusion) — flagged separately below.
models = [
    ("SDAR-30B-A3B",     83, "Diffusion", "2.7B active"),
    ("Qwen3-8B",         81, "AR",        "8B"),
    ("LLaDA2.0-mini",    80, "Diffusion", "1.4B active"),
    ("Gemini Diffusion", 69, "Closed",    "size undisclosed*"),
    ("Qwen2.5-7B",       68, "AR",        "7B"),
    ("LLaMA-3-8B",       68, "AR",        "8B"),
    ("Dream-7B",         66, "Diffusion", "7B"),
    ("LLaDA-8B",         61, "Diffusion", "8B"),
    ("Mistral-7B",       60, "AR",        "7B"),
]
models.sort(key=lambda r: r[1], reverse=True)

fig, ax = plt.subplots(figsize=(11.5, 8.1), facecolor=SURFACE)
ax.set_facecolor(SURFACE)

y_pos = list(range(len(models)))[::-1]
bar_h = 0.62

for y, (name, val, kind, note) in zip(y_pos, models):
    if kind == "AR":
        color, hatch, ec = BLUE, None, "none"
    elif kind == "Diffusion":
        color, hatch, ec = ORANGE, None, "none"
    else:  # Closed — Gemini Diffusion: different metric, flagged with a hatch
        color, hatch, ec = ORANGE, "///", "#fcfcfb"
    ax.barh(y, val, height=bar_h, color=color, edgecolor=ec, hatch=hatch, linewidth=1.2, zorder=3)
    label = f"{val}*" if kind == "Closed" else f"{val}"
    ax.text(val + 1.3, y, label, va="center", ha="left",
             fontsize=15, color=INK, fontweight="600")
    ax.text(-1.3, y, name, va="center", ha="right",
             fontsize=15.5, color=INK, fontweight="600")
    ax.text(-1.3, y - 0.30, note, va="center", ha="right",
             fontsize=10.5, color=MUTED)

ax.set_xlim(0, 96)
ax.set_ylim(-0.8, len(models) - 0.2)
ax.set_yticks([])
for spine in ["top", "right", "left"]:
    ax.spines[spine].set_visible(False)
ax.spines["bottom"].set_color(GRID)
ax.set_xticks([0, 20, 40, 60, 80])
ax.tick_params(axis="x", colors=MUTED, labelsize=12)
ax.xaxis.grid(True, color=GRID, linewidth=1, zorder=0)
ax.set_axisbelow(True)
ax.set_xlabel("MMLU accuracy (%)", fontsize=13, color=MUTED, labelpad=12)

# Legend
legend_handles = [
    patches.Patch(facecolor=BLUE, label="Autoregressive (AR)"),
    patches.Patch(facecolor=ORANGE, label="Diffusion (MDLM)"),
    patches.Patch(facecolor=ORANGE, hatch="///", edgecolor="#fcfcfb", linewidth=1.0,
                  label="Diffusion, closed-source*"),
]
fig.legend(handles=legend_handles, loc="upper left", bbox_to_anchor=(0.12, 0.965),
           bbox_transform=fig.transFigure, ncol=3, frameon=False, fontsize=17,
           labelcolor=INK_SEC, handlelength=1.4, handleheight=1.4,
           columnspacing=1.8, handletextpad=0.6)

fig.suptitle("MMLU accuracy at comparable active-parameter scale",
              fontsize=20, fontweight="bold", color=INK, x=0.2, ha="left", y=1)
fig.subplots_adjust(left=0.30, right=0.96, top=0.9, bottom=0.17)
fig.savefig("motivation_quality_gap.png", dpi=220, facecolor=SURFACE, bbox_inches="tight")
print("saved")