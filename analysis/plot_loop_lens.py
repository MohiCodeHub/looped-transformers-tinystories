# Plot Experiment 1: validation loss read out after every block of every loop.
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "loop_lens.json")))
INK, MUTED, GRID, SURFACE = "#2b2b29", "#6f6e69", "#e6e5e1", "#fcfcfb"
# Hue = how the model was made, line style = loops trained with.
STYLE = {
    "cont_k1":    dict(color="#8a8984", ls="-",  label="control, 1 loop"),
    "conv_k2":    dict(color="#eb6834", ls="--", label="converted, 2 loops"),
    "conv_k4":    dict(color="#eb6834", ls="-",  label="converted, 4 loops"),
    "scratch_k2": dict(color="#2a78d6", ls="--", label="from scratch, 2 loops"),
    "scratch_k4": dict(color="#2a78d6", ls="-",  label="from scratch, 4 loops"),
}
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": INK, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
})

fig, ax = plt.subplots(figsize=(8.5, 4.8))
L = 8
for run, r in R.items():
    s = STYLE[run]
    xs = [i + 1 for i in range(len(r["block_loss"]))]
    ax.plot(xs, r["block_loss"], color=s["color"], ls=s["ls"], lw=2, label=s["label"])
    k = r["trained_loops"]
    ax.plot([k * L], [r["loop_loss"][k - 1]], "o", ms=8, color=s["color"],
            markeredgecolor=SURFACE, markeredgewidth=2, zorder=4)
for i in range(1, 8):
    ax.axvline(i * L + 0.5, color=GRID, lw=1, zorder=0)
ax.set_yscale("log")
ax.set_ylim(1.25, 9)
ax.yaxis.set_major_locator(FixedLocator([1.4, 2, 3, 5, 8]))
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
ax.yaxis.set_minor_formatter(NullFormatter())
ax.set_xlim(0.5, 64.5)
ax.set_xticks([i * L + L / 2 + 0.5 for i in range(8)])
ax.set_xticklabels([f"loop {i + 1}" for i in range(8)])
ax.tick_params(axis="x", length=0)
ax.grid(True, axis="y", color=GRID, lw=0.8)
ax.set_ylabel("validation loss (nats/token)")
ax.set_title("Loss read out after every block, looping past the trained count", loc="left", fontsize=12)
ax.legend(frameon=False, fontsize=9, loc="upper left", ncol=2)
fig.text(0.01, 0.01, "Dot = the model's real output (after the loops it was trained with). "
         "131k validation tokens; readout = final LayerNorm + unembedding.", fontsize=8, color=MUTED)
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(os.path.join(HERE, "loop_lens.png"), dpi=170)
print("saved loop_lens.png")
