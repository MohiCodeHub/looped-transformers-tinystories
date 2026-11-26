# Two Kaplan-style plots from the pretraining sweep (log-log axes, as in the paper):
#   1. validation loss vs tokens processed D   (cf. Kaplan Fig. 2 left)
#   2. validation loss vs compute C = 6ND       (cf. Kaplan Fig. 1 left / Fig. 2 right), with the
#      compute-efficient frontier: the lowest loss any of our models reached at each compute budget.
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
from scaling_data import RUNS, PF_DAY, load

HERE = os.path.dirname(os.path.abspath(__file__))
COLORS = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]   # ordinal blue ramp, small -> large
INK, MUTED, GRID, SURFACE = "#2b2b29", "#6f6e69", "#e6e5e1", "#fcfcfb"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": INK, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
})

data = {run: load(run) for run in RUNS}
label = {run: f"{N / 1e6:.1f}M" for run, (N, _, _) in data.items()}

def style(ax, xlabel):
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_ylim(1.15, 3.0)
    ax.yaxis.set_major_locator(plt.FixedLocator([1.2, 1.4, 1.6, 2.0, 2.5, 3.0]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.grid(True, which="major", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel(xlabel); ax.set_ylabel("validation loss (nats/token)")

def end_labels(ax, xs_key):
    """Label each line at its end, nudging labels apart vertically so they never overlap."""
    ends = [(run, xs_key(pts[-1]), pts[-1]["val"]) for run, (_, _, pts) in data.items()]
    ys = {}
    for run, x, y in sorted(ends, key=lambda e: e[2]):        # bottom to top
        if ys:
            y = max(y, max(ys.values()) * 1.035)                 # min gap on the log axis
        ys[run] = y
    for run, x, y in ends:
        ax.plot([x], [dict((r, v) for r, _, v in ends)[run]], "o", ms=4,
                color=COLORS[list(RUNS).index(run)], zorder=3)
        ax.annotate(label[run], (x, ys[run]), xytext=(7, 0), textcoords="offset points",
                    va="center", color=INK, fontsize=9)

# --- 1. loss vs tokens -----------------------------------------------------
fig, ax = plt.subplots(figsize=(7, 4.5))
for (run, (N, _, pts)), c in zip(data.items(), COLORS):
    pts = [p for p in pts if p["D"] > 0]
    ax.plot([p["D"] for p in pts], [p["val"] for p in pts], color=c, lw=2, label=f"{label[run]} non-emb params")
style(ax, "tokens processed D")
end_labels(ax, lambda p: p["D"])
ax.set_title("Validation loss vs tokens processed", loc="left", fontsize=12, color=INK)
ax.legend(frameon=False, loc="upper right", fontsize=9)
fig.text(0.01, 0.005, "Same data, batch (32,768 tokens) and 40k steps for every model; LR schedule spans the full 40k steps.",
         fontsize=8, color=MUTED)
fig.tight_layout(rect=(0, 0.03, 0.97, 1))
fig.savefig(os.path.join(HERE, "loss_vs_tokens.png"), dpi=170)

# --- 2. loss vs compute + frontier -------------------------------------------
fig, ax = plt.subplots(figsize=(7, 4.5))
all_C = [p["C"] / PF_DAY for _, _, pts in data.values() for p in pts if p["D"] > 0]
grid = np.logspace(np.log10(min(all_C) * 1.001), np.log10(max(all_C) * 0.999), 400)   # PF-days
curves = []
for (run, (N, _, pts)), c in zip(data.items(), COLORS):
    pts = [p for p in pts if p["D"] > 0]
    C = np.array([p["C"] for p in pts]) / PF_DAY
    L = np.array([p["val"] for p in pts])
    ax.plot(C, L, color=c, lw=2, label=f"{label[run]} non-emb params")
    # interpolate in log-log space for the frontier; NaN outside this run's compute range
    interp = np.exp(np.interp(np.log(grid), np.log(C), np.log(L), left=np.nan, right=np.nan))
    curves.append(interp)
frontier = np.nanmin(np.vstack(curves), axis=0)
# Frontier drawn as a wide grey band behind the lines (it traces whichever line is lowest).
ax.plot(grid, frontier, color="#c9c8c3", lw=7, alpha=0.7, solid_capstyle="round",
        label="compute-efficient frontier", zorder=0)
style(ax, "compute C = 6ND (PF-days)")
end_labels(ax, lambda p: p["C"] / PF_DAY)
ax.set_title("Validation loss vs compute", loc="left", fontsize=12, color=INK)
ax.legend(frameon=False, loc="upper right", fontsize=9)
fig.text(0.01, 0.005, "Frontier = lowest loss any model reached at that compute. Mid-run points are not runs tuned to that budget.",
         fontsize=8, color=MUTED)
fig.tight_layout(rect=(0, 0.03, 0.97, 1))
fig.savefig(os.path.join(HERE, "loss_vs_compute.png"), dpi=170)

# Which model sits on the frontier where (printed, for the write-up).
best = np.nanargmin(np.vstack(curves), axis=0)
names = list(RUNS)
prev = None
for g, b in zip(grid, best):
    if b != prev:
        print(f"from {g:.2e} PF-days ({g * PF_DAY:.2e} FLOPs): {names[b]} ({label[names[b]]}) is most compute-efficient")
        prev = b
print("saved loss_vs_tokens.png, loss_vs_compute.png")
