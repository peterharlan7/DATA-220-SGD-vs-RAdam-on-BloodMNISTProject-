"""Learning-rate sensitivity figure for the slides (transparent, deck colours).

Reads results/screen_sgd_summary.csv and results/screen_radam_summary.csv
(validation accuracy after the 3-epoch screen, seed 42) and plots accuracy
against learning rate on a log axis. The chosen rate of each optimizer is
ringed and labelled, and a key at the top right gives each accuracy spread.

Writes results/lr_sensitivity_slide_transparent.png

Run in Colab after the template's clone cell:
    !python notebooks/plot_lr_sensitivity_slide.py
"""
import os

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

RESULTS = "results"
rcParams["font.family"] = ["Liberation Serif", "DejaVu Serif", "serif"]
INK, SUB, GRID, AXIS = "#1C2B3D", "#4F5E6E", "#D9D6C6", "#8EA3B5"
RUNS = {  # name: (summary file, colour)
    "SGD": ("screen_sgd_summary.csv", "#204F84"),
    "RAdam": ("screen_radam_summary.csv", "#B03A2E"),
}

fig, ax = plt.subplots(figsize=(13, 5.6), dpi=200)
spreads = []
for name, (fname, colour) in RUNS.items():
    s = pd.read_csv(os.path.join(RESULTS, fname)).sort_values("lr")
    acc = s.val_acc * 100
    best = s.loc[s.val_acc.idxmax()]
    spread = acc.max() - acc.min()
    print(f"{name}: best lr {best.lr:g} ({best.val_acc * 100:.1f}%), spread {spread:.1f} points")

    ax.plot(s.lr, acc, color=colour, lw=2.6, marker="o", ms=9, zorder=3)
    for lr, a in zip(s.lr, acc):                       # value on every other point
        if lr == best.lr:
            continue
        ax.annotate(f"{a:.1f}%", (lr, a), xytext=(0, -24), textcoords="offset points",
                    ha="center", fontsize=15, color=SUB)
    ax.scatter([best.lr], [best.val_acc * 100], s=420, facecolors="none",   # ring the chosen rate
               edgecolors=colour, linewidths=2.2, zorder=4)
    ax.annotate(f"{name}: lr {best.lr:g} \u2192 {best.val_acc * 100:.1f}%", (best.lr, best.val_acc * 100),
                xytext=(0, 20), textcoords="offset points", ha="center",
                fontsize=17, color=colour, fontweight="bold")
    spreads.append((name, spread, colour))

# key: accuracy spread across each optimizer's learning rates, top right
ax.text(0.99, 0.97, "Accuracy spread across learning rates", transform=ax.transAxes,
        ha="right", va="top", fontsize=15, color=SUB)
for k, (name, spread, colour) in enumerate(spreads):
    ax.text(0.99, 0.88 - k * 0.09, f"{name}: {spread:.1f} points", transform=ax.transAxes,
            ha="right", va="top", fontsize=18, color=colour, fontweight="bold")

ax.set_xscale("log")
ax.set_xticks([0.0003, 0.001, 0.003, 0.01, 0.03, 0.1])
ax.set_xticklabels(["0.0003", "0.001", "0.003", "0.01", "0.03", "0.1"])
ax.set_xlim(0.0002, 0.25)
ax.set_ylim(55, 100)
ax.set_xlabel("Learning rate (log scale)", fontsize=17, color=SUB)
ax.set_ylabel("Validation accuracy after 3 epochs (%)", fontsize=17, color=SUB)
ax.tick_params(labelsize=15, colors=SUB)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
for side in ("left", "bottom"):
    ax.spines[side].set_color(AXIS)
ax.yaxis.grid(True, color=GRID, lw=0.8)
ax.set_axisbelow(True)
ax.patch.set_alpha(0)
fig.patch.set_alpha(0)
fig.tight_layout()
out = os.path.join(RESULTS, "lr_sensitivity_slide_transparent.png")
fig.savefig(out, transparent=True)
print("saved", out)
