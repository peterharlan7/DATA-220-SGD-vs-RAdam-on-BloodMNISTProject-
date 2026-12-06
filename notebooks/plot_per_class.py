"""Per-class test accuracy, SGD vs RAdam (slides and report).

Reads results/test_per_class.csv (written by final_test_eval.py: per-class test
accuracy for each optimizer, mean over seeds 42-44) and draws a dot plot: one row
per cell type, the SGD dot and the RAdam dot joined by a line, rows sorted by
RAdam's gain over SGD, with the gain in points printed on the right.

Writes:
    results/per_class_accuracy.png                    regular (white background, report colours)
    results/per_class_accuracy_slide_transparent.png  slides (transparent, deck colours)

Run in Colab after the template's clone cell:
    !python notebooks/plot_per_class.py
"""
import os

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

RESULTS = "results"

pc = pd.read_csv(os.path.join(RESULTS, "test_per_class.csv"), index_col=0) * 100   # rows: classes; cols: sgd, radam
pc.index = [c[0].upper() + c[1:] for c in pc.index]                                # "monocyte" -> "Monocyte"
pc["gain"] = pc.radam - pc.sgd
pc = pc.sort_values("gain")             # smallest gain first = bottom row, so the biggest gain sits on top
print(pc.sort_values("gain", ascending=False).round(1).to_string())

STYLES = {
    "regular": dict(font=["DejaVu Sans"], sgd="#1F77B4", radam="#D62728",
                    ink="#222222", sub="#555555", grid="#E5E5E5", link="#BBBBBB",
                    out="per_class_accuracy.png", transparent=False),
    "slide": dict(font=["Liberation Serif", "DejaVu Serif", "serif"], sgd="#204F84", radam="#B03A2E",
                  ink="#1C2B3D", sub="#4F5E6E", grid="#D9D6C6", link="#8EA3B5",
                  out="per_class_accuracy_slide_transparent.png", transparent=True),
}

for name, st in STYLES.items():
    rcParams["font.family"] = st["font"]
    fig, ax = plt.subplots(figsize=(13, 6.2), dpi=200)
    y = range(len(pc))
    ax.hlines(y, pc.sgd, pc.radam, color=st["link"], lw=4, zorder=1)          # the gap
    ax.scatter(pc.sgd, y, s=230, color=st["sgd"], zorder=3, label="SGD (lr 0.01)")
    ax.scatter(pc.radam, y, s=230, color=st["radam"], zorder=3, label="RAdam (lr 0.001)")

    for i, (cls, r) in enumerate(pc.iterrows()):                              # gain column on the right
        big = r.gain >= 20
        ax.text(1.02, i, f"{r.gain:+.1f}", transform=ax.get_yaxis_transform(),
                va="center", ha="left", fontsize=17,
                color=st["ink"] if big else st["sub"], fontweight="bold" if big else "normal")
    ax.text(1.02, len(pc) - 0.35, "Gain (points)", transform=ax.get_yaxis_transform(),
            va="bottom", ha="left", fontsize=14, color=st["sub"])

    ax.set_yticks(list(y))
    ax.set_yticklabels(pc.index, fontsize=17, color=st["ink"])
    ax.set_xlim(0, 102)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=15, color=st["sub"])
    ax.set_xlabel("Test accuracy per cell type (mean of 3 seeds)", fontsize=16, color=st["sub"])
    ax.set_ylim(-0.6, len(pc) - 0.4)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", colors=st["sub"])
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(st["grid"])
    ax.xaxis.grid(True, color=st["grid"], lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False,
              fontsize=16, labelcolor=st["ink"], handletextpad=0.3, columnspacing=1.6)

    fig.tight_layout()
    path = os.path.join(RESULTS, st["out"])
    if st["transparent"]:
        ax.patch.set_alpha(0)
        fig.patch.set_alpha(0)
        fig.savefig(path, transparent=True)
    else:
        fig.savefig(path, facecolor="white")
    plt.close(fig)
    print("saved", path)
