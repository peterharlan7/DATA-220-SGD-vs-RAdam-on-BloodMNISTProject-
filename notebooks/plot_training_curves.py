"""Training-curves figure for the final runs (report Fig. 6 and the Training curves slide).

Reads the six final-run logs in results/:
    final_sgd_lr0.01_seed{42,43,44}.csv
    final_radam_lr0.001_seed{42,43,44}_rerun.csv
The RAdam logs are the recreated runs from final_test_eval.py, i.e. the same
models that were scored on the test set. (Sai's original RAdam logs,
final_radam_lr0.001_seed4*.csv, are kept as a replication check.)
and plots validation accuracy and validation loss per epoch: the mean of the
three seeds as a line, the min-max range as a shaded band.

Writes:
    results/curves.png                              report version (white, 7 x 3.2 in)
    results/training_curves_slide_transparent.png   slide version (navy/red, transparent)

Run in Colab after final_test_eval.py has created the _rerun.csv files:
    !python notebooks/plot_training_curves.py
"""
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

RESULTS = "results"
SEEDS = (42, 43, 44)
RUNS = {"sgd": ("0.01", "SGD (lr 0.01)"), "radam": ("0.001", "RAdam (lr 0.001)")}
SUFFIX = {"sgd": "", "radam": "_rerun"}   # RAdam: the recreated runs that were test-scored

logs = {opt: [pd.read_csv(os.path.join(RESULTS, f"final_{opt}_lr{lr}_seed{s}{SUFFIX[opt]}.csv"))
              for s in SEEDS]
        for opt, (lr, _) in RUNS.items()}


def band(opt, col):
    """Epochs, mean, min and max of one column across the three seeds."""
    a = np.vstack([df[col].values for df in logs[opt]])
    return logs[opt][0].epoch.values, a.mean(0), a.min(0), a.max(0)


# Print the numbers quoted in the report and slides --------------------------
for opt in RUNS:
    last = np.array([df.val_acc.iloc[-1] for df in logs[opt]])
    first90 = [int(df.loc[df.val_acc >= 0.9, "epoch"].min()) if (df.val_acc >= 0.9).any() else None
               for df in logs[opt]]
    best = max(df.val_acc.max() for df in logs[opt])
    print(f"{opt:5s}: epoch-10 val acc {last.mean() * 100:.1f} ± {last.std(ddof=1) * 100:.1f}%  "
          f"first epoch >= 90%: {first90}  best single epoch {best * 100:.1f}%")

# Two styles: report (white background) and slide (transparent, deck colours) --
STYLES = {
    "report": dict(font=["DejaVu Sans"], colors={"sgd": "#1F77B4", "radam": "#D62728"},
                   ink="#222222", sub="#555555", grid="#E5E5E5", axis="#E5E5E5",
                   scale=1.0, size=(7, 3.2), dpi=300, lw=1.6, ms=3,
                   out="curves.png", transparent=False),
    "slide": dict(font=["Liberation Serif", "DejaVu Serif", "serif"],
                  colors={"sgd": "#204F84", "radam": "#B03A2E"},
                  ink="#1C2B3D", sub="#4F5E6E", grid="#D9D6C6", axis="#8EA3B5",
                  scale=1.45, size=(13, 5.6), dpi=200, lw=2.2, ms=5.8,
                  out="training_curves_slide_transparent.png", transparent=True),
}

for name, st in STYLES.items():
    rcParams["font.family"] = st["font"]
    fs = st["scale"]
    fig, axes = plt.subplots(1, 2, figsize=st["size"], dpi=st["dpi"])
    panels = ((axes[0], "val_acc", "Validation accuracy (%)", 100),
              (axes[1], "val_loss", "Validation loss", 1))
    for ax, col, ylabel, k in panels:
        for opt, (_, label) in RUNS.items():
            e, m, lo, hi = band(opt, col)
            c = st["colors"][opt]
            ax.fill_between(e, lo * k, hi * k, color=c, alpha=0.16, linewidth=0)
            ax.plot(e, m * k, color=c, lw=st["lw"], marker="o", ms=st["ms"], label=label)
        if col == "val_acc":
            ax.axhline(90, color=st["sub"], lw=1, ls="--")
            ax.text(0.3, 91, "90% target", ha="left", va="bottom", fontsize=8 * fs, color=st["sub"])
            ax.set_ylim(0, 100)
        ax.set_xticks(range(0, 11, 2))
        ax.set_xlim(0, 10.2)
        ax.set_xlabel("Epoch", fontsize=9 * fs, color=st["sub"])
        ax.set_ylabel(ylabel, fontsize=9 * fs, color=st["sub"])
        ax.tick_params(labelsize=8 * fs, colors=st["sub"])
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(st["axis"])
        ax.yaxis.grid(True, color=st["grid"], lw=0.8)
        ax.set_axisbelow(True)
        if st["transparent"]:
            ax.patch.set_alpha(0)
    axes[0].legend(frameon=False, fontsize=8.5 * fs, loc="lower right", labelcolor=st["ink"])
    fig.tight_layout()
    path = os.path.join(RESULTS, st["out"])
    if st["transparent"]:
        fig.patch.set_alpha(0)
        fig.savefig(path, transparent=True)
    else:
        fig.savefig(path, facecolor="white")
    plt.close(fig)
    print("saved", path)
