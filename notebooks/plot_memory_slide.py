"""Optimizer memory: calculated vs measured (Cost slide and report).

Calculated: from the model itself. RAdam stores two float32 values per weight
(m = exp_avg, v = exp_avg_sq), plus one float32 step counter per weight tensor.
Measured: results/memory_check.csv, written by sai_memory_check.py, which sums
every tensor in PyTorch's optimizer.state after a training step.

Draws stacked bars (m + v + step counters) for RAdam calculated and RAdam
measured, and SGD measured (0 B).

Writes:
    results/memory_slide_transparent.png   slides (transparent, deck colors)
    results/memory.png                     regular (white background)

Run in Colab after the template's clone and install cells:
    !python notebooks/plot_memory_slide.py
"""
import os
import re
import sys

sys.path.insert(0, os.getcwd())

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

from src.model import build_model
from src.utils import count_parameters

RESULTS = "results"
MIB = 1024 ** 2

# Calculated from the model ---------------------------------------------------
model = build_model()
n_weights = count_parameters(model)                                   # 77,912
n_tensors = sum(1 for p in model.parameters() if p.requires_grad)     # 29
calc = {"m": n_weights * 4, "v": n_weights * 4, "step": n_tensors * 4}

# Measured, from the memory check -----------------------------------------------
mc = pd.read_csv(os.path.join(RESULTS, "memory_check.csv"))
radam_row = mc[mc.optimizer.str.startswith("RAdam")].iloc[0]
sgd_row = mc[mc.optimizer.str.startswith("SGD (plain")].iloc[0]
parts = dict(re.findall(r"(\w+)=([\d,]+)", radam_row.breakdown))     # step=116 + exp_avg=... + exp_avg_sq=...
meas = {"m": int(parts["exp_avg"].replace(",", "")),
        "v": int(parts["exp_avg_sq"].replace(",", "")),
        "step": int(parts["step"].replace(",", ""))}
assert sum(meas.values()) == int(radam_row.measured_bytes)

print(f"weights {n_weights:,}, tensors {n_tensors}")
for k in calc:
    print(f"{k:5s} calculated {calc[k]:>9,} B   measured {meas[k]:>9,} B")
print(f"total calculated {sum(calc.values()):,} B, measured {sum(meas.values()):,} B, "
      f"SGD measured {int(sgd_row.measured_bytes)} B")

STYLES = {
    "slide": dict(font=["Liberation Serif", "DejaVu Serif", "serif"],
                  m="#B03A2E", v="#D98A80", sgd="#204F84",
                  ink="#1C2B3D", sub="#4F5E6E", grid="#D9D6C6",
                  out="memory_slide_transparent.png", transparent=True),
    "regular": dict(font=["DejaVu Sans"], m="#D62728", v="#F2A09E", sgd="#1F77B4",
                    ink="#222222", sub="#555555", grid="#E5E5E5",
                    out="memory.png", transparent=False),
}

rows = [("RAdam, calculated", calc), ("RAdam, measured", meas)]

for name, st in STYLES.items():
    rcParams["font.family"] = st["font"]
    fig, ax = plt.subplots(figsize=(13, 4.6), dpi=200)
    ys = [2, 1]
    for y, (label, d) in zip(ys, rows):
        m_kb, v_kb, s_kb = d["m"] / 1000, d["v"] / 1000, d["step"] / 1000
        ax.barh(y, m_kb, height=0.6, color=st["m"])
        ax.barh(y, v_kb, left=m_kb, height=0.6, color=st["v"])
        ax.barh(y, s_kb, left=m_kb + v_kb, height=0.6, color=st["ink"])
        ax.text(m_kb / 2, y, f"m: {d['m']:,} B", ha="center", va="center",
                fontsize=17, color="white", fontweight="bold")
        ax.text(m_kb + v_kb / 2, y, f"v: {d['v']:,} B", ha="center", va="center",
                fontsize=17, color=st["ink"], fontweight="bold")
        total = sum(d.values())
        ax.text(m_kb + v_kb + 8, y + 0.08, f"{total:,} B = {total / MIB:.2f} MiB",
                va="center", fontsize=18, color=st["ink"], fontweight="bold")
        ax.text(m_kb + v_kb + 8, y - 0.2, f"incl. {d['step']} B step counters",
                va="center", fontsize=13, color=st["sub"])
    # SGD row
    ax.barh(0, 0.0001, height=0.6, color=st["sgd"])
    ax.text(8, 0, f"0 B: plain SGD stores nothing between steps",
            va="center", fontsize=17, color=st["sgd"], fontweight="bold")

    ax.set_yticks([2, 1, 0])
    ax.set_yticklabels([r[0] for r in rows] + ["SGD, measured"], fontsize=17, color=st["ink"])
    ax.set_xlim(0, 860)
    ax.set_xlabel("Optimizer memory (kB)", fontsize=15, color=st["sub"])
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", labelsize=14, colors=st["sub"])
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(st["grid"])
    ax.xaxis.grid(True, color=st["grid"], lw=0.8)
    ax.set_axisbelow(True)
    ax.set_ylim(-0.6, 2.6)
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
