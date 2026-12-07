"""[S4] Evaluate on the test set once (all six final models).

What it does
  1. Makes sure all six final checkpoints exist in checkpoints/.
     All six are now in the repo. (Sai's original RAdam models were never pushed;
     the committed RAdam checkpoints are the re-runs this script made.) Any
     checkpoint that is missing is recreated by re-running that final run (same
     init.pt, same seed, same LR, 10 epochs). The rerun's per-epoch log is saved as
     final_radam_lr0.001_seed<S>_rerun.csv and compared with Sai's original CSV,
     so we can show the recreated model matches the original run.
  2. Evaluates each of the six models ONCE on the test set.
  3. Writes, in results/:
       test_results.csv        one row per model (optimizer, seed, acc, auc, loss)
       test_summary.csv        mean and std over the three seeds, per optimizer
       test_per_class.csv      per-class test accuracy, mean over seeds
       confusion_matrices.png  summed over the three seeds, SGD and RAdam side by side
       test_results.md         the same numbers as Markdown, ready for slides/report

Run in Colab after the template's clone + pip cells:
    !python notebooks/final_test_eval.py
Takes about 15-20 minutes on CPU if the RAdam runs have to be recreated.
"""
import os
import sys

sys.path.insert(0, os.getcwd())

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data import CLASS_NAMES
from src.model import build_model
from src.train import run_experiment, test_model

SEEDS = [42, 43, 44]
RUNS = {"sgd": 0.01, "radam": 0.001}   # chosen on validation data (see RESULTS.md)
EPOCHS = 10
os.makedirs("checkpoints", exist_ok=True)
os.makedirs("results", exist_ok=True)


def ckpt(opt, seed):
    return f"checkpoints/final_{opt}_seed{seed}.pth"


# 1. Recreate any missing checkpoint -----------------------------------------
for opt, lr in RUNS.items():
    for seed in SEEDS:
        if os.path.exists(ckpt(opt, seed)):
            print(f"found {ckpt(opt, seed)}")
            continue
        print(f"\n{ckpt(opt, seed)} missing: re-running final {opt} lr={lr} seed={seed}")
        rerun_csv = f"final_{opt}_lr{lr:g}_seed{seed}_rerun.csv"
        df, _ = run_experiment(opt, lr=lr, epochs=EPOCHS, batch_size=64, seed=seed,
                               out_csv=rerun_csv, save_model=ckpt(opt, seed))
        orig = f"results/final_{opt}_lr{lr:g}_seed{seed}.csv"
        if os.path.exists(orig):
            o = pd.read_csv(orig)
            a, b = o.val_acc.iloc[-1], df.val_acc.iloc[-1]
            print(f"  epoch-{EPOCHS} val acc: original {a:.4f}  rerun {b:.4f}  "
                  f"(difference {abs(a - b) * 100:.2f} points)")

# 2. Test each model once ------------------------------------------------------
rows, per_class, cms = [], [], {opt: 0 for opt in RUNS}
for opt in RUNS:
    for seed in SEEDS:
        model = build_model()
        model.load_state_dict(torch.load(ckpt(opt, seed), map_location="cpu"))
        model.eval()
        r = test_model(model)
        rows.append(dict(optimizer=opt, lr=RUNS[opt], seed=seed,
                         test_acc=r["acc"], test_auc=r["auc"], test_loss=r["loss"]))
        per_class.append(dict(optimizer=opt, seed=seed, **r["per_class_acc"]))
        cms[opt] = cms[opt] + r["confusion_matrix"]
        print(f"{opt:5s} seed {seed}: test acc {r['acc']:.4f}  AUC {r['auc']:.4f}")

res = pd.DataFrame(rows)
res.to_csv("results/test_results.csv", index=False)

summ = res.groupby("optimizer")[["test_acc", "test_auc", "test_loss"]].agg(["mean", "std"])
summ.columns = [f"{a}_{b}" for a, b in summ.columns]
summ = summ.loc[list(RUNS)]
summ.to_csv("results/test_summary.csv")

pc = pd.DataFrame(per_class).groupby("optimizer")[CLASS_NAMES].mean().loc[list(RUNS)].T
pc.to_csv("results/test_per_class.csv")

# 3. Confusion matrices ----------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), dpi=160)
for ax, opt in zip(axes, RUNS):
    cm = cms[opt]
    norm = cm / cm.sum(axis=1, keepdims=True)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(CLASS_NAMES)):
        for j in range(len(CLASS_NAMES)):
            ax.text(j, i, f"{norm[i, j] * 100:.0f}", ha="center", va="center", fontsize=8,
                    color="white" if norm[i, j] > 0.6 else "black")
    ax.set_xticks(range(8), CLASS_NAMES, rotation=40, ha="right", fontsize=8)
    ax.set_yticks(range(8), CLASS_NAMES, fontsize=8)
    ax.set_xlabel("Predicted class")
    ax.set_title(f"{'SGD' if opt == 'sgd' else 'RAdam'} (lr {RUNS[opt]:g}), % of true class, 3 seeds")
axes[0].set_ylabel("True class")
fig.tight_layout()
fig.savefig("results/confusion_matrices.png")

# 4. Markdown summary -------------------------------------------------------------
pm = lambda m, s, k=100, d=1: f"{m * k:.{d}f} ± {s * k:.{d}f}"
lines = ["# Test-set results (last-epoch models, seeds 42-44)", "",
         "| Model | Optimizer | Epochs | Test accuracy (%) | Test AUC |",
         "|---|---|---|---|---|"]
for opt in RUNS:
    s = summ.loc[opt]
    lines.append(f"| ResNet-8 (ours) | {'SGD' if opt == 'sgd' else 'RAdam'}, {RUNS[opt]:g} | {EPOCHS} | "
                 f"{pm(s.test_acc_mean, s.test_acc_std)} | {pm(s.test_auc_mean, s.test_auc_std, 1, 3)} |")
lines += ["| ResNet-18, 28x28 (Yang et al. 2023) | Adam, 0.001 | 100 | 95.8 | 0.998 |",
          "| ResNet-50, 28x28 (Yang et al. 2023) | Adam, 0.001 | 100 | 95.6 | 0.997 |", "",
          "## Per-class test accuracy (%), mean over 3 seeds", "",
          "| Class | SGD | RAdam |", "|---|---|---|"]
for c in CLASS_NAMES:
    lines.append(f"| {c} | {pc.loc[c, 'sgd'] * 100:.1f} | {pc.loc[c, 'radam'] * 100:.1f} |")
lines += ["", "## Per model", "", "```", res.round(4).to_string(index=False), "```"]
open("results/test_results.md", "w").write("\n".join(lines) + "\n")

print("\n" + "\n".join(lines[:9]))
print("\nSaved: results/test_results.csv, test_summary.csv, test_per_class.csv, "
      "confusion_matrices.png, test_results.md")
