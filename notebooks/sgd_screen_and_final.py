"""SGD LR screen and final SGD runs, as a script.

The original SGD runs were done in a Colab notebook that was never committed.
This script repeats the same calls with the settings recorded in the README and
in the committed CSVs, so the SGD results can be reproduced like the RAdam ones:

  screen: 3 epochs, seed 42, batch 64, from init.pt, lr 0.003 / 0.01 / 0.03 / 0.1
          -> screen_sgd_lr<lr>_seed42.csv, screen_sgd_summary.csv
  final:  10 epochs at the best screen LR, seeds 42 / 43 / 44
          -> final_sgd_lr<lr>_seed<S>.csv, checkpoints/final_sgd_seed<S>.pth

Selection rule (same as the RAdam screen): highest val acc after the screen,
ties -> lower val loss.

CPU training is not bit-for-bit reproducible, so a new run can differ from the
committed CSVs by a few points. Running it overwrites the committed files.

Run from the repo root:
    python notebooks/sgd_screen_and_final.py            # screen, then final
    python notebooks/sgd_screen_and_final.py screen     # screen only
    python notebooks/sgd_screen_and_final.py final      # final only (reads screen_sgd_summary.csv)
"""
import os
import sys

sys.path.insert(0, os.getcwd())

import pandas as pd

from src.train import run_experiment

SCREEN_LRS = [0.003, 0.01, 0.03, 0.1]
SCREEN_EPOCHS = 3
FINAL_EPOCHS = 10
SEEDS = [42, 43, 44]


def screen():
    for lr in SCREEN_LRS:
        run_experiment("sgd", lr=lr, epochs=SCREEN_EPOCHS, batch_size=64, seed=42,
                       out_csv=f"screen_sgd_lr{lr}_seed42.csv")
    last = [pd.read_csv(f"results/screen_sgd_lr{lr}_seed42.csv").iloc[-1] for lr in SCREEN_LRS]
    summary = pd.DataFrame(last)[["lr", "val_acc", "val_loss", "val_auc", "epoch_seconds"]]
    summary.to_csv("results/screen_sgd_summary.csv", index=False)
    print(summary.to_string(index=False))


def best_lr():
    s = pd.read_csv("results/screen_sgd_summary.csv")
    lr = s.sort_values(["val_acc", "val_loss"], ascending=[False, True]).iloc[0].lr
    return float(f"{lr:g}")


def final():
    lr = best_lr()
    print("best SGD LR from screen:", lr)
    finals = []
    for seed in SEEDS:
        df, _ = run_experiment("sgd", lr=lr, epochs=FINAL_EPOCHS, batch_size=64, seed=seed,
                               out_csv=f"final_sgd_lr{lr:g}_seed{seed}.csv",
                               save_model=f"checkpoints/final_sgd_seed{seed}.pth")
        finals.append(df)
    last = pd.concat(finals).query("epoch == @FINAL_EPOCHS")
    print("\nFinal epoch, per seed")
    print(last[["seed", "val_acc", "val_auc", "val_loss", "epoch_seconds"]].to_string(index=False))
    print(f"val_acc mean {last.val_acc.mean():.4f} +- {last.val_acc.std():.4f}")


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    if stage not in ("screen", "final", "all"):
        sys.exit("usage: python notebooks/sgd_screen_and_final.py [screen|final|all]")
    if stage in ("screen", "all"):
        screen()
    if stage in ("final", "all"):
        final()
