# results

CSV logs and PNG plots go here and are committed.

Run logs: `<stage>_<optimizer>_lr<rate>_seed<seed>[_rerun].csv`
e.g. `screen_sgd_lr0.03_seed42.csv`, `final_radam_lr0.001_seed42_rerun.csv`
Stages: `smoke`, `early`, `screen`, `final`. `_rerun` marks the RAdam final runs
recreated by `final_test_eval.py` (these are the ones scored on the test set).

Other files:

| File | Made by |
|---|---|
| `screen_*_summary.csv` | LR screens (`sgd_screen_and_final.py`, `sai_radam_screen.py`) |
| `test_results.*`, `test_summary.csv`, `test_per_class.csv`, `confusion_matrices.png` | `notebooks/final_test_eval.py` |
| `memory_check.csv` | `notebooks/sai_memory_check.py` |
| `curves.png`, `training_curves_slide_transparent.png` | `notebooks/plot_training_curves.py` |
| `sample_grid.png`, `class_counts.png` | `src/data.py` |
| `early_curves.png` | `src/plots.py` (`plot_curves`) |
| `lr_sensitivity.png` | original SGD screen notebook (not committed) |
| `lr_sensitivity_slide_transparent.png` | `notebooks/plot_lr_sensitivity_slide.py` |
| `per_class_accuracy*.png` | `notebooks/plot_per_class.py` |
| `memory.png`, `memory_slide_transparent.png` | `notebooks/plot_memory_slide.py` |

`RESULTS.md` summarises all of it.
