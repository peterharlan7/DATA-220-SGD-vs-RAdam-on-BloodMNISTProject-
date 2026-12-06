# DATA 220 – SGD vs RAdam on BloodMNIST (Group 7)

How do plain SGD and RAdam differ in accuracy, convergence speed, learning-rate
sensitivity and memory when training the same ResNet-8 on BloodMNIST?

Team: Ashritha, Jason, Peter, Sai

## Repo layout

```
src/          shared code, imported by every notebook
  utils.py    seeds, device, optimizer-state memory      
  data.py     BloodMNIST loading + DataLoaders           
  model.py    ResNet-8                                   
  train.py    training / evaluation loop + CSV logging   
notebooks/    one notebook per experiment or person
results/      CSV logs and PNG plots (committed)
init.pt       shared starting weights (committed, never regenerate)
```

## Run it in Colab

1. Open `notebooks/00_colab_template.ipynb` in Colab
   (File → Open notebook → GitHub tab → paste this repo's URL).
2. File → Save a copy in Drive, then rename it for your experiment.
3. Run all cells. The first cell clones this repo so `from src import ...` works.

## Team rules

1. Edit only the files your Trello card owns. Need a change in someone else's file? Ask them.
2. Pull (re-run the clone cell) before you start; commit when you finish.
3. Clear notebook outputs before committing (Edit → Clear all outputs).
4. Never change `init.pt`. Both optimizers start from these exact weights.
5. Results go in `results/` as CSV or PNG and do get committed.

## Fixed experiment settings

| Setting | Value |
|---|---|
| Dataset | BloodMNIST 28×28, official split 11,959 / 1,712 / 3,421 |
| Model | ResNet-8 (16 → 32 → 64 channels) |
| Starting weights | `init.pt` |
| Batch size | 64 |
| Seed(s) | 42 (screen); 42, 43, 44 (final runs) |
| LR screen | 3 epochs; SGD 0.003 / 0.01 / 0.03 / 0.1, RAdam 0.0003 / 0.001 / 0.003 |
| Final training | 10 epochs at best validation LR: SGD 0.01, RAdam 0.001 |
| Hardware | Colab CPU |

## Results

Test set, last-epoch models, mean ± std over seeds 42–44
(full tables: [`results/test_results.md`](results/test_results.md); summary of all experiments: [`results/RESULTS.md`](results/RESULTS.md)).

| Model | Optimizer | Epochs | Test accuracy (%) | Test AUC |
|---|---|---|---|---|
| ResNet-8 (ours, 77,912 weights) | SGD, lr 0.01 | 10 | 75.9 ± 6.9 | 0.969 ± 0.016 |
| ResNet-8 (ours, 77,912 weights) | RAdam, lr 0.001 | 10 | **91.0 ± 1.5** | **0.993 ± 0.002** |
| ResNet-18, 28×28 (Yang et al. 2023) | Adam, lr 0.001 | 100 | 95.8 | 0.998 |
| ResNet-50, 28×28 (Yang et al. 2023) | Adam, lr 0.001 | 100 | 95.6 | 0.997 |

- **Learning-rate sensitivity** (3-epoch screen, 10× range around the best rate): SGD's validation accuracy varied by 21.2 points, RAdam's by 6.2.
- **Convergence** (final runs, validation): every RAdam run reached 90% (epochs 3, 10, 10); no SGD run did.
- **Cost:** RAdam stores 623,412 bytes (0.59 MiB) of optimizer state, SGD none; time per epoch was the same (about 30 s on Colab CPU).

Note: the RAdam final models were not saved from the original runs (`final_radam_lr0.001_seed4*.csv`),
(checkpoints/ is git-ignored, so `sai_radam_final.py`'s saved models never reached the repo), so `final_test_eval.py` re-ran them with the same `init.pt`, seeds and learning rate
(`*_rerun.csv`). The test scores and training curves use the re-runs. The originals ended
at 91.8% mean validation accuracy, the re-runs at 92.0%.

## Reproduce

In Colab, run the template's clone and install cells, then:

| Step | Command | Output in `results/` |
|---|---|---|
| Data figures | `from src.data import save_sample_grid, save_class_counts` | `sample_grid.png`, `class_counts.png` |
| LR screens | `run_experiment(...)` calls in `notebooks/` (SGD) and `notebooks/sai_radam_screen.py` | `screen_*.csv`, `lr_sensitivity.png` |
| Final SGD runs | `run_experiment("sgd", lr=0.01, epochs=10, seed=s, save_model=...)` for s in 42, 43, 44 | `final_sgd_*.csv` |
| Final RAdam runs (originals) | `notebooks/sai_radam_final.py` | `final_radam_*.csv` |
| Test evaluation (re-runs any RAdam model not saved locally) | `!python notebooks/final_test_eval.py` (about 20 min) | `test_*`, `confusion_matrices.png`, `*_rerun.csv` |
| Training curves | `!python notebooks/plot_training_curves.py` | `curves.png`, `training_curves_slide_transparent.png` |
| Memory check | `notebooks/sai_memory_check.py` | `memory_check.csv` |

## Dataset

BloodMNIST downloads automatically through the `medmnist` package.
Source: https://github.com/MedMNIST/MedMNIST
(Yang et al., *MedMNIST v2*, Scientific Data, 2023)

BloodMNIST downloads automatically through the `medmnist` package.
Source: https://github.com/MedMNIST/MedMNIST
(Yang et al., *MedMNIST v2*, Scientific Data, 2023)
