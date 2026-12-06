# Results summary — SGD vs RAdam on BloodMNIST

All runs: ResNet-8 from `init.pt`, batch size 64, BloodMNIST 28×28, official split.
Numbers below are **validation** results. The test set has not been used yet.

## 1. Learning-rate screen (3 epochs, seed 42)

| Optimizer | Learning rate | Val accuracy | Val AUC |
|---|---|---|---|
| SGD | 0.003 | 62.8% | 0.948 |
| SGD | **0.01 (chosen)** | **84.0%** | 0.973 |
| SGD | 0.03 | 72.8% | 0.974 |
| SGD | 0.1 | 76.5% | 0.979 |
| RAdam | 0.0003 | 85.3% | 0.979 |
| RAdam | **0.001 (chosen)** | **91.5%** | 0.992 |
| RAdam | 0.003 | 87.7% | 0.991 |

- Rule (set in advance): pick the highest **validation accuracy**; ties go to lower validation loss.
- SGD's first range (0.01–0.1) had its best at the edge, so 0.003 was added to confirm the peak.
- Accuracy and AUC disagree for SGD (AUC would pick 0.1). We keep 0.01 per the accuracy rule.
- **Sensitivity** over a 10× range centred on each best rate: SGD 0.003–0.03 spans **21.2 points**; RAdam 0.0003–0.003 spans **6.2 points**.
- Plot: `lr_sensitivity.png`

## 2. Final runs (10 epochs, seeds 42 / 43 / 44)

| | SGD (lr 0.01) | RAdam (lr 0.001), re-runs | RAdam, Sai's original runs |
|---|---|---|---|
| Final val accuracy per seed | 69.2 / 78.7 / 81.8 | 93.5 / 92.4 / 90.0 | 90.8 / 92.1 / 92.6 |
| **Mean ± std** | **76.6% ± 6.5** | **92.0% ± 1.8** | 91.8% ± 1.0 |
| First epoch reaching 90% | never (best single epoch 87.9%) | 3 / 10 / 10 | 3 / 6 / 7 |
| Largest swing between epochs | 30 points | 18 points | 17 points |

- The RAdam re-runs are the ones reported in the report and slides, because they are the models scored on the test set (`final_test_eval.py`). Sai's original checkpoints were saved to the git-ignored `checkpoints/` folder and never reached the repo; the re-runs use the same `init.pt`, seeds and learning rate. CPU training is not bit-for-bit reproducible, so individual runs differ by 0.3–2.7 points, but the means agree within 0.2 points.
- Files: `final_sgd_*.csv`, `final_radam_*_rerun.csv` (reported), `final_radam_lr0.001_seed4*.csv` (originals)
- Figure: `curves.png` (report), `training_curves_slide_transparent.png` (slides)

## 3. Cost

| | SGD | RAdam |
|---|---|---|
| Extra optimizer memory | 0 B | 623,412 B = 0.59 MiB (matches the calculation exactly) |
| Seconds per epoch (early runs, same Colab CPU) | 30.6 | 30.6 |

- Sai's RAdam final runs were on a Mac (~17 s/epoch) and Peter's SGD runs on Colab (~31 s/epoch), so compare time only on the same machine.
- File: `memory_check.csv`

## 4. Test set (last-epoch models, evaluated once)

| Model | Optimizer | Epochs | Test accuracy | Test AUC |
|---|---|---|---|---|
| ResNet-8 (ours) | SGD, 0.01 | 10 | 75.9% ± 6.9 | 0.969 ± 0.016 |
| ResNet-8 (ours) | RAdam, 0.001 | 10 | **91.0% ± 1.5** | **0.993 ± 0.002** |
| ResNet-18, 28×28 (Yang et al. 2023) | Adam, 0.001 | 100 | 95.8% | 0.998 |
| ResNet-50, 28×28 (Yang et al. 2023) | Adam, 0.001 | 100 | 95.6% | 0.997 |

- RAdam beats SGD by 15.1 points and is 4.8 points below ResNet-18, with about 140× fewer weights and 10× fewer epochs.
- Hardest classes (per-class test accuracy, SGD → RAdam): monocyte 16.1% → 72.8%, immature granulocytes 47.8% → 88.4%, basophil 55.2% → 82.2%, lymphocyte 68.3% → 79.0%. Platelets are near 100% for both.
- Files: `test_results.md`, `test_results.csv`, `test_summary.csv`, `test_per_class.csv`, `confusion_matrices.png`
