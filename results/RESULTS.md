# Results summary — SGD vs RAdam on BloodMNIST

All runs: ResNet-8 from `init.pt`, batch size 64, BloodMNIST 28×28, official split.
Sections 1–3 are **validation** results, used for every choice (learning rate, epochs).
Section 4 is the **test** set, evaluated once per final model after those choices were fixed.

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
- Plot: `lr_sensitivity.png` (report), `lr_sensitivity_slide_transparent.png` (slides)

## 2. Final runs (10 epochs, seeds 42 / 43 / 44)

| | SGD (lr 0.01) | RAdam (lr 0.001), re-runs | RAdam, Sai's original runs |
|---|---|---|---|
| Final val accuracy per seed | 69.2 / 78.7 / 81.8 | 93.5 / 92.4 / 90.0 | 90.8 / 92.1 / 92.6 |
| **Mean ± std** | **76.6% ± 6.5** | **92.0% ± 1.8** | 91.8% ± 1.0 |
| First epoch reaching 90% | never (best single epoch 87.9%) | 3 / 10 / 10* | 3 / 6 / 7 |
| Largest swing between epochs | 30 points | 18 points | 17 points |

- \*Seed 44's re-run reaches 90.01% (1,541 / 1,712) only at epoch 10, so "every RAdam run reached 90%" holds by one image.
- The RAdam re-runs are the ones reported in the report and slides, because they are the models scored on the test set (`final_test_eval.py`). Sai's original checkpoints were saved locally and never pushed; the re-runs use the same `init.pt`, seeds and learning rate, and their checkpoints are committed in `checkpoints/`. CPU training is not bit-for-bit reproducible, so individual runs differ by 0.3–2.7 points, but the means agree within 0.2 points.
- Files: `final_sgd_*.csv`, `final_radam_*_rerun.csv` (reported), `final_radam_lr0.001_seed4*.csv` (originals)
- Figure: `curves.png` (report), `training_curves_slide_transparent.png` (slides)

## 3. Cost

| | SGD | RAdam |
|---|---|---|
| Extra optimizer memory | 0 B | 623,412 B = 0.59 MiB (matches the calculation exactly) |
| Seconds per epoch (early runs, same Colab CPU) | 29.7 | 30.6 |

- Sai's RAdam final runs were on a Mac (~17 s/epoch) and Peter's SGD runs on Colab (~31 s/epoch), so compare time only on the same machine.
- File: `memory_check.csv`; figure: `memory.png` (report), `memory_slide_transparent.png` (slides)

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
- Figure: `per_class_accuracy.png` (report), `per_class_accuracy_slide_transparent.png` (slides)

## 5. Limitations

- **The SGD learning rate rests on one noisy screen.** The screen used one seed and 3 epochs, and SGD's validation accuracy swings by up to 30 points between epochs in the final runs. AUC would have picked 0.1 instead of 0.01. A different seed or a longer screen could pick a different rate.
- **Last-epoch scoring penalises the optimizer that oscillates more.** Seed 42's SGD run fell from 85.7% to 69.2% validation accuracy over its last two epochs. Scoring the best-validation epoch would narrow the gap; we report the last epoch because that rule was fixed in advance.
- **Plain SGD is the weakest SGD baseline.** It has no momentum, no weight decay and no LR schedule. SGD with momentum 0.9 would cost 311,648 B (half of RAdam's state, see `memory_check.csv`) and is the more common baseline; it was not tested.
- **Three seeds give rough error bars.** The ± values are sample standard deviations over 3 runs.
- **"Every RAdam run reached 90%" holds by one image** (seed 44's re-run, 90.01% at epoch 10).
- **Timing is only comparable on one machine.** The RAdam originals ran on a Mac and the SGD runs on Colab.
- **CPU training is not bit-for-bit reproducible.** Re-running with the same seed changed individual RAdam results by 0.3–2.7 points.
