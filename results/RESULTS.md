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

| | SGD (lr 0.01) | RAdam (lr 0.001) |
|---|---|---|
| Final val accuracy per seed | 69.2 / 78.7 / 81.8 | 90.8 / 92.1 / 92.6 |
| **Mean ± std** | **76.6% ± 6.5** | **91.8% ± 1.0** |
| Best epoch, mean over seeds | 86.8% | 92.5% |
| First epoch reaching 90% | never (in 10 epochs) | 3 / 6 / 7 |

- SGD's validation accuracy swings by up to 30 points between epochs; RAdam's by up to 17.
- Files: `final_sgd_*.csv`, `final_radam_*.csv`

## 3. Cost

| | SGD | RAdam |
|---|---|---|
| Extra optimizer memory | 0 B | 623,412 B = 0.59 MiB (matches the calculation exactly) |
| Seconds per epoch (early runs, same Colab CPU) | 30.6 | 30.6 |

- Sai's RAdam final runs were on a Mac (~17 s/epoch) and Peter's SGD runs on Colab (~31 s/epoch), so compare time only on the same machine.
- File: `memory_check.csv`

## 4. Still to do

- [ ] Upload RAdam checkpoints to `checkpoints/` 
- [ ] Test-set evaluation, once per final model 
- [ ] Results figures 
- [ ] Results table vs MedMNIST baselines 
- [ ] Conclusions 
- [ ] README cleanup 
- [ ] Final slides and submission as "Group 7", Dec 7 
