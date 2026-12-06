# Test-set results (last-epoch models, seeds 42-44)

| Model | Optimizer | Epochs | Test accuracy (%) | Test AUC |
|---|---|---|---|---|
| ResNet-8 (ours) | SGD, 0.01 | 10 | 75.9 ± 6.9 | 0.969 ± 0.016 |
| ResNet-8 (ours) | RAdam, 0.001 | 10 | 91.0 ± 1.5 | 0.993 ± 0.002 |
| ResNet-18, 28x28 (Yang et al. 2023) | Adam, 0.001 | 100 | 95.8 | 0.998 |
| ResNet-50, 28x28 (Yang et al. 2023) | Adam, 0.001 | 100 | 95.6 | 0.997 |

## Per-class test accuracy (%), mean over 3 seeds

| Class | SGD | RAdam |
|---|---|---|
| basophil | 55.2 | 82.2 |
| eosinophil | 94.9 | 97.7 |
| erythroblast | 90.2 | 91.0 |
| immature granulocytes | 47.8 | 88.4 |
| lymphocyte | 68.3 | 79.0 |
| monocyte | 16.1 | 72.8 |
| neutrophil | 94.6 | 96.2 |
| platelet | 99.9 | 99.7 |

## Per model

```
optimizer    lr  seed  test_acc  test_auc  test_loss
      sgd 0.010    42    0.6817    0.9511     1.0835
      sgd 0.010    43    0.7808    0.9764     0.6420
      sgd 0.010    44    0.8132    0.9809     0.5609
    radam 0.001    42    0.9258    0.9940     0.2231
    radam 0.001    43    0.9073    0.9939     0.2500
    radam 0.001    44    0.8971    0.9909     0.3235
```
