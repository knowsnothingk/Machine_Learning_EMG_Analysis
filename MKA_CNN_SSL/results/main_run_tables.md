22 DB7 subjects [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22], 17 classes (labels 13-29), 100 SSL epochs, filtered=True, per-subject normalisation=True, temperature=0.1

## heldout_rep

| supervised (90:10) | Acc | Prec | Recall | F1 |
|---|---|---|---|---|
| MKA 1D-CNN | 80.91 | 81.51 | 80.91 | 81.01 |
| DeepCNN | 83.88 | 84.25 | 83.88 | 83.90 |
| DNN | 82.22 | 82.56 | 82.22 | 82.27 |

| SSL (MKA encoder) | linear probe 10% labels | linear probe all labels | fine-tuned Acc | Prec | Recall | F1 |
|---|---|---|---|---|---|---|
| SimCLR | 58.83 | 63.09 | 82.51 | 82.75 | 82.51 | 82.53 |
| SimCLRv2 | 59.61 | 66.25 | 82.67 | 83.13 | 82.67 | 82.70 |
| BYOL | 43.31 | 57.63 | 83.10 | 83.54 | 83.10 | 83.11 |
| TNC | 55.31 | 63.29 | 82.88 | 83.09 | 82.88 | 82.90 |
