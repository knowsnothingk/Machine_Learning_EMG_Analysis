<!-- nav -->
[🏠 Home](../../../README.md) › [MKA_CNN_V0.1](../../README.md) › [06_ensemble_40class](../README.md) › **baselines**

---

## Baseline results (mean subject accuracy)

> 📊 Eight single models to compare the ensemble against: `bi-lstm.ipynb`, `cnn-bilstm.ipynb`, `cnn-transformer.ipynb`, `cnn1d.ipynb`, `dnn.ipynb`, `gnn.ipynb`, `lstm-40-sub.ipynb`, `transformer.ipynb`.

Intact cohort: 20 subjects, subject-specific models, 40 active classes, no rest class, test repetitions held out. All values are percentages, and the best value in each column is in **bold**. The numbers in brackets are the 95% subject-level bootstrap confidence intervals.

| # | Model | Window | Whole repetition | Raw window |
|---|-------|--------|------------------|------------|
| 1 | DNN | **98.33** [97.84, 98.78] | 99.50 [99.12, 99.81] | 97.79 [97.13, 98.38] |
| 2 | 1D-CNN | 98.16 [97.62, 98.60] | **99.56** [99.19, 99.81] | **97.91** [97.35, 98.39] |
| 3 | LSTM | 97.81 [97.29, 98.26] | 99.44 [98.94, 99.81] | 97.50 [96.84, 98.06] |
| 4 | BiLSTM | 98.11 [97.61, 98.56] | 99.38 [98.94, 99.75] | 97.72 [97.11, 98.27] |
| 5 | GNN | 97.51 [96.93, 98.04] | 99.38 [98.94, 99.75] | 97.08 [96.34, 97.75] |
| 6 | Transformer | 97.97 [97.48, 98.42] | 99.50 [99.13, 99.81] | 97.60 [96.95, 98.17] |
| 7 | CNN-BiLSTM | 97.94 [97.41, 98.43] | 99.44 [99.06, 99.81] | 97.43 [96.79, 98.02] |
| 8 | CNN-Transformer | 98.03 [97.48, 98.49] | **99.56** [99.12, 99.88] | 97.67 [97.07, 98.20] |



### Window

| # | Model | Mean acc | Balanced acc | Macro-F1 | Pooled acc |
|---|-------|----------|--------------|----------|------------|
| 1 | DNN | **98.33** | **98.25** | **98.18** | **98.30** |
| 2 | 1D-CNN | 98.16 | 98.08 | 98.02 | 98.14 |
| 3 | LSTM | 97.81 | 97.69 | 97.61 | 97.79 |
| 4 | BiLSTM | 98.11 | 98.02 | 97.95 | 98.07 |
| 5 | GNN | 97.51 | 97.41 | 97.29 | 97.45 |
| 6 | Transformer | 97.97 | 97.85 | 97.80 | 97.95 |
| 7 | CNN-BiLSTM | 97.94 | 97.90 | 97.83 | 97.90 |
| 8 | CNN-Transformer | 98.03 | 97.93 | 97.87 | 97.99 |

### Whole repetition

| # | Model | Mean acc | Balanced acc | Macro-F1 | Pooled acc |
|---|-------|----------|--------------|----------|------------|
| 1 | DNN | 99.50 | 99.50 | 99.47 | 99.50 |
| 2 | 1D-CNN | **99.56** | **99.56** | 99.53 | **99.56** |
| 3 | LSTM | 99.44 | 99.44 | 99.41 | 99.44 |
| 4 | BiLSTM | 99.38 | 99.38 | 99.34 | 99.38 |
| 5 | GNN | 99.38 | 99.38 | 99.34 | 99.38 |
| 6 | Transformer | 99.50 | 99.50 | 99.48 | 99.50 |
| 7 | CNN-BiLSTM | 99.44 | 99.44 | 99.41 | 99.44 |
| 8 | CNN-Transformer | **99.56** | **99.56** | **99.54** | **99.56** |

### Raw window

| # | Model | Mean acc | Balanced acc | Macro-F1 | Pooled acc |
|---|-------|----------|--------------|----------|------------|
| 1 | DNN | 97.79 | 97.79 | 97.74 | 97.71 |
| 2 | 1D-CNN | **97.91** | **97.88** | **97.83** | **97.83** |
| 3 | LSTM | 97.50 | 97.49 | 97.41 | 97.41 |
| 4 | BiLSTM | 97.72 | 97.75 | 97.68 | 97.63 |
| 5 | GNN | 97.08 | 97.08 | 96.98 | 96.99 |
| 6 | Transformer | 97.60 | 97.56 | 97.51 | 97.51 |
| 7 | CNN-BiLSTM | 97.43 | 97.51 | 97.43 | 97.32 |
| 8 | CNN-Transformer | 97.67 | 97.67 | 97.60 | 97.59 |

---

<div align="center">

👨‍💻 **Team:** Shimul Kumar · Farzana Yeasmin Keya · Shormin Fiza · Anika Nawar<br>
🎓 **Supervisor:** Dr. Md. Tauhid Bin Iqbal, Assistant Professor, CSE, East West University<br>
📬 [Profiles and email addresses](../../../README.md#team) · [⬆️ Back to home](../../../README.md)

</div>
