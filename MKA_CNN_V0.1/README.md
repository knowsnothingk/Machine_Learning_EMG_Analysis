<!-- nav -->
[🏠 Home](../README.md) › **MKA_CNN_V0.1**

---

# MKA_CNN_V0.1: gesture recognition experiments on NinaPro DB7

> 🧪 The record of the original experiments.

```mermaid
flowchart LR
    A["01 🔍 Explore"] --> B["02 🎯 Supervised"] --> C["03 🧠 SSL benchmark"] --> D["04 🔧 BYOL ablation"] --> E["05 🔒 Leak-free"] --> F["06 🤝 Ensemble"]
```

All original notebooks, grouped by what they are used for. File names are unchanged; only folders were reorganised.

To **rerun the paper's experiments**, use the Colab setup in [`../MKA_CNN_SSL/`](../MKA_CNN_SSL/README.md). The notebooks here are the record of the original runs (mostly on Kaggle).

## Folders

| Folder | Use | In the paper |
|---|---|---|
| [`01_data_exploration/`](01_data_exploration/) | Looking at the raw signals and class balance | no |
| [`02_supervised_baselines/`](02_supervised_baselines/) | Supervised models across nine train/test splits | Tables I–IV |
| [`03_ssl_benchmark/`](03_ssl_benchmark/) | SimCLR, SimCLRv2, BYOL, TNC with different encoders | Tables V–VII |
| [`04_ssl_byol_ablation/`](04_ssl_byol_ablation/) | BYOL: split ratio × pre-training epochs | no |
| [`05_leakage_free_17class/`](05_leakage_free_17class/) | Model comparison with whole repetitions held out | no |
| [`06_ensemble_40class/`](06_ensemble_40class/) | 40-class ensemble model with baselines and ablations | no |
| [`99_archive/`](99_archive/) | Duplicates, broken files, empty placeholders | no |

```
01_data_exploration/
02_supervised_baselines/
├── mka_cnn/                  proposed MKA 1D-CNN, 9 splits
├── deepcnn/                  deep residual CNN, 9 splits
├── dnn/                      feature-based DNN, 9 splits
├── dnn_emg_only/             DNN without accelerometer (10:90)
├── tinymyo/                  transformer, 90:10 (run in 3 parts)
├── flops/                    FLOPs counting (see caution below)
└── report.md                 result tables
03_ssl_benchmark/
├── mka_cnn_encoder/          4 methods, proposed encoder
├── resnet1d_encoder/         4 methods, ResNet1D
├── dnn_encoder/              4 methods, DNN
├── patchtst_encoder/         PatchTST (not in the paper)
└── report.md                 result tables
04_ssl_byol_ablation/
├── epochs_250/  epochs_200/  epochs_150/
└── report.md
05_leakage_free_17class/
├── per_subject_models/       one model per subject
└── pooled_models/            one model for all subjects
06_ensemble_40class/
├── new-model.ipynb
├── baselines/
└── component_analysis/
```

## Two kinds of split: do not compare across them

| Split | Used in | Meaning |
|---|---|---|
| Random windows | 02, 03, 04 | Overlapping windows are split at random, so train and test share signal. Accuracy is optimistic. |
| Held-out repetitions | 05, 06 | Whole movement repetitions are kept for testing. No shared signal. |

## Main results

### 02 and 03: random-window split, 17 classes (labels 13–29), 90:10

| Supervised | Accuracy |
|---|---|
| MKA 1D-CNN | 98.72 % |
| DeepCNN | 98.03 % |
| TinyMyo | 97.81 % |
| DNN | 92.83 % |

| SSL, fine-tuned | MKA | ResNet1D | DNN |
|---|---|---|---|
| SimCLR | 98.12 | 98.33 | 86.69 |
| SimCLRv2 | 98.36 | 98.21 | 86.57 |
| BYOL | 98.92 | 98.68 | 85.53 |
| TNC | 98.68 | 98.40 | 90.69 |

### 05: held-out repetitions (4 train, 1 validation, 1 test)

| Notebook (per-subject models) | Mean accuracy | Labels |
|---|---|---|
| `cnn-within-sub` | 91.27 % | 13–29 |
| `mka-within-sub-fixed` | 90.12 % | 13–29 |
| `cnn-transformer-within-sub` | 89.61 % | 13–29 |
| `patchtst-within-sub` | 87.90 % | 13–29 |
| `lstm-within-sub` | 87.18 % | 13–29 |
| `mobilevit-within-sub` (a Transformer) | 87.04 % | **1–17** |
| `bi-lstm-within-sub` | 84.98 % | **1–17** |
| `gnn-within-sub` | 81.00 % | **1–17** |
| `dnn-within-subject` | 80.50 % | **1–17** |

| Notebook (pooled model) | Test accuracy | Labels |
|---|---|---|
| `gnn-sub-independent` | 86.25 % | 13–29 |
| `dnn-sub-independent` | 70.32 % | 13–29 |
| `mka-sub-independent-fixed` | 21.53 % | 13–29 |
| `cnn-sub-independent` | 21.26 % | 13–29 |

- Rows with different **labels** are different tasks and cannot be ranked against each other.
- "Sub-independent" here is **not** leave-one-subject-out: every subject also appears in training.
- The two pooled CNNs score about 21 % where the GNN reaches 86 % on the same split. Check them for a bug before using these numbers.

### 06: 40 classes, subjects 1–20, per-subject models

The ensemble reports 98.19 % per window and 98.88 % with its causal filter. The notebook itself notes that its test repetitions had already been seen by an earlier version, so this is not an untouched test. Baselines and ablations are in the READMEs of the two sub-folders.

## Things to know

- **Class set.** Labels 13–29 are five Exercise B movements and twelve Exercise C grasps, not "Exercise B" only.
- **`flops/GFLOPs.ipynb`** measures small networks named DeepCNN and TinyMyo that are not the ones trained in `deepcnn/` and `tinymyo/`.
- **`dnn/readme.md`** says 84 features. The runs used 336 (7 features × 48 channels).
- **`cnn-within-sub.ipynb`** has a title cell describing a pooled model, but it trains one model per subject.
- **`epochs_250/BYOL_(90_10).ipynb`** is the same file as the BYOL notebook in `03_ssl_benchmark/mka_cnn_encoder/`, kept so the ablation grid is complete.
- The paper-versus-code differences are listed in [`../MKA_CNN_SSL/README.md`](../MKA_CNN_SSL/README.md).

## Archive

| Folder | Contents |
|---|---|
| `99_archive/broken/` | `lstm-sub-independent` and `bi-lstm-sub-independent` are cut off at 50 MB and cannot be opened. Re-export them from Kaggle. |
| `99_archive/duplicates/` | Byte-identical copies of files kept elsewhere |
| `99_archive/empty_placeholders/` | Empty README files from the old layout |
| `99_archive/moved_files.tsv` | Old path → new path for every file |

## Data

NinaPro DB7 is not included. Get it from <https://ninapro.hevs.ch> and follow its terms and citation requirements.

---

<div align="center">

👨‍💻 **Team:** Shimul Kumar · Farzana Yeasmin Keya · Shormin Fiza · Anika Nawar<br>
🎓 **Supervisor:** Dr. Md. Tauhid Bin Iqbal, Assistant Professor, CSE, East West University<br>
📬 [Profiles and email addresses](../README.md#team) · [⬆️ Back to home](../README.md)

</div>
