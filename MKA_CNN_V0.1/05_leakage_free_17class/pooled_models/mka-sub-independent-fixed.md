# Study Notes: `mka-sub-independent-fixed.ipynb` — Multi-Kernel Attention 1D CNN (Global Cross-Subject Training with 4/1/1 Repetition Split)

| Field | Details |
| :--- | :--- |
| **Notebook** | [`mka-sub-independent-fixed.ipynb`](./mka-sub-independent-fixed.ipynb) |
| **Folder** | `New_Codes/Sub_Independent` |
| **Dataset / Task** | NinaPro DB7 — Subjects `S01`–`S22` (`S01`–`S20` intact, `S21`–`S22` amputee), Gestures `13`–`29` (17 classes from Exercises E1 & E2), 48 channels (12 EMG + 36 ACC) |
| **Model / Architecture** | `MultiKernelAttention1DCNN` — 3 parallel multi-kernel conv stages (`kernels=(3, 5, 7)` → `64 → 128 → 256` channels) + Squeeze-and-Excitation `ChannelAttentionBlock` after each stage + `TemporalAttentionPool` + MLP classifier head |
| **Evaluation Protocol** | **Global cross-subject training after within-subject 4/1/1 repetition split** (NO LOSO; one shared model trained on pooled train reps from all 22 subjects and tested on pooled held-out test reps from the same 22 subjects) |
| **Total Cells** | **24 cells** (12 Markdown cells, 12 Code cells; `Cell 0` through `Cell 23`) |
| **Execution Environment** | Kaggle Notebook (`DEVICE = cuda`, Python `3.12.13`, Papermill `2.7.0`; total wall time `2347.66 s` / ~39.1 min; note metadata snapshot lists `accelerator: nvidiaTeslaT4` with `isGpuEnabled: false` even though runtime output confirms `Device : cuda`) |

---

## 1. Purpose of the Notebook

This notebook implements and evaluates the **fixed Multi-Kernel Attention 1D CNN (`MultiKernelAttention1DCNN`, or MKA-CNN)** under the **global cross-subject pooling protocol** on **NinaPro DB7** (`S01`–`S22`, gestures `13`–`29`, 12 EMG + 36 ACC channels).

Within `New_Codes/Sub_Independent/` and `CSE475_ML`, this notebook serves two purposes:
1. **Architecture fix (`-fixed`)**: Upgrades the MKA-CNN from sequential single-kernel stages (`7 → 5 → 3` across depth) and plain global average pooling to **true parallel multi-scale branches (`kernels=(3, 5, 7)` at every depth)**, explicit **Squeeze-and-Excitation channel attention (`ChannelAttentionBlock`)**, and **learned temporal attention pooling (`TemporalAttentionPool`)** that down-weights uninformative resting/transition time steps inside a 400 ms window.
2. **Cross-subject benchmark**: Tests whether multi-scale temporal feature extraction plus dual attention (channel + time) improves generalization when one shared model is trained across all 22 pooled subjects after a within-subject `4/1/1` repetition split.

Key outcomes:
- Built leak-free, repetition-local `.npz` caches for all 22 subjects (`102` repetitions each, `48` total channels) and streamed `400 ms` windows (`100 ms` stride) on demand.
- Evaluated on **12,431** held-out test windows, the single global `MultiKernelAttention1DCNN` achieved **21.53% test accuracy** (`0.2153`), **21.50% balanced accuracy** (`0.2150`), and **20.02% weighted F1** (`0.2002`)—slightly edging out the ResNet-style [`cnn-sub-independent.ipynb`](./cnn-sub-independent.ipynb) (`0.2126` accuracy, `0.2089` balanced accuracy) and training faster (`1108.9 s` vs `1575.0 s` selection time), while still reflecting strong inter-subject domain shift across raw EMG+ACC signals.

---

## 2. Required Resources & Prerequisites (To Understand Every Cell & Output)

### Python Libraries & Frameworks
- **Standard library**: `os`, `gc`, `time`, `json`, `warnings`, `random`, `re`, `pathlib.Path`, `math.gcd`.
- **Numerical & Signal Processing**: `numpy`, `pandas`, `scipy.io` (`loadmat`), `scipy.signal` (`butter`, `sosfiltfilt`, `iirnotch`, `filtfilt`, `resample_poly`).
- **Deep Learning ([PyTorch](https://pytorch.org/docs/stable/))**: `torch`, `torch.nn` (`Conv1d`, `BatchNorm1d`, `MaxPool1d`, `AdaptiveAvgPool1d`, `Dropout1d`, `ModuleList`, `Sigmoid`, `Linear`, `CrossEntropyLoss`), `torch.utils.data` (`IterableDataset`, `DataLoader`), `torch.optim.Adam`, `torch.optim.lr_scheduler.CosineAnnealingLR`.
- **Evaluation ([scikit-learn](https://scikit-learn.org/stable/modules/model_evaluation.html))**: `accuracy_score`, `balanced_accuracy_score`, `precision_score`, `recall_score`, `f1_score`, `roc_auc_score`, `confusion_matrix`.

### Dataset & Domain Concepts
- **NinaPro DB7**: `22` subjects (`S01`–`S20` intact, `S21`–`S22` amputee), `17` gestures (`13`–`29`) from Exercises `E1` and `E2`, `6` repetitions per gesture (`102` total repetitions per subject).
- **48 Input Channels**: `12` surface EMG channels (`2000 Hz`, filtered `20–450 Hz` 4th-order zero-phase Butterworth bandpass + `50 Hz` notch at `Q=30`) + `36` ACC channels (`148 Hz`, extracted repetition-locally from the same `.mat` file and polyphase-resampled via `resample_poly` to `2000 Hz`).
- **Trimming & Windowing**: `100 ms` (`200` samples) trimmed from each end of every repetition to remove filter edge transients; remaining signal is sliced into `400 ms` (`800` samples) windows with `100 ms` (`200` samples) stride (`(48, 800)` per sample).
- **Within-Subject `4/1/1` Repetition Split + Global Pooling**: Each `(subject, gesture)` splits its 6 repetitions into `4 train / 1 val / 1 test`. All 22 subjects are pooled into one global train pool, one global val pool, and one global test pool. As Cell 0 and Cell 23 highlight, this is **not LOSO** because every test subject also appears in training (with different repetitions).

### Model & Algorithmic Concepts
- **Parallel Multi-Kernel Convolution (`ParallelMultiKernelBlock`)**: Inspired by Inception-style multi-scale blocks. Splits `out_ch` channels evenly across 3 parallel branches with kernels `3`, `5`, and `7` (e.g., `64 → [22, 21, 21]`, `128 → [43, 43, 42]`, `256 → [86, 85, 85]`), applies two `Conv1d + BN + ReLU` layers per branch at the same temporal resolution, concatenates along the channel axis, and merges with a `1×1 Conv1d + BN + ReLU`. Captures short, medium, and long temporal EMG/ACC patterns simultaneously.
- **Channel Attention (`ChannelAttentionBlock`)**: Squeeze-and-Excitation (SE) block (`AdaptiveAvgPool1d(1) → 1×1 Conv(in_ch → in_ch//4) → ReLU → 1×1 Conv(in_ch//4 → in_ch) → Sigmoid`) that rescales each feature channel globally across time, emphasizing informative EMG/ACC feature maps.
- **Temporal Attention Pooling (`TemporalAttentionPool`)**: Replaces uniform global average pooling (`AdaptiveAvgPool1d(1)`) with a learned `1×1 Conv(256 → 1)` + `softmax(dim=-1)` weighted sum across the time axis, letting the model focus on active muscle contraction frames inside the 400 ms window.
- **Two-Stage Selection + Refit**: Selection phase (`train` only for normalizer and weights, `val` for early stopping `best_epoch`) followed by a fresh refit (`train + val` for normalizer and weights over `max(best_epoch, 10)` epochs) and single-pass evaluation on `test`.

### External References
- [PyTorch `nn.Conv1d` & `ModuleList`](https://pytorch.org/docs/stable/nn.html)
- [Squeeze-and-Excitation Networks (Hu et al., 2018)](https://arxiv.org/abs/1709.01507)
- [SciPy Signal Processing](https://docs.scipy.org/doc/scipy/reference/signal.html)
- [scikit-learn Classification Metrics](https://scikit-learn.org/stable/modules/model_evaluation.html#classification-metrics)
- [NinaPro DB7 Documentation](https://ninapro.hevs.ch/instructions/DB7.html)

---

## 3. Complete Cell-by-Cell Explanation & Output Reading Guide

### Cell 0 (Markdown) — Notebook Title, Representation & Protocol Overview
- **What this cell does**: Introduces the `Multi-Kernel Attention 1D CNN` global cross-subject experiment (`NinaPro DB7 | S01–S22 | gestures 13–29 | EMG + ACC | one shared MKA-CNN`), explains the `4/1/1` within-subject repetition split pooled across 22 subjects (explicitly stating **no LOSO**), and explains why repetitions are cached once without saving overlapping windows. Note: Cell 0 mentions `kernels 7 → 5 → 3` from the earlier draft description, whereas Cell 14 implements the fixed parallel `(3, 5, 7)` multi-kernel blocks.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Establishes the experimental scope and explains the disk-saving caching philosophy used in Cells 6 and 12.

---

### Cell 1 (Code, `exec=1`) — Imports & Warning Suppression
- **What this cell does**: Imports `os`, `gc`, `time`, `json`, `warnings`, `random`, `re`, `Path`, `gcd`, `numpy`, `pandas`, `scipy.io`, `scipy.signal` (`resample_poly`, `butter`, `sosfiltfilt`, `iirnotch`, `filtfilt`), `torch`, `torch.nn`, `IterableDataset`, `DataLoader`, `Adam`, `CosineAnnealingLR`, and `sklearn.metrics`. Suppresses warnings and prints confirmation.
- **Observed Output**:
  ```text
  Imports done.
  ```
- **How to read & relate this output**: Confirms all Python dependencies loaded cleanly.

---

### Cell 2 (Code, `exec=2`) — Input Discovery, `Config`, Seeding & Assertions
- **What this cell does**:
  - Defines `_find_kaggle_input()` (searches `/kaggle/input` up to depth 5 for `subject_*` directories, defaulting to `/kaggle/input/ninapro-db7/Dataset`).
  - Defines `Config` with `RUN_TAG = 'v1_mka_cnn_global_cross_subject_r4v1t1_emg_acc'`, `KAGGLE_WORKING` (`/kaggle/working` or `./mka_cnn_global_cross_subject_working`), `SUBJECTS = 1..22`, `EXERCISE_IDS = (1, 2)`, `GESTURE_MIN = 13`, `GESTURE_MAX = 29` (`N_CLASSES = 17`), `REPS_PER_GESTURE = 6` (`4/1/1`), `EMG_FS = 2000`, `ACC_FS = 148`, bandpass `20–450 Hz` (`order=4`), notch `50 Hz` (`Q=30`), `WIN_MS = 400` (`800` samples), `STEP_MS = 100` (`200` samples), `TRIM_MS = 100` (`200` samples), `DROPOUT = 0.15`, `MIN_EPOCHS = 20`, `MAX_EPOCHS = 150`, `PATIENCE = 15`, `MIN_REFIT_EPOCHS = 10`, `BATCH_SIZE = 128`, `LR = 3e-4`, `WEIGHT_DECAY = 1e-4`, `GRAD_CLIP = 5.0`, `NUM_WORKERS = 0`, `KEEP_MODEL = False`, `SEED = 42`, and `DEVICE`.
  - Creates cache/checkpoint/result directories, seeds all RNGs, verifies protocol assertions, and prints the configuration summary.
- **Observed Output**:
  ```text
  Device             : cuda
  Evaluation         : GLOBAL CROSS-SUBJECT MODEL, NO LOSO
  Within split       : 4 train + 1 validation + 1 test repetition per subject/gesture
  Global training    : pool training repetitions from all 22 subjects
  Global validation  : pool validation repetitions from all 22 subjects
  Global test        : pool held-out test repetitions from all 22 subjects
  Model count        : ONE shared MKA-CNN
  Input              : raw filtered EMG + repetition-local resampled ACC
  Window / step      : 400 / 100 ms
  Gestures           : 13–29 (17 classes)
  ```
- **How to read & relate this output**: Confirms GPU (`cuda`) execution and identical preprocessing/training hyperparameters to [`cnn-sub-independent.ipynb`](./cnn-sub-independent.ipynb), ensuring a fair architectural comparison.

---

### Cell 3 (Markdown) — Section Header: Raw Loading & Preprocessing
- **What this cell does**: Section divider (`## Raw loading and repetition-local preprocessing`).
- **Observed Output**: None.
- **How to read & relate this output**: Introduces Cell 4.

---

### Cell 4 (Code, `exec=3`) — `RawEMGACCPreprocessor`, `RepetitionEMGFilter` & `RepetitionACCResampler`
- **What this cell does**:
  - `RawEMGACCPreprocessor`: Loads `.mat` files, locates `emg`, `acc`, and `restimulus` (with fallbacks), enforces `(time, channels)` layout via `_time_major()`, trims `emg` and `labels` to matching length, and checks `len(acc) >= 2`.
  - `RepetitionEMGFilter`: Applies zero-phase 4th-order `20–450 Hz` SOS Butterworth bandpass (`sosfiltfilt`) and `50 Hz` (`Q=30`) notch filtering (`filtfilt`) strictly within a single repetition slice (`len >= 64`).
  - `RepetitionACCResampler`: Extracts the proportional `[emg_start, emg_end)` ACC interval from the same `.mat` file and resamples it to `target_length` using `resample_poly` with `gcd`-reduced rational factors.
- **Observed Output**:
  ```text
  Repetition-local EMG filter and ACC resampler defined.
  ```
- **How to read & relate this output**: Ensures zero filter leakage across repetition boundaries and exact sample-level alignment between EMG and ACC.

---

### Cell 5 (Markdown) — Section Header: Disk-Safe Processed Repetition Cache
- **What this cell does**: Summarizes that each trimmed repetition is cached once and assigned to `train`/`val`/`test` later via metadata.
- **Observed Output**: None.
- **How to read & relate this output**: Introduces Cell 6.

---

### Cell 6 (Code, `exec=4`) — `ProcessedRepetitionCache`
- **What this cell does**: Builds or reuses `S{sid:02d}_processed_repetitions.npz` for every subject. Finds `_E1_` and `_E2_` `.mat` files, extracts constant-label runs via `_constant_label_runs()`, asserts `6` repetitions per gesture (`13..29`) and consistent ACC channel count, runs repetition-local EMG filtering + ACC resampling, concatenates `[emg_filtered, acc_resampled]`, trims `200` samples (`100 ms`) from both ends, checks `len >= 800`, computes `n_windows`, and saves compressed arrays + `metadata_json`.
- **Observed Output**:
  ```text
  Disk-safe processed-repetition cache defined.
  ```
- **How to read & relate this output**: Prepares the caching layer invoked in Cell 22 (`102` repetitions per subject, `22` subjects).

---

### Cell 7 (Markdown) — Section Header: Deterministic 4/1/1 Repetition Assignment
- **What this cell does**: Section divider (`## Deterministic 4/1/1 repetition assignment`).
- **Observed Output**: None.
- **How to read & relate this output**: Introduces Cell 8.

---

### Cell 8 (Code, `exec=5`) — `split_repetition_indices`, `build_global_assignment` & `GLOBAL_ASSIGNMENT`
- **What this cell does**: Deterministically permutes repetition indices `0..5` per `(sid, gesture)` using seed `42 + 1009 * sid + 9176 * gesture`, assigns `1 test / 1 val / 4 train` (1-based `1..6`), asserts disjointness, and populates `GLOBAL_ASSIGNMENT` for all 22 subjects and 17 gestures.
- **Observed Output**:
  ```text
  Deterministic subject-wise 4/1/1 assignment defined.
  ```
- **How to read & relate this output**: Guarantees the exact same repetition split as [`cnn-sub-independent.ipynb`](./cnn-sub-independent.ipynb), so performance differences reflect model architecture rather than split luck.

---

### Cell 9 (Markdown) — Section Header: Split-Aware Streaming Channel Normalizer
- **What this cell does**: Section divider (`## Split-aware streaming channel normalizer`).
- **Observed Output**: None.
- **How to read & relate this output**: Introduces Cell 10.

---

### Cell 10 (Code, `exec=6`) — `SplitAwareStreamingChannelNormalizer`
- **What this cell does**: Uses `_window_weights(length)` (difference-array + `np.cumsum`) to weight each sample by the exact number of sliding windows containing it, then accumulates `float64` sums and squared sums across only the repetitions in `split_names` to compute exact per-channel `mean` and `std` (`float32`, variance clamped `>= 1e-12`, std `>= 1e-6`). `transform_window` standardizes each `(48, 800)` window.
- **Observed Output**:
  ```text
  Split-aware streaming channel normalizer defined.
  ```
- **How to read & relate this output**: Prevents validation and test repetitions from leaking into normalization statistics.

---

### Cell 11 (Markdown) — Section Header: Streaming Windows from Selected Repetitions
- **What this cell does**: Section divider (`## Streaming windows from selected repetitions only`).
- **Observed Output**: None.
- **How to read & relate this output**: Introduces Cell 12.

---

### Cell 12 (Code, `exec=7`) — `GlobalSplitWindowDataset` & `make_global_loader`
- **What this cell does**: Implements an `IterableDataset` that computes total window count `__len__()` from cached metadata and streams normalized `(48, 800)` windows on the fly. When `shuffle=True`, shuffles `subject_order`, repetition order within each subject, and window start indices within each repetition using `seed + 104729 * iteration`. `make_global_loader` wraps it in a `DataLoader` (`batch_size=128`, `num_workers=0`, `pin_memory=True` on CUDA).
- **Observed Output**:
  ```text
  Global split-aware streaming dataset defined.
  ```
- **How to read & relate this output**: Streams all 22 subjects' windows without exploding RAM, though batches remain grouped by subject/repetition during iteration (see Section 4).

---

### Cell 13 (Markdown) — Section Header: Multi-Kernel Attention 1D CNN
- **What this cell does**: Section divider (`## Multi-Kernel Attention 1D CNN`).
- **Observed Output**: None.
- **How to read & relate this output**: Introduces the fixed MKA-CNN architecture in Cell 14.

---

### Cell 14 (Code, `exec=8`) — `ParallelMultiKernelBlock`, `ChannelAttentionBlock`, `TemporalAttentionPool` & `MultiKernelAttention1DCNN`
- **What this cell does**: Re-imports `torch` and `torch.nn` and defines the four building blocks of the fixed MKA-CNN:
  1. `ParallelMultiKernelBlock(in_ch, out_ch, kernels=(3, 5, 7), pool=True, dropout=0.1)`:
     - Splits `out_ch` evenly across 3 branches (`[22, 21, 21]` for `64`; `[43, 43, 42]` for `128`; `[86, 85, 85]` for `256`).
     - Each branch runs two `Conv1d(padding=k//2, bias=False) + BatchNorm1d + ReLU` layers with kernel `k`.
     - Concatenates branches along `dim=1` (`out_ch` channels), fuses via `1×1 Conv1d + BN + ReLU`, applies `Dropout1d(0.15)`, and optionally `MaxPool1d(2)`.
  2. `ChannelAttentionBlock(in_ch, reduction=4)`:
     - Squeeze-and-Excitation channel attention: `AdaptiveAvgPool1d(1) → Conv1d(in_ch, in_ch//4, 1) → ReLU → Conv1d(in_ch//4, in_ch, 1) → Sigmoid`, multiplied elementwise (`x * self.attention(x)`).
  3. `TemporalAttentionPool(in_ch)`:
     - Scores every time step via `Conv1d(in_ch, 1, kernel_size=1)`, applies `softmax(dim=-1)`, and computes `(x * weights).sum(dim=-1)` to collapse `(B, 256, 200)` → `(B, 256)`.
  4. `MultiKernelAttention1DCNN(n_channels, n_classes, dropout=Config.DROPOUT)`:
     - `stage1(48→64, pool=True) → attn1(64)` → `(B, 64, 400)`
     - `stage2(64→128, pool=True) → attn2(128)` → `(B, 128, 200)`
     - `stage3(128→256, pool=False) → attn3(256)` → `(B, 256, 200)`
     - `temporal_pool(256)` → `(B, 256)`
     - `head`: `Linear(256, 128) → ReLU → Dropout(0.15) → Linear(128, 17)` → `(B, 17)`.
- **Observed Output**:
  ```text
  MKA-CNN architecture defined (parallel multi-kernel + channel attention + temporal-attention pooling).
  ```
- **How to read & relate this output**: Clarifies the exact "fixed" MKA-CNN design: true parallel multi-kernel inception-like stages paired with both SE channel attention and learned temporal attention pooling.

---

### Cell 15 (Markdown) — Section Header: Trainer
- **What this cell does**: Section divider (`## Trainer`).
- **Observed Output**: None.
- **How to read & relate this output**: Introduces Cell 16.

---

### Cell 16 (Code, `exec=9`) — `Trainer` Class
- **What this cell does**: Trains models with `Adam(lr=3e-4, weight_decay=1e-4)`, `CrossEntropyLoss()`, gradient clipping (`5.0`), and `CosineAnnealingLR`:
  - `fit(train_loader, val_loader)` uses `T_max=150`, checkpoints lowest `val_loss`, prints epoch 1 and every 10th epoch, and stops early when `epoch >= 20` and `patience_count >= 15`.
  - `fit_fixed_epochs(train_loader, epochs)` trains for `epochs` with `T_max=max(epochs, 1)` and saves final weights.
- **Observed Output**:
  ```text
  Trainer defined.
  ```
- **How to read & relate this output**: Identical training loop to [`cnn-sub-independent.ipynb`](./cnn-sub-independent.ipynb).

---

### Cell 17 (Markdown) — Section Header: Evaluator
- **What this cell does**: Section divider (`## Evaluator`).
- **Observed Output**: None.
- **How to read & relate this output**: Introduces Cell 18.

---

### Cell 18 (Code, `exec=10`) — `Evaluator` Class
- **What this cell does**: Loads `MultiKernelAttention1DCNN` from `save_path`, evaluates on `test_loader` with `torch.no_grad()`, and computes `accuracy`, `balanced_accuracy`, `precision_w`, `recall_w`, `f1_w`, `roc_auc_w`, `per_class_acc`, `test_wall_s`, and `test_samples`, freeing GPU memory afterward.
- **Observed Output**:
  ```text
  Evaluator defined.
  ```
- **How to read & relate this output**: Produces the full metrics dictionary saved to JSON in Cell 22.

---

### Cell 19 (Markdown) — Section Header: One Global MKA-CNN
- **What this cell does**: Section divider (`## One global MKA-CNN`).
- **Observed Output**: None.
- **How to read & relate this output**: Introduces Cell 20.

---

### Cell 20 (Code, `exec=11`) — `GlobalCrossSubjectMKACNNExperiment`
- **What this cell does**: Runs the two-stage leakage-safe experiment (`GLOBAL_MKA_CNN_ALL22_R4_V1_T1`):
  1. Fits `selection_normalizer` on `'train'`, trains `MultiKernelAttention1DCNN` on `'train'` with `'val'` early stopping to get `best_epoch`.
  2. Sets `refit_epochs = max(best_epoch, 10)`, fits a fresh `final_normalizer` on `('train', 'val')`, trains a fresh `MultiKernelAttention1DCNN` on `('train', 'val')` for `refit_epochs`, evaluates on `'test'`, records metadata (`n_params`, window counts, `same_subjects_across_splits=True`, `unseen_subject_evaluation=False`), prints the test line, and deletes `.pt` checkpoints (`KEEP_MODEL = False`).
- **Observed Output**:
  ```text
  One-global-MKA-CNN experiment defined.
  ```
- **How to read & relate this output**: Connects dataset streaming, MKA-CNN, `Trainer`, and `Evaluator` cleanly.

---

### Cell 21 (Markdown) — Section Header: Main Pipeline
- **What this cell does**: Section divider (`## Main pipeline`).
- **Observed Output**: None.
- **How to read & relate this output**: Introduces Cell 22.

---

### Cell 22 (Code, `exec=12`) — `main_global_mka()` Execution & Final Summary
- **What this cell does**: Calls `cache_manager.build_all(Config.SUBJECTS)`, writes `global_mka_repetition_assignments.json`, runs `GlobalCrossSubjectMKACNNExperiment.run()`, writes `global_mka_aggregate_results.json`, and prints the final metrics, protocol interpretation, and 12-point leakage/disk-control checklist.
- **Observed Output**:
  - **Cache creation**: All 22 subjects (`S01`–`S22`) saved `102 reps` each, `ACC=36 ch`, file sizes `96.2 MB` (`S22`) to `169.2 MB` (`S11`); `Input channels : 48 (12 EMG + 36 ACC)`.
  - **Selection training**:
    ```text
      Epoch   1 | train_loss=2.5971 train_acc=0.1455 | val_loss=3.2249 val_acc=0.1187
      Epoch  10 | train_loss=1.8159 train_acc=0.3511 | val_loss=3.1842 val_acc=0.1954
      Epoch  20 | train_loss=1.5674 train_acc=0.4401 | val_loss=3.3968 val_acc=0.2330
      Early stop at epoch 21
      Selection training: 1108.9 s | best epoch=6 | best val loss=2.6931
    ```
  - **Final refit & test**:
    ```text
      Refit epoch   1/10 | loss=2.5593 | acc=0.1503
      Refit epoch  10/10 | loss=1.6114 | acc=0.4178
    GLOBAL MKA-CNN TEST | Acc=0.2153 | BalAcc=0.2150 | F1=0.2002 | best/refit=6/10
    ========================================================================
      FINAL GLOBAL CROSS-SUBJECT MKA-CNN SUMMARY
    ========================================================================
    Pooled global test accuracy : 0.2153
    Pooled balanced accuracy    : 0.2150
    Pooled weighted F1          : 0.2002
    Test windows                : 12,431
    ```
- **How to read & relate this output**:
  - Validation loss peaks early at **epoch 6** (`2.6931`), and rises thereafter (`3.1842` at epoch 10, `3.3968` at epoch 20) even as `val_acc` reaches `0.2330` at epoch 20 and `train_acc` reaches `0.4401`—triggering early stopping at **epoch 21** (`6 + 15 = 21`).
  - Because `best_epoch = 6 < MIN_REFIT_EPOCHS = 10`, the refit runs for **10 epochs** (`final loss=1.6114`, `acc=0.4178`).
  - Final held-out test accuracy is **21.53%** (`0.2153`) with **21.50%** balanced accuracy (`0.2150`) across all **12,431** test windows. Notice `Selection training: 1108.9 s` is ~29.6% faster than `Residual1DCNN` (`1575.0 s`) while achieving slightly higher accuracy and balanced accuracy.

---

### Cell 23 (Markdown) — Recommended Reporting Language
- **What this cell does**: Provides exact thesis/paper reporting prose so the experiment is described accurately as a global MKA-CNN trained on pooled data after a subject-wise `4/1/1` repetition split (not LOSO or unseen-subject evaluation).
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Use this exact framing when reporting numbers from `mka-sub-independent-fixed.ipynb` in capstone reports or tables.

---

## 4. Important Notes, Caveats & Gotchas

1. **Cell 0 vs. Cell 14 Description Mismatch**: Cell 0 mentions `multi-kernel convolution blocks with kernels 7 → 5 → 3`, which was the legacy sequential design. Cell 14 contains the **fixed** implementation (`ParallelMultiKernelBlock` with parallel `(3, 5, 7)` branches at every stage, plus `ChannelAttentionBlock` and `TemporalAttentionPool`), which is why the file is named `mka-sub-independent-fixed.ipynb`.
2. **Not LOSO / Unseen-Subject Evaluation**: Despite the `Sub_Independent/` folder name, all 22 subjects appear in `train`, `val`, and `test` via subject-wise `4/1/1` repetition splits. Cell 23 explicitly warns against describing this as LOSO.
3. **Hardcoded Kaggle Paths**: `_find_kaggle_input()` expects `/kaggle/input/.../Subject_*` (falling back to `/kaggle/input/ninapro-db7/Dataset`) and writes to `/kaggle/working` when `/kaggle` exists (or `./mka_cnn_global_cross_subject_working` locally).
4. **Metadata GPU Flag Quirks**: Notebook JSON metadata records `accelerator: nvidiaTeslaT4` alongside `isGpuEnabled: false`, yet Cell 2 output proves the execution ran on `Device : cuda`.
5. **Subject-Clustered Streaming Batches (`IterableDataset`)**: Because `GlobalSplitWindowDataset` iterates `subject -> repetition -> window`, shuffling happens within each level rather than across all subjects globally. Consequently, `BATCH_SIZE = 128` batches are dominated by one subject at a time, which affects `BatchNorm1d` statistics and accelerates overfitting (`best_epoch = 6` while `train_acc` climbs to `0.4401`).
6. **LR Schedule Difference Between Selection & Refit**: Selection uses `CosineAnnealingLR(T_max=150)` (barely decaying before early stop at epoch 21), whereas refit uses `CosineAnnealingLR(T_max=10)` (full cosine decay over 10 epochs).
7. **Checkpoints Deleted & Full Metrics in JSON**: `KEEP_MODEL = False` deletes `*_selection.pt` and `*_refit.pt` after testing. Only `accuracy`, `balanced_accuracy`, `f1_w`, and `test_windows` are printed to stdout; `roc_auc_w`, `precision_w`, `recall_w`, `per_class_acc`, `n_params`, and split window counts are only saved to `global_mka_aggregate_results.json`.
8. **Widget Metadata Integrity**: No truncated widget metadata occurred (`truncated_widget_metadata=False`); all 24 cells executed cleanly with zero errors.

---

## 5. Summary of Results & Related Files

### Observed Test Results Comparison (`Sub_Independent` CNN vs. MKA-CNN)
| Model / Notebook | Test Acc | Bal Acc | Weighted F1 | Best / Refit Epochs | Selection Time | Test Windows |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`MultiKernelAttention1DCNN`** ([`mka-sub-independent-fixed.ipynb`](./mka-sub-independent-fixed.ipynb)) | **`0.2153`** | **`0.2150`** | `0.2002` | `6 / 10` (stop @ `21`) | `1108.9 s` | `12,431` |
| **`Residual1DCNN`** ([`cnn-sub-independent.ipynb`](./cnn-sub-independent.ipynb)) | `0.2126` | `0.2089` | **`0.2035`** | `7 / 10` (stop @ `22`) | `1575.0 s` | `12,431` |

### Related Files
- Folder README: [`New_Codes/Sub_Independent/README.md`](./README.md) | Parent README: [`New_Codes/README.md`](../README.md)
- Sibling Notebooks & Notes in `New_Codes/Sub_Independent/`:
  - [`cnn-sub-independent.ipynb`](./cnn-sub-independent.ipynb) ([Study Notes](./cnn-sub-independent.md)) — 1D Residual CNN baseline
  - [`dnn-sub-independent.ipynb`](./dnn-sub-independent.ipynb)
  - [`lstm-sub-independent.ipynb`](./lstm-sub-independent.ipynb)
  - [`bi-lstm-sub-independent.ipynb`](./bi-lstm-sub-independent.ipynb)
  - [`gnn-sub-independent.ipynb`](./gnn-sub-independent.ipynb)
