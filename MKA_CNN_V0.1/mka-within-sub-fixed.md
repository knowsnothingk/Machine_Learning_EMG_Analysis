# Study Notes: `mka-within-sub-fixed.ipynb` (Subject-Dependent Within-Subject Multi-Kernel Attention 1D CNN)

| Field | Value |
| :--- | :--- |
| **Notebook Filename** | [`mka-within-sub-fixed.ipynb`](./mka-within-sub-fixed.ipynb) |
| **Folder** | `New_Codes/Sub_dependent/` |
| **Dataset & Task** | NinaPro DB7 — 17-class hand/wrist gesture classification (gestures `13`–`29`, Exercises `E1` + `E2`, Subjects `S01`–`S22`) using multimodal sEMG (12 ch) + Accelerometry (36 ch) |
| **Model / Architecture** | `MultiKernelAttention1DCNN` (3 `ParallelMultiKernelBlock` stages with `(3, 5, 7)` parallel branches + `ChannelAttentionBlock` Squeeze-and-Excitation + `TemporalAttentionPool` softmax time pooling + 2-layer MLP head) |
| **Evaluation Split / Protocol** | **Subject-Dependent (Within-Subject) 4 / 1 / 1 Repetition Split** — one independent model trained from scratch per subject (`4` train, `1` val, `1` test complete repetitions per gesture, with `train + val` refit) |
| **Total Cells** | **29 cells** (`Cell 0` – `Cell 28`: 14 Markdown, 15 Code) |
| **Execution Environment** | Kaggle Notebook (`Python 3`, PyTorch on `cuda`, `/kaggle/input` & `/kaggle/working`, `papermill` metadata present) |

---

## 1. Purpose of the Notebook

This notebook implements and evaluates a **Multi-Kernel Attention 1D CNN (`MultiKernelAttention1DCNN`, or MKA-CNN)** under the **subject-dependent (within-subject), leakage-safe, disk-safe EMG + ACC protocol** on **NinaPro DB7**.

### Why It Exists & What Problem It Solves
1. **Multi-Scale Temporal + Channel + Time-Step Attention ("Fixed" Architecture):** Earlier sequential CNN designs changed kernel sizes across depth (`7 -> 5 -> 3`) rather than in parallel, or confused channel attention with temporal attention. The `-fixed` version introduces three explicit mechanisms:
   - **`ParallelMultiKernelBlock`:** Runs three parallel double-convolution branches with kernel sizes `(3, 5, 7)` at the *same* feature depth, concatenates them along channels, and fuses them with a `1x1` conv+BN+ReLU merge layer. This captures short-, medium-, and long-range temporal dynamics simultaneously at every stage.
   - **`ChannelAttentionBlock`:** Squeeze-and-Excitation (SE) channel attention (`reduction=4`) that learns per-channel importance weights across the 48 multimodal sensors (12 EMG electrodes + 36 ACC axes) and their learned feature maps.
   - **`TemporalAttentionPool`:** Replaces uniform global average pooling (`AdaptiveAvgPool1d(1)`) with a learned `Conv1d(256, 1, kernel_size=1)` + `softmax` weighted sum across time steps, allowing the network to focus on active contraction frames and down-weight less informative segments inside each 400 ms window.
2. **Strict Leakage & Disk-Quota Safety (`v5`):** Identical to [`cnn-within-sub.ipynb`](./cnn-within-sub.ipynb), complete repetitions are split `4 train / 1 val / 1 test` per gesture *before* bandpass/notch filtering, ACC resampling, boundary trimming, z-score normalization, and sliding windowing. Only one subject's windows live in RAM at a time, and no `.npz` caches or persistent `.pt` checkpoints are retained on disk.
3. **Controlled Architectural Comparison in `New_Codes/Sub_dependent/`:** Because data splitting, signal preprocessing, optimizer (`Adam`), learning-rate schedule (`CosineAnnealingLR`), early stopping, and train+val refitting match [`cnn-within-sub.ipynb`](./cnn-within-sub.ipynb) line-for-line, any performance difference directly isolates the effect of multi-kernel parallel blocks + channel/temporal attention vs. standard residual skip connections (`Residual1DCNN`).

### Key Outcomes Observed
- Across all **22 subjects** (`S01`–`S20` intact + `S21`–`S22` amputees), `MultiKernelAttention1DCNN` achieved:
  - **Mean subject accuracy:** `0.9012 ± 0.0696` (90.12%)
  - **Mean subject weighted F1:** `0.8964 ± 0.0731` (89.64%)
  - **Pooled test accuracy:** `0.9012` (90.12%)
- Top intact subjects reached `0.9876` (`S20`) and `0.9842` (`S03`), while amputee subjects scored `0.6613` (`S21`) and `0.8246` (`S22`). Overall, MKA-CNN trailed `Residual1DCNN` (`0.9127 ± 0.0599`) by `1.15` percentage points on mean subject accuracy, though it outperformed `Residual1DCNN` on 7 individual subjects (`S01`, `S02`, `S07`, `S10`, `S18`, `S19`, `S20`).

---

## 2. Required Resources & Prerequisites (To Understand Every Cell & Output)

### A. Python Libraries & Frameworks
- **Core Scientific Stack:** `numpy`, `pandas`, `scipy.io` (`loadmat`), `scipy.signal` (`butter`, `sosfiltfilt`, `iirnotch`, `filtfilt`, `resample_poly`), `math.gcd`.
- **Deep Learning:** `torch`, `torch.nn`, `torch.nn.functional`, `torch.utils.data` (`Dataset`, `DataLoader`), `torch.optim.Adam`, `torch.optim.lr_scheduler.CosineAnnealingLR`.
- **Evaluation & Visualization:** `scikit-learn` (`accuracy_score`, `precision_score`, `recall_score`, `f1_score`, `confusion_matrix`, `roc_auc_score`, `roc_curve`), `matplotlib`, `seaborn`, `tqdm.auto`.
- **Optional Profiling:** `thop.profile` (`HAS_THOP`) for GFLOPs estimation per `(1, 48, 800)` window.

### B. Dataset & Domain Concepts (NinaPro DB7)
- **Subjects:** 22 subjects — `S01`–`S20` (intact) and `S21`–`S22` (amputees).
- **Target Classes:** Gestures `13`–`29` (`17` classes, mapped to `0`–`16`) from Exercise files `E1` and `E2`, each repeated `6` times (`REPS_PER_GESTURE = 6`).
- **Multimodal Inputs (48 channels):**
  - `12` sEMG channels at `2000 Hz` (`EMG_FS = 2000`).
  - `36` accelerometer channels at `148 Hz` (`ACC_FS = 148`).
  - Labels taken from `restimulus` (aligned to the EMG time base).
- **Repetition-Local Preprocessing:**
  - **EMG:** 4th-order Butterworth bandpass (`20–450 Hz`, zero-phase `sosfiltfilt`) + `50 Hz` (`Q = 30.0`, zero-phase `filtfilt`) notch filter applied inside each repetition independently.
  - **ACC:** Matching interval `[ceil(emg_start * ratio), ceil(emg_end * ratio))` sliced from the same `.mat` file and resampled via `resample_poly` to match `len(emg_filtered)`.
  - **Trim & Window:** `100 ms` (`200` samples) trimmed from each repetition boundary; `400 ms` (`800`-sample) sliding windows extracted every `100 ms` (`200` samples).
- **Subject-Dependent (`4/1/1`) Protocol:** Every subject has 102 gesture repetitions (`17 * 6`), split into `68` train (`4/gesture`), `17` validation (`1/gesture`), and `17` test (`1/gesture`) repetitions. A separate MKA-CNN is trained and tested per subject.

### C. Model & Optimization Concepts
- **Inception-style Multi-Kernel Convolutions (`ParallelMultiKernelBlock`):** Splits `out_ch` evenly across 3 branches (`divmod(out_ch, 3)` → e.g. `64 -> [22, 21, 21]`, `128 -> [43, 43, 42]`, `256 -> [86, 85, 85]`), applies two `Conv1d-BN-ReLU` layers per kernel (`3`, `5`, `7`), concatenates, merges with a `1x1` conv, applies `Dropout1d(0.15)` (channel-wise dropout), and optionally `MaxPool1d(2)`.
- **Squeeze-and-Excitation (`ChannelAttentionBlock`):** `AdaptiveAvgPool1d(1)` squeezes time into a per-channel descriptor `(B, C, 1)`, passed through a bottleneck MLP (`C -> max(C//4, 1) -> C`) with `Sigmoid` gating to rescale feature channels.
- **Attention Pooling (`TemporalAttentionPool`):** Computes scalar importance logits `(B, 1, T)` with `Conv1d(C, 1, 1)`, normalizes via `softmax(dim=-1)`, and computes the weighted sum `(x * weights).sum(dim=-1)` → `(B, C)`.
- **Two-Stage Selection + Refit & Metrics:** Early stopping on `val_loss` (`PATIENCE = 15`, `MIN_EPOCHS = 20`, `MAX_EPOCHS = 150`) determines `best_epoch`; a fresh model is then trained on `train + val` (with `ChannelNormalizer` re-fit on `train + val`) for `max(best_epoch, 10)` epochs using `CosineAnnealingLR(T_max=refit_epochs)`. Evaluated using accuracy, weighted precision/recall/F1, and weighted OvR ROC-AUC.

### D. Helpful External References
- [PyTorch `Conv1d` & `Dropout1d` Documentation](https://pytorch.org/docs/stable/nn.html#convolution-layers)
- [Squeeze-and-Excitation Networks (Hu et al., 2018)](https://arxiv.org/abs/1709.01507)
- [Going Deeper with Convolutions / Inception Multi-Scale Blocks (Szegedy et al., 2015)](https://arxiv.org/abs/1409.4842)
- [SciPy Signal Processing (`sosfiltfilt`, `resample_poly`)](https://docs.scipy.org/doc/scipy/reference/signal.html)
- [NinaPro DB7 Dataset Documentation](https://ninapro.hevs.ch/instructions/DB7.html)

---

## 3. Complete Cell-by-Cell Explanation & Output Reading Guide

### Cell 0 (Markdown) — Notebook Title & Protocol Summary
- **What this cell does:** Correctly states the notebook title (`# Multi-Kernel Attention 1D CNN — Subject-Dependent Within-Subject, Strict Leakage-Safe EMG + ACC`), dataset (`NinaPro DB7 | S01–S22 | gestures 13–29`), protocol (`4 train, 1 validation, 1 test` per gesture, one separate CNN per subject), and disk-safe RAM-only policy.
- **Observed Output:** None.
- **How to read & relate this output:** Unlike `cnn-within-sub.ipynb`, Cell 0 here accurately matches the code in Cells 3–28.

### Cell 1 (Code, `exec=1`) — Library Imports & Plot Styling
- **What this cell does:** Imports `os`, `gc`, `time`, `json`, `warnings`, `random`, `re`, `shutil`, `Path`, `deepcopy`, `gcd`, `numpy`, `pandas`, `scipy.io`, `scipy.signal` filters/resamplers, `matplotlib`, `seaborn`, `tqdm.auto`, PyTorch (`torch`, `nn`, `F`, `Dataset`, `DataLoader`, `Adam`, `CosineAnnealingLR`), `sklearn.metrics`, and optional `thop.profile` (`HAS_THOP`). Configures warnings and plot theme.
- **Observed Output:** None (`imgs=0, widgets=0, errs=[]`).
- **How to read & relate this output:** Confirms all dependencies loaded cleanly before configuring paths and model classes.

### Cell 2 (Markdown) — Configuration Header
- **What this cell does:** Markdown heading: `# Configuration — matched to the leakage-safe DNN/GNN within-subject protocol`.
- **Observed Output:** None.
- **How to read & relate this output:** Signals alignment of preprocessing and split settings with sibling models in `New_Codes/Sub_dependent/`.

### Cell 3 (Code, `exec=2`) — Kaggle Path Discovery, `Config`, Seeds & Legacy Cache Cleanup
- **What this cell does:**
  - Defines `_find_kaggle_input()` searching `/kaggle/input` up to depth 5 for `subject_*` directories.
  - Defines `Config` with working directory `/kaggle/working` (or `./mka_cnn_within_working` locally), `RUN_TAG = 'v5_mka_cnn_subject_dependent_r4v1t1_emg_acc_disk_safe'`, `INTACT_SUBJECTS = 1..20`, `AMPUTEE_SUBJECTS = [21, 22]`, `4/1/1` splits, `E1`/`E2`, gestures `13..29` (`17` classes), `2000 Hz` EMG (`12` ch) + `148 Hz` ACC (`USE_ACC = True`), `20–450 Hz` bandpass (`order=4`), `50 Hz` notch (`Q=30`), `400 ms` window / `100 ms` step / `100 ms` trim (`800` / `200` / `200` samples), `DROPOUT = 0.15`, `MIN_EPOCHS = 20`, `MAX_EPOCHS = 150`, `PATIENCE = 15`, `MIN_REFIT_EPOCHS = 10`, `BATCH_SIZE = 128`, `LR = 3e-4`, `WEIGHT_DECAY = 1e-4`, `GRAD_CLIP = 5.0`, `NUM_WORKERS = 0`, `REFIT_ON_TRAIN_PLUS_VAL = True`, `KEEP_SUBJECT_CHECKPOINTS = False`, `SEED = 42`, and `DEVICE`.
  - Sets seeds, creates output directories, removes any legacy `v4` MKA-CNN caches, runs assertions, and prints configuration.
- **Observed Output:**
  ```text
  Device             : cuda
  Population         : [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22]
  Subject models     : [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22]
  Evaluation         : SUBJECT-DEPENDENT / SUBJECT-SPECIFIC WITHIN-SUBJECT
  Training rule      : train a fresh independent CNN separately for each subject
  Exercise files      : E1 + E2
  Input modality     : EMG + ACC
  ACC handling       : repetition-local segment + repetition-local resampling
  Window / step      : 400 / 100 ms
  Boundary trim      : 100 ms per repetition side
  Gestures           : 13–29 (17 classes)
  Within split       : 4 train + 1 val + 1 test repetitions
  Refit train+val    : True
  Persistent windows : disabled (disk-safe)
  Persistent raw cache: disabled (disk-safe)
  ```
- **How to read & relate this output:** Confirms CUDA execution across all 22 subjects with identical protocol hyperparameters to `cnn-within-sub.ipynb`.

### Cell 4 (Code, `exec=3`) — Reproducibility & Protocol Assertions
- **What this cell does:** Re-seeds `random`, `numpy`, and `torch` with `42`, and asserts `WIN_MS == 400`, `STEP_MS == 100`, `REPS_PER_GESTURE == 6`, and `(TRAIN_REPS, VAL_REPS, TEST_REPS) == (4, 1, 1)`.
- **Observed Output:**
  ```text
  Leakage-safe protocol configured.
  ```
- **How to read & relate this output:** Confirms invariant protocol settings prior to defining signal loaders.

### Cell 5 (Markdown) — Raw Signal Processing Section Header
- **What this cell does:** Markdown heading: `# Raw EMG + ACC loading — all signal transforms happen only AFTER repetition assignment`.
- **Observed Output:** None.
- **How to read & relate this output:** Introduces Cell 6.

### Cell 6 (Code, `exec=4`) — `RawEMGACCPreprocessor`, `RepetitionEMGFilter`, `RepetitionACCResampler`
- **What this cell does:** Identical to `cnn-within-sub.ipynb` Cell 6:
  - `RawEMGACCPreprocessor`: Reads `.mat` files, extracts time-major raw `emg` `(T, 12)`, `acc` `(T_acc, 36)`, and `restimulus` labels `(T,)` without filtering or resampling.
  - `RepetitionEMGFilter`: Applies zero-phase 4th-order `20–450 Hz` Butterworth bandpass (`sosfiltfilt`) and `50 Hz` `Q=30` notch (`filtfilt`) on a single repetition (`len >= 64`).
  - `RepetitionACCResampler`: Slices the matching ACC segment (`ceil` bounds) from the same `.mat` file and resamples to `len(emg_filtered)` via `gcd`-reduced `resample_poly`.
- **Observed Output:**
  ```text
  Raw EMG+ACC loader, repetition-local EMG filter and ACC resampler defined.
  ```
- **How to read & relate this output:** Guarantees signal preprocessing parity with `cnn-within-sub.ipynb`.

### Cell 7 (Markdown) — Subject Loader Header
- **What this cell does:** Markdown heading: `# Subject loader — split complete repetitions first, then process EMG + ACC locally`.
- **Observed Output:** None.
- **How to read & relate this output:** Introduces Cell 8.

### Cell 8 (Code, `exec=5`) — `SubjectLoader`
- **What this cell does:** Identical to `cnn-within-sub.ipynb` Cell 8: loads `E1`/`E2` for one subject, collects contiguous constant-label runs for gestures `13..29` (verifying `6` repetitions each), splits deterministically into `4 train / 1 val / 1 test` using `default_rng(42 + 1009*sid + 9176*gesture)`, verifies disjointness of the `68 / 17 / 17` repetition IDs, filters EMG and resamples ACC per repetition, trims `200` samples from each end, and slices `(48, 800)` windows with stride `200`.
- **Observed Output:**
  ```text
  Disk-safe subject-dependent leakage-safe EMG+ACC SubjectLoader defined.
  ```
- **How to read & relate this output:** Ensures identical window tensors (`X_train`, `X_val`, `X_test`) are produced for each subject as in `cnn-within-sub.ipynb`.

### Cell 9 (Markdown) — Channel Normalization Header
- **What this cell does:** Markdown heading: `# Training-only channel normalization`.
- **Observed Output:** None.
- **How to read & relate this output:** Introduces Cell 10.

### Cell 10 (Code, `exec=6`) — `ChannelNormalizer`
- **What this cell does:** Per-channel z-score normalizer (`mean` and `std + 1e-8` over `axis=(0, 2)`, shape `(1, 48, 1)`), fit only on the training (or refit `train + val`) split.
- **Observed Output:**
  ```text
  Training-only ChannelNormalizer defined.
  ```
- **How to read & relate this output:** Standardizes the 12 EMG and 36 ACC channels onto comparable scales before feeding into `MultiKernelAttention1DCNN`.

### Cell 11 (Markdown) — PyTorch Dataset Header
- **What this cell does:** Markdown heading: `# PyTorch dataset`.
- **Observed Output:** None.
- **How to read & relate this output:** Introduces Cell 12.

### Cell 12 (Code, `exec=7`) — `EMGWindowDataset`
- **What this cell does:** Minimal PyTorch `Dataset` wrapping `(X, y)` as `float32` and `int64` tensors.
- **Observed Output:** None (`imgs=0, widgets=0, errs=[]`).
- **How to read & relate this output:** Silent definition used by `DataLoader` in Cell 24.

### Cell 13 (Markdown) — Model Architecture Header
- **What this cell does:** Markdown heading: `# Multi-Kernel Attention 1D CNN`.
- **Observed Output:** None.
- **How to read & relate this output:** Introduces the defining architecture of this notebook in Cell 14.

### Cell 14 (Code, `exec=8`) — `ParallelMultiKernelBlock`, `ChannelAttentionBlock`, `TemporalAttentionPool`, `MultiKernelAttention1DCNN`
- **What this cell does:** Re-imports `torch` and `torch.nn` (redundant with Cell 1) and defines four modules:
  1. `ParallelMultiKernelBlock(in_ch, out_ch, kernels=(3, 5, 7), pool=True, dropout=0.1)`:
     - Checks all kernels are odd for symmetric padding (`k // 2`).
     - Splits `out_ch` across the 3 branches via `_split_channels`: `[22, 21, 21]` for `64`, `[43, 43, 42]` for `128`, `[86, 85, 85]` for `256`.
     - Each branch applies `Conv1d(in_ch -> b_ch, k) -> BN -> ReLU -> Conv1d(b_ch -> b_ch, k) -> BN -> ReLU`.
     - Concatenates along `dim=1`, applies `1x1 Conv1d(out_ch -> out_ch) -> BN -> ReLU`, `Dropout1d(dropout)`, and `MaxPool1d(2)` (if `pool=True`).
  2. `ChannelAttentionBlock(in_ch, reduction=4)`:
     - Squeeze-and-Excitation: `AdaptiveAvgPool1d(1) -> Conv1d(in_ch -> in_ch//4, 1) -> ReLU -> Conv1d(in_ch//4 -> in_ch, 1) -> Sigmoid`, multiplied elementwise with input `x`.
  3. `TemporalAttentionPool(in_ch)`:
     - `Conv1d(in_ch -> 1, kernel_size=1)` produces raw scores `(B, 1, T)`; `softmax(dim=-1)` turns them into temporal attention weights; returns `(x * weights).sum(dim=-1)` of shape `(B, in_ch)`.
  4. `MultiKernelAttention1DCNN(n_channels, n_classes, dropout=0.15)`:
     - `stage1` (`48 -> 64`, `pool=True`) → `attn1(64)`: `(B, 64, 400)`.
     - `stage2` (`64 -> 128`, `pool=True`) → `attn2(128)`: `(B, 128, 200)`.
     - `stage3` (`128 -> 256`, `pool=False`) → `attn3(256)`: `(B, 256, 200)`.
     - `temporal_pool(256)` → `(B, 256)`.
     - `head`: `Linear(256 -> 128) -> ReLU -> Dropout(0.15) -> Linear(128 -> 17)`.
- **Observed Output:**
  ```text
  MKA-CNN architecture defined (parallel multi-kernel + channel attention + temporal-attention pooling).
  ```
- **How to read & relate this output:** This is the **only major modeling difference** from `cnn-within-sub.ipynb`. Instead of residual skip additions and uniform average pooling, MKA-CNN relies on parallel multi-scale branches + SE channel attention + softmax temporal pooling.

### Cell 15 (Markdown) — GFLOPs Header
- **What this cell does:** Markdown heading: `# Compute GFLOPs`.
- **Observed Output:** None.
- **How to read & relate this output:** Introduces Cell 16.

### Cell 16 (Code, `exec=9`) — `compute_gflops`
- **What this cell does:** Estimates FLOPs (`macs * 2 / 1e9`) via `thop_profile` on `(1, n_channels, 800)` if `HAS_THOP` is `True`, else returns `-1.0`.
- **Observed Output:** None (`imgs=0, widgets=0, errs=[]`).
- **How to read & relate this output:** Silent helper called during evaluation (Cells 20 and 24).

### Cell 17 (Markdown) — Trainer Header
- **What this cell does:** Markdown heading: `# Trainer — validation selects epoch; final model can be refitted on train+validation`.
- **Observed Output:** None.
- **How to read & relate this output:** Introduces Cell 18.

### Cell 18 (Code, `exec=10`) — `Trainer`
- **What this cell does:** Identical to `cnn-within-sub.ipynb` Cell 18: `Adam(lr=3e-4, weight_decay=1e-4)`, `CrossEntropyLoss`, gradient clipping (`5.0`), `CosineAnnealingLR(T_max=150)` during early-stopping `fit` (`MIN_EPOCHS=20`, `PATIENCE=15`), and `CosineAnnealingLR(T_max=max(epochs, 1))` during `fit_fixed_epochs`.
- **Observed Output:**
  ```text
  Trainer defined.
  ```
- **How to read & relate this output:** Ensures training dynamics, regularization, and LR schedules match the `Residual1DCNN` baseline.

### Cell 19 (Markdown) — Evaluator Header
- **What this cell does:** Markdown heading: `# Evaluator`.
- **Observed Output:** None.
- **How to read & relate this output:** Introduces Cell 20.

### Cell 20 (Code, `exec=11`) — `Evaluator`
- **What this cell does:** Loads the best/refit checkpoint, computes `accuracy`, `precision_w`, `recall_w`, `f1_w`, `roc_auc_w`, `per_class_acc`, `test_wall_s`, `test_samples`, `gflops_per_window`, and optionally plots confusion matrices and ROC curves when `Config.PLOT_EACH_SUBJECT` is `True`.
- **Observed Output:** None (`imgs=0, widgets=0, errs=[]`).
- **How to read & relate this output:** Silent definition cell; returns per-subject metrics and probability predictions in Cell 24.

### Cell 21 (Markdown) — Learning-Curve Plotter Header
- **What this cell does:** Markdown heading: `# Learning-curve plotter`.
- **Observed Output:** None.
- **How to read & relate this output:** Introduces Cell 22.

### Cell 22 (Code, `exec=12`) — `plot_learning_curves`
- **What this cell does:** Plots train/val loss and accuracy curves across epochs when `Config.PLOT_EACH_SUBJECT` is `True`.
- **Observed Output:** None (`imgs=0, widgets=0, errs=[]`).
- **How to read & relate this output:** Not triggered during the full 22-subject run (`PLOT_EACH_SUBJECT = False`).

### Cell 23 (Markdown) — Subject-Dependent Experiment Header
- **What this cell does:** Markdown heading: `# Subject-dependent experiment — train one separate CNN for each subject`.
- **Observed Output:** None.
- **How to read & relate this output:** Introduces Cell 24.

### Cell 24 (Code, `exec=13`) — `SubjectDependentCNNExperiment`
- **What this cell does:** Identical pipeline to `cnn-within-sub.ipynb` Cell 24, except it instantiates `MultiKernelAttention1DCNN` for both the selection model (`mka_{tag}_selection.pt`) and the refit model (`mka_{tag}_refit.pt`), as well as inside `Evaluator` and `compute_gflops`. Runs selection (`train` / `val`), refits on `train + val` for `max(best_epoch, 10)` epochs, evaluates on held-out `test`, unlinks temporary checkpoints, and runs `gc.collect()` + `torch.cuda.empty_cache()`.
- **Observed Output:**
  ```text
  Subject-dependent within-subject CNN experiment defined.
  ```
- **How to read & relate this output:** Notice that this cell also contains `del locals()[name]` (a no-op in Python 3, though variables are freed on function return) and names the class `SubjectDependentCNNExperiment`.

### Cell 25 (Markdown) — Aggregation Header
- **What this cell does:** Markdown heading: `# Aggregate subject-dependent results`.
- **Observed Output:** None.
- **How to read & relate this output:** Introduces Cell 26.

### Cell 26 (Code, `exec=14`) — `aggregate_subject_results` & `plot_subject_accuracy_summary`
- **What this cell does:** Aggregates per-subject DataFrames and pooled predictions (`mean_subject_accuracy`, `std_subject_accuracy`, `mean_subject_f1_w`, `std_subject_f1_w`, `pooled_test_accuracy`, `pooled_test_f1_w`, `pooled_test_roc_auc_w`), and plots a `14x5` bar chart titled `'Leakage-Safe Subject-Specific MKA 1D CNN'` saved as `subject_specific_accuracy_summary.png`.
- **Observed Output:** None (`imgs=0, widgets=0, errs=[]`).
- **How to read & relate this output:** Here the chart title (`Leakage-Safe Subject-Specific MKA 1D CNN`) accurately matches the notebook's architecture.

### Cell 27 (Markdown) — Main Execution Header
- **What this cell does:** Markdown heading: `# Main — subject-dependent training, one disk-safe subject at a time`.
- **Observed Output:** None.
- **How to read & relate this output:** Introduces Cell 28.

### Cell 28 (Code, `exec=15`) — `main()` Execution Across All 22 Subjects & Final Summary
- **What this cell does:** Iterates `sid` from `1` to `22`, prepares subject splits (`48` channels = `12 EMG + 36 ACC`), runs `SubjectDependentCNNExperiment`, saves per-subject JSON (`metrics_subject_dependent_cnn_S{sid:02d}.json`), frees subject data from RAM, saves assignment/provenance JSONs, `subject_dependent_within_cnn_results.csv`, and `subject_dependent_within_cnn_aggregate.json`, renders the bar chart, and prints the summary table, aggregate metrics, interpretation, and leakage controls.
- **Observed Output (`imgs=1, widgets=0, errs=[]`):**
  - **1 inline figure:** `<Figure size 1400x500 with 1 Axes>` saved as `subject_specific_accuracy_summary.png`.
  - **Per-subject window shapes & logs:** Exact same window counts as `cnn-within-sub.ipynb` (confirming identical deterministic splits), with MKA-CNN selection and refit epoch traces printed for `S01`–`S22`. Notice Epoch 1 validation accuracy for MKA-CNN starts very low (`0.0424`–`0.3188`, near random `1/17 ≈ 0.0588` on many subjects) before jumping sharply by Epoch 10 (`~0.85`–`0.97` on intact subjects).
  - **Final printed summary table & aggregate metrics:**
    ```text
     subject  accuracy  precision_w  recall_w     f1_w  roc_auc_w  best_epoch
           1  0.914286     0.921292  0.914286 0.910725   0.988795          40
           2  0.862595     0.890973  0.862595 0.854362   0.989041          29
           3  0.984211     0.987440  0.984211 0.983863   0.999944           6
           4  0.910811     0.924020  0.910811 0.909963   0.997022          11
           5  0.852998     0.881428  0.852998 0.849356   0.994084          21
           6  0.869932     0.888844  0.869932 0.865518   0.993667          13
           7  0.947368     0.959991  0.947368 0.945397   0.998802          36
           8  0.962302     0.963817  0.962302 0.962293   0.998617          18
           9  0.902256     0.922846  0.902256 0.902972   0.997548          10
          10  0.940945     0.946086  0.940945 0.939965   0.998432          18
          11  0.957801     0.965658  0.957801 0.957768   0.995597          11
          12  0.963878     0.969200  0.963878 0.963423   0.999831          40
          13  0.913644     0.935579  0.913644 0.911414   0.998154          35
          14  0.904085     0.908263  0.904085 0.903752   0.995652          15
          15  0.867470     0.867434  0.867470 0.846240   0.997044          13
          16  0.860585     0.884942  0.860585 0.855480   0.982083           8
          17  0.897881     0.874557  0.897881 0.878540   0.998373          38
          18  0.901361     0.928319  0.901361 0.885373   0.998240          21
          19  0.939216     0.953223  0.939216 0.934595   0.999245          16
          20  0.987603     0.988142  0.987603 0.987600   0.999656          45
          21  0.661261     0.659945  0.661261 0.646769   0.978554           5
          22  0.824607     0.843305  0.824607 0.824557   0.987920           9

    Mean subject accuracy : 0.9012 ± 0.0696
    Mean subject F1       : 0.8964 ± 0.0731
    Pooled test accuracy  : 0.9012
    ```
- **How to read & relate this output:**
  - Notice `S21` (amputee) drops to `0.6613` (`best_epoch=5`, forced to `refit=10`), and `S22` scores `0.8246` (`best_epoch=9`, `refit=10`). Because `MultiKernelAttention1DCNN` has multiple branches, SE gating, and attention pooling without residual skip connections, it can overfit faster or struggle on noisier/sparser amputee signals (`S21`, `S22`) when each subject only has ~1,666–2,543 training windows.
  - Conversely, on cleaner or well-separated subjects like `S01` (`0.9143`), `S07` (`0.9474`), `S10` (`0.9409`), `S19` (`0.9392`), and `S20` (`0.9876`), MKA-CNN beats `Residual1DCNN`.

---

## 4. Important Notes, Caveats & Gotchas

1. **Output Filenames Reuse Generic `cnn` Names:** Cell 28 writes `metrics_subject_dependent_cnn_S{sid:02d}.json`, `subject_dependent_within_cnn_results.csv`, and `subject_dependent_within_cnn_aggregate.json` into `Config.RESULTS_DIR` (`results_v5_mka_cnn_subject_dependent_r4v1t1_emg_acc_disk_safe`). The `RUN_TAG` keeps directories separate from `cnn-within-sub.ipynb`, but the filenames inside are identical.
2. **Hardcoded Kaggle Environment Paths:** `_find_kaggle_input()` expects `/kaggle/input` and `/kaggle/working`. Local execution outside Kaggle requires placing the dataset under `/kaggle/input/ninapro-db7/Dataset` or editing `Config.KAGGLE_INPUT`.
3. **Strict Leakage-Prevention Design:** Repetition-level `4/1/1` assignment (`68/17/17` disjoint IDs) occurs before EMG bandpass/notch filtering, ACC interval slicing + `resample_poly`, `100 ms` edge trimming, windowing, and `ChannelNormalizer` fitting.
4. **Disk-Safe RAM Policy & `del locals()[name]` Quirk:** Only one subject's tensors are kept in RAM at once, and checkpoints are deleted immediately (`KEEP_SUBJECT_CHECKPOINTS = False`). In Cell 24, `del locals()[name]` does not actually unbind local variables in Python 3, though `run()` returning and `main()` running `del data, experiment, y_true, y_proba` + `gc.collect()` frees memory cleanly between subjects.
5. **Cosine Schedule Reset During Refit:** Selection uses `CosineAnnealingLR(T_max=150)`, whereas refit uses `CosineAnnealingLR(T_max=refit_epochs)`. When `best_epoch` is small (e.g., `5` for `S21`, clamped to `10` via `MIN_REFIT_EPOCHS`), the refit run decays LR to zero over 10 epochs rather than stopping partway along a 150-epoch curve.
6. **Seed & GPU Notes:** `SEED = 42` is set globally in Cells 3–4 (not reset per subject). Executed on CUDA (`Device : cuda`); per-subject training wall times (`selection + refit`) ranged from `~36.6 s` (`S22`) to `~139.3 s` (`S20`), faster per epoch than `Residual1DCNN`.
7. **File Integrity:** `truncated_widget_metadata=False` — the notebook JSON is intact across all 29 cells (`0` errors, `1` output image).

---

## 5. Summary of Results & Related Files

### Observed Test Results Across All 22 Subjects (`MultiKernelAttention1DCNN`, EMG + ACC)

| Subject | Group | Train / Val / Test Windows | Best / Refit Epochs | Test Accuracy | Weighted Precision | Weighted F1 | Weighted OvR ROC-AUC |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **S01** | Intact | 2,395 / 632 / 595 | 40 / 40 | 0.9143 | 0.9213 | 0.9107 | 0.9888 |
| **S02** | Intact | 2,824 / 744 / 786 | 29 / 29 | 0.8626 | 0.8910 | 0.8544 | 0.9890 |
| **S03** | Intact | 2,273 / 568 / 570 | 6 / 10 | 0.9842 | 0.9874 | 0.9839 | 0.9999 |
| **S04** | Intact | 3,060 / 786 / 740 | 11 / 11 | 0.9108 | 0.9240 | 0.9100 | 0.9970 |
| **S05** | Intact | 2,064 / 497 / 517 | 21 / 21 | 0.8530 | 0.8814 | 0.8494 | 0.9941 |
| **S06** | Intact | 2,240 / 562 / 592 | 13 / 13 | 0.8699 | 0.8888 | 0.8655 | 0.9937 |
| **S07** | Intact | 1,744 / 430 / 437 | 36 / 36 | 0.9474 | 0.9600 | 0.9454 | 0.9988 |
| **S08** | Intact | 2,123 / 521 / 504 | 18 / 18 | 0.9623 | 0.9638 | 0.9623 | 0.9986 |
| **S09** | Intact | 2,350 / 567 / 532 | 10 / 10 | 0.9023 | 0.9228 | 0.9030 | 0.9975 |
| **S10** | Intact | 2,047 / 498 / 508 | 18 / 18 | 0.9409 | 0.9461 | 0.9400 | 0.9984 |
| **S11** | Intact | 3,140 / 740 / 782 | 11 / 11 | 0.9578 | 0.9657 | 0.9578 | 0.9956 |
| **S12** | Intact | 2,138 / 530 / 526 | 40 / 40 | 0.9639 | 0.9692 | 0.9634 | 0.9998 |
| **S13** | Intact | 2,391 / 622 / 579 | 35 / 35 | 0.9136 | 0.9356 | 0.9114 | 0.9982 |
| **S14** | Intact | 2,288 / 601 / 563 | 15 / 15 | 0.9041 | 0.9083 | 0.9038 | 0.9957 |
| **S15** | Intact | 2,356 / 596 / 581 | 13 / 13 | 0.8675 | 0.8674 | 0.8462 | 0.9970 |
| **S16** | Intact | 2,260 / 610 / 581 | 8 / 10 | 0.8606 | 0.8849 | 0.8555 | 0.9821 |
| **S17** | Intact | 2,063 / 525 / 519 | 38 / 38 | 0.8979 | 0.8746 | 0.8785 | 0.9984 |
| **S18** | Intact | 2,283 / 532 / 588 | 21 / 21 | 0.9014 | 0.9283 | 0.8854 | 0.9982 |
| **S19** | Intact | 2,014 / 538 / 510 | 16 / 16 | 0.9392 | 0.9532 | 0.9346 | 0.9992 |
| **S20** | Intact | 2,028 / 504 / 484 | 45 / 45 | **0.9876** | 0.9881 | **0.9876** | 0.9997 |
| **S21** | Amputee | 2,543 / 611 / 555 | 5 / 10 | 0.6613 | 0.6599 | 0.6468 | 0.9786 |
| **S22** | Amputee | 1,666 / 401 / 382 | 9 / 10 | 0.8246 | 0.8433 | 0.8246 | 0.9879 |
| **Mean ± SD** | **All 22** | — | — | **0.9012 ± 0.0696** | — | **0.8964 ± 0.0731** | — |
| **Pooled** | **All 22** | — | — | **0.9012** | — | — | — |

### Related Files
- Folder README: [`README.md`](./README.md) (parent: [`../README.md`](../README.md))
- Sibling Notebooks in `New_Codes/Sub_dependent/`:
  - [`cnn-within-sub.ipynb`](./cnn-within-sub.ipynb) ([Study Notes](./cnn-within-sub.md)) — 1D ResNet CNN baseline under the identical protocol (`0.9127 ± 0.0599`)
  - [`dnn-within-subject.ipynb`](./dnn-within-subject.ipynb)
  - [`gnn-within-sub.ipynb`](./gnn-within-sub.ipynb)
  - [`lstm-within-sub.ipynb`](./lstm-within-sub.ipynb)
  - [`bi-lstm-within-sub.ipynb`](./bi-lstm-within-sub.ipynb)
  - [`cnn-transformer-within-sub.ipynb`](./cnn-transformer-within-sub.ipynb)
  - [`mobilevit-within-sub.ipynb`](./mobilevit-within-sub.ipynb)
  - [`patchtst-within-sub.ipynb`](./patchtst-within-sub.ipynb)
