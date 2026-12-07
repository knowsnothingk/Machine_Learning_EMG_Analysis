# Study Notes: `multi-kernel-attention-1d-cnn-0-80-0-20.ipynb`

| Field | Value |
|---|---|
| **Notebook** | [`multi-kernel-attention-1d-cnn-0-80-0-20.ipynb`](./multi-kernel-attention-1d-cnn-0-80-0-20.ipynb) |
| **Folder** | `Project_Code/Task_2/Multi-Kernel Attention 1D CNN/` |
| **Dataset / Task** | NinaPro DB7 — Exercise B, 17 hand/wrist gestures (`G13`–`G29`), 22 subjects, 48-channel multimodal (12 sEMG + 36 ACC) window classification |
| **Model / Architecture** | `MultiKernelAttention1DCNN` (sequential kernel sizes `7 → 5 → 3` with 1D Squeeze-and-Excitation `AttentionBlock`s; `515,329` trainable parameters) |
| **Evaluation Split / Protocol** | Single `80:20` trainval/test window-level stratified split (`train=63,081`, `val=7,010`, `test=17,523`), `MIN_EPOCHS=100`, `MAX_EPOCHS=150`, `PATIENCE=20` |
| **Total Cells** | 30 (`Cell 0` to `Cell 29`: 14 Markdown cells, 16 Code cells) |
| **Execution Environment** | Kaggle Notebook with CUDA GPU (`Device : cuda`), `thop` not installed (`HAS_THOP=False`) |

---

## 1. Purpose of the Notebook

This notebook trains and evaluates the **Multi-Kernel Attention 1D CNN** (`MultiKernelAttention1DCNN`) on the **80:20** train-to-test split of **NinaPro DB7 Exercise B** (gestures `G13`–`G29`).

Within `CSE475_ML` and `Project_Code/Task_2/`, Task 2 benchmarks four supervised baselines across nine split ratios (`90:10` down to `10:90`) to establish reference supervised performance and data-efficiency curves before Self-Supervised Learning (SSL) experiments:
1. **TinyMyo** (evaluated at `90:10`)
2. **PaperDNN** (336-feature MLP across all 9 splits)
3. **DeepCNN** (~5.94M-parameter raw-signal 1D CNN across all 9 splits)
4. **MKA 1D-CNN** (this model family: compact 515K-parameter raw-signal 1D CNN with decreasing temporal kernels and channel attention across all 9 splits)

**Why this notebook exists:** It isolates the `80:20` split and trains for up to `150` epochs (compared to `100` in the `70:30` notebook) to measure peak supervised accuracy with a lightweight raw-waveform CNN.

**Main outcome / takeaway:** According to [`../README.md`](../README.md), this `80:20` run achieved the **highest overall performance of any model and split in Task 2**: **98.76% test accuracy**, **0.9876 weighted F1**, and **0.9999 weighted OvR ROC-AUC** (`train_wall_s = 2068.9 s`, ~34.5 minutes), with every single gesture achieving at least **97.6%** accuracy (`G16` worst at `0.976`, `G15` best at `0.999`). It is designated in `../README.md` as the primary supervised baseline for downstream SSL experiments.

---

## 2. Required Resources & Prerequisites (To Understand Every Cell & Output)

### Python Libraries & Frameworks Used
- **Core Numerics & Data Handling:** `numpy`, `pandas`, `os`, `gc`, `time`, `json`, `warnings`, `random`, `pathlib.Path`, `copy.deepcopy`, `math.gcd`.
- **Signal Processing & `.mat` I/O:** `scipy.io.loadmat` (reading NinaPro DB7 MATLAB files) and `scipy.signal.resample_poly` (upsampling 148 Hz ACC channels to match 2000 Hz EMG).
- **Deep Learning:** `torch` (`nn`, `F`, `Dataset`, `DataLoader`, `Adam`, `CosineAnnealingLR`) for building, training, saving, and evaluating the GPU model.
- **Machine Learning Utilities & Metrics:** `sklearn.model_selection.train_test_split`, `sklearn.preprocessing.LabelEncoder` (imported in Cell 1, unused), and `sklearn.metrics` (`accuracy_score`, `precision_score`, `recall_score`, `f1_score`, `confusion_matrix`, `roc_auc_score`, `roc_curve`).
- **Visualization & Progress:** `matplotlib`, `matplotlib.gridspec` (imported, unused), `seaborn`, and `tqdm.auto`.
- **Model Profiling (Optional):** `thop.profile` (wrapped in `try/except ImportError`; unavailable in this runtime, so `HAS_THOP = False`).

### Dataset & Domain Concepts
- **NinaPro DB7 (Exercise B, Gestures `G13`–`G29`):** Surface EMG + accelerometry recordings across 22 subjects (`Subject 1`–`Subject 22`) performing 17 distinct hand/wrist gestures (`restimulus` `13..29`).
- **Multimodal Channels (48 total vs. 12 EMG-only):**
  - **12 sEMG channels** at `2000 Hz`.
  - **36 Accelerometer (ACC) channels** originally at `148 Hz`, polyphase-resampled to `2000 Hz` and concatenated (`12 + 36 = 48` channels). Using all 48 multimodal channels provides kinematic wrist-pose information alongside muscle activation, yielding much higher accuracy than 12 EMG channels alone.
- **Sliding Windows & Overlap:**
  - Window length: `200 ms` (`WIN_SAMPLES = 400` at `2000 Hz`).
  - Step / stride: `100 ms` (`STEP_SAMPLES = 200` at `2000 Hz`), creating **50% overlap** between consecutive windows and yielding **87,614** windows of shape `(48, 400)`.
- **Raw Signal Input vs. Hand-Crafted Features (Task 2 Context):**
  - Unlike `PaperDNN` in `Project_Code/Task_2/DNN/` (which extracts 336 hand-crafted features such as **MAV**, **ZC**, **SSC**, and **MAVSLP**), `MultiKernelAttention1DCNN` ingests raw standardized `(48, 400)` windows end-to-end.
- **9-Split Benchmark Protocol:** The folder evaluates splits from `90:10` to `10:90`. Here `SPLIT_RATIOS = [(0.80, 0.20)]`, with `VAL_FRAC_OF_TRAIN = 0.10` carving `10%` of the `80%` training pool for validation (`72%` train, `8%` val, `20%` test of all windows).
- **Architecture & Efficiency Concepts (Multi-Kernel CNN, Channel Attention, MACs & GFLOPs):**
  - **Multi-Kernel Hierarchy:** Three sequential `_ConvBlock` stages use shrinking kernel widths (`7 → 5 → 3`) to extract wide-window context first and fine-grained local dynamics deeper in the network.
  - **Channel Attention (`AttentionBlock`):** A 1D Squeeze-and-Excitation (SE) block (`AdaptiveAvgPool1d(1)` → `1×1` bottleneck Conv `C → C/4 → C` → `Sigmoid`) that learns per-channel importance weights for each window.
  - **MACs & GFLOPs:** `compute_gflops` converts `thop` MACs to GFLOPs via `macs * 2 / 1e9`, or returns `-1.0` if `thop` is not installed.

### Evaluation Metrics & Output Reading Concepts
- **Accuracy & Per-Class / Balanced Accuracy:** Overall fraction correct across all test windows, plus individual gesture recall across `G13`–`G29`.
- **Weighted Precision, Recall, and F1:** Weighted by class support in the test set (`recall_w == accuracy` for single-label classification).
- **ROC-AUC (One-vs-Rest, Weighted):** Area under the ROC curve averaged across all 17 binary One-vs-Rest subproblems weighted by class frequency.
- **Diagnostic Plots Saved:**
  - `curves_80_20.png`: Loss and accuracy curves across all 150 epochs.
  - `cm_80_20.png`: `17 × 17` raw count and row-normalized confusion matrices.
  - `roc_80_20.png`: Overlaid 17-class ROC curves with per-class AUC scores.
  - `summary_mka_all_splits.png`: Grouped bar chart of Accuracy and Weighted F1 across splits (`80:20` here).

### Helpful External Reference Links
- [PyTorch `nn.Conv1d` & `torch.nn` Documentation](https://pytorch.org/docs/stable/generated/torch.nn.Conv1d.html)
- [PyTorch `CosineAnnealingLR` Scheduler](https://pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.CosineAnnealingLR.html)
- [SciPy `resample_poly` Documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.resample_poly.html)
- [scikit-learn Metrics & Model Evaluation (`roc_auc_score`, `confusion_matrix`)](https://scikit-learn.org/stable/modules/model_evaluation.html)
- [thop: PyTorch-OpCounter](https://github.com/Lyken17/pytorch-OpCounter)
- [NinaPro Database 7 (DB7) Official Page](https://ninapro.hevs.ch/instructions/DB7.html)

---

## 3. Complete Cell-by-Cell Explanation & Output Reading Guide

### Cell 0 (Markdown) — Section Header: Imports
- **What this cell does:** Displays `# Imports`.
- **Observed Output:** None (Markdown cell).
- **How to read & relate this output:** Marks the start of dependency imports in Cell 1.

---

### Cell 1 (Code, `exec=1`) — Library Imports, Optional Profiler Check, and Plot Styling
- **What this cell does:**
  - Imports standard utilities (`os`, `gc`, `time`, `json`, `warnings`, `Path`, `deepcopy`), array/tabular tools (`numpy`, `pandas`), SciPy loaders/resamplers (`scipy.io`, `resample_poly`, `gcd`), visualization tools (`matplotlib`, `plt`, `gridspec`, `seaborn`), progress bars (`tqdm.auto`), PyTorch (`torch`, `nn`, `F`, `Dataset`, `DataLoader`, `Adam`, `CosineAnnealingLR`), and scikit-learn helpers (`train_test_split`, `LabelEncoder`, classification & ROC metrics).
  - Checks `from thop import profile as thop_profile`, setting `HAS_THOP = False` if unavailable.
  - Silences warnings and applies `seaborn-v0_8-darkgrid` and `husl` palette.
- **Observed Output:** No printed output (`imgs=0, widgets=0, errs=[]`).
- **How to read & relate this output:** All required libraries loaded cleanly; `thop` was absent (`HAS_THOP=False`), which explains the `-1.0` GFLOPs reported in Cells 25/29.

---

### Cell 2 (Markdown) — Section Header: Configuration
- **What this cell does:** Displays `# Configuration¶`.
- **Observed Output:** None (Markdown cell).
- **How to read & relate this output:** Introduces global paths and hyperparameters in Cells 3–4.

---

### Cell 3 (Code, `exec=2`) — Kaggle Path Discovery, `Config` Class, Seeding, and Output Directories
- **What this cell does:**
  - Defines `_find_kaggle_input()`, searching `/kaggle/input/datasets/rayaanraza1/ninapro-db7` up to depth 5 for `subject_*` directories, with fallback to `/kaggle/input/ninapro-db7/Dataset` if the base path does not exist.
  - Defines `Config`:
    - Working subdirectories under `/kaggle/working`: `ckpts_MKA`, `cache_exB`, `plots_MKA`, `results_MKA`.
    - Subjects `1`–`22`, `EMG_FS = 2000`, `ACC_FS = 148`, `TARGET_FS = 2000`, keys `'emg'`, `'acc'`, `'restimulus'`, gestures `13`–`29`.
    - Windowing: `WIN_MS = 200` (`400` samples), `STEP_MS = 100` (`200` samples).
    - Split: `SPLIT_RATIOS = [(0.80, 0.20)]`, `VAL_FRAC_OF_TRAIN = 0.10`.
    - Training: `MIN_EPOCHS = 100`, `MAX_EPOCHS = 150`, `PATIENCE = 20`, `BATCH_SIZE = 256`, `LR = 1e-3`, `WEIGHT_DECAY = 1e-4`, `NUM_WORKERS = 2`, `SEED = 42`, `DEVICE` (`cuda` if available).
  - Seeds Python/NumPy/PyTorch, creates working directories, and prints device, gesture count, and split ratio.
- **Observed Output:**
  ```text
  Device  : cuda
  Gestures: 13–29 (17 classes)
  Splits  : [(0.8, 0.2)]
  ```
- **How to read & relate this output:** Confirms CUDA GPU acceleration and the `(0.8, 0.2)` split. Notably, `MIN_EPOCHS=100` and `MAX_EPOCHS=150` give this run 50% more optimization epochs (and a longer cosine schedule) than the `70:30` notebook (`80`/`100`).

---

### Cell 4 (Code, `exec=3`) — Redundant Re-Seeding & Window Configuration Printout
- **What this cell does:** Re-runs seeding and `mkdir`, then prints `Device`, `Win`, `Step`, and `Gestures`.
- **Observed Output:**
  ```text
  Device  : cuda
  Win     : 400 samples (200 ms)
  Step    : 200 samples (100 ms)
  Gestures: 13–29 (17 classes)
  ```
- **How to read & relate this output:** Verifies the `400`-sample window (`200 ms`) and `200`-sample step (`100 ms`, 50% overlap) across 17 classes.

---

### Cell 5 (Markdown) — Section Header: Data Loading
- **What this cell does:** Displays `# DATA LOADING (EMG + ACC + labels)`.
- **Observed Output:** None (Markdown cell).
- **How to read & relate this output:** Introduces `.mat` loading and signal resampling in Cell 6.

---

### Cell 6 (Code, `exec=4`) — `EMGAccPreprocessor` Class
- **What this cell does:**
  - Loads `.mat` recordings with `scipy.io.loadmat`, locating EMG, ACC (or `'glove'`), and label arrays case-insensitively.
  - Resamples ACC from `148 Hz` to `2000 Hz` via `scipy.signal.resample_poly` with reduced integer ratio `(up // gcd, down // gcd)` and trims/pads to match EMG length.
  - Aligns lengths across signals and filters exclusively to active Exercise B samples (`13 <= labels <= 29`).
- **Observed Output:** None (class definition only).
- **How to read & relate this output:** Produces synchronized `(N_samples, 12)` EMG and `(N_samples, 36)` ACC arrays for each recording before subject-level caching in Cell 8.

---

### Cell 7 (Markdown) — Section Header: Subject Loader
- **What this cell does:** Displays `# Subject Loader`.
- **Observed Output:** None (Markdown cell).
- **How to read & relate this output:** Introduces subject caching and sliding-window segmentation in Cell 8.

---

### Cell 8 (Code, `exec=5`) — `SubjectLoader` Class
- **What this cell does:**
  - `process_all()`: Finds each subject folder (`1..22`), stacks all Exercise B `.mat` data per subject, and caches compressed `subj_{sid:02d}_exB.npz` files inside `/kaggle/working/cache_exB`.
  - `build_windows()`: Concatenates EMG and ACC to `(T, 48)` and extracts `(48, 400)` windows every `200` samples, assigning each window its majority gesture label mapped to `0..16` via `np.bincount(lbls - 13, minlength=17).argmax()`.
- **Observed Output:** None (class definition only).
- **How to read & relate this output:** Converts variable-length subject streams into uniform `(N, 48, 400)` tensors ready for splitting and normalization.

---

### Cell 9 (Markdown) — Section Header: Normalization
- **What this cell does:** Displays `# Normalization`.
- **Observed Output:** None (Markdown cell).
- **How to read & relate this output:** Introduces channel normalization in Cell 10.

---

### Cell 10 (Code, `exec=6`) — `ChannelNormalizer` Class
- **What this cell does:** Computes per-channel mean and standard deviation (`+ 1e-8`) across `(batch, time)` (`axis=(0, 2)`) via `fit(X)` and standardizes tensors via `transform(X)`.
- **Observed Output:** None (class definition only).
- **How to read & relate this output:** Ensures all 48 sensor channels (12 EMG + 36 ACC) are on comparable unit-variance scales using statistics computed exclusively from `X_train`.

---

### Cell 11 (Markdown) — Section Header: Torch Dataset
- **What this cell does:** Displays `# Torch Dataset`.
- **Observed Output:** None (Markdown cell).
- **How to read & relate this output:** Introduces the dataset wrapper in Cell 12.

---

### Cell 12 (Code, `exec=7`) — `EMGWindowDataset` Class
- **What this cell does:** Wraps NumPy arrays `X` and `y` with `torch.from_numpy()` into a standard map-style PyTorch `Dataset`.
- **Observed Output:** None (class definition only).
- **How to read & relate this output:** Feeds `(48, 400)` windows and integer gesture IDs (`0..16`) to `DataLoader`.

---

### Cell 13 (Markdown) — Section Header: Multi-Kernel Attention 1D CNN Model
- **What this cell does:** Displays `# Multi-Kernel Attention 1D CNN Model`.
- **Observed Output:** None (Markdown cell).
- **How to read & relate this output:** Introduces the convolutional blocks and `MultiKernelAttention1DCNN` class in Cells 14–15.

---

### Cell 14 (Code, `exec=8`) — `_ConvBlock` Module
- **What this cell does:** Implements two `Conv1d → BatchNorm1d → ReLU` layers with `padding=kernel // 2` (`bias=False`), followed by `MaxPool1d(2)` when `pool=True`.
- **Observed Output:** None (module definition only).
- **How to read & relate this output:** Serves as the repeated feature-extraction block across the three kernel scales (`7`, `5`, `3`).

---

### Cell 15 (Code, `exec=9`) — `AttentionBlock` & `MultiKernelAttention1DCNN` Architecture
- **What this cell does:**
  - `AttentionBlock(in_ch)`: 1D Squeeze-and-Excitation channel attention (`AdaptiveAvgPool1d(1)` → `Conv1d(in_ch, in_ch // 4, 1)` → `ReLU` → `Conv1d(in_ch // 4, in_ch, 1)` → `Sigmoid`), scaling `x` channel-wise.
  - `MultiKernelAttention1DCNN(n_channels, n_classes, dropout=0.3)`:
    - `_ConvBlock(48, 64, kernel=7, pool=True)` → `(B, 64, 200)` → `AttentionBlock(64)`
    - `_ConvBlock(64, 128, kernel=5, pool=True)` → `(B, 128, 100)` → `AttentionBlock(128)`
    - `_ConvBlock(128, 256, kernel=3, pool=False)` → `(B, 256, 100)`
    - `AdaptiveAvgPool1d(1)` → `.squeeze(-1)` → `Linear(256, 128)` → `ReLU` → `Dropout(0.3)` → `Linear(128, 17)`.
  - `count_params()`: Sums trainable parameter elements.
- **Observed Output:** None (class definition only).
- **How to read & relate this output:** Architecturally identical to `ALR_CNN` in `mka-cnn-0-70-0-30.ipynb` (`515,329` trainable parameters), renamed cleanly to `MultiKernelAttention1DCNN`. Note that "multi-kernel" here refers to progressive kernel sizes (`7 → 5 → 3`) across sequential depth stages rather than parallel multi-branch kernels.

---

### Cell 16 (Markdown) — Section Header: Compute GFLOPs
- **What this cell does:** Displays `# Compute GFLOPs`.
- **Observed Output:** None (Markdown cell).
- **How to read & relate this output:** Introduces the FLOPs estimator in Cell 17.

---

### Cell 17 (Code, `exec=10`) — `compute_gflops()` Function
- **What this cell does:** Profiles a CPU copy of `model` using `thop_profile` on `(1, n_channels, 400)` if `HAS_THOP` is `True`, returning `macs * 2 / 1e9`; otherwise returns `-1.0`.
- **Observed Output:** None (function definition only).
- **How to read & relate this output:** Returns `-1.0` during this run because `thop` was not installed.

---

### Cell 18 (Markdown) — Section Header: Trainer
- **What this cell does:** Displays `# Trainer`.
- **Observed Output:** None (Markdown cell).
- **How to read & relate this output:** Introduces the training loop in Cell 19.

---

### Cell 19 (Code, `exec=11`) — `Trainer` Class
- **What this cell does:**
  - Trains with `Adam(lr=1e-3, weight_decay=1e-4)`, `CrossEntropyLoss()`, and `CosineAnnealingLR(T_max=150)`.
  - Saves `model.state_dict()` to `save_path` whenever `val_loss` reaches a new minimum.
  - Logs metrics every 10 epochs and allows early stopping only once `epoch >= 100` (`MIN_EPOCHS`) and `patience_cnt >= 20` (`PATIENCE`).
- **Observed Output:** None (class definition only).
- **How to read & relate this output:** Unlike the `70:30` run (`T_max=100`), this trainer decays the learning rate smoothly over `150` epochs and allows a 50-epoch post-`MIN_EPOCHS` window where validation loss can keep improving or trigger early stopping.

---

### Cell 20 (Markdown) — Section Header: Evaluator
- **What this cell does:** Displays `# Evaluator`.
- **Observed Output:** None (Markdown cell).
- **How to read & relate this output:** Introduces test-set evaluation and plotting in Cell 21.

---

### Cell 21 (Code, `exec=12`) — `Evaluator` Class
- **What this cell does:**
  - Reloads the best-validation checkpoint onto `Config.DEVICE` in `.eval()` mode.
  - Computes test wall-clock time, overall accuracy, per-class accuracies (`G13`–`G29`), weighted precision/recall/F1, weighted OvR ROC-AUC, and GFLOPs.
  - Generates and saves `cm_80_20.png` (raw count + row-normalized confusion matrices) and `roc_80_20.png` (17 OvR ROC curves).
- **Observed Output:** None (class definition only).
- **How to read & relate this output:** Produces all quantitative test metrics and diagnostic confusion/ROC figures in Cell 29.

---

### Cell 22 (Markdown) — Section Header: Learning-Curve Plotter
- **What this cell does:** Displays `# LEARNING-CURVE PLOTTER`.
- **Observed Output:** None (Markdown cell).
- **How to read & relate this output:** Introduces `plot_learning_curves` in Cell 23.

---

### Cell 23 (Code, `exec=13`) — `plot_learning_curves()` Function
- **What this cell does:** Plots `train_loss` vs. `val_loss` and `train_acc` vs. `val_acc` side by side (`14 × 5`), saves `curves_80_20.png`, displays it, and prints the saved filename.
- **Observed Output:** None (function definition only).
- **How to read & relate this output:** Visualizes convergence across all 150 epochs.

---

### Cell 24 (Markdown) — Section Header: Experiment Runner
- **What this cell does:** Displays `# EXPERIMENT RUNNER (one split ratio)`.
- **Observed Output:** None (Markdown cell).
- **How to read & relate this output:** Introduces `SplitExperiment` in Cell 25.

---

### Cell 25 (Code, `exec=14`) — `SplitExperiment` Class
- **What this cell does:**
  - Splits `(X, y)` stratified into `80%` `trainval` and `20%` `test`, then splits `trainval` stratified (`10%`) into `train` and `val`.
  - Fits `ChannelNormalizer` on `X_train` only, transforms `X_train`, `X_val`, and `X_test`, and wraps them in `DataLoader`s (`batch_size=256`, `num_workers=2`, `pin_memory=True`).
  - Trains `MultiKernelAttention1DCNN`, saves checkpoint `mka_1d_cnn_80_20.pt`, plots learning curves, runs `Evaluator.evaluate()`, prints metrics, and returns `(metrics, y_true, y_proba)`.
- **Observed Output:** None (class definition only).
- **How to read & relate this output:** Coordinates the full split pipeline cleanly, though note again that window-level `train_test_split` mixes 50%-overlapping neighboring windows across splits.

---

### Cell 26 (Markdown) — Section Header: Failure Mode Analysis
- **What this cell does:** Displays `# Failure Mode Ananlysis` (with the `"Ananlysis"` typo preserved from the template).
- **Observed Output:** None (Markdown cell).
- **How to read & relate this output:** Introduces `analyse_failure_modes` in Cell 27.

---

### Cell 27 (Code, `exec=15`) — `analyse_failure_modes()` Function
- **What this cell does:**
  - Ranks all 17 gestures from lowest to highest mean per-class accuracy and prints a horizontal ASCII bar chart.
  - Identifies the best split by `f1_w` and saves `summary_mka_all_splits.png` comparing Accuracy and Weighted F1 across splits.
- **Observed Output:** None (function definition only).
- **How to read & relate this output:** Highlights which gestures remain the most challenging (e.g., `G16` at `0.976` vs. `G15` at `0.999`). As in the `70:30` notebook, `ax.legend()` precedes `ax.axhline(..., label=...)`, so the red dashed line label does not appear in the legend.

---

### Cell 28 (Markdown) — Section Header: Main Function
- **What this cell does:** Displays `# Main function`.
- **Observed Output:** None (Markdown cell).
- **How to read & relate this output:** Introduces `main()` in Cell 29.

---

### Cell 29 (Code, `exec=16`) — `main()` Execution: Full Data Pipeline, `80:20` Training, Evaluation, Plots & Summary
- **What this cell does:**
  - Executes Step 1 (subject loading/caching for subjects `1`–`22`), Step 2 (window construction and class distribution summary), Step 3 (`SplitExperiment.run(0.80, 0.20)` + JSON export `metrics_mka_80_20.json`), failure mode analysis, and CSV export (`summary_mka_all_splits.csv`).
- **Observed Output (`imgs=4, widgets=0, errs=[]`):**
  1. **Step 1 — Subject Loading (`22` subjects, `36` ACC channels):**
     - Saved identical per-subject row counts as the `70:30` notebook (`Subject 01`: `836,278` rows … `Subject 22`: `601,704` rows; `Available subjects : [1..22]`, `ACC channels : 36`).
  2. **Step 2 — Windowed Dataset (`87,614` total windows, `48` channels, `400` samples / `200 ms`, `17` classes):**
     - `G13`: `4,701` (`5.4%`), `G14`: `4,298` (`4.9%`), `G15`: `4,150` (`4.7%`), `G16`: `5,088` (`5.8%`), `G17`: `4,374` (`5.0%`), `G18`: `4,898` (`5.6%`), `G19`: `5,070` (`5.8%`), `G20`: `4,873` (`5.6%`), `G21`: `5,090` (`5.8%`), `G22`: `5,348` (`6.1%`), `G23`: `5,248` (`6.0%`), `G24`: `6,457` (`7.4%`), `G25`: `5,463` (`6.2%`), `G26`: `6,465` (`7.4%`), `G27`: `5,225` (`6.0%`), `G28`: `5,399` (`6.2%`), `G29`: `5,467` (`6.2%`).
  3. **Step 3 — Split `80:20` Training & Evaluation:**
     - Split sizes: `train=63,081`, `val=7,010`, `test=17,523`.
     - Model: `Multi-Kernel Attention 1D CNN params : 515,329`, `GFLOPs/window : -1.0000 (input 48×400)`.
     - Training progression (every 10 epochs, full `150` epochs without early stopping):
       - `Epoch  10`: `train_loss=0.3716`, `train_acc=0.8648`, `val_loss=0.2980`, `val_acc=0.8887`
       - `Epoch  20`: `train_loss=0.2533`, `train_acc=0.9074`, `val_loss=0.2351`, `val_acc=0.9131`
       - `Epoch  30`: `train_loss=0.2093`, `train_acc=0.9236`, `val_loss=0.1949`, `val_acc=0.9275`
       - `Epoch  40`: `train_loss=0.1762`, `train_acc=0.9364`, `val_loss=0.1746`, `val_acc=0.9372`
       - `Epoch  50`: `train_loss=0.1449`, `train_acc=0.9469`, `val_loss=0.1553`, `val_acc=0.9441`
       - `Epoch  60`: `train_loss=0.1226`, `train_acc=0.9559`, `val_loss=0.1187`, `val_acc=0.9578`
       - `Epoch  70`: `train_loss=0.0980`, `train_acc=0.9644`, `val_loss=0.1104`, `val_acc=0.9611`
       - `Epoch  80`: `train_loss=0.0806`, `train_acc=0.9709`, `val_loss=0.0969`, `val_acc=0.9649`
       - `Epoch  90`: `train_loss=0.0595`, `train_acc=0.9792`, `val_loss=0.0946`, `val_acc=0.9673`
       - `Epoch 100`: `train_loss=0.0401`, `train_acc=0.9857`, `val_loss=0.0698`, `val_acc=0.9767`
       - `Epoch 110`: `train_loss=0.0290`, `train_acc=0.9900`, `val_loss=0.0725`, `val_acc=0.9793`
       - `Epoch 120`: `train_loss=0.0201`, `train_acc=0.9933`, `val_loss=0.0550`, `val_acc=0.9849`
       - `Epoch 130`: `train_loss=0.0132`, `train_acc=0.9958`, `val_loss=0.0521`, `val_acc=0.9857`
       - `Epoch 140`: `train_loss=0.0101`, `train_acc=0.9971`, `val_loss=0.0480`, `val_acc=0.9869`
       - `Epoch 150`: `train_loss=0.0089`, `train_acc=0.9974`, `val_loss=0.0463`, `val_acc=0.9879`
     - `Training wall-clock: 2068.9 s | Best val_loss: 0.0463`.
     - Inline figures generated (`4` PNGs): `curves_80_20.png` (`1400×500`), confusion matrices (`1800×700`), ROC curves (`1000×700`), and `summary_mka_all_splits.png` (`1200×500`).
     - Test metrics (`80:20`): `Accuracy=0.9876`, `Precision (W)=0.9876`, `Recall (W)=0.9876`, `F1 (W)=0.9876`, `ROC-AUC (W)=0.9999`, `Train wall=2068.9 s`, `Test wall=1.65 s`, `Model saved → mka_1d_cnn_80_20.pt`.
  4. **Failure Mode Analysis (worst → best per-class accuracy):**
     - `G16`: `0.976`, `G28`: `0.980`, `G17`: `0.981`, `G25`: `0.981`, `G23`: `0.981`, `G29`: `0.984`, `G20`: `0.984`, `G27`: `0.984`, `G19`: `0.985`, `G14`: `0.991`, `G26`: `0.991`, `G22`: `0.992`, `G21`: `0.994`, `G18`: `0.996`, `G24`: `0.996`, `G13`: `0.997`, `G15`: `0.999`.
  5. **Final Summary Table:**
     - `split=80:20`, `train_size=63081`, `test_size=17523`, `accuracy=0.987616`, `precision_w=0.987625`, `recall_w=0.987616`, `f1_w=0.98761`, `roc_auc_w=0.999888`, `train_wall_s=2068.909737`, `test_wall_s=1.646278`, `gflops_per_window=-1.0`.
     - Saved to `/kaggle/working/results_MKA/summary_mka_all_splits.csv`.
- **How to read & relate this output:**
  - Validation loss kept improving all the way to `Epoch 150` (`0.0463`, `val_acc=0.9879`), showing that the extra 50 epochs compared to `70:30` (`MAX_EPOCHS=100`) combined with the larger training set (`63,081` vs. `55,196`) drove `val_loss` down from `0.0726` to `0.0463` and raised test accuracy from `97.93%` to `98.76%`.
  - Test accuracy (`0.9876`) aligns almost identically with epoch-150 validation accuracy (`0.9879`), confirming consistent behavior across held-out windows.
  - Test inference took only `1.65 s` for `17,523` windows (~`0.094 ms/window`), making the 515K-parameter model fast at inference time.

---

## 4. Important Notes, Caveats & Gotchas

1. **Window-Level Split Leakage Risk (50% Overlap):**
   - `build_windows` creates `400`-sample windows every `200` samples (`50%` overlap), and `SplitExperiment.run()` applies random stratified `train_test_split` at the window level rather than by subject or repetition.
   - Because consecutive overlapping windows share `100 ms` of identical sensor data, train/val/test sets contain near-adjacent windows from the same gesture repetition, which **can inflate accuracy** relative to repetition-disjoint or cross-subject (LOSO) splits.
2. **Hardcoded Kaggle Environment Paths:**
   - Inputs are searched under `/kaggle/input/datasets/rayaanraza1/ninapro-db7` (with fallback `/kaggle/input/ninapro-db7/Dataset`), and checkpoints/plots/CSVs are written under `/kaggle/working/{ckpts_MKA,cache_exB,plots_MKA,results_MKA}`. Running outside Kaggle requires modifying `Config`.
3. **Epoch & Folder Differences vs. Sibling Notebooks:**
   - Unlike `mka-cnn-0-70-0-30.ipynb` (which uses `ALR_CNN`, `*_ALR` output directories, and `MIN_EPOCHS=80`, `MAX_EPOCHS=100`), this `80:20` notebook uses `MultiKernelAttention1DCNN`, `*_MKA` output directories, and `MIN_EPOCHS=100`, `MAX_EPOCHS=150`.
   - It covers only a single split (`(0.80, 0.20)`); the remaining 8 splits are in sibling notebooks in this folder.
4. **Missing `thop` (`gflops_per_window = -1.0`):**
   - `thop` was not installed in Kaggle (`HAS_THOP=False`), so `compute_gflops()` returned `-1.0`. See [`../GFLOPs.ipynb`](../GFLOPs.ipynb) for the dedicated compute-complexity measurement.
5. **Minor Code Quirks & Reproducibility:**
   - Seeding (`SEED=42`) is duplicated in Cells 3 and 4; `torch.backends.cudnn.deterministic` is not set.
   - Cell 26 contains the markdown typo `# Failure Mode Ananlysis`.
   - Cell 27 calls `ax.legend()` before `ax.axhline(..., label=...)`, omitting the `Best F1` reference line from the legend.
   - `pin_memory=True` and `num_workers=2` are geared toward Linux/Kaggle CUDA environments and may need adjustment on CPU-only or macOS local machines.

---

## 5. Summary of Results & Related Files

### Final Metrics (`80:20` Split — Best Overall Split in Task 2)

| Split | Train Size | Val Size | Test Size | Accuracy | Precision (W) | Recall (W) | F1 (W) | ROC-AUC (W) | Train Wall (s) | Test Wall (s) | Params | GFLOPs/win |
|:---:|---:|---:|---:|:---:|:---:|:---:|:---:|:---:|---:|---:|---:|:---:|
| `80:20` | 63,081 | 7,010 | 17,523 | **0.987616** | 0.987625 | 0.987616 | **0.987610** | **0.999888** | 2068.91 | 1.65 | 515,329 | -1.0 (`thop` missing) |

### Related Documentation & Sibling Notebooks
- Folder readme (empty placeholder): [`readme.md`](./readme.md)
- Task 2 comprehensive summary & cross-model comparison: [`../README.md`](../README.md)
- Dedicated FLOPs profiler notebook: [`../GFLOPs.ipynb`](../GFLOPs.ipynb)
- Sibling MKA 1D-CNN split notebooks in this folder:
  - `90:10`: [`multi-kernel-attention-1d-cnn-0-90-0-10.ipynb`](./multi-kernel-attention-1d-cnn-0-90-0-10.ipynb)
  - `70:30`: [`mka-cnn-0-70-0-30.ipynb`](./mka-cnn-0-70-0-30.ipynb) ([study notes](./mka-cnn-0-70-0-30.md))
  - `60:40`: [`mka-cnn-0-60-0-40.ipynb`](./mka-cnn-0-60-0-40.ipynb)
  - `50:50`: [`mka-cnn-0-50-0-50.ipynb`](./mka-cnn-0-50-0-50.ipynb)
  - `40:60`: [`mka-cnn-0-40-0-60.ipynb`](./mka-cnn-0-40-0-60.ipynb)
  - `30:70`: [`mka-cnn-0-30-0-70.ipynb`](./mka-cnn-0-30-0-70.ipynb)
  - `20:80`: [`mka-cnn-0-20-0-80.ipynb`](./mka-cnn-0-20-0-80.ipynb)
  - `10:90`: [`mka-cnn-0-10-0-90.ipynb`](./mka-cnn-0-10-0-90.ipynb)
