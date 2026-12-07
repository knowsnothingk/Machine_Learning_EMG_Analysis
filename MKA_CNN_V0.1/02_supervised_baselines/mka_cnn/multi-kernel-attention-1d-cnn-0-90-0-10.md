# Study Notes: Multi-Kernel Attention 1D CNN (`90:10` Split)

| Property | Value |
|---|---|
| **Notebook** | [`multi-kernel-attention-1d-cnn-0-90-0-10.ipynb`](./multi-kernel-attention-1d-cnn-0-90-0-10.ipynb) |
| **Folder** | `Project_Code/Task_2/Multi-Kernel Attention 1D CNN/` |
| **Dataset & Task** | **NinaPro DB7** — Exercise B (17 hand/wrist gestures, `G13`–`G29`), multi-class classification across 22 subjects (`87,614` windows, `48` channels: 12 sEMG + 36 ACC) |
| **Model / Architecture** | `MultiKernelAttention1DCNN` — 3-stage 1D CNN with decreasing kernel sizes (`7 → 5 → 3`), Squeeze-and-Excitation channel `AttentionBlock` modules, global average pooling, and a 2-layer MLP head (`515,329` trainable parameters) |
| **Evaluation Split & Protocol** | Single **`90:10` train/test split** (`10%` of train held out as validation → `70,966` train / `7,886` val / `8,762` test windows), stratified random split at the window level |
| **Total Cells** | **30 cells** (`14` Markdown, `16` Code; all `16` code cells executed sequentially `exec=1..16` with `0` errors) |
| **Execution Environment** | Kaggle GPU (`cuda`), reading from `/kaggle/input/datasets/rayaanraza1/ninapro-db7` (fallback `/kaggle/input/ninapro-db7/Dataset`) and saving outputs under `/kaggle/working/` |

---

## 1. Purpose of the Notebook

This notebook trains and evaluates the **Multi-Kernel Attention 1D CNN (`MultiKernelAttention1DCNN`)** on the **90:10 train/test split** of the **NinaPro DB7 Exercise B** multimodal gesture-recognition dataset (12 surface EMG channels + 36 accelerometer channels across 22 subjects and 17 gesture classes `G13`–`G29`).

Within `CSE475_ML` and `Project_Code/Task_2/`, Task 2 benchmarks four supervised deep learning baselines across nine train:test data ratios (`90:10` down to `10:90`) to study data efficiency, generalization, and failure modes before downstream **Self-Supervised Learning (SSL)** experiments:
- **TinyMyo** (evaluated at `90:10`)
- **PaperDNN** (feed-forward network over 336 hand-crafted time-domain features: MAV, ZC, SSC, MAVSLP)
- **DeepCNN** (deep raw-signal 1D CNN, `5,941,649` parameters)
- **MKA 1D-CNN** (this model family — lightweight raw-signal 1D CNN with multi-scale temporal kernels and channel attention, `515,329` parameters)

Unlike PaperDNN, which relies on manually engineered EMG features, `MultiKernelAttention1DCNN` learns temporal representations directly from raw normalized `48 × 400` windows (`200 ms` at `2000 Hz`). Each split ratio in the MKA 1D-CNN study has its own standalone notebook in this folder so each Kaggle GPU run fits comfortably within session limits.

**Main Outcome / Takeaway:** On the `90:10` split, the model trained for the full `150` epochs in `2,366.6 s` (~39.4 minutes) on GPU, reaching **`0.9872` (`98.72%`) test accuracy**, **`0.9872` weighted F1**, and **`0.9999` weighted OvR ROC-AUC** (`0.9890` best validation accuracy / `0.0412` best validation loss). Across all 17 classes, per-class test accuracy ranged from `0.963` (`G17`) to `0.998` (`G18`).

---

## 2. Required Resources & Prerequisites (To Understand Every Cell & Output)

### Python Libraries & Frameworks
- **PyTorch (`torch`, `torch.nn`, `torch.utils.data`, `Adam`, `CosineAnnealingLR`)**: Defines the 1D CNN architecture, `Dataset`/`DataLoader` batching, GPU training loop, learning-rate scheduling, and `.pt` state-dict checkpointing.
- **SciPy (`scipy.io.loadmat`, `scipy.signal.resample_poly`)**: Reads MATLAB `.mat` files from NinaPro DB7 and performs polyphase rational resampling of `148 Hz` accelerometer streams up to `2000 Hz` to align sample-by-sample with EMG.
- **NumPy & Pandas**: Vectorized array slicing, per-channel standardization, window stacking (`float32`/`int64`), and tabular summary export (`summary_mka_all_splits.csv`).
- **scikit-learn (`train_test_split`, `accuracy_score`, `precision_score`, `recall_score`, `f1_score`, `confusion_matrix`, `roc_auc_score`, `roc_curve`)**: Stratified data splitting and multi-class evaluation metrics (`LabelEncoder` is imported in Cell 1 but unused).
- **Matplotlib & Seaborn (`pyplot`, `gridspec`, `sns.heatmap`)**: Plots training/validation learning curves, raw and row-normalized confusion matrices, one-vs-rest ROC curves, and cross-split summary bar charts.
- **`thop` (`thop.profile`)**: Optional profiler used in `compute_gflops` to count Multiply-Accumulate operations (MACs) and estimate GFLOPs per window. **Note:** `thop` was *not* installed in this Kaggle runtime (`HAS_THOP = False`), so GFLOPs printed as `-1.0`.
- **Standard Utilities (`pathlib`, `tqdm.auto`, `json`, `gc`, `time`, `random`, `copy.deepcopy`, `math.gcd`)**: Filesystem handling, progress bars, metric serialization, memory cleanup, wall-clock timing, and deterministic seeding.

### Dataset & Domain Concepts
- **NinaPro DB7 (Exercise B: `G13`–`G29`)**: A public benchmark of 22 subjects performing 17 isotonic/isometric hand, wrist, and grasping movements (numbered `13` through `29` in `restimulus`; rest class `0` and other exercises are filtered out).
- **Multimodal Sensors (`48` channels vs. `12` EMG-only)**:
  - **12 sEMG channels** sampled at `2000 Hz` (`EMG_FS = 2000`), capturing muscle electrical activity.
  - **36 Accelerometer (ACC) channels** sampled at `148 Hz` (`ACC_FS = 148`, typically 3-axis acceleration across 12 sensor nodes), capturing limb orientation and kinematics.
  - Because `148 Hz` ≠ `2000 Hz`, the notebook upsamples ACC via `resample_poly` to match `len(emg)` and concatenates `[emg, acc]` into a `48`-channel signal. (In `Task_2`, MKA 1D-CNN uses all 48 channels; contrast with EMG-only experiments where `n_channels = 12`.)
- **Sliding Windowing (`400` samples / `200 ms`, stride `200` samples / `100 ms`)**:
  - At `2000 Hz`, `200 ms` = `400` samples and `100 ms` = `200` samples (`50%` overlap between consecutive windows).
  - Each window has shape `(48, 400)` (`channels × time`) and receives a single class label `0..16` via majority vote (`np.bincount`) over the `400` sample labels inside that window.
- **Raw Waveform Learning vs. Hand-Crafted Features**:
  - Feature-based pipelines (like `PaperDNN` in `Task_2`) extract time-domain summaries such as **MAV** (Mean Absolute Value), **ZC** (Zero Crossings), **SSC** (Slope Sign Changes), and **MAVSLP** (Modified Mean Absolute Value Slope) per window.
  - By contrast, `MultiKernelAttention1DCNN` (like `DeepCNN` and `TinyMyo`) ingests the standardized raw `48 × 400` time series directly, letting 1D convolutions learn temporal filters end-to-end.
- **Multi-Kernel Attention 1D-CNN Architecture**:
  - Uses three `_ConvBlock` stages with progressively smaller kernels (`7 → 5 → 3`), capturing wider temporal context in early layers and finer local patterns in deeper layers while downsampling temporal length (`400 → 200 → 100`).
  - Inserts **Squeeze-and-Excitation (SE) channel `AttentionBlock`** layers after stages 1 and 2 (`AdaptiveAvgPool1d(1)` → bottleneck `1×1` Conv1d with reduction ratio `4` → `Sigmoid` channel gates) to dynamically re-weight the most informative feature maps across EMG/ACC channels.
- **Train:Test Split Ratios & MACs / GFLOPs**:
  - The overall `Task_2` benchmark sweeps `90:10`, `80:20`, ..., `10:90`. This notebook runs only `(0.90, 0.10)`, further carving `10%` of the `90%` training pool for validation (`81%` train / `9%` val / `10%` test of total windows).
  - **MACs & GFLOPs**: One Multiply-Accumulate counts as `2` floating-point operations (`FLOPs = 2 × MACs`), divided by `1e9` to give GFLOPs per single `(1, 48, 400)` forward pass.

### Evaluation Metrics & Output Reading Concepts
- **Accuracy & Weighted Precision / Recall / F1**: Accuracy is overall fraction correct; weighted metrics average per-class scores weighted by class support (`test` counts), accounting for the mild class imbalance (`G15` at `4.7%` vs. `G26` at `7.4%`). Note that `recall_w` equals overall `accuracy` mathematically in single-label multi-class classification.
- **Per-Class Accuracy**: Recall on each individual gesture `G13`–`G29`, used in Failure Mode Analysis to pinpoint which gestures are easiest vs. hardest to separate.
- **ROC-AUC (OvR, weighted)**: One-vs-Rest area under the ROC curve computed from softmax probabilities across all 17 classes (`1.0` = perfect probability ranking).
- **Confusion Matrix (Count & Normalised)**: `17 × 17` grid comparing true (rows) vs. predicted (columns) gestures. Strong diagonal = high accuracy; off-diagonal cells identify specific gesture pairs being confused.
- **Learning Curves**: Dual subplots of `train_loss`/`val_loss` and `train_acc`/`val_acc` over epochs; converging curves with minimal gap indicate low overfitting.

### External Reference Documentation
- [PyTorch `nn.Conv1d` & `torch.nn` Documentation](https://pytorch.org/docs/stable/nn.html)
- [PyTorch `CosineAnnealingLR` Scheduler](https://pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.CosineAnnealingLR.html)
- [SciPy `signal.resample_poly` Documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.resample_poly.html)
- [scikit-learn Model Evaluation Metrics](https://scikit-learn.org/stable/modules/model_evaluation.html)
- [thop: PyTorch-OpCounter](https://github.com/Lyken17/pytorch-OpCounter)
- [NinaPro Database 7 (DB7) Official Page](https://ninapro.hevs.ch/instructions/DB7.html)

---

## 3. Complete Cell-by-Cell Explanation & Output Reading Guide

### Cell 0 (Markdown) — Section Header: Imports
- **What this cell does**: Markdown heading `# Imports` introducing the library-loading cell.
- **Observed Output**: None (`imgs=0, widgets=0, errs=[]`).
- **How to read & relate this output**: Structural divider before Cell 1.

---

### Cell 1 (Code, `exec=1`) — Library Imports & Plot Styling
- **What this cell does**:
  - Imports core utilities (`os`, `gc`, `time`, `json`, `warnings`, `Path`, `deepcopy`, `math.gcd`), scientific arrays/dataframes (`numpy`, `pandas`), signal/MAT I/O (`scipy.io`, `scipy.signal.resample_poly`), plotting (`matplotlib`, `gridspec`, `seaborn`), progress bars (`tqdm.auto.tqdm`), PyTorch (`torch`, `nn`, `F`, `Dataset`, `DataLoader`, `Adam`, `CosineAnnealingLR`), and scikit-learn utilities (`train_test_split`, `LabelEncoder`, and classification metrics).
  - Attempts `from thop import profile as thop_profile`, setting `HAS_THOP = True` on success or `HAS_THOP = False` on `ImportError`.
  - Silences Python warnings (`warnings.filterwarnings('ignore')`) and sets global Matplotlib/Seaborn themes (`seaborn-v0_8-darkgrid`, `husl` palette).
- **Observed Output**: No stdout/display output (`imgs=0, widgets=0, errs=[]`).
- **How to read & relate this output**: Silent execution confirms all required packages imported cleanly. Because `gflops_per_window` prints `-1.0` later in Cell 29, we know `HAS_THOP` evaluated to `False` here. Note also that `LabelEncoder` and `gridspec` are imported but never referenced later in the notebook.

---

### Cell 2 (Markdown) — Section Header: Configuration
- **What this cell does**: Markdown heading `# Configuration¶` introducing dataset paths, signal parameters, and training hyperparameters.
- **Observed Output**: None (`imgs=0, widgets=0, errs=[]`).
- **How to read & relate this output**: Structural divider before Cells 3–4.

---

### Cell 3 (Code, `exec=2`) — Kaggle Path Discovery, `Config`, Seeding & Directories
- **What this cell does**:
  - Defines `_find_kaggle_input() -> Path`: checks `/kaggle/input/datasets/rayaanraza1/ninapro-db7` (falling back to `/kaggle/input/ninapro-db7/Dataset` if absent) and recursively searches up to depth `5` for a directory containing subfolders named `subject_*` (case-insensitive).
  - Defines `Config` holding:
    - **Paths**: `CKPT_DIR = /kaggle/working/ckpts_MKA`, `DATA_CACHE_DIR = /kaggle/working/cache_exB`, `PLOT_DIR = /kaggle/working/plots_MKA`, `RESULTS_DIR = /kaggle/working/results_MKA`.
    - **Signal & Dataset**: `SUBJECTS = 1..22`, `EMG_FS = 2000`, `ACC_FS = 148`, `TARGET_FS = 2000`, keys `'emg'`, `'acc'`, `'restimulus'`, gesture range `13..29` (`17` classes).
    - **Windowing**: `WIN_MS = 200` (`WIN_SAMPLES = 400`), `STEP_MS = 100` (`STEP_SAMPLES = 200`).
    - **Splits & Training**: `SPLIT_RATIOS = [(0.90, 0.10)]`, `VAL_FRAC_OF_TRAIN = 0.10`, `MIN_EPOCHS = 100`, `MAX_EPOCHS = 150`, `PATIENCE = 20`, `BATCH_SIZE = 256`, `LR = 1e-3`, `WEIGHT_DECAY = 1e-4`, `NUM_WORKERS = 2`, `SEED = 42`, `DEVICE = cuda` if available else `cpu`.
  - Sets `random`, `np.random`, `torch`, and `torch.cuda` seeds to `42`, creates output directories, and prints device, gesture range, and split ratios.
- **Observed Output**:
  ```text
  Device  : cuda
  Gestures: 13–29 (17 classes)
  Splits  : [(0.9, 0.1)]
  ```
- **How to read & relate this output**: Confirms GPU acceleration (`cuda`) is active and that this notebook is configured strictly for a single `90:10` split across the 17 Exercise B gestures.

---

### Cell 4 (Code, `exec=3`) — Redundant Seed/Directory Verification & Window Printout
- **What this cell does**: Repeats the exact random seed setup and `mkdir` loop from the bottom of Cell 3, then prints the device, window size in samples/ms, step size in samples/ms, and gesture count.
- **Observed Output**:
  ```text
  Device  : cuda
  Win     : 400 samples (200 ms)
  Step    : 200 samples (100 ms)
  Gestures: 13–29 (17 classes)
  ```
- **How to read & relate this output**: Likely left over from splitting an earlier config cell; harmless to re-run and confirms the `400`-sample window with `200`-sample (`50%` overlap) stride.

---

### Cell 5 (Markdown) — Section Header: Data Loading
- **What this cell does**: Markdown heading `# DATA LOADING (EMG + ACC + labels)`.
- **Observed Output**: None (`imgs=0, widgets=0, errs=[]`).
- **How to read & relate this output**: Structural divider before Cell 6.

---

### Cell 6 (Code, `exec=4`) — `EMGAccPreprocessor` Class Definition
- **What this cell does**:
  - Defines `EMGAccPreprocessor` to parse one `.mat` file via `apply(mat_path)`:
    1. Performs case-insensitive key lookup (`_find_key`) for EMG (`'emg'`), ACC (`'acc'` or `'glove'`), and labels (`'restimulus'`, `'stimulus'`, `'label'`, `'labels'`). Raises `KeyError` if EMG or labels are missing.
    2. Casts `emg` to `float32` and flattens `labels` to `int32`.
    3. If `acc` exists and `len(acc) != len(emg)`, computes `up = round((len(emg) / len(acc)) * 148)` and `down = 148`, reduces by `gcd(up, down)`, and resamples along `axis=0` with `resample_poly` to align ACC length to `2000 Hz` EMG; trims or zero-pads any remaining 1–few sample mismatch. If no ACC key exists, creates a `(len(emg), 0)` empty array.
    4. Truncates all arrays to `min(len(emg), len(labels))` and filters strictly to rows where `13 <= labels <= 29`, removing rest (`0`) and non-Exercise-B samples.
- **Observed Output**: No stdout/display output (`imgs=0, widgets=0, errs=[]`).
- **How to read & relate this output**: Defines the per-`.mat` preprocessing logic invoked by `SubjectLoader` in Cell 8. Note that concatenating only filtered gesture rows means transitions between gestures become immediately adjacent in time before windowing.

---

### Cell 7 (Markdown) — Section Header: Subject Loader
- **What this cell does**: Markdown heading `# Subject Loader`.
- **Observed Output**: None (`imgs=0, widgets=0, errs=[]`).
- **How to read & relate this output**: Structural divider before Cell 8.

---

### Cell 8 (Code, `exec=5`) — `SubjectLoader` Class Definition
- **What this cell does**:
  - Defines `SubjectLoader` with caching (`subj_XX_exB.npz` inside `DATA_CACHE_DIR`):
    - `_find_subject_dir(sid)`: Checks `Subject_{sid}`, `subject_{sid}`, `S{sid}`, `s{sid}`, or any subfolder ending with `str(sid)`.
    - `_load_subject(sid)`: Reads all `.mat` files in the subject directory through `EMGAccPreprocessor.apply`, stacking `emg`, `acc`, and `labels` across files.
    - `process_all(subjects)`: Loops over subjects `1..22` with a `tqdm` progress bar; loads existing `.npz` cache if present or processes and saves compressed `.npz` checkpoints (`emg`, `acc`, `labels`, `n_acc_ch`, `n_rows`) followed by `gc.collect()`. Returns `(available_sids, n_acc_ch)`.
    - `build_windows(subjects, n_acc_ch)`: Loads each subject's cached `.npz`, concatenates `sig = [emg, acc]` along channels (`48` total), and slides a window of length `W = 400` with step `S = 200` (`range(0, T - W + 1, S)`). Each window is transposed to `(48, 400)` (`channels × samples`) and assigned the modal label `np.bincount(lbls - 13, minlength=17).argmax()` (`0..16`). Returns `X` (`(N, 48, 400)`, `float32`), `y` (`(N,)`, `int64`), and `n_ch` (`48`).
- **Observed Output**: No stdout/display output (`imgs=0, widgets=0, errs=[]`).
- **How to read & relate this output**: Defines the data-ingestion and windowing pipeline; actually executed inside `main()` in Cell 29.

---

### Cell 9 (Markdown) — Section Header: Normalization
- **What this cell does**: Markdown heading `# Normalization`.
- **Observed Output**: None (`imgs=0, widgets=0, errs=[]`).
- **How to read & relate this output**: Structural divider before Cell 10.

---

### Cell 10 (Code, `exec=6`) — `ChannelNormalizer` Class Definition
- **What this cell does**:
  - Defines `ChannelNormalizer` for z-score standardization per sensor channel across the training set:
    - `fit(X)` computes `mean = X.mean(axis=(0, 2), keepdims=True)` and `std = X.std(axis=(0, 2), keepdims=True) + 1e-8`, producing statistics of shape `(1, 48, 1)` across all training windows (`axis=0`) and all `400` time steps (`axis=2`).
    - `transform(X)` applies `(X - mean) / std`; `fit_transform(X)` chains both.
- **Observed Output**: No stdout/display output (`imgs=0, widgets=0, errs=[]`).
- **How to read & relate this output**: Essential because the `12` sEMG channels (millivolt/microvolt scale) and `36` ACC channels (g-force scale) differ drastically in amplitude; normalizing per channel balances gradient magnitudes across all 48 inputs and prevents scaler leakage when fitted only on `X_train` in Cell 25.

---

### Cell 11 (Markdown) — Section Header: Torch Dataset
- **What this cell does**: Markdown heading `# Torch Dataset`.
- **Observed Output**: None (`imgs=0, widgets=0, errs=[]`).
- **How to read & relate this output**: Structural divider before Cell 12.

---

### Cell 12 (Code, `exec=7`) — `EMGWindowDataset` Class Definition
- **What this cell does**: Subclasses `torch.utils.data.Dataset`, converting NumPy arrays `X` and `y` via `torch.from_numpy(...)` once at initialization and returning `(self.X[idx], self.y[idx])` per item.
- **Observed Output**: No stdout/display output (`imgs=0, widgets=0, errs=[]`).
- **How to read & relate this output**: Thin PyTorch wrapper enabling multi-worker `DataLoader` batching (`BATCH_SIZE = 256`, `NUM_WORKERS = 2`, `pin_memory=True`) in Cell 25.

---

### Cell 13 (Markdown) — Section Header: Model Architecture
- **What this cell does**: Markdown heading `# Multi-Kernel Attention 1D CNN Model`.
- **Observed Output**: None (`imgs=0, widgets=0, errs=[]`).
- **How to read & relate this output**: Structural divider before Cells 14–15.

---

### Cell 14 (Code, `exec=8`) — `_ConvBlock` Building Block
- **What this cell does**:
  - Defines `_ConvBlock(in_ch, out_ch, kernel=3, pool=True)`, a double-convolution 1D block:
    1. `Conv1d(in_ch, out_ch, kernel, padding=kernel // 2, bias=False)` → `BatchNorm1d(out_ch)` → `ReLU(inplace=True)`
    2. `Conv1d(out_ch, out_ch, kernel, padding=kernel // 2, bias=False)` → `BatchNorm1d(out_ch)` → `ReLU(inplace=True)`
    3. Optional `MaxPool1d(2)` when `pool=True` (halving temporal length).
  - Using `padding = kernel // 2` preserves sequence length across odd kernels (`7, 5, 3`) prior to pooling, and `bias=False` avoids redundant bias parameters before `BatchNorm1d`.
- **Observed Output**: No stdout/display output (`imgs=0, widgets=0, errs=[]`).
- **How to read & relate this output**: Reusable convolutional backbone block stacked three times in Cell 15.

---

### Cell 15 (Code, `exec=9`) — `AttentionBlock` & `MultiKernelAttention1DCNN`
- **What this cell does**:
  - Defines `AttentionBlock(in_ch)` (a 1D Squeeze-and-Excitation channel attention module):
    - Squeezes temporal dimension via `AdaptiveAvgPool1d(1)` (`(B, C, L) → (B, C, 1)`).
    - Computes channel weights via `Conv1d(C, C // 4, 1)` → `ReLU` → `Conv1d(C // 4, C, 1)` → `Sigmoid`.
    - Scales input feature maps elementwise (`x * self.attention(x)`).
  - Defines `MultiKernelAttention1DCNN(n_channels, n_classes, dropout=0.3)`:
    - Input `(B, 48, 400)`:
      - Stage 1: `_ConvBlock(48, 64, kernel=7, pool=True)` → `(B, 64, 200)` → `AttentionBlock(64)`
      - Stage 2: `_ConvBlock(64, 128, kernel=5, pool=True)` → `(B, 128, 100)` → `AttentionBlock(128)`
      - Stage 3: `_ConvBlock(128, 256, kernel=3, pool=False)` → `(B, 256, 100)`
    - Global pooling: `AdaptiveAvgPool1d(1).squeeze(-1)` → `(B, 256)`
    - Classifier head: `Linear(256, 128)` → `ReLU` → `Dropout(0.3)` → `Linear(128, 17)` → `(B, 17)` logits.
  - Provides `count_params()` returning total trainable parameters (`515,329`).
- **Observed Output**: No stdout/display output (`imgs=0, widgets=0, errs=[]`).
- **How to read & relate this output**: Notice the name "Multi-Kernel Attention" refers to using **different kernel sizes across sequential stages (`7`, `5`, `3`)** interleaved with **channel attention blocks**, rather than parallel Inception-style branches.

---

### Cell 16 (Markdown) — Section Header: Compute GFLOPs
- **What this cell does**: Markdown heading `# Compute GFLOPs`.
- **Observed Output**: None (`imgs=0, widgets=0, errs=[]`).
- **How to read & relate this output**: Structural divider before Cell 17.

---

### Cell 17 (Code, `exec=10`) — `compute_gflops` Function
- **What this cell does**:
  - Defines `compute_gflops(model, n_channels, win_samples=Config.WIN_SAMPLES)`:
    - If `HAS_THOP` is `True`, runs `thop_profile` on a CPU copy of `model` with dummy tensor `(1, n_channels, win_samples)` and converts MACs to GFLOPs (`macs * 2 / 1e9`).
    - Otherwise returns `-1.0`.
- **Observed Output**: No stdout/display output (`imgs=0, widgets=0, errs=[]`).
- **How to read & relate this output**: Explains why `-1.0000` appears for `GFLOPs/window` in Cell 29—`thop` was unavailable in the environment, so the fallback branch executed cleanly without crashing.

---

### Cell 18 (Markdown) — Section Header: Trainer
- **What this cell does**: Markdown heading `# Trainer`.
- **Observed Output**: None (`imgs=0, widgets=0, errs=[]`).
- **How to read & relate this output**: Structural divider before Cell 19.

---

### Cell 19 (Code, `exec=11`) — `Trainer` Class Definition
- **What this cell does**:
  - Defines `Trainer(model, save_path, n_classes)`:
    - Moves `model` to `Config.DEVICE` (`cuda`) and initializes `self.history` tracking `train_loss`, `val_loss`, `train_acc`, `val_acc`.
    - `_run_epoch(loader, optimizer, criterion)`: Iterates batches, computes cross-entropy loss and top-1 accuracy, performing backprop when `optimizer` is given (`model.train(True)`) or `torch.no_grad()` otherwise (`model.train(False)`).
    - `fit(train_loader, val_loader)`: Uses `Adam(lr=1e-3, weight_decay=1e-4)`, `nn.CrossEntropyLoss()`, and `CosineAnnealingLR(optimizer, T_max=150)` for up to `150` epochs. Saves `state_dict` to `save_path` whenever `vl_loss < best_val_loss` (resetting `patience_cnt = 0`). Prints progress every `10` epochs and only allows early stopping once `epoch >= 100` (`MIN_EPOCHS`) and `patience_cnt >= 20` (`PATIENCE`). Records `self.train_wall`.
- **Observed Output**: No stdout/display output (`imgs=0, widgets=0, errs=[]`).
- **How to read & relate this output**: Guarantees at least 100 epochs of cosine-annealed training while always restoring the checkpoint with lowest validation loss (`best_val_loss`) for final testing.

---

### Cell 20 (Markdown) — Section Header: Evaluator
- **What this cell does**: Markdown heading `# Evaluator`.
- **Observed Output**: None (`imgs=0, widgets=0, errs=[]`).
- **How to read & relate this output**: Structural divider before Cell 21.

---

### Cell 21 (Code, `exec=12`) — `Evaluator` Class Definition
- **What this cell does**:
  - Defines `Evaluator(model_cls, model_kwargs, save_path, n_classes, class_names)`:
    - `_load_model()`: Instantiates a fresh model and loads the best saved `state_dict` from `save_path`, setting `.eval()`.
    - `evaluate(test_loader, split_tag)`: Runs inference over `test_loader` under `torch.no_grad()`, timing `test_wall`, collecting softmax probabilities (`all_proba`) and predictions (`all_preds`), and computing:
      - Overall `accuracy`, per-class accuracy dict (`per_class_acc`), weighted `precision_w`, `recall_w`, `f1_w`, weighted OvR `roc_auc_w`, and `gflops_per_window`.
      - Calls `_plot_confusion` (renders side-by-side raw count & row-normalized `17 × 17` heatmaps with `annot=True`, saved to `cm_90_10.png`) and `_plot_roc` (renders 17 OvR ROC curves with per-class AUC in legend, saved to `roc_90_10.png`).
      - Returns `(metrics, all_true, all_proba)` (note: the signature annotation says `-> dict` even though it actually returns a 3-tuple).
- **Observed Output**: No stdout/display output (`imgs=0, widgets=0, errs=[]`).
- **How to read & relate this output**: Ensures test metrics and diagnostic plots are always computed from the best-validation checkpoint rather than simply the final epoch weights.

---

### Cell 22 (Markdown) — Section Header: Learning-Curve Plotter
- **What this cell does**: Markdown heading `# LEARNING-CURVE PLOTTER`.
- **Observed Output**: None (`imgs=0, widgets=0, errs=[]`).
- **How to read & relate this output**: Structural divider before Cell 23.

---

### Cell 23 (Code, `exec=13`) — `plot_learning_curves` Function
- **What this cell does**: Defines `plot_learning_curves(history, split_tag)`, plotting side-by-side `Train loss` vs. `Val loss` and `Train acc` vs. `Val acc` across epochs (`figsize=(14, 5)`), saving `curves_<tag>.png` at `120` dpi in `Config.PLOT_DIR` and displaying it inline.
- **Observed Output**: No stdout/display output (`imgs=0, widgets=0, errs=[]`).
- **How to read & relate this output**: Called right after `trainer.fit(...)` inside `SplitExperiment.run()` (Cell 25) to produce Figure 1 in Cell 29.

---

### Cell 24 (Markdown) — Section Header: Experiment Runner
- **What this cell does**: Markdown heading `# EXPERIMENT RUNNER (one split ratio)`.
- **Observed Output**: None (`imgs=0, widgets=0, errs=[]`).
- **How to read & relate this output**: Structural divider before Cell 25.

---

### Cell 25 (Code, `exec=14`) — `SplitExperiment` Class Definition
- **What this cell does**:
  - Defines `SplitExperiment(X, y, n_channels, n_classes, class_names)` with `run(train_frac, test_frac)`:
    1. Performs stratified split of `(X, y)` into `(trainval, test)` using `test_size=test_frac` and `random_state=42`.
    2. Performs a second stratified split of `trainval` into `(train, val)` using `test_size=0.10` (`VAL_FRAC_OF_TRAIN`) and `random_state=42`.
    3. Fits `ChannelNormalizer` **only on `X_train`**, then transforms `X_train`, `X_val`, and `X_test`.
    4. Builds `DataLoader` objects (`batch_size=256`, `shuffle=True` for train, `False` for val/test).
    5. Instantiates `MultiKernelAttention1DCNN(n_channels=48, n_classes=17)`, logs parameter count & GFLOPs, trains via `Trainer`, plots learning curves, evaluates via `Evaluator`, augments `metrics` with wall time/params/epochs/sizes, prints formatted metrics, and returns `(metrics, y_true, y_proba)`.
- **Observed Output**: No stdout/display output (`imgs=0, widgets=0, errs=[]`).
- **How to read & relate this output**: Encapsulates the full end-to-end experiment lifecycle for a single split ratio.

---

### Cell 26 (Markdown) — Section Header: Failure Mode Analysis
- **What this cell does**: Markdown heading `# Failure Mode Ananlysis` (sic — typo in original heading).
- **Observed Output**: None (`imgs=0, widgets=0, errs=[]`).
- **How to read & relate this output**: Structural divider before Cell 27.

---

### Cell 27 (Code, `exec=15`) — `analyse_failure_modes` Function
- **What this cell does**:
  - Defines `analyse_failure_modes(all_metrics, class_names)`:
    - Aggregates per-class accuracy across all evaluated splits in `all_metrics`, computes the mean accuracy per gesture, and prints an ASCII bar chart sorted from worst to best.
    - Finds the best split by `f1_w`, prints its summary, and plots a grouped bar chart of `Accuracy` vs. `F1 (weighted)` across splits (`summary_mka_all_splits.png`).
    - Returns the `best` split dict.
- **Observed Output**: No stdout/display output (`imgs=0, widgets=0, errs=[]`).
- **How to read & relate this output**: Designed for multi-split runs; here `all_metrics` contains a single entry (`90:10`), so the ASCII ranking reflects the `90:10` per-class test accuracies directly and the summary bar chart renders a single pair of bars.

---

### Cell 28 (Markdown) — Section Header: Main Function
- **What this cell does**: Markdown heading `# Main function`.
- **Observed Output**: None (`imgs=0, widgets=0, errs=[]`).
- **How to read & relate this output**: Structural divider before Cell 29.

---

### Cell 29 (Code, `exec=16`) — `main()` Execution: Data Prep, Training, Evaluation & Summary
- **What this cell does**:
  - Executes the complete pipeline under `if __name__ == '__main__': main()`:
    1. **Step 1**: Loads all 22 subjects (`SubjectLoader.process_all`), caching each `.npz` file.
    2. **Step 2**: Builds sliding windows (`SubjectLoader.build_windows`), prints dataset dimensions and per-class window distribution.
    3. **Step 3**: Loops over `Config.SPLIT_RATIOS` (`[(0.90, 0.10)]`), runs `SplitExperiment.run(0.90, 0.10)`, and saves `metrics_mka_90_10.json`.
    4. Runs `analyse_failure_modes`, exports `summary_mka_all_splits.csv` (excluding nested `per_class_acc` dict), and prints the final summary table and artifact paths.
- **Observed Output** (`imgs=4, widgets=0, errs=[]`):
  - **Step 1 (Subjects 01–22)**: All 22 subjects loaded and cached (`601,704` rows for Subject 22 up to `1,043,164` rows for Subject 11); `Available subjects: [1..22]`, `ACC channels: 36`.
  - **Step 2 (Windowed Dataset)**:
    - `Total windows: 87,614`, `Input channels: 48 (EMG=12, ACC=36)`, `Window size: 400 samples (200 ms)`, `Classes: 17 → ['G13'..'G29']`.
    - Per-class counts: `G13`: `4,701` (`5.4%`), `G14`: `4,298` (`4.9%`), `G15`: `4,150` (`4.7%`), `G16`: `5,088` (`5.8%`), `G17`: `4,374` (`5.0%`), `G18`: `4,898` (`5.6%`), `G19`: `5,070` (`5.8%`), `G20`: `4,873` (`5.6%`), `G21`: `5,090` (`5.8%`), `G22`: `5,348` (`6.1%`), `G23`: `5,248` (`6.0%`), `G24`: `6,457` (`7.4%`), `G25`: `5,463` (`6.2%`), `G26`: `6,465` (`7.4%`), `G27`: `5,225` (`6.0%`), `G28`: `5,399` (`6.2%`), `G29`: `5,467` (`6.2%`).
  - **Step 3 (`90:10` Split Training)**:
    - `Sizes train=70,966  val=7,886  test=8,762`
    - `Multi-Kernel Attention 1D CNN params : 515,329`
    - `GFLOPs/window  : -1.0000  (input 48×400)`
    - Training trajectory (logged every 10 epochs):
      - Epoch 10: `train_loss=0.3637 train_acc=0.8683  val_loss=0.3103 val_acc=0.8824`
      - Epoch 20: `train_loss=0.2575 train_acc=0.9048  val_loss=0.2601 val_acc=0.9011`
      - Epoch 30: `train_loss=0.2038 train_acc=0.9258  val_loss=0.1862 val_acc=0.9278`
      - Epoch 40: `train_loss=0.1725 train_acc=0.9373  val_loss=0.1808 val_acc=0.9376`
      - Epoch 50: `train_loss=0.1388 train_acc=0.9489  val_loss=0.1451 val_acc=0.9472`
      - Epoch 60: `train_loss=0.1244 train_acc=0.9562  val_loss=0.1170 val_acc=0.9609`
      - Epoch 70: `train_loss=0.0946 train_acc=0.9659  val_loss=0.0948 val_acc=0.9679`
      - Epoch 80: `train_loss=0.0790 train_acc=0.9722  val_loss=0.0842 val_acc=0.9710`
      - Epoch 90: `train_loss=0.0597 train_acc=0.9792  val_loss=0.0868 val_acc=0.9712`
      - Epoch 100: `train_loss=0.0428 train_acc=0.9849  val_loss=0.0747 val_acc=0.9770`
      - Epoch 110: `train_loss=0.0273 train_acc=0.9906  val_loss=0.0549 val_acc=0.9831`
      - Epoch 120: `train_loss=0.0199 train_acc=0.9936  val_loss=0.0495 val_acc=0.9857`
      - Epoch 130: `train_loss=0.0130 train_acc=0.9956  val_loss=0.0461 val_acc=0.9877`
      - Epoch 140: `train_loss=0.0101 train_acc=0.9968  val_loss=0.0432 val_acc=0.9882`
      - Epoch 150: `train_loss=0.0094 train_acc=0.9972  val_loss=0.0412 val_acc=0.9890`
    - `Training wall-clock: 2366.6 s | Best val_loss: 0.0412`
  - **Generated Figures (`imgs=4`)**:
    1. `<Figure size 1400x500 with 2 Axes>` (`curves_90_10.png`)
    2. `<Figure size 1800x700 with 4 Axes>` (`cm_90_10.png` — 2 heatmaps + 2 colorbars)
    3. `<Figure size 1000x700 with 1 Axes>` (`roc_90_10.png`)
    4. `<Figure size 1200x500 with 1 Axes>` (`summary_mka_all_splits.png`)
  - **Evaluation Metrics (`90:10`)**:
    - `Accuracy: 0.9872` (`0.987218`), `Precision (W): 0.9873` (`0.987253`), `Recall (W): 0.9872` (`0.987218`), `F1 (W): 0.9872` (`0.987214`), `ROC-AUC (W): 0.9999` (`0.999899`), `Train wall: 2366.6 s` (`2366.598481`), `Test wall: 1.10 s` (`1.099135`), `GFLOPs/win: -1.0000`, `Model saved → mka_1d_cnn_90_10.pt`.
  - **Failure Mode Per-Class Accuracy (worst → best)**:
    - `G17: 0.963`, `G14: 0.977`, `G25: 0.980`, `G16: 0.980`, `G20: 0.982`, `G19: 0.984`, `G23: 0.985`, `G28: 0.987`, `G29: 0.987`, `G27: 0.989`, `G21: 0.990`, `G15: 0.993`, `G26: 0.994`, `G24: 0.995`, `G13: 0.996`, `G22: 0.996`, `G18: 0.998`.
  - **Saved Outputs**: `/kaggle/working/results_MKA/summary_mka_all_splits.csv`, `/kaggle/working/plots_MKA`, `/kaggle/working/ckpts_MKA`.
- **How to read & relate this output**:
  - `val_loss` decreases steadily all the way to epoch `150` (`0.0412`) without triggering early stopping (`PATIENCE=20`), meaning the cosine LR decay helped squeeze extra generalization in epochs `100–150` (`val_acc` rose from `0.9770` to `0.9890`).
  - Test accuracy (`0.9872`) closely matches validation accuracy (`0.9890`), confirming zero overfitting to the validation split.

---

## 4. Important Notes, Caveats & Gotchas

1. **Window-Level Overlapping Split Leakage Risk (Critical Methodological Caveat)**:
   - Sliding windows use `WIN_SAMPLES = 400` (`200 ms`) and `STEP_SAMPLES = 200` (`100 ms`), creating a **`50%` sample overlap** between adjacent windows.
   - `SplitExperiment.run()` calls `train_test_split` randomly across the pooled `87,614` windows from all 22 subjects. Consequently, consecutive overlapping windows from the same gesture repetition—and signals from the same subjects—can land in both training and test sets. This temporal and subject overlap inflates test accuracy (`98.72%`) relative to stricter **repetition-disjoint** or **leave-one-subject-out (LOSO)** protocols.
2. **Hardcoded Kaggle Paths**:
   - `_find_kaggle_input()` and `Config` hardcode `/kaggle/input/datasets/rayaanraza1/ninapro-db7`, `/kaggle/input/ninapro-db7/Dataset`, and `/kaggle/working/...`. Running this notebook locally requires updating `KAGGLE_INPUT` and `KAGGLE_WORKING` in Cell 3 to local workspace directories.
3. **Single-Split Scope vs. Sibling Notebooks**:
   - Although `analyse_failure_modes` and the CSV filename (`summary_mka_all_splits.csv`) use multi-split naming, `Config.SPLIT_RATIOS` here contains **only `(0.90, 0.10)`**. Each split ratio (`90:10` down to `10:90`) is executed in a separate notebook in this folder (rather than looping over all 9 splits in a single notebook).
4. **Missing `thop` → `gflops_per_window = -1.0`**:
   - Because `thop` was not installed in the Kaggle environment (`HAS_THOP = False`), `compute_gflops()` returned the sentinel `-1.0`. Refer to [`../GFLOPs.ipynb`](../GFLOPs.ipynb) for the dedicated FLOPs profiling analysis across Task 2 architectures.
5. **Concatenation Across Gesture Boundaries**:
   - `EMGAccPreprocessor.apply` filters out `restimulus == 0` (rest intervals) before `build_windows` runs. Therefore, windows spanning the boundary between the end of one gesture and the start of the next combine samples from two different movements and take the majority label.
6. **Hardware, Timing & Reproducibility**:
   - Training 150 epochs over `70,966` windows (`48 × 400`) took `2,366.6 s` (~39.4 min) on a Kaggle CUDA GPU (`batch_size=256`); CPU execution would take many hours.
   - Seeds (`SEED = 42`) are set for `random`, `numpy`, and `torch`, though `torch.backends.cudnn.deterministic` is not forced, so minor GPU non-determinism is expected across reruns.
   - Normalization (`ChannelNormalizer`) is properly fit **only on `X_train`** after splitting—no normalization leakage occurs.

---

## 5. Summary of Results & Related Files

### Observed Performance Summary (`90:10` Split)

| Split | Train / Val / Test Windows | Params | Epochs | Accuracy | Precision (W) | Recall (W) | F1 (W) | ROC-AUC (W) | Train Time (s) | Test Time (s) | GFLOPs/win |
|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `90:10` | `70,966` / `7,886` / `8,762` | `515,329` | `150` | `0.987218` | `0.987253` | `0.987218` | `0.987214` | `0.999899` | `2366.60` | `1.10` | `-1.0` *(thop missing)* |

- **Lowest per-class test accuracy**: `G17` (`0.963`), followed by `G14` (`0.977`), `G25` (`0.980`), `G16` (`0.980`).
- **Highest per-class test accuracy**: `G18` (`0.998`), `G22` (`0.996`), `G13` (`0.996`), `G24` (`0.995`).
- *(Note from Task 2 benchmark context in [`../README.md`](../README.md): the sibling `80:20` split nudges slightly higher at `0.9876` weighted F1 in `2,068.9 s`, making `80:20` the overall Task 2 MKA best split.)*

### Related Files & Sibling Notebooks
- **Task 2 Overview & Cross-Model Benchmark**: [`../README.md`](../README.md)
- **Folder README**: [`./readme.md`](./readme.md) *(currently empty placeholder)*
- **Task 2 FLOPs Analysis**: [`../GFLOPs.ipynb`](../GFLOPs.ipynb)
- **Sibling MKA 1D-CNN Split Notebooks (Same Folder)**:
  - [`multi-kernel-attention-1d-cnn-0-80-0-20.ipynb`](./multi-kernel-attention-1d-cnn-0-80-0-20.ipynb) (`80:20`)
  - [`mka-cnn-0-70-0-30.ipynb`](./mka-cnn-0-70-0-30.ipynb) (`70:30`)
  - [`mka-cnn-0-60-0-40.ipynb`](./mka-cnn-0-60-0-40.ipynb) (`60:40`)
  - [`mka-cnn-0-50-0-50.ipynb`](./mka-cnn-0-50-0-50.ipynb) (`50:50`)
  - [`mka-cnn-0-40-0-60.ipynb`](./mka-cnn-0-40-0-60.ipynb) (`40:60`)
  - [`mka-cnn-0-30-0-70.ipynb`](./mka-cnn-0-30-0-70.ipynb) (`30:70`)
  - [`mka-cnn-0-20-0-80.ipynb`](./mka-cnn-0-20-0-80.ipynb) (`20:80`)
  - [`mka-cnn-0-10-0-90.ipynb`](./mka-cnn-0-10-0-90.ipynb) (`10:90`)
