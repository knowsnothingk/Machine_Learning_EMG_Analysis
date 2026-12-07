# Study Notes: `BYOL_DNN_(90_10).ipynb`

| Field | Details |
| :--- | :--- |
| **Notebook** | [`BYOL_DNN_(90_10).ipynb`](./BYOL_DNN_(90_10).ipynb) |
| **Folder** | `Project_Code/SSL_Task4/SSL_With_DNN/` |
| **Dataset / Task** | NinaPro DB7 (22 subjects), Exercise B — 17 hand/wrist gestures (`G13`–`G29`, `restimulus` 13–29), 48 channels (`12` sEMG + `36` ACC), `87,614` sliding windows (`400` samples = 200 ms @ 2000 Hz, stride `200` samples = 100 ms), 17-class gesture recognition |
| **Model / Backbone & SSL Method** | `DNNBackbone` (in-model PyTorch extraction of 6 time-domain features → `336` features → `512 → 256 → 256 → 128` MLP with `BatchNorm1d`, `ReLU`, `Dropout(0.20)`, **404,864** encoder parameters) pretrained via **BYOL** (Bootstrap Your Own Latent — online/target EMA momentum encoder without negative pairs, `pred_dim=256`, `proj_dim=128`, cosine $\tau \in [0.9960, 1.0]$) |
| **Evaluation Split / Protocol** | **90:10** stratified random window-level split (`70,091` train / `8,761` val / `8,762` test windows); evaluated via Linear Probe (`LogisticRegression`), Shallow Heads (`MLP`, `LinearSVC`, `DecisionTree`, `RandomForest`), cosine `k`-NN (`k ∈ {1, 5, 20}`), Label Efficiency (`1%`–`50%` frozen Linear Probe & unfrozen Fine-Tune), Embedding Analysis (`PCA`, `t-SNE`, `UMAP`, Silhouette), and Full Fine-Tuning |
| **Total Cells** | **80 cells** (`Cell 0` to `Cell 79`: **37** Markdown cells + **43** executed Code cells) |
| **Execution Environment** | Kaggle Notebook (`nvidiaTeslaT4` GPU, `cuda`), Python `3.12.12`, Papermill `2.6.0` (total notebook execution: `16,433.99 s` ≈ 4.56 hours) |

---

## 1. Purpose of the Notebook

This notebook implements and benchmarks **BYOL (Bootstrap Your Own Latent)** self-supervised pre-training paired with a **Feed-Forward Deep Neural Network (`DNNBackbone`)** on **NinaPro Database 7 (DB7), Exercise B (gestures `G13`–`G29`)** under the **90:10** split protocol.

Within `Project_Code/SSL_Task4/` and the broader `CSE475_ML` capstone project, Task 4 investigates whether self-supervised representation learning (SSL) can learn useful myoelectric + kinematic representations from **unlabeled** 48-channel sEMG+ACC windows before downstream supervised probing or fine-tuning. Task 4 compares **four SSL algorithms** (`SimCLRv1`, `SimCLRv2`, `BYOL`, and `TNC`) across **four neural backbones**:
1. **`SSL_With_ResNet1D/`** — 1D residual convolutional network operating on raw `(48, 400)` windows.
2. **`SSL_With_CustomCNN/`** — Custom 1D CNN operating on raw `(48, 400)` windows.
3. **`SSL_With_DNN/`** *(this folder)* — Lightweight `DNNBackbone` inspired by Sri-iesaranusorn et al. (2021), which computes 6 classic hand-crafted EMG time-domain feature families (`336` scalars total) inside `forward()` before a 3-hidden-layer MLP (`512 → 256 → 256 → 128`).
4. **`SSL_with_patchTST/`** — Transformer-based masked patching model.

This notebook uses a modular multi-SSL notebook template (`SimCLRv1`, `SimCLRv2`, `BYOL`, `TNC` are all defined), with **`RUN_BYOL = True`** and all other method flags set to `False`. It addresses the practical question: *When BYOL learns purely by aligning an online network to an exponential moving average (EMA) target network on augmented views—without negative pairs—how well does a hand-crafted-feature DNN encode 17 hand/wrist gestures when frozen versus fine-tuned?*

**Main Outcome / Takeaway:**
- **SSL Pre-training**: BYOL trains for all `250` epochs (`11,701.3 s` ≈ `195.0 min`), hitting its lowest validation loss (`0.0787`, cosine-proxy accuracy `0.9803`) early at **Epoch 30**, after which validation loss drifts back up toward `0.105–0.116`. The best validation checkpoint is restored at the end.
- **Frozen Representation Quality Is Weak**: Without negative pairs, BYOL on `336` hand-crafted features struggles to keep the 17 gesture classes linearly or locally separated in the frozen `128`-D embedding space:
  - **Linear Probe**: **33.75%** accuracy (`0.3325` weighted F1, `0.8358` ROC-AUC)
  - **Best Shallow Head (`MLP`)**: **46.22%** accuracy (`0.4601` weighted F1, `0.9032` ROC-AUC)
  - **Cosine `k`-NN (`k=1`)**: **31.98%** accuracy
  - **Silhouette Score**: **`-0.2865`** (negative, indicating heavy cluster overlap across gestures)
- **Full Fine-Tuning Recovers Strong Performance**: Unfreezing the encoder (`lr=1e-4`) and training a linear classifier (`lr=1e-3`) on 100% of the labeled training split boosts accuracy by **+51.78 percentage points** to **85.53%** (`0.8554` weighted F1, `0.9937` ROC-AUC)—though it still trails both the purely supervised `Task_2/DNN` baseline (**92.83%** at 90:10) and `SimCLRv1_DNN` (**86.69%** fine-tune, **75.29%** `k=1` k-NN) as well as convolutional SSL backbones (`ResNet1D` / `CustomCNN` BYOL fine-tuning at **98.68%–98.92%**).

---

## 2. Required Resources & Prerequisites (To Understand Every Cell & Output)

### Python Libraries & Frameworks
- **PyTorch (`torch`, `torch.nn`, `torch.nn.functional`, `torch.utils.data`, `Adam`, `CosineAnnealingLR`, `LambdaLR`)**: Implements GPU (`cuda`) tensor math, memory-mapped `Dataset` / `DataLoader` pipelines, `DNNBackbone`, all four SSL model classes, differentiable hand-crafted feature extraction, FFT-based frequency masking (`torch.fft.rfft`/`irfft`), gradient accumulation, and fine-tuning.
- **NumPy (`numpy`)**: Uses memory-mapped `.npy` arrays (`np.load(..., mmap_mode='r')` and `np.lib.format.open_memmap`) so ~6.7 GB of windowed raw and normalized arrays are streamed from disk without overflowing Kaggle CPU RAM.
- **SciPy (`scipy.io.loadmat`, `scipy.signal.resample_poly`)**: Reads MATLAB `.mat` files from NinaPro DB7 and resamples 148 Hz accelerometer signals to match 2000 Hz sEMG via polyphase filtering.
- **scikit-learn (`StratifiedShuffleSplit`, `StandardScaler`, `LogisticRegression`, `LinearSVC`, `DecisionTreeClassifier`, `RandomForestClassifier`, `MLPClassifier`, `KNeighborsClassifier`, `PCA`, `TSNE`, `silhouette_score`, classification/ROC metrics)**: Drives stratified splitting, leakage-free feature scaling, all frozen-feature probes, 2D dimensionality reduction, and evaluation scoring.
- **UMAP (`umap.UMAP`)**: Optional non-linear manifold projection (`HAS_UMAP = True` in this Kaggle runtime).
- **Pandas, Matplotlib (`Agg` headless backend), Seaborn, `tqdm.auto`, `IPython.display`**: Tabular summaries, saved high-DPI PNG figures, progress bars, and inline image rendering.

### Dataset & Domain Concepts
- **NinaPro DB7 (Exercise B, Gestures `G13`–`G29`)**:
  - Contains recordings from **22 subjects** (`Subject_1` through `Subject_22`), combining **12 surface EMG (sEMG) channels** sampled at `2000 Hz` with **36 accelerometer (ACC) channels** (tri-axial `x/y/z` sensors) sampled at `148 Hz`.
  - Accelerometer channels are upsampled to `2000 Hz` and concatenated with EMG to form **48 channels** (`12 EMG + 36 ACC`).
  - Only samples where `restimulus` is between `13` and `29` (inclusive) are kept, representing **17 isometric/isotonic hand and wrist gestures** (internally zero-indexed to `0`–`16`, named `G13`–`G29`).
- **Sliding Window Segmentation**:
  - Continuous per-subject signals are sliced into **400-sample windows** (`200 ms` at `2000 Hz`) with a **200-sample stride** (`100 ms`), yielding **50% overlap** between consecutive windows and **87,614** total windows of shape `(48, 400)`.
  - Each window receives a single gesture label via **majority vote** (`np.bincount(...).argmax()`).
- **In-Model Hand-Crafted Feature Extraction (`_extract_features_torch`) & `DNNBackbone`**:
  - Unlike 1D CNN backbones that process raw `(B, 48, 400)` waveforms with learnable convolutional filters, `DNNBackbone` computes **6 deterministic time-domain feature families** per channel inside `forward()` using PyTorch tensor ops:
    1. **RMS** (Root Mean Square): $\sqrt{\frac{1}{L}\sum x^2}$ (`1` value/ch).
    2. **MAV** (Mean Absolute Value): $\frac{1}{L}\sum |x|$ (`1` value/ch).
    3. **MAVSLP** (MAV Slope): Splits `L=400` into `3` sub-segments (`seg = 133`) and takes adjacent MAV differences (`2` values/ch).
    4. **ZC** (Zero Crossings): Count of sign changes with step magnitude $\ge T = 10^{-8}$ (`1` value/ch).
    5. **SSC** (Slope Sign Changes): Count of local extrema where adjacent differences exceed $T = 10^{-8}$ (`1` value/ch).
    6. **WL** (Waveform Length): $\sum |x[t+1] - x[t]|$ (`1` value/ch).
  - Total feature dimensionality: $48 \text{ channels} \times 7 \text{ scalars/channel} = \mathbf{336\text{ features}}$.
  - Those `336` features pass through `[Linear → BatchNorm1d → ReLU → Dropout(0.20)]` with hidden widths `512 → 256 → 256`, followed by `Linear(256, 128) → BatchNorm1d(128)`, producing a `128`-D embedding (`404,864` parameters).
- **Signal Augmentations (`Aug.weak` vs. `Aug.strong`)**:
  - **Weak view** (used as `aug1` in BYOL): Gaussian jitter ($\sigma = 0.03$) + per-channel amplitude scaling ($\sigma = 0.08$).
  - **Strong view** (used as `aug2` in BYOL): Gaussian jitter ($\sigma = 0.05$) + scaling ($\sigma = 0.15$) + random time shift ($\pm 10\%$) + contiguous time masking (`10%` zeroed) + channel dropout ($p = 0.10$) + FFT frequency masking (`5%` bins zeroed).
- **Self-Supervised Objectives Defined in This Notebook**:
  - **BYOL (Active — `RUN_BYOL = True`)**: Trains without negative samples using two asymmetric branches:
    - **Online branch** (updated by gradient descent): `online_enc` (`DNNBackbone`) → `online_proj` (2-layer MLP with BN) → `predictor` (2-layer MLP, hidden dim `256`, no final BN).
    - **Target branch** (no gradient, updated by EMA): `target_enc` → `target_proj` (no predictor). Target weights $\xi$ track online weights $\theta$ via $\xi \leftarrow \tau \xi + (1 - \tau)\theta$, where $\tau$ follows a cosine schedule from `0.9960` to `1.0`.
    - **Symmetric Loss**: Given weak view $x_1$ and strong view $x_2$, minimizes $\frac{1}{2}\big[\mathcal{L}(p_1, \text{sg}(z_2)) + \mathcal{L}(p_2, \text{sg}(z_1))\big]$, where $\mathcal{L}(p, z) = 2 - 2\cos(p, z) = \|\hat{p} - \hat{z}\|_2^2$.
  - **Inactive Models Included in the Template**:
    - **SimCLR v1** (`RUN_SIMCLR = False`): Contrastive NT-Xent loss across `2N` augmented views with temperature `0.07`.
    - **SimCLRv2** (`RUN_SIMCLRV2 = False`): Deeper 3-layer projection head (`ft_proj_selector=1`) plus knowledge distillation helper (`distill_fine_tune`).
    - **TNC** (`RUN_TNC = False`): Temporal Neighbourhood Coding (`TNCTemporalDS`) pairing nearby windows ($\pm 5$ steps = $\pm 500\text{ ms}$) against distant negatives via a binary discriminator.
- **Downstream Evaluation Probes**:
  - **Frozen Feature Probes**: Keep `online_enc` weights fixed and evaluate representation quality via Linear Probe (`LogisticRegression` with validation $C$-tuning), Shallow Heads (`MLPClassifier`, `LinearSVC`, `DecisionTreeClassifier`, `RandomForestClassifier`), Cosine `k`-NN (`k = 1, 5, 20`), and Linear Label Efficiency (`1%` to `50%` labeled subsets).
  - **Unfrozen Fine-Tuning**: Attaches `nn.Linear(128, 17)` and trains the entire `online_enc` (`lr = 1e-4`) + head (`lr = 1e-3`) end-to-end on `1%`–`50%` and `100%` of the labeled training split.

### Evaluation Metrics & Output Reading Concepts
- **BYOL Pretext Loss & Cosine-Proxy Accuracy**: Loss lies in $[0, 4]$ (`0` = perfect alignment, `2` = orthogonal, `4` = opposite). The logged `train_acc` / `val_acc` in BYOL is $(\cos + 1)/2 \in [0, 1]$, **not** a classification accuracy—high values (e.g., `0.98`) simply show that the predictor matches the EMA target projection, which can happen even if representations lack strong class discrimination.
- **Accuracy, Weighted Precision / Recall / F1**: `Accuracy` is the overall fraction of test windows classified correctly (`Recall (weighted)` equals accuracy in single-label multiclass tasks). `Weighted F1` accounts for slight gesture class imbalances (`415` to `647` test windows per class).
- **ROC-AUC (One-vs-Rest, Weighted)**: Measures ranking/calibration quality across all 17 gestures using predicted class probabilities (`NaN` for `LinearSVC`, which lacks `predict_proba`).
- **Silhouette Score**: Ranges from `-1` to `+1` on frozen `128`-D test embeddings; negative values indicate overlapping class clusters in Euclidean embedding space.
- **GFLOPs**: Estimated via forward hooks on `Conv1d`, `Linear`, and `BatchNorm1d` layers for a single `(1, 48, 400)` forward pass through `encode()`.

### Helpful External Reference Links
- [PyTorch `torch.nn` Documentation](https://pytorch.org/docs/stable/nn.html) — `Linear`, `BatchNorm1d`, `Dropout`, `CrossEntropyLoss`, `kaiming_uniform_`
- [PyTorch `torch.optim` Documentation](https://pytorch.org/docs/stable/optim.html) — `Adam`, `CosineAnnealingLR`, `LambdaLR`
- [scikit-learn API Reference](https://scikit-learn.org/stable/api/index.html) & [Model Evaluation Guide](https://scikit-learn.org/stable/modules/model_evaluation.html) — `LogisticRegression`, `LinearSVC`, `RandomForestClassifier`, `MLPClassifier`, `KNeighborsClassifier`, `PCA`, `TSNE`, `silhouette_score`, `roc_auc_score`
- [SciPy Signal & File I/O Reference](https://docs.scipy.org/doc/scipy/reference/signal.html) — `scipy.signal.resample_poly`, `scipy.io.loadmat`
- [UMAP Documentation](https://umap-learn.readthedocs.io/) — Uniform Manifold Approximation and Projection
- [NinaPro Database 7 (DB7) Official Documentation](https://ninapro.hevs.ch/instructions/DB7.html)
- [BYOL Paper (Grill et al., NeurIPS 2020)](https://arxiv.org/abs/2006.07733) — *Bootstrap Your Own Latent: A New Approach to Self-Supervised Learning*
- [SimCLR v1 Paper (Chen et al., ICML 2020)](https://arxiv.org/abs/2002.05709) & [SimCLR v2 Paper (Chen et al., NeurIPS 2020)](https://arxiv.org/abs/2006.10029)
- [TNC Paper (Tonekaboni et al., ICLR 2021)](https://arxiv.org/abs/2106.00750) — *Unsupervised Representation Learning for Time Series with Temporal Neighborhood Coding*
- [PaperDNN Reference (Sri-iesaranusorn et al., 2021)](https://doi.org/10.3389/fbioe.2021.548357) — *Classification of 41 Hand and Wrist Movements via Surface Electromyogram Using Deep Neural Network*

---

## 3. Complete Cell-by-Cell Explanation & Output Reading Guide

### Cell 0 (Markdown) — Section Header: Imports
- **What this cell does**: Markdown heading `## Imports` marking the start of the dependency setup section.
- **Observed Output**: *None (Markdown cell).*
- **How to read & relate this output**: Structural divider for Cell 1.

---

### Cell 1 (Code, `exec=1`) — Library Imports, Headless Backend & Environment Setup
- **What this cell does**:
  - Imports Python standard utilities (`os`, `gc`, `time`, `json`, `random`, `warnings`, `Path`, `deepcopy`, `gcd`), numerical/signal tools (`numpy`, `pandas`, `scipy.io`, `scipy.signal.resample_poly`), plotting libraries (`matplotlib` configured with `'Agg'` non-interactive backend before importing `pyplot`, plus `seaborn` and `tqdm.auto`).
  - Imports PyTorch (`torch`, `nn`, `F`, `Dataset`, `DataLoader`, `Adam`, `CosineAnnealingLR`) and scikit-learn (`StratifiedShuffleSplit`, classification/clustering/ROC metrics, `LogisticRegression`, `LinearSVC`, `DecisionTreeClassifier`, `RandomForestClassifier`, `MLPClassifier`, `KNeighborsClassifier`, `PCA`, `TSNE`, `label_binarize`).
  - Attempts to import `UMAP` from `umap`, setting `HAS_UMAP = True/False`.
  - Suppresses Python warnings, sets `TF_CPP_MIN_LOG_LEVEL='3'` and `CUDA_MODULE_LOADING='LAZY'`, and configures the `'seaborn-v0_8-darkgrid'` Matplotlib style and `'husl'` Seaborn palette.
- **Observed Output**:
  ```text
  2026-04-07 02:14:10.091901: E external/local_xla/xla/stream_executor/cuda/cuda_fft.cc:467] Unable to register cuFFT factory: ...
  WARNING: All log messages before absl::InitializeLog() is called are written to STDERR
  ... (cuDNN / cuBLAS / computation_placer registration warnings from Kaggle's preloaded XLA/TF runtime)
  UMAP available.
  Imports OK
  ```
- **How to read & relate this output**: The XLA/CUDA plugin messages are harmless stderr noise emitted automatically in Kaggle GPU containers when `umap` or system libraries touch TensorFlow/XLA dependencies; the final two lines (`UMAP available.` and `Imports OK`) confirm that all required libraries—including UMAP—loaded properly.

---

### Cell 2 (Markdown) — Section Header: Model Selection
- **What this cell does**: Markdown heading `## Model Selection`.
- **Observed Output**: *None (Markdown cell).*
- **How to read & relate this output**: Introduces the boolean model-selection switches in Cell 3.

---

### Cell 3 (Code, `exec=2`) — SSL Method Selection Flags (`RUN_BYOL = True`)
- **What this cell does**: Sets four boolean flags controlling which SSL algorithms run later in Cells 63, 65, 67, and 69:
  - `RUN_SIMCLR = False`
  - `RUN_SIMCLRV2 = False`
  - `RUN_BYOL = True`
  - `RUN_TNC = False`
  Builds a `selected` list and raises a `ValueError` if none are `True`.
- **Observed Output**:
  ```text
  Selected models: ['BYOL']
  ```
- **How to read & relate this output**: Confirms that only **BYOL** will be pre-trained and evaluated in this run, while SimCLR v1, SimCLRv2, and TNC cells will print skip messages.

---

### Cell 4 (Markdown) — Section Header: Configuration
- **What this cell does**: Markdown heading `## Configuration`.
- **Observed Output**: *None (Markdown cell).*
- **How to read & relate this output**: Introduces path discovery, hyperparameters, and RNG seeding in Cell 5.

---

### Cell 5 (Code, `exec=3`) — Kaggle Path Discovery, `Config` Class, Seeds & Output Directories
- **What this cell does**:
  - Defines `_find_kaggle_input()`, which recursively searches `/kaggle/input` up to depth `5` for a directory containing `subject_*` folders (defaulting to `/kaggle/input/ninapro-db7/Dataset`).
  - Defines the `Config` namespace containing:
    - **Paths** under `/kaggle/working`: `ckpts_ssl`, `cache_exB`, `splits`, `plots_ssl`, `results_ssl`.
    - **Dataset**: `SUBJECTS = 1..22`, `EMG_FS = 2000`, `ACC_FS = 148`, `TARGET_FS = 2000`, `EMG_KEY = 'emg'`, `ACC_KEY = 'acc'`, `LBL_KEY = 'restimulus'`, `GESTURE_MIN = 13`, `GESTURE_MAX = 29`, `N_CLASSES = 17`, `EMG_CH = 12`.
    - **Windowing**: `WIN_MS = 200` (`WIN_SAMPLES = 400`), `STEP_MS = 100` (`STEP_SAMPLES = 200`).
    - **Encoder / SSL Head Params**: `BASE_FILTERS = 64` (unused template parameter from CNN notebooks), `FEAT_DIM = 128`, `PROJ_DIM = 128`, `PRED_DIM = 256`, `TEMPERATURE = 0.07`.
    - **DNN Backbone**: `ZC_SSC_THRESHOLD = 1e-8`, `MAVSLP_SEGMENTS = 3`, `DNN_HIDDEN = [512, 256, 256]`, `DNN_DROPOUT = 0.20`.
    - **SSL Pre-training**: `SSL_EPOCHS = 250`, `SSL_BATCH = 256`, `SSL_ACCUM = 4` (effective batch = `1024`), `SSL_LR = 3e-4`, `SSL_WARMUP = 10`, `SSL_WD = 1e-4`.
    - **Downstream Fine-Tuning**: `FT_EPOCHS = 100`, `FT_BATCH = 256`, `FT_LR = 1e-3`, `FT_WD = 1e-4`, `FT_PATIENCE = 15`.
    - **Splits**: `TEST_FRAC = 0.10`, `VAL_FRAC = round(0.10 / 0.90, 4) = 0.1111` (meaning 10% of the full dataset goes to test, 10% of full dataset goes to validation, and 80% goes to train—often referred to by the 90:10 train+val : test split naming convention).
    - **Misc**: `SEED = 42`, `NUM_WORKERS = 2`, `DEVICE = 'cuda'` if available.
  - Seeds Python `random`, `numpy`, and `torch` (including `cuda.manual_seed_all`), and creates all five output directories.
- **Observed Output**:
  ```text
  Device      : cuda
  Window      : 400 samples  (200 ms @ 2000 Hz)
  Classes     : 17  (G13-G29)
  SSL epochs  : 250
  ```
- **How to read & relate this output**: Confirms execution on a CUDA GPU with `400`-sample (`200 ms`) windows across `17` gestures (`G13`–`G29`) and a `250`-epoch SSL pre-training budget.

---

### Cell 6 (Markdown) — Section Header: Data Loading & Windowing
- **What this cell does**: Markdown heading `## Data Loading & Windowing`.
- **Observed Output**: *None (Markdown cell).*
- **How to read & relate this output**: Introduces `EMGPreprocessor` and `DataManager` in Cell 7.

---

### Cell 7 (Code, `exec=4`) — `EMGPreprocessor` and Disk-Backed `DataManager`
- **What this cell does**:
  - **`EMGPreprocessor.load(mat_path)`**:
    - Case-insensitively locates `'emg'`, `'acc'` (fallback `'glove'`), and `'restimulus'` (fallbacks `'stimulus'`, `'label'`, `'labels'`) inside a `.mat` file.
    - Converts `emg` to `float32` and `labels` to flattened `int32`.
    - If `acc` length differs from `emg` length, computes integer resampling ratio `up = round(len(emg) / len(acc) * 148)`, `dn = 148`, divides by `gcd(up, dn)`, and applies `resample_poly`, then truncates or zero-pads to match `len(emg)`.
    - Aligns lengths via `min(len(emg), len(labels))` and filters strictly to Exercise B gestures (`13 <= labels <= 29`).
  - **`DataManager`**:
    - `load_all()`: Iterates over Subjects `1..22`. Uses cached `subj_<sid>_exB.npz` files if present; otherwise loads all `.mat` files in each subject folder, stacks EMG/ACC/labels, and saves compressed `.npz` caches to `CACHE_DIR`.
    - `build_windows_to_disk(subjects, n_acc_ch)`: Two-pass memory-safe sliding-window builder (`W=400`, `S=200`). Pass 1 sums window counts across subjects; Pass 2 opens `X_raw.npy` (`float32`, shape `[total_wins, n_ch, 400]`), `y_raw.npy` (`int64`, shape `[total_wins]`), and `X_meta.npy` (`int64`, shape `[total_wins, 2]` storing `[subject_id, sample_offset]`) via `open_memmap`, assigns each window the majority label (`bincount(...).argmax()`), and trims if fewer windows were written.
- **Observed Output**:
  ```text
  Data classes defined.
  ```
- **How to read & relate this output**: Confirms class definitions succeeded; `load_all()` and `build_windows_to_disk()` are invoked later in Cells 53 and 55.

---

### Cell 8 (Markdown) — Augmentation Recipe Table
- **What this cell does**: Documents the asymmetric weak/strong signal augmentation table (`Gaussian Jitter`, `Amplitude Scale`, `Time Shift`, `Time Mask`, `Channel Drop`, `Frequency Mask`) following MoCo-v3 / SimCLR-v2 conventions and notes export to `results_ssl/aug_recipe.json`.
- **Observed Output**: *None (Markdown cell).*
- **How to read & relate this output**: Explains the domain rationale behind each transformation implemented in Cell 9.

---

### Cell 9 (Code, `exec=5`) — `Aug` Signal Augmentation Class & JSON Export
- **What this cell does**:
  - Defines `Aug` with `RECIPE` dictionary:
    - `"weak"`: `[("jitter", {"s": 0.03}), ("scale", {"s": 0.08})]`
    - `"strong"`: `[("jitter", {"s": 0.05}), ("scale", {"s": 0.15}), ("time_shift", {"frac": 0.10}), ("time_mask", {"frac": 0.10}), ("chan_drop", {"p": 0.10}), ("freq_mask", {"frac": 0.05})]`
  - Implements vectorized tensor transformations operating on `(..., C, T)` windows:
    - `jitter`: adds $\mathcal{N}(0, s^2)$ noise.
    - `scale`: multiplies each channel independently by $1 + s \cdot \epsilon$, $\epsilon \sim \mathcal{N}(0, 1)$.
    - `time_shift`: shifts signal horizontally by random $k \in [-\text{frac}\cdot T, +\text{frac}\cdot T]$ with zero-padding.
    - `time_mask`: zeroes out a contiguous slice of width `int(frac * T)` (`40` samples = `20 ms`).
    - `freq_mask`: computes real FFT (`torch.fft.rfft`), zeroes out `max(1, int(frac * F))` contiguous frequency bins (`10` bins out of `201`), and reconstructs via `irfft`.
    - `chan_drop`: independently zeroes entire channels with probability `p = 0.10`.
  - Writes `Aug.RECIPE` to `/kaggle/working/results_ssl/aug_recipe.json`.
- **Observed Output**:
  ```text
  Augmentation recipe saved -> /kaggle/working/results_ssl/aug_recipe.json

  WEAK  view : ['jitter', 'scale']
  STRONG view: ['jitter', 'scale', 'time_shift', 'time_mask', 'chan_drop', 'freq_mask']
  Augmentations defined.
  ```
- **How to read & relate this output**: Confirms the exact weak/strong recipe used by `PairedViewMemmapDS` (and therefore by BYOL in Cell 67) is persisted on disk.

---

### Cell 10 (Markdown) — Memory-Efficient Datasets Note
- **What this cell does**: Explains that dataset classes read from `numpy.memmap` arrays so only the active mini-batch is paged into RAM rather than loading ~6.7 GB into memory at once.
- **Observed Output**: *None (Markdown cell).*
- **How to read & relate this output**: Sets the context for the `MemmapDS` hierarchy in Cell 11.

---

### Cell 11 (Code, `exec=6`) — `MemmapDS`, `LabeledMemmapDS`, `PairedViewMemmapDS` & Worker Init
- **What this cell does**:
  - **`MemmapDS(Dataset)`**: Opens `x_path` and `y_path` in `mmap_mode='r'`, re-opens them inside each DataLoader worker via `_worker_init()` so multi-worker `DataLoader` processes do not share stale file descriptors, and returns `(torch.float32 tensor, int label)`.
  - **`LabeledMemmapDS`**: Returns `(x, torch.tensor(y, dtype=torch.long))` for supervised probing, feature extraction, and fine-tuning.
  - **`PairedViewMemmapDS`**: Defaults `aug1=Aug.weak` and `aug2=Aug.strong`, returning `(aug1(x), aug2(x))` for unlabeled SSL pre-training.
  - **`_worker_init_fn`**: PyTorch `DataLoader` hook calling `ds._worker_init()`.
- **Observed Output**:
  ```text
  Memory-efficient dataset classes defined.
  ```
- **How to read & relate this output**: Note that BYOL in Cell 67 uses `mk_paired`, which instantiates `PairedViewMemmapDS` with its default asymmetric `Aug.weak` + `Aug.strong` views.

---

### Cell 12 (Markdown) — Section Header: Backbone: DNN
- **What this cell does**: Markdown heading `## Backbone: DNN` noting it is shared across all SSL methods.
- **Observed Output**: *None (Markdown cell).*
- **How to read & relate this output**: Introduces the hand-crafted feature extractor (Cell 13) and MLP backbone (Cell 14).

---

### Cell 13 (Code, `exec=7`) — Vectorized PyTorch Feature Extractor (`_extract_features_torch`)
- **What this cell does**: Defines `_extract_features_torch(x, n_segments=3, T=1e-8)` taking a batch `x` of shape `(B, C, L)` (here `(B, 48, 400)`) and computing 6 time-domain EMG/ACC feature types fully in PyTorch (on GPU during training/inference):
  1. `rms`: `(B, C)` — $\sqrt{\text{mean}(x^2)}$ along time.
  2. `mav`: `(B, C)` — $\text{mean}(|x|)$ along time.
  3. `mavslp`: `(B, C, 2)` — divides `L=400` into `3` segments of length `133` (discarding sample `399`), computes segment MAVs, and takes `torch.diff` across segments.
  4. `zc`: `(B, C)` — counts adjacent sign flips `(x[:-1] * x[1:]) < 0` whose jump $|x_t - x_{t+1}| \ge 10^{-8}$.
  5. `ssc`: `(B, C)` — counts strict local peaks/troughs `(d1 * d2) > 0` where at least one adjacent difference has magnitude $\ge 10^{-8}$.
  6. `wl`: `(B, C)` — waveform length $\sum |x_{t+1} - x_t|$.
  Concatenates per-channel features `[rms, mav, mavslp_0, mavslp_1, zc, ssc, wl]` into shape `(B, C * 7)` = `(B, 336)`.
- **Observed Output**: *No stdout/display output.*
- **How to read & relate this output**: This is a crucial architectural detail: because `_extract_features_torch` runs inside `DNNBackbone.forward()` with fixed mathematical formulas (and thresholded indicator counts like `zc`/`ssc` have zero gradients), **no learnable parameters exist prior to the 336-D feature vector**. Consequently, BYOL's augmentations (`time_shift`, `time_mask`, `freq_mask`, `chan_drop`) act on raw `(48, 400)` windows, and `DNNBackbone` only sees their 7 summary statistics per channel.

---

### Cell 14 (Code, `exec=8`) — `DNNBackbone` & Shared `mlp()` Helper
- **What this cell does**:
  - Defines **`DNNBackbone(nn.Module)`**:
    - Computes `n_feat = n_channels * (2 + (n_segments - 1) + 3)` = `48 * 7 = 336`.
    - Builds three hidden blocks from `Config.DNN_HIDDEN = [512, 256, 256]`: each is `Linear(in_d, h) → BatchNorm1d(h) → ReLU(inplace=True) → Dropout(0.20)`.
    - Appends output projection: `Linear(256, 128) → BatchNorm1d(128)` (no ReLU or Dropout on the `128`-D representation).
    - Initializes all `Linear` weights with He Uniform (`kaiming_uniform_`, `nonlinearity='relu'`) and zero biases.
    - Parameter count for `n_ch = 48`: $(336\cdot 512 + 512 + 2\cdot 512) + (512\cdot 256 + 256 + 2\cdot 256) + (256\cdot 256 + 256 + 2\cdot 256) + (256\cdot 128 + 128 + 2\cdot 128) = \mathbf{404,864}$.
  - Defines **`mlp(in_d, hid_d, out_d)`**: `Linear → BatchNorm1d → ReLU → Linear` (used by `SimCLR`, while BYOL defines its own projector/predictor in Cell 21).
- **Observed Output**:
  ```text
  DNNBackbone defined.
  ```
- **How to read & relate this output**: Notice the final `BatchNorm1d(128)` in `DNNBackbone`: every extracted `128`-D representation is already batch-normalized during SSL pre-training before entering downstream probes or projection heads.

---

### Cell 15 (Markdown) — Section Header: SSL Model Definitions
- **What this cell does**: Markdown heading `## SSL Model Definitions`.
- **Observed Output**: *None (Markdown cell).*
- **How to read & relate this output**: Introduces the four SSL model architectures in Cells 16–25.

---

### Cell 16 (Markdown) — Subsection Header: SimCLR
- **What this cell does**: Markdown heading `### SimCLR`.
- **Observed Output**: *None (Markdown cell).*
- **How to read & relate this output**: Introduces `SimCLR` in Cell 17.

---

### Cell 17 (Code, `exec=9`) — `SimCLR` (v1) Class Definition (Inactive Here)
- **What this cell does**: Defines `SimCLR(nn.Module)` with `DNNBackbone(n_ch, 128)` encoder, 2-layer `mlp(128, 256, 128)` projector, temperature `T = 0.07`, `_nt_xent(z1, z2)` computing Normalized Temperature-scaled Cross-Entropy loss over `2N` normalized embeddings (masking diagonal self-similarity with `-1e9`) plus top-1 contrastive accuracy, and `encode(x)` returning `self.encoder(x)`.
- **Observed Output**:
  ```text
  SimCLR v1 defined.
  ```
- **How to read & relate this output**: Defined as part of the shared notebook template; skipped during training because `RUN_SIMCLR = False`.

---

### Cell 18 (Markdown) — Subsection Header: SimCLRv2
- **What this cell does**: Markdown heading `### SimCLRv2`.
- **Observed Output**: *None (Markdown cell).*
- **How to read & relate this output**: Introduces `SimCLRv2` and `distill_fine_tune` in Cell 19.

---

### Cell 19 (Code, `exec=10`) — `SimCLRv2` Class & `distill_fine_tune` Function (Inactive Here)
- **What this cell does**:
  - Defines `SimCLRv2(nn.Module)` with `DNNBackbone(n_ch, 128)`, a 3-layer projection head (`ModuleList` of `128→256→256→128` blocks with `BatchNorm1d` and `ReLU` on blocks 0–1 and `BatchNorm1d` only on block 2), `_nt_xent`, `encode(x)` supporting `ft_proj_selector=1` (returning the output of projection block 0, i.e., `256`-D), and static `distill_loss` (temperature-scaled KL divergence multiplied by $T_{\text{distill}}^2$).
  - Defines `distill_fine_tune(...)` implementing Phase 1 (10-epoch linear teacher head warm-up on frozen features) and Phase 2 (student fine-tuning with blended $(1-\lambda_d)\text{CE} + \lambda_d\text{KD}$ loss and CosineAnnealingLR).
- **Observed Output**:
  ```text
  SimCLRv2 defined.
  ```
- **How to read & relate this output**: Defined for template compatibility across the `SSL_With_DNN` suite; not invoked because `RUN_SIMCLRV2 = False`.

---

### Cell 20 (Markdown) — Subsection Header: BYOL
- **What this cell does**: Markdown heading `### BYOL`.
- **Observed Output**: *None (Markdown cell).*
- **How to read & relate this output**: Introduces the active SSL model (`BYOL`) defined in Cell 21.

---

### Cell 21 (Code, `exec=11`) — `BYOL` Model, Projector/Predictor MLPs & Cosine EMA Schedule (Active Model)
- **What this cell does**:
  - **`_byol_proj_mlp(in_d, hid_d, out_d)`**: Builds `Linear(128, 256) → BatchNorm1d(256) → ReLU → Linear(256, 128) → BatchNorm1d(128)` (following BYOL §3, including trailing `BatchNorm1d` on the projection).
  - **`_byol_pred_mlp(in_d, hid_d, out_d)`**: Builds `Linear(128, pred_dim) → BatchNorm1d(pred_dim) → ReLU → Linear(pred_dim, 128)` (default `pred_dim=64`, though Cell 67 overrides it with `Config.PRED_DIM = 256`).
  - **`BYOL(nn.Module)`**:
    - **Online network** (trainable): `online_enc` (`DNNBackbone`), `online_proj`, and `predictor`.
    - **Target network** (`requires_grad_(False)`): `deepcopy` of `online_enc` and `online_proj` (no predictor).
    - **Cosine EMA update (`_ema_update`)**: Called once per optimizer step from `SSLTrainer._step`; computes $\tau = 1 - (1 - 0.996)\cdot(\cos(\pi k / K) + 1)/2$ and updates `t.data.mul_(tau).add_((1 - tau) * o.data)`.
    - **Symmetric cosine regression loss (`_loss` & `forward`)**: Computes online predictions $p_1, p_2$ and no-grad target projections $z_1, z_2$, then $\frac{1}{2}\big[(2 - 2\cos(p_1, \text{sg}(z_2))) + (2 - 2\cos(p_2, \text{sg}(z_1)))\big]$. Returns `(loss, acc)` where `acc = (cos + 1.0) / 2.0` maps mean cosine similarity $[-1, 1] \to [0, 1]$.
    - **`encode(x)`**: Returns `self.online_enc(x)` (`128`-D) for downstream probing and fine-tuning.
- **Observed Output**:
  ```text
  BYOL defined.
  ```
- **How to read & relate this output**: Defines the exact architecture instantiated in Cell 67 (`online_enc`: `404,864` params, `online_proj`: `128→256→128`, `predictor`: `128→256→128`). Notice there are **no negative pairs** in `BYOL._loss`; collapse prevention relies entirely on the predictor asymmetry, `BatchNorm1d`, and slow EMA target updates.

---

### Cell 22 (Markdown) — Subsection Header: TNCTemporalDS
- **What this cell does**: Markdown heading `### TNCTemporalDS`.
- **Observed Output**: *None (Markdown cell).*
- **How to read & relate this output**: Introduces the temporal neighborhood dataset in Cell 23.

---

### Cell 23 (Code, `exec=12`) — `TNCTemporalDS` Temporal Neighborhood Dataset (Inactive Here)
- **What this cell does**: Defines `TNCTemporalDS(Dataset)` which uses `X_meta.npy` (`[subject_id, sample_offset]`) and binary search (`np.searchsorted`) per subject to sample one temporal positive within `±delta_steps * STEP_SAMPLES` (`±1000` samples = `±500 ms`) and `mc_sample=5` temporal negatives outside that neighborhood, applying `Aug.weak` to each window.
- **Observed Output**:
  ```text
  TNCTemporalDS defined.
  ```
- **How to read & relate this output**: Defined for the shared template; unused in this notebook because `RUN_TNC = False`.

---

### Cell 24 (Markdown) — Subsection Header: TNC — Temporal Neighbourhood Coding
- **What this cell does**: Markdown heading `### TNC — Temporal Neighbourhood Coding`.
- **Observed Output**: *None (Markdown cell).*
- **How to read & relate this output**: Introduces `TNC` in Cell 25.

---

### Cell 25 (Code, `exec=13`) — `TNC` Model Class Definition (Inactive Here)
- **What this cell does**: Defines `TNC(nn.Module)` pairing `DNNBackbone(n_ch, 128)` with a pairwise MLP discriminator `disc` (`256 → 512 → ReLU → Dropout(0.5) → 1`) trained via binary cross-entropy (with optional debiased positive-unlabeled correction via `tau_plus`) to distinguish temporal neighbors from non-neighbors.
- **Observed Output**:
  ```text
  TNC defined.
  ```
- **How to read & relate this output**: Defined for template consistency; skipped because `RUN_TNC = False`.

---

### Cell 26 (Markdown) — Section Header: SSL Trainer
- **What this cell does**: Markdown heading `## SSL Trainer`.
- **Observed Output**: *None (Markdown cell).*
- **How to read & relate this output**: Introduces the unified SSL training loop in Cell 27.

---

### Cell 27 (Code, `exec=14`) — `SSLTrainer` Class (Warmup + Cosine LR, Gradient Accumulation & EMA Hook)
- **What this cell does**:
  - Defines `SSLTrainer(model, name)` managing GPU training (`Adam`, `lr=3e-4`, `weight_decay=1e-4`), gradient accumulation (`accum_steps = Config.SSL_ACCUM = 4`), linear learning-rate warmup over `SSL_WARMUP = 10` epochs (`LambdaLR`), followed by `CosineAnnealingLR(T_max=240, eta_min=1e-6)` for epochs `11..250`.
  - In `_step`, unpacks `inputs = [b.to(Config.DEVICE) for b in batch]`, calls `loss, acc = self.model(*inputs)`, divides `loss` by `accum_steps`, runs `.backward()`, steps optimizer every `accum_steps` batches (or on the final batch of the epoch), and immediately triggers `self.model._ema_update()` when present (which executes for **BYOL**!).
  - Monitors validation loss (`vl` when `val_dl` is provided), saving the best full-model checkpoint to `ckpts_ssl/byol.pt`. **Does not early-stop** (runs all `250` epochs), then reloads the best checkpoint and exports `online_enc.state_dict()` to `ckpts_ssl/byol_encoder_frozen.pt`.
- **Observed Output**:
  ```text
  SSLTrainer defined.
  ```
- **How to read & relate this output**: Sets up the exact pre-training loop executed in Cell 67. Crucially, reloading `self.ckpt` at the end means downstream probes evaluate the **lowest-validation-loss checkpoint** (Epoch 30 for BYOL), not necessarily Epoch 250.

---

### Cell 28 (Markdown) — Section Header: Downstream Evaluation Functions
- **What this cell does**: Markdown heading `## Downstream Evaluation Functions`.
- **Observed Output**: *None (Markdown cell).*
- **How to read & relate this output**: Introduces all helper functions in Cells 29–44.

---

### Cell 29 (Markdown) — Subsection Header: Extract Features
- **What this cell does**: Markdown heading `### Extract Features`.
- **Observed Output**: *None (Markdown cell).*
- **How to read & relate this output**: Introduces `extract_features` in Cell 30.

---

### Cell 30 (Code, `exec=15`) — `extract_features` Utility
- **What this cell does**: Defines `extract_features(model, x_path, y_path, indices, l2_norm=False)`: switches `model` to `.eval()`, runs batched inference (`batch_size=512`, no shuffle) through `model.encode(xb)` under `torch.no_grad()`, stacks features into `(N, 128)` NumPy arrays, and optionally L2-normalizes each row.
- **Observed Output**: *No stdout/display output.*
- **How to read & relate this output**: Used by Linear Probe (`l2_norm=False`), Shallow Heads (`l2_norm=False`), `k`-NN (`l2_norm=True`), Label Efficiency (`l2_norm=False`), and Embedding Plots (`l2_norm=False`).

---

### Cell 31 (Markdown) — Subsection Header: Estimate Gflops
- **What this cell does**: Markdown heading `### Estimate Gflops`.
- **Observed Output**: *None (Markdown cell).*
- **How to read & relate this output**: Introduces `estimate_gflops` in Cell 32.

---

### Cell 32 (Code, `exec=16`) — `estimate_gflops` Forward-Hook Estimator
- **What this cell does**: Registers forward hooks on `nn.Conv1d`, `nn.Linear` (`2 * in * out`), and `nn.BatchNorm1d` (`2 * out.numel()`), runs a single dummy `(1, n_ch, 400)` tensor through `model.encode()`, and returns `total_ops / 1e9`.
- **Observed Output**: *No stdout/display output.*
- **How to read & relate this output**: For `DNNBackbone` (`336→512→256→256→128` + four `BatchNorm1d` layers), hooked ops equal $2(336\cdot 512 + 512\cdot 256 + 256\cdot 256 + 256\cdot 128) + 2(512 + 256 + 256 + 128) = 805,120\text{ FLOPs} \approx \mathbf{0.000805\text{ GFLOPs}}$ (note that operations inside `_extract_features_torch` are unhooked).

---

### Cell 33 (Markdown) — Subsection Header: Linear Probe
- **What this cell does**: Markdown heading `### Linear Probe`.
- **Observed Output**: *None (Markdown cell).*
- **How to read & relate this output**: Introduces `linear_probe` in Cell 34.

---

### Cell 34 (Code, `exec=17`) — `linear_probe` (Frozen Feature Extraction + $C$ Sweep + Multinomial Logistic Regression)
- **What this cell does**:
  - Extracts frozen `128`-D features for train (`70,091`), val (`8,761`), and test (`8,762`), fits `StandardScaler` on train features **only**, and sweeps regularization $C \in \{0.001, 0.01, 0.1, 1.0, 10.0\}$ using `LogisticRegression(max_iter=2000, solver='lbfgs', multi_class='multinomial')` evaluated on validation accuracy (monitoring `ConvergenceWarning`).
  - Retrains `LogisticRegression` at the best $C$ on combined `train + val` standardized features (`78,852` rows) and computes test accuracy, weighted precision/recall/F1, and weighted OvR ROC-AUC.
- **Observed Output**: *No stdout/display output.*
- **How to read & relate this output**: Standard linear separability probe (`[A]` in Cell 73) directly measuring how linearly separable BYOL's frozen `128`-D representations are across the 17 gesture classes.

---

### Cell 35 (Markdown) — Subsection Header: Shallow Heads
- **What this cell does**: Markdown heading `### Shallow Heads`.
- **Observed Output**: *None (Markdown cell).*
- **How to read & relate this output**: Introduces `shallow_heads` in Cell 36.

---

### Cell 36 (Code, `exec=18`) — `shallow_heads` (MLP, LinearSVC, Decision Tree & Random Forest on Frozen Features)
- **What this cell does**: Extracts frozen train/test features, scales with `StandardScaler` fit on train only, and trains four scikit-learn classifiers:
  - `'MLP'`: `MLPClassifier(hidden_layer_sizes=(256, 128), max_iter=300, early_stopping=True, n_iter_no_change=10)`
  - `'SVM'`: `LinearSVC(max_iter=3000, C=1.0)` (no `predict_proba`, so `roc_auc = NaN`)
  - `'DTree'`: `DecisionTreeClassifier(max_depth=20)`
  - `'RF'`: `RandomForestClassifier(n_estimators=100, n_jobs=-1)`
- **Observed Output**: *No stdout/display output.*
- **How to read & relate this output**: Contrasts linear (`LinearSVC`) vs. non-linear (`MLP`, `RF`, `DTree`) classifiers on frozen BYOL embeddings. If `MLP`/`RF` substantially beat Linear Probe/`SVM`, the gesture information is present in the frozen embeddings but encoded non-linearly.

---

### Cell 37 (Markdown) — Subsection Header: KNN
- **What this cell does**: Markdown heading `### KNN`.
- **Observed Output**: *None (Markdown cell).*
- **How to read & relate this output**: Introduces `knn_accuracy` in Cell 38.

---

### Cell 38 (Code, `exec=19`) — `knn_accuracy` (Cosine $k$-NN at $k \in \{1, 5, 20\}$)
- **What this cell does**: Extracts L2-normalized frozen embeddings (`l2_norm=True`) for train and test splits and evaluates `KNeighborsClassifier(n_neighbors=k, metric='cosine')` for `k = 1, 5, 20` on test accuracy (leaving `precision`, `recall`, `f1_w`, `roc_auc` as `NaN`).
- **Observed Output**: *No stdout/display output.*
- **How to read & relate this output**: Non-parametric test of local neighborhood purity in cosine embedding space (`[C]` in Cell 73).

---

### Cell 39 (Markdown) — Subsection Header: Label Efficiency (Linear)
- **What this cell does**: Markdown heading `### Label Efficiency (Linear)`.
- **Observed Output**: *None (Markdown cell).*
- **How to read & relate this output**: Introduces `label_efficiency` in Cell 40.

---

### Cell 40 (Code, `exec=20`) — `label_efficiency` (Frozen Linear Probe at 1%, 5%, 10%, 25%, 50% Labels)
- **What this cell does**: Extracts frozen train/test embeddings once, then for each fraction `frac ∈ (0.01, 0.05, 0.10, 0.25, 0.50)` selects a stratified subset of size `max(34, int(frac * len(y_tr)))`, fits `StandardScaler` on that subset, trains `LogisticRegression(C=1.0, solver='saga', max_iter=2000 if frac<=0.05 else 1000)`, and records test accuracy.
- **Observed Output**: *No stdout/display output.*
- **How to read & relate this output**: Evaluates frozen-feature label efficiency (`[D1]` in Cell 73) under scarce annotation budgets (`700` to `35,045` labeled windows).

---

### Cell 41 (Markdown) — Subsection Header: Label Efficiency (Fine-tuned)
- **What this cell does**: Markdown heading `### Label Efficiency (Fine-tuned)`.
- **Observed Output**: *None (Markdown cell).*
- **How to read & relate this output**: Introduces `label_efficiency_finetune` in Cell 42.

---

### Cell 42 (Code, `exec=21`) — `label_efficiency_finetune` (Unfrozen End-to-End Fine-Tuning at 1%–50% Labels)
- **What this cell does**: For each fraction `frac ∈ (0.01, 0.05, 0.10, 0.25, 0.50)`, draws a stratified subset of `tr_idx` and calls `fine_tune(deepcopy(model), ...)` (Cell 44) using that reduced training subset while keeping the full validation (`8,761`) and test (`8,762`) sets intact.
- **Observed Output**: *No stdout/display output.*
- **How to read & relate this output**: Tests how rapidly BYOL's pretrained `online_enc` adapts when unfrozen under limited labeled data (`[D2]` in Cell 73).

---

### Cell 43 (Markdown) — Subsection Header: Fine-Tuning
- **What this cell does**: Markdown heading `### Fine-Tuning`.
- **Observed Output**: *None (Markdown cell).*
- **How to read & relate this output**: Introduces `fine_tune` in Cell 44.

---

### Cell 44 (Code, `exec=22`) — `fine_tune` (Differential-LR End-to-End Adaptation & Checkpoint Selection)
- **What this cell does**:
  - Attaches a fresh `nn.Linear(feat_dim, n_classes)` classification head onto `model`.
  - Uses `Adam` with differential learning rates (`ENC_LR = 1e-4` for `model.parameters()`, `HEAD_LR = 1e-3` for `head.parameters()`, `weight_decay = 1e-4`) and `CosineAnnealingLR(T_max=100, eta_min=1e-6)`.
  - Trains up to `100` epochs with `WARMUP_EP = 20` (resetting patience `pat = 0` at Epoch 20, then triggering early stopping if validation cross-entropy loss does not improve for `FT_PATIENCE = 15` consecutive epochs).
  - Reloads the lowest-val-loss checkpoint `ckpts_ssl/<name>_ft_<tag>.pt`, evaluates test predictions/probabilities, and returns `(metrics_dict, trues, preds, probas)`.
- **Observed Output**:
  ```text
  Evaluation functions defined.
  ```
- **How to read & relate this output**: Marks completion of all evaluation helper definitions (`Cells 28–44`). Note that `fine_tune` saves separate checkpoints for each label-efficiency split (`le_1pct`..`le_50pct`) and full `90_10`.

---

### Cell 45 (Markdown) — Section Header: Visualisation Functions
- **What this cell does**: Markdown heading `## Visualisation Functions`.
- **Observed Output**: *None (Markdown cell).*
- **How to read & relate this output**: Introduces the 6 plotting helpers in Cells 46–51.

---

### Cell 46 (Code, `exec=23`) — `plot_loss_curves` Function
- **What this cell does**: Plots SSL pre-training train (`solid`) and validation (`dashed`) loss trajectories per trained method and saves `/kaggle/working/plots_ssl/ssl_loss_curves.png` at 150 DPI.
- **Observed Output**: *No stdout/display output.*
- **How to read & relate this output**: Invoked in Cell 71 and regenerated in Cell 78 (`main()`).

---

### Cell 47 (Code, `exec=24`) — `plot_bar_comparison` Function
- **What this cell does**: Filters results to `linear_probe` and `fine_tune` rows and renders a 3-panel grouped bar chart (`accuracy`, `f1_w`, `roc_auc`) saved to `/kaggle/working/plots_ssl/ssl_comparison.png`.
- **Observed Output**: *No stdout/display output.*
- **How to read & relate this output**: Invoked inside `main()` (Cell 78) to visually show the Linear Probe vs. Fine-Tune jump.

---

### Cell 48 (Code, `exec=25`) — `plot_cm` Confusion Matrix Plotter
- **What this cell does**: Computes the 17×17 confusion matrix (`cm`) and row-normalized confusion matrix (`cmn`), plotting them side by side with `seaborn.heatmap` and saving `/kaggle/working/plots_ssl/cm_<tag>.png`.
- **Observed Output**: *No stdout/display output.*
- **How to read & relate this output**: Called in Cell 73 for fine-tuned BYOL predictions (`cm_byol_90_10.png`).

---

### Cell 49 (Code, `exec=26`) — `plot_roc` Multi-Class OvR ROC Curve Plotter
- **What this cell does**: Binarizes ground-truth test labels across the 17 gesture classes and plots 17 One-vs-Rest ROC curves with per-class AUC scores in the legend, saving `/kaggle/working/plots_ssl/roc_<tag>.png`.
- **Observed Output**: *No stdout/display output.*
- **How to read & relate this output**: Called in Cell 73 for fine-tuned BYOL probabilities (`roc_byol_90_10.png`).

---

### Cell 50 (Code, `exec=27`) — `plot_label_efficiency` Function
- **What this cell does**: Plots test accuracy vs. `% Labelled Training Data` (`1%` to `50%`) with solid circle-marked curves for frozen Linear Probe (`le_results`) and dashed square-marked curves for unfrozen Fine-Tune (`ft_le_results`), saving `/kaggle/working/plots_ssl/label_efficiency.png`.
- **Observed Output**: *No stdout/display output.*
- **How to read & relate this output**: Invoked in Cell 75 and again in Cell 78 (`main()`).

---

### Cell 51 (Code, `exec=28`) — `plot_embeddings` (PCA, t-SNE, UMAP & Silhouette Score)
- **What this cell does**: Subsamples up to `n_samples=3000` test embeddings (fixed `SEED=42`), generates three 2D scatter plots colored by gesture (`G13`–`G29`)—**PCA** (`pca_<name>.png`, reporting 2-component explained variance %), **t-SNE** (`perplexity=40`, `tsne_<name>.png`), and **UMAP** (`umap_<name>.png`)—and computes the global **`silhouette_score`** on the subsampled `128`-D features.
- **Observed Output**:
  ```text
  Visualisation functions defined.
  ```
- **How to read & relate this output**: Quantifies and visualizes cluster separation of BYOL's frozen `128`-D representations in Cell 73 (`[E]`) and Cell 78.

---

### Cell 52 (Markdown) — Section Header: Load NinaPro DB7
- **What this cell does**: Markdown heading `## Load NinaPro DB7`.
- **Observed Output**: *None (Markdown cell).*
- **How to read & relate this output**: Introduces Step 1 data loading in Cell 53.

---

### Cell 53 (Code, `exec=29`) — Step 1: Load and Cache All 22 Subjects from NinaPro DB7
- **What this cell does**: Instantiates `DataManager()` and calls `dm.load_all()` to parse `.mat` recordings for Subjects `1..22`, upsample 148 Hz ACC to 2000 Hz, filter to `restimulus ∈ [13, 29]`, and cache `.npz` files in `/kaggle/working/cache_exB/`.
- **Observed Output**:
  ```text
  ======================================================================
    STEP 1 — Load NinaPro DB7 (Exercise B, G13-G29)
  ======================================================================
    S01: 836,278 rows | EMG=12ch ACC=36ch
    S02: 981,857 rows | EMG=12ch ACC=36ch
    S03: 793,505 rows | EMG=12ch ACC=36ch
    S04: 1,030,056 rows | EMG=12ch ACC=36ch
    S05: 727,456 rows | EMG=12ch ACC=36ch
    S06: 791,365 rows | EMG=12ch ACC=36ch
    S07: 633,593 rows | EMG=12ch ACC=36ch
    S08: 740,815 rows | EMG=12ch ACC=36ch
    S09: 802,119 rows | EMG=12ch ACC=36ch
    S10: 723,376 rows | EMG=12ch ACC=36ch
    S11: 1,043,164 rows | EMG=12ch ACC=36ch
    S12: 750,726 rows | EMG=12ch ACC=36ch
    S13: 830,746 rows | EMG=12ch ACC=36ch
    S14: 803,185 rows | EMG=12ch ACC=36ch
    S15: 818,191 rows | EMG=12ch ACC=36ch
    S16: 801,268 rows | EMG=12ch ACC=36ch
    S17: 734,520 rows | EMG=12ch ACC=36ch
    S18: 792,861 rows | EMG=12ch ACC=36ch
    S19: 724,143 rows | EMG=12ch ACC=36ch
    S20: 714,657 rows | EMG=12ch ACC=36ch
    S21: 854,172 rows | EMG=12ch ACC=36ch
    S22: 601,704 rows | EMG=12ch ACC=36ch
    Subjects loaded : [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22]
    ACC channels    : 36
  ```
- **How to read & relate this output**: All 22 subjects loaded cleanly with zero skipped subjects; total filtered samples per subject range from `601,704` (`S22`) to `1,043,164` (`S11`), consistently containing `12` EMG + `36` ACC channels.

---

### Cell 54 (Markdown) — Section Header: Build Sliding Windows → Disk (Memory-Safe)
- **What this cell does**: Markdown note explaining that sliding windows are written directly to `numpy.memmap` files on disk, keeping peak RAM around ~1 GB.
- **Observed Output**: *None (Markdown cell).*
- **How to read & relate this output**: Introduces Step 2 window construction in Cell 55.

---

### Cell 55 (Code, `exec=30`) — Step 2: Build Memory-Mapped Sliding Windows (`87,614 × 48 × 400`)
- **What this cell does**: Runs `dm.build_windows_to_disk(sids, n_acc_ch)` to generate `X_raw.npy`, `y_raw.npy`, and `X_meta.npy`, inspects array shapes via `mmap_mode='r'`, and defines `class_names = ['G13', ..., 'G29']`.
- **Observed Output**:
  ```text
  ======================================================================
    STEP 2 — Build Sliding Windows -> Disk (memory-safe)
  ======================================================================
    Pass 1/2: counting windows...
    Total windows: 87,614  n_ch=48
    Pass 2/2: writing windows to disk...
    Windowed: X=(87614, 48, 400)  y=(87614,)  meta=(87614, 2)
    Windows  : 87,614
    Shape    : (87614, 48, 400)  (N x channels x time)
    Channels : 48  (EMG=12, ACC=36)
    File     : /kaggle/working/splits/X_raw.npy
    Classes  : ['G13', 'G14', 'G15', 'G16', 'G17', 'G18', 'G19', 'G20', 'G21', 'G22', 'G23', 'G24', 'G25', 'G26', 'G27', 'G28', 'G29']
  ```
- **How to read & relate this output**: Confirms exact dataset dimensions: `87,614` windows of `48` channels by `400` time steps (`87,614 × 48 × 400 × 4 bytes ≈ 6.73 GB` uncompressed float32 on disk), matching the dataset size used in `Task_2` benchmarks.

---

### Cell 56 (Markdown) — Section Header: Index-Based Split + Online Normalisation Stats
- **What this cell does**: Explains that splitting uses index arrays only and per-channel normalization mean/std are accumulated online in chunks (peak RAM < 0.5 GB).
- **Observed Output**: *None (Markdown cell).*
- **How to read & relate this output**: Introduces Step 3 in Cell 57.

---

### Cell 57 (Code, `exec=31`) — Step 3: Stratified Window Split & Online Training-Set Z-Score Statistics
- **What this cell does**:
  - Runs two nested `StratifiedShuffleSplit` calls (`SEED=42`): first holds out `TEST_FRAC = 0.10` (`8,762` windows), then splits the remaining `78,852` windows using `VAL_FRAC = 0.1111` into `70,091` train (`~80%`) and `8,761` validation (`~10%`).
  - Saves `tr_idx.npy`, `vl_idx.npy`, `te_idx.npy`, `y_tr.npy`, `y_vl.npy`, and `y_te.npy`.
  - Scans `X_raw[tr_idx]` in `2,000`-window chunks to compute per-channel mean and standard deviation (clamped at variance $\ge 10^{-8}$) on the **training split only**, saving `norm_mean.npy` and `norm_std.npy`.
- **Observed Output**:
  ```text
  ======================================================================
    STEP 3 — Index Split + Online Normalisation
  ======================================================================
    train=70,091  val=8,761  test=8,762
    Computing normalisation stats (online, batch-by-batch)...
    norm_mean range : [-0.9288, 0.9082]
    norm_std range  : [0.0001,  0.4111]
    Split + normalisation stats saved.
  ```
- **How to read & relate this output**: Confirms exact split sizes (`70,091 / 8,761 / 8,762`) and shows wide scale variation across the 48 sensors (`std` spanning `0.0001` on tiny-amplitude sEMG channels up to `0.4111` on accelerometer axes), making per-channel standardization essential before feature extraction and augmentation.

---

### Cell 58 (Markdown) — Section Header: Write Normalised Splits to Disk
- **What this cell does**: Markdown heading `## Write Normalised Splits to Disk`.
- **Observed Output**: *None (Markdown cell).*
- **How to read & relate this output**: Introduces Cell 59's memmap writer.

---

### Cell 59 (Code, `exec=32`) — Write Normalized `X_tr_n.npy`, `X_vl_n.npy`, `X_te_n.npy` Memmaps
- **What this cell does**: Defines `write_normed_split(...)` and materializes standardized `float32` memmap arrays `(X - mean) / std` in chunks of `2,000` rows for train (`X_tr_n.npy`), val (`X_vl_n.npy`), and test (`X_te_n.npy`), creating contiguous index ranges `tr_seq`, `vl_seq`, and `te_seq` (`0..N-1`).
- **Observed Output**:
  ```text
    Written: X_tr_n.npy (70,091 windows)
    Written: X_vl_n.npy (8,761 windows)
    Written: X_te_n.npy (8,762 windows)

    train=70,091  val=8,761  test=8,762
    All normalised splits ready.
  ```
- **How to read & relate this output**: Confirms all three normalized memmap files are safely materialized on disk without normalizing validation or test windows using their own statistics.

---

### Cell 60 (Markdown) — Section Header: DataLoader Factory & Global Accumulators
- **What this cell does**: Markdown heading `## DataLoader Factory & Global Accumulators`.
- **Observed Output**: *None (Markdown cell).*
- **How to read & relate this output**: Introduces Cell 61.

---

### Cell 61 (Code, `exec=33`) — `mk_paired` Factory & Result Accumulator Dictionaries
- **What this cell does**: Defines `mk_paired(x_path, y_path, indices, shuffle=True)` returning a `DataLoader` over `PairedViewMemmapDS` (`Aug.weak` + `Aug.strong`, `batch_size=256`, `drop_last=True`, `pin_memory=True`), and initializes empty global containers (`ssl_models`, `ssl_hist`, `ssl_times`, `all_results`, `le_results`, `ft_le_results`, `ft_cache`, `silhouette_scores`) and label paths `_yp_tr`, `_yp_vl`, `_yp_te`.
- **Observed Output**:
  ```text
  DataLoader factory ready.
    SSL train        : 70,091 windows
    SSL val          : 8,761 windows
    Downstream test  : 8,762 windows
  ```
- **How to read & relate this output**: Confirms exact counts available to SSL pre-training and downstream testing. Note that `mk_paired` enforces asymmetric weak/strong views, which Cell 67 uses directly for BYOL.

---

### Cell 62 (Markdown) — Section Header: SimCLR
- **What this cell does**: Markdown heading `## SimCLR`.
- **Observed Output**: *None (Markdown cell).*
- **How to read & relate this output**: Introduces the conditional SimCLR training block in Cell 63.

---

### Cell 63 (Code, `exec=34`) — Conditional SimCLR Pre-training Block (Skipped)
- **What this cell does**: Checks `if RUN_SIMCLR:`, which evaluates to `False` (set in Cell 3), so SimCLR v1 instantiation and training are bypassed.
- **Observed Output**:
  ```text
  [SimCLR] Skipped (RUN_SIMCLR = False)
  ```
- **How to read & relate this output**: Confirms SimCLR v1 did not execute in this notebook.

---

### Cell 64 (Markdown) — Section Header: SimCLRv2
- **What this cell does**: Markdown heading `## SimCLRv2`.
- **Observed Output**: *None (Markdown cell).*
- **How to read & relate this output**: Introduces Cell 65.

---

### Cell 65 (Code, `exec=35`) — Conditional SimCLRv2 Pre-training Block (Skipped)
- **What this cell does**: Checks `if RUN_SIMCLRV2:`, which evaluates to `False`, bypassing SimCLRv2 pre-training.
- **Observed Output**:
  ```text
  [SimCLRv2] Skipped (RUN_SIMCLRV2 = False)
  ```
- **How to read & relate this output**: Confirms SimCLRv2 did not execute in this notebook.

---

### Cell 66 (Markdown) — Section Header: BYOL
- **What this cell does**: Markdown heading `## BYOL`.
- **Observed Output**: *None (Markdown cell).*
- **How to read & relate this output**: Introduces the active BYOL pre-training execution in Cell 67.

---

### Cell 67 (Code, `exec=36`) — BYOL SSL Pre-Training Execution (250 Epochs, Active)
- **What this cell does**:
  - Instantiates `BYOL(n_ch=48, feat_dim=128, proj_dim=128, pred_dim=256)` (`online_enc` = `404,864` params).
  - Creates asymmetric weak/strong `tr_dl` (`273` batches/epoch with `drop_last=True`) and `vl_dl` (`34` batches/epoch) via `mk_paired`.
  - Computes `steps_per_epoch = (273 + 4 - 1) // 4 = 69` and `total_steps = 69 * 250 = 17,250`, initializing BYOL's cosine EMA momentum schedule (`0.9960 → 1.0`).
  - Trains via `SSLTrainer(m, 'byol').fit(tr_dl, vl_dl)` for 250 epochs and stores the best-val-loss model, history, and wall time in `ssl_models['BYOL']`, `ssl_hist['BYOL']`, `ssl_times['BYOL']`.
- **Observed Output**:
  ```text
  ======================================================================
    BYOL — SSL Pre-training
  ======================================================================
    Online encoder params : 404,864
    Predictor hidden dim  : 256  (proj_dim=128)
    Augmentation          : weak + strong views — both seen by online and target networks
    Effective batch       : 1024  (256 × 4 accum steps)
    EMA τ schedule        : 0.9960 → 1.0  over 17,250 optimizer steps  (69 steps/epoch × 250 epochs)
    [byol] Ep  10  train_loss=0.2943  train_acc=0.9264  lr=3.00e-04  val_loss=0.1860  val_acc=0.9535
    [byol] Ep  20  train_loss=0.1131  train_acc=0.9717  lr=2.99e-04  val_loss=0.0882  val_acc=0.9780
    [byol] Ep  30  train_loss=0.0984  train_acc=0.9754  lr=2.95e-04  val_loss=0.0787  val_acc=0.9803
    [byol] Ep  40  train_loss=0.0930  train_acc=0.9768  lr=2.89e-04  val_loss=0.0829  val_acc=0.9793
    [byol] Ep  50  train_loss=0.0901  train_acc=0.9775  lr=2.80e-04  val_loss=0.0908  val_acc=0.9773
    [byol] Ep  60  train_loss=0.0913  train_acc=0.9772  lr=2.69e-04  val_loss=0.0919  val_acc=0.9770
    [byol] Ep  70  train_loss=0.0934  train_acc=0.9766  lr=2.56e-04  val_loss=0.1080  val_acc=0.9730
    [byol] Ep  80  train_loss=0.0974  train_acc=0.9756  lr=2.42e-04  val_loss=0.1010  val_acc=0.9747
    [byol] Ep  90  train_loss=0.1014  train_acc=0.9746  lr=2.25e-04  val_loss=0.1084  val_acc=0.9729
    [byol] Ep 100  train_loss=0.1052  train_acc=0.9737  lr=2.08e-04  val_loss=0.1139  val_acc=0.9715
    [byol] Ep 110  train_loss=0.1083  train_acc=0.9729  lr=1.89e-04  val_loss=0.1156  val_acc=0.9711
    [byol] Ep 120  train_loss=0.1116  train_acc=0.9721  lr=1.70e-04  val_loss=0.1090  val_acc=0.9728
    [byol] Ep 130  train_loss=0.1135  train_acc=0.9716  lr=1.51e-04  val_loss=0.1112  val_acc=0.9722
    [byol] Ep 140  train_loss=0.1155  train_acc=0.9711  lr=1.31e-04  val_loss=0.1120  val_acc=0.9720
    [byol] Ep 150  train_loss=0.1147  train_acc=0.9713  lr=1.12e-04  val_loss=0.1115  val_acc=0.9721
    [byol] Ep 160  train_loss=0.1148  train_acc=0.9713  lr=9.33e-05  val_loss=0.1036  val_acc=0.9741
    [byol] Ep 170  train_loss=0.1143  train_acc=0.9714  lr=7.58e-05  val_loss=0.1109  val_acc=0.9723
    [byol] Ep 180  train_loss=0.1136  train_acc=0.9716  lr=5.95e-05  val_loss=0.1106  val_acc=0.9723
    [byol] Ep 190  train_loss=0.1136  train_acc=0.9716  lr=4.48e-05  val_loss=0.1048  val_acc=0.9738
    [byol] Ep 200  train_loss=0.1129  train_acc=0.9718  lr=3.19e-05  val_loss=0.1047  val_acc=0.9738
    [byol] Ep 210  train_loss=0.1114  train_acc=0.9721  lr=2.10e-05  val_loss=0.1078  val_acc=0.9731
    [byol] Ep 220  train_loss=0.1119  train_acc=0.9720  lr=1.24e-05  val_loss=0.1042  val_acc=0.9740
    [byol] Ep 230  train_loss=0.1117  train_acc=0.9721  lr=6.09e-06  val_loss=0.1056  val_acc=0.9736
    [byol] Ep 240  train_loss=0.1116  train_acc=0.9721  lr=2.28e-06  val_loss=0.1041  val_acc=0.9740
    [byol] Ep 250  train_loss=0.1119  train_acc=0.9720  lr=1.00e-06  val_loss=0.1051  val_acc=0.9737
    Done in 11701.3s  |  best=0.0787
    Frozen encoder saved -> /kaggle/working/ckpts_ssl/byol_encoder_frozen.pt
  ```
- **How to read & relate this output**: Look closely at the training dynamics:
  1. `val_loss` drops rapidly during the first 30 epochs, hitting its minimum **`0.0787`** (`val_acc = 0.9803`) around **Epoch 30**, while `train_loss` hits its minimum around **Epoch 50** (`0.0901`).
  2. Between Epochs 50 and 140, both `train_loss` (`0.0901 → 0.1155`) and `val_loss` (`0.0908 → 0.1156`) slightly *increase* as $\tau$ ramps closer to `1.0` and the predictor adapts to the moving target before settling around `0.105` val / `0.112` train.
  3. Because `SSLTrainer` restores the best validation checkpoint (`best=0.0787`), downstream evaluations in Cell 73 evaluate the **Epoch ~30 BYOL encoder**, explaining why its frozen representations are under-clustered compared to methods that benefit from sustained contrastive separation.
  4. Note also why `val_loss < train_loss` in early epochs: `Dropout(0.20)` inside `DNNBackbone` is active during `train` (`self.model.train(True)`) and disabled during `val` (`eval` mode), making view prediction cleaner on validation.

---

### Cell 68 (Markdown) — Section Header: TNC
- **What this cell does**: Markdown heading `## TNC`.
- **Observed Output**: *None (Markdown cell).*
- **How to read & relate this output**: Introduces Cell 69.

---

### Cell 69 (Code, `exec=37`) — Conditional TNC Pre-training Block (Skipped)
- **What this cell does**: Checks `if RUN_TNC:`, which evaluates to `False`, bypassing `TNCTemporalDS` creation and TNC training.
- **Observed Output**:
  ```text
  [TNC] Skipped (RUN_TNC = False)
  ```
- **How to read & relate this output**: Confirms TNC did not execute in this notebook.

---

### Cell 70 (Markdown) — Section Header: Plot SSL Pre-training Loss Curves
- **What this cell does**: Markdown heading `## Plot SSL Pre-training Loss Curves`.
- **Observed Output**: *None (Markdown cell).*
- **How to read & relate this output**: Introduces Cell 71.

---

### Cell 71 (Code, `exec=38`) — Save SSL Pre-training Loss Curve Plot
- **What this cell does**: Calls `plot_loss_curves(ssl_hist)` since `ssl_hist` contains `'BYOL'`.
- **Observed Output**:
  ```text
    Saved -> /kaggle/working/plots_ssl/ssl_loss_curves.png
  ```
- **How to read & relate this output**: Writes the 250-epoch train/val BYOL loss plot to disk (later displayed in Cell 79).

---

### Cell 72 (Markdown) — Section Header: Downstream Evaluation
- **What this cell does**: Lists the six downstream evaluation tracks `(A)` Linear Probe, `(B)` Shallow Heads, `(C)` `k`-NN, `(D)` Label-Efficiency Curves, `(E)` Embedding Analysis, and `(F)` Full Fine-Tune.
- **Observed Output**: *None (Markdown cell).*
- **How to read & relate this output**: Outlines the evaluation suite executed in Cell 73.

---

### Cell 73 (Code, `exec=39`) — Step 4: Complete Downstream Evaluation of Pretrained BYOL Encoder
- **What this cell does**: Loops over `ssl_models` (`{'BYOL': m}`), clones the model with `deepcopy`, verifies feature dimension (`fd = 128`), computes GFLOPs, and sequentially executes:
  - `(A)` `linear_probe`
  - `(B)` `shallow_heads` (`MLP`, `SVM`, `DTree`, `RF`)
  - `(C)` `knn_accuracy` (`k=1, 5, 20`)
  - `(D1)` `label_efficiency` (frozen Linear Probe at `1%, 5%, 10%, 25%, 50%`)
  - `(D2)` `label_efficiency_finetune` (unfrozen Fine-Tune at `1%, 5%, 10%, 25%, 50%`)
  - `(E)` `extract_features` + `plot_embeddings` (PCA/t-SNE/UMAP + Silhouette score)
  - `(F)` Full `fine_tune` (`90:10`), saving `cm_byol_90_10.png` and `roc_byol_90_10.png`, and printing the 17-class `classification_report`.
- **Observed Output**:
  - **GFLOPs**: `0.001` (`0.000805` exact).
  - **`[A]` Linear Probe**:
    - `C=0.001`: `val_acc=0.1849` | `C=0.01`: `val_acc=0.2083` | `C=0.1`: `val_acc=0.2655` | `C=1`: `val_acc=0.3179` | `C=10`: `val_acc=0.3389` (with `ConvergenceWarning: lbfgs failed to converge` at `C=10` during validation sweep and again on final `train+val` fit).
    - Test result: `Acc=0.3375`, `F1=0.3325`, `AUC=0.8358`, `best_C=10.0`, `t=446.7s`.
  - **`[B]` Shallow Heads (Frozen Features)**:
    - `MLP`: `Acc=0.4622`, `F1=0.4601`, `AUC=0.9032`, `t=328.8s`
    - `SVM`: `Acc=0.3307`, `F1=0.3185`, `AUC=nan`, `t=296.3s`
    - `DTree`: `Acc=0.2575`, `F1=0.2575`, `AUC=0.6437`, `t=30.0s`
    - `RF`: `Acc=0.3880`, `F1=0.3851`, `AUC=0.8488`, `t=68.5s`
  - **`[C]` Cosine `k`-NN (Frozen L2-Normalized Features)**:
    - `k=1`: `Acc=0.3198` (`t=10.8s`) | `k=5`: `Acc=0.3062` (`t=9.1s`) | `k=20`: `Acc=0.2998` (`t=9.1s`)
  - **`[D1]` Label Efficiency (Frozen Linear Probe — `saga` solver triggered `ConvergenceWarning` on all 5 fractions)**:
    - `1%` (`n=700`): `0.1791` | `5%` (`n=3,504`): `0.2197` | `10%` (`n=7,009`): `0.2302` | `25%` (`n=17,522`): `0.2465` | `50%` (`n=35,045`): `0.2459`
  - **`[D2]` Label Efficiency (Unfrozen Fine-Tune — ran full 100 epochs on every fraction; `pat` never hit 15)**:
    - `1%` (`n=700`): `Acc=0.2003`, `F1=0.1718`, `AUC=0.7086`, `t=112.7s`
    - `5%` (`n=3,504`): `Acc=0.3992`, `F1=0.3975`, `AUC=0.8832`, `t=138.6s`
    - `10%` (`n=7,009`): `Acc=0.4966`, `F1=0.4978`, `AUC=0.9216`, `t=166.8s`
    - `25%` (`n=17,522`): `Acc=0.6335`, `F1=0.6345`, `AUC=0.9602`, `t=261.2s`
    - `50%` (`n=35,045`): `Acc=0.7415`, `F1=0.7422`, `AUC=0.9807`, `t=413.3s`
  - **`[E]` Embedding Analysis**:
    - Saved `pca_byol.png`, `tsne_byol.png`, `umap_byol.png`; **`Silhouette score [BYOL] = -0.2865`**.
  - **`[F]` Full Fine-Tune (`90:10`, 100 epochs, `val_acc`: `0.6038` at Ep 10 → `0.8515` at Ep 100)**:
    - Test result: **`Acc=0.8553`**, **`F1=0.8554`**, **`AUC=0.9937`**, `t=713.5s`.
    - Saved `cm_byol_90_10.png` and `roc_byol_90_10.png`.
    - Per-class F1 highlights across `8,762` test windows: highest on **`G15`** (`0.96`, prec `0.98`, rec `0.94`, support `415`), **`G21`** (`0.89`), **`G23`** (`0.89`), **`G13`/`G14`/`G27`** (`0.88`); lowest on **`G19`** (`0.77`, prec `0.79`, rec `0.75`, support `507`) and **`G20`** (`0.81`). Macro/weighted averages: `0.86` across precision, recall, F1.
- **How to read & relate this output**:
  - The frozen probes tell a consistent story: BYOL's frozen `DNNBackbone` features have weak linear separability (`33.75%`), weak local cosine neighborhoods (`31.98%` at `k=1`), and negative Silhouette (`-0.2865`). Non-linear `shallow_MLP` improves to `46.22%`, confirming some non-linear structure exists, yet still far below contrastive SimCLR (`73.41%` MLP, `75.29%` `k=1`).
  - Once unfrozen, fine-tuning adapts the `336→512→256→256→128` weights to supervised gesture boundaries, jumping `+51.78%` to **`85.53%`** overall accuracy (with per-class difficulty matching supervised `Task_2/DNN`, where `G15` is easiest and `G19` is hardest).

---

### Cell 74 (Markdown) — Section Header: Label-Efficiency Plot
- **What this cell does**: Markdown heading `## Label-Efficiency Plot`.
- **Observed Output**: *None (Markdown cell).*
- **How to read & relate this output**: Introduces Cell 75.

---

### Cell 75 (Code, `exec=40`) — Generate Combined Label-Efficiency Plot
- **What this cell does**: Calls `plot_label_efficiency(le_results, ft_le_results)`.
- **Observed Output**:
  ```text
    Label-efficiency saved -> /kaggle/working/plots_ssl/label_efficiency.png
  ```
- **How to read & relate this output**: Plots both BYOL curves on one axis: the frozen Linear Probe plateau (`17.91%` → `24.59%`) vs. the steep Fine-Tune curve (`20.03%` at 1% → `74.15%` at 50%).

---

### Cell 76 (Markdown) — Section Header: Final Summary & Full Report
- **What this cell does**: Markdown heading `## Final Summary & Full Report`.
- **Observed Output**: *None (Markdown cell).*
- **How to read & relate this output**: Introduces the `main()` reporting function (Cell 77) and its invocation (Cell 78).

---

### Cell 77 (Code, `exec=41`) — `main()` Comprehensive Reporting & Plot Regeneration Function
- **What this cell does**: Defines `main()` with 16 numbered sections (`SECTION 0` through `SECTION 15`) designed to work either from live in-memory globals or from saved disk artifacts (`ssl_results.csv`, `label_efficiency.csv`, `full_report.json`):
  - **Sections 0–1**: Safely reads globals (`all_results`, `le_results`, `ft_le_results`, `silhouette_scores`, `ssl_times`, `ssl_hist`, `ft_cache`) or CSV/JSON fallbacks.
  - **Sections 2–8**: Prints GFLOPs, SSL wall time, Linear Probe, Shallow Heads, `k`-NN, Fine-Tune, and LP-vs-FT comparison tables.
  - **Sections 9–11**: Prints Linear Probe label-efficiency pivot & table, ASCII Silhouette bar chart, and `ft_cache` status.
  - **Section 12**: Regenerates Plot 1 (`ssl_loss_curves.png`), Plot 2 (`ssl_comparison.png`), Plot 3 (`label_efficiency.png`), and Plot 4 (`pca_byol.png`, `tsne_byol.png`, `umap_byol.png`), and checks Plot 5 (`cm_byol_90_10.png`, `roc_byol_90_10.png`).
  - **Sections 13–15**: Prints complete results table, checks expected output filenames on disk (`outputs` checklist), and prints final summary stats.
- **Observed Output**: *No stdout/display output.* (Defines `main()` only; executed in Cell 78.)
- **How to read & relate this output**: Note a minor filename mismatch inside Section 14's checklist (`cm_<method>_main.png` / `roc_<method>_main.png` vs. actual `cm_byol_90_10.png` / `roc_byol_90_10.png` checked in Section 12), and note that `main()` does not itself write `ssl_results.csv`, `label_efficiency.csv`, or `full_report.json`.

---

### Cell 78 (Code, `exec=42`) — Execute `main()` Summary & Plot Regeneration
- **What this cell does**: Calls `main()` to print all 15 summary sections and regenerate Plots 1–4.
- **Observed Output**:
  - **Sections 1–3**: Loaded `9` rows from memory for `['BYOL']`; `GFLOPs = 0.0008` (`0.000805` in Sec 13); SSL pre-training wall time = **`11701.3 s` (`195.0 min`)**.
  - **Sections 4–8**: Confirms Linear Probe `0.3375` vs. Fine-Tune `0.8553` (`Acc Gain = +0.5178`, `F1 Gain = +0.5229`); Best Shallow Head `shallow_MLP = 0.4622`; Best `k`-NN `knn_k1 = 0.3198`.
  - **Sections 9–10**: Prints frozen LP label efficiency (`1%: 0.1791`, `5%: 0.2197`, `10%: 0.2302`, `25%: 0.2465`, `50%: 0.2459`) and Silhouette score **`-0.2865` (`negative — overlapping clusters`)**.
  - **Section 12**: Successfully regenerates `ssl_loss_curves.png`, `ssl_comparison.png`, `label_efficiency.png`, `pca_byol.png`, `tsne_byol.png`, `umap_byol.png`, and verifies `[EXISTS]` for `cm_byol_90_10.png` and `roc_byol_90_10.png`.
  - **Section 14 (Checklist)**: Reports `[✓ EXISTS]` for `aug_recipe.json`, `ssl_loss_curves.png`, `ssl_comparison.png`, `label_efficiency.png`, `pca_byol.png`, `tsne_byol.png`, `umap_byol.png`, and `byol_encoder_frozen.pt`; reports `[✗ MISSING]` for `ssl_results.csv`, `label_efficiency.csv`, `full_report.json`, `cm_byol_main.png`, and `roc_byol_main.png`.
  - **Section 15 (Final Summary)**: `DNN 512→256→256 (404,864 params)`, `Feature dim: 128`, `SSL epochs: 250`, `Classes: 17 (G13–G29)`, `Train/Val/Test: 70,091 / 8,761 / 8,762`; Fine-Tune (`Acc=0.8553`, `F1=0.8554`, `Prec=0.8566`, `Rec=0.8553`, `AUC=0.9937`) vs. Linear Probe (`Acc=0.3375`, `F1=0.3325`, `AUC=0.8358`); `[✓] BYOL`, `[—]` for SimCLR, SimCLRv2, TNC.
- **How to read & relate this output**: Consolidates every numerical result and confirms all 8 PNG plots and the frozen encoder checkpoint exist under `/kaggle/working/` before Cell 79 renders them inline.

---

### Cell 79 (Code, `exec=43`) — Display All Saved Plots Inline
- **What this cell does**: Lists and renders all `.png` files sorted alphabetically in `/kaggle/working/plots_ssl` using `IPython.display.Image`.
- **Observed Output**: Prints `Found 8 plots` and displays 8 inline PNG images:
  1. `CM BYOL 90 10` (`cm_byol_90_10.png`)
  2. `LABEL EFFICIENCY` (`label_efficiency.png`)
  3. `PCA BYOL` (`pca_byol.png`)
  4. `ROC BYOL 90 10` (`roc_byol_90_10.png`)
  5. `SSL COMPARISON` (`ssl_comparison.png`)
  6. `SSL LOSS CURVES` (`ssl_loss_curves.png`)
  7. `TSNE BYOL` (`tsne_byol.png`)
  8. `UMAP BYOL` (`umap_byol.png`)
- **How to read & relate this output**: Visually confirms all generated diagnostic plots from the BYOL run are intact and rendered inside the executed notebook.

---

## 4. Important Notes, Caveats & Gotchas

1. **Window-Level Split & 50%-Overlap Data Leakage (Critical Caveat)**:
   - `DataManager.build_windows_to_disk` slices consecutive `400`-sample (`200 ms`) windows with a `200`-sample (`100 ms`) stride—so **adjacent windows share 50% (200 samples) of identical sensor data**—and Cell 57 then performs a **random stratified split across pooled windows** (`StratifiedShuffleSplit`).
   - Because windows are split randomly rather than by subject (LOSO) or repetition trial, adjacent overlapping windows from the *same* subject and *same* gesture repetition appear in train, val, and test sets. This inflates both SSL fine-tuning (`85.53%`) and downstream probes relative to strict repetition-wise or cross-subject evaluation.
2. **Sample Filtering Boundary Straddling**:
   - `EMGPreprocessor.load` discards rest (`0`) and non-Exercise-B samples *before* concatenating `.mat` files and sliding windows. Windows near gesture transitions can therefore span two separate repetitions, resolved only approximately by majority-vote labeling.
3. **Why BYOL Frozen Representations Underperform on `DNNBackbone` (Collapse & Early Checkpoint Dynamics)**:
   - `_extract_features_torch` compresses each `(48, 400)` window into `336` fixed hand-crafted statistics (where `ZC` and `SSC` are non-differentiable step-counts) before entering `DNNBackbone`. Unlike raw-signal 1D CNNs (`ResNet1D`, `CustomCNN`), the DNN has **no learnable temporal/spatial front-end filters** to adapt during SSL.
   - Without negative pairs, BYOL reached its lowest validation cosine loss (`0.0787`) as early as **Epoch 30** and then drifted upward (`0.1156` by Ep 110), meaning `SSLTrainer` reloaded the Epoch ~30 checkpoint. That early predictor-target alignment yielded heavily overlapping frozen clusters (`Silhouette = -0.2865`, `Linear Probe = 33.75%`, `k=1 k-NN = 31.98%`). By contrast, `SimCLRv1_DNN` (using NT-Xent negative repulsion) retained much better frozen class structure (`75.29%` `k=1`, `73.73%` RF), and BYOL with convolutional backbones achieved `64.16%–66.45%` Linear Probe and `83.11%–83.25%` `k=1` k-NN (see [`../report.md`](../report.md)).
4. **Hardcoded Kaggle Paths & Local Portability**:
   - `Config` assumes `/kaggle/input` and `/kaggle/working`. Running locally requires updating `KAGGLE_INPUT` and `KAGGLE_WORKING` in Cell 5, and `num_workers=2` in `DataLoader` may require `num_workers=0` on some local macOS/Windows setups.
5. **No Early Stopping in SSL Pre-training (`SSLTrainer.fit`)**:
   - Cell 27 initializes and increments `pat` during SSL training, yet never checks `if pat >= ...: break`. Consequently, BYOL always runs all `250` epochs (~`3.25 hours` on Tesla T4), though it still saves and restores the best validation checkpoint (`0.0787`).
6. **Gradient Accumulation Remainder Step**:
   - With `70,091` train windows, `SSL_BATCH=256`, and `drop_last=True`, each epoch has `273` batches (`273 = 68 × 4 + 1`). In `SSLTrainer._step`, the 69th optimizer step of every epoch runs on `(i + 1) == len(loader)` with only **1 batch** while still scaling its loss by `1 / 4`.
7. **Section 14 Output Checklist & Label-Efficiency Table Discrepancies**:
   - In Cell 78 (`main()`), Section 14 marks `ssl_results.csv`, `label_efficiency.csv`, and `full_report.json` as `[✗ MISSING]` because no cell ever writes those three files to `results_ssl/`. It also checks `cm_byol_main.png` / `roc_byol_main.png` even though Cell 73 saved `cm_byol_90_10.png` / `roc_byol_90_10.png` (confirmed `[EXISTS]` in Section 12).
   - Section 9 of `main()` only prints the **frozen Linear Probe** label-efficiency results (`le_results`), omitting `ft_le_results` from the printed table even though `plot_label_efficiency` plots both.
8. **LogisticRegression `ConvergenceWarning` & Missing SVM AUC**:
   - `lbfgs` (`max_iter=2000`) failed to converge at `C=10.0` in Linear Probe, and `saga` (`max_iter=1000/2000`) failed to converge across all 5 fractions in `[D1]` Label Efficiency. Additionally, `LinearSVC` does not expose `predict_proba`, resulting in `roc_auc = NaN` for `shallow_SVM`.
9. **`GFLOPs` Underestimation for `DNNBackbone`**:
   - `estimate_gflops` (`0.000805` GFLOPs) only hooks `Conv1d`, `Linear`, and `BatchNorm1d` modules and ignores arithmetic inside `_extract_features_torch`.
10. **Compute Budget & Reproducibility**:
    - BYOL pre-training alone took `11,701.3 s` (`195.0 min`) and total notebook runtime was `16,433.99 s` (~`4.56 hr`) on a Kaggle NVIDIA Tesla T4 GPU. Seeds are fixed (`SEED=42`), though `torch.backends.cudnn.deterministic = True` is not set.

---

## 5. Summary of Results & Related Files

### Final Metrics Summary (`BYOL` + `DNNBackbone`, `90:10` Split)

**SSL Pre-training Summary (Cell 67):**
- **Best Validation Loss**: `0.0787` (logged at Ep 30, cosine-proxy `val_acc = 0.9803`)
- **Final Epoch (Ep 250)**: `train_loss = 0.1119` (`train_acc = 0.9720`), `val_loss = 0.1051` (`val_acc = 0.9737`)
- **Pre-training Wall Time**: `11,701.3 s` (`195.0 min`) | **Encoder Params**: `404,864` | **GFLOPs**: `0.000805` | **Silhouette Score**: `-0.2865`

**Downstream Evaluation Results (Cells 73 & 78):**

| Evaluation Method | Encoder State | Accuracy | Precision (W) | Recall (W) | F1 (W) | ROC-AUC (W) | Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `linear_probe` (`best_C=10.0`) | Frozen | 0.3375 | 0.3378 | 0.3375 | 0.3325 | 0.8358 | 446.68 |
| `shallow_MLP` | Frozen | **0.4622** | **0.4714** | **0.4622** | **0.4601** | **0.9032** | 328.82 |
| `shallow_SVM` (`LinearSVC`) | Frozen | 0.3307 | 0.3311 | 0.3307 | 0.3185 | — (`NaN`) | 296.27 |
| `shallow_DTree` | Frozen | 0.2575 | 0.2580 | 0.2575 | 0.2575 | 0.6437 | 30.05 |
| `shallow_RF` | Frozen | 0.3880 | 0.3910 | 0.3880 | 0.3851 | 0.8488 | 68.49 |
| `knn_k1` (Cosine) | Frozen | 0.3198 | — | — | — | — | 10.78 |
| `knn_k5` (Cosine) | Frozen | 0.3062 | — | — | — | — | 9.06 |
| `knn_k20` (Cosine) | Frozen | 0.2998 | — | — | — | — | 9.05 |
| **`fine_tune` (Full `90:10`)** | **Unfrozen** | **0.8553** | **0.8566** | **0.8553** | **0.8554** | **0.9937** | 713.53 |

**Label-Efficiency Results (`1%`–`50%` of Training Set, Cell 73):**

| Labeled Fraction | `N` Labeled | Frozen Linear Probe Acc | Fine-Tune Acc | Fine-Tune F1 (W) | Fine-Tune AUC (W) | Fine-Tune Time (s) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1%` | 700 | 0.1791 | 0.2003 | 0.1718 | 0.7086 | 112.7 |
| `5%` | 3,504 | 0.2197 | 0.3992 | 0.3975 | 0.8832 | 138.6 |
| `10%` | 7,009 | 0.2302 | 0.4966 | 0.4978 | 0.9216 | 166.8 |
| `25%` | 17,522 | 0.2465 | 0.6335 | 0.6345 | 0.9602 | 261.2 |
| `50%` | 35,045 | 0.2459 | 0.7415 | 0.7422 | 0.9807 | 413.3 |

### Related Files
- **Task 4 Master Report**: [`../report.md`](../report.md) — Cross-method comparison (`SimCLRv1`, `SimCLRv2`, `BYOL`, `TNC`) across `ResNet1D`, `DNN`, and `CustomCNN`.
- **Sibling `SSL_With_DNN` Notebooks**:
  - [`SimCLRv1_DNN_(90_10).ipynb`](./SimCLRv1_DNN_(90_10).ipynb) ([Study Notes](./SimCLRv1_DNN_(90_10).md)) — SimCLR v1 (NT-Xent) with `DNNBackbone`.
  - [`SimCLRv2_DNN_(90_10).ipynb`](./SimCLRv2_DNN_(90_10).ipynb) — SimCLRv2 (3-layer projector + distillation) with `DNNBackbone`.
  - [`TNC_DNN_(90_10).ipynb`](./TNC_DNN_(90_10).ipynb) — Temporal Neighbourhood Coding with `DNNBackbone`.
- **Same SSL Method (`BYOL`) on Other Backbones**:
  - [`../SSL_With_ResNet1D/BYOL(90_10).ipynb`](../SSL_With_ResNet1D/BYOL(90_10).ipynb) — BYOL with ResNet1D (`0.6416` LP, `0.9868` FT).
  - [`../SSL_With_CustomCNN/BYOL_CustomCNN_(90_10).ipynb`](../SSL_With_CustomCNN/BYOL_CustomCNN_(90_10).ipynb) — BYOL with Custom CNN (`0.6645` LP, `0.9892` FT).
- **Task 2 Supervised DNN Baseline**:
  - [`../../Task_2/DNN/readme.md`](../../Task_2/DNN/readme.md) & [`../../Task_2/DNN/DNN_Paper_90-80_80-20.ipynb`](../../Task_2/DNN/DNN_Paper_90-80_80-20.ipynb) ([Notes](../../Task_2/DNN/DNN_Paper_90-80_80-20.md)) — Supervised `PaperDNN` baseline (`92.83%` at 90:10).
