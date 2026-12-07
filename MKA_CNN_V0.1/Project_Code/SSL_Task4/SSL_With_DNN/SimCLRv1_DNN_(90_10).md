# Study Notes: `SimCLRv1_DNN_(90_10).ipynb`

| Field | Details |
| :--- | :--- |
| **Notebook** | [`SimCLRv1_DNN_(90_10).ipynb`](./SimCLRv1_DNN_(90_10).ipynb) |
| **Folder** | `Project_Code/SSL_Task4/SSL_With_DNN/` |
| **Dataset / Task** | NinaPro DB7 (22 subjects), Exercise B — 17 hand/wrist gestures (`G13`–`G29`, `restimulus` 13–29), 48 channels (`12` sEMG + `36` ACC), `87,614` sliding windows (`400` samples = 200 ms @ 2000 Hz, stride `200` samples = 100 ms), 17-class gesture recognition |
| **Model / Backbone & SSL Method** | `DNNBackbone` (in-model PyTorch extraction of 6 time-domain features → `336` features → `512 → 256 → 256 → 128` MLP with `BatchNorm1d`, `ReLU`, `Dropout(0.20)`, **404,864** encoder parameters) pretrained via **SimCLR v1** (symmetric `strong` / `strong` augmented views, 2-layer `128→256→128` projection head, NT-Xent contrastive loss with temperature $\tau = 0.07$, effective batch `1024`) |
| **Evaluation Split / Protocol** | **90:10** stratified random window-level split (`70,091` train / `8,761` val / `8,762` test windows); evaluated via Linear Probe (`LogisticRegression`), Shallow Heads (`MLP`, `LinearSVC`, `DecisionTree`, `RandomForest`), cosine `k`-NN (`k ∈ {1, 5, 20}`), Label Efficiency (`1%`–`50%` frozen Linear Probe & unfrozen Fine-Tune), Embedding Analysis (`PCA`, `t-SNE`, `UMAP`, Silhouette), and Full Fine-Tuning |
| **Total Cells** | **80 cells** (`Cell 0` to `Cell 79`: **37** Markdown cells + **43** executed Code cells) |
| **Execution Environment** | Kaggle Notebook (`nvidiaTeslaT4` GPU, `cuda`), Python `3.12.12`, Papermill `2.6.0` (total notebook execution: `19,407.21 s` ≈ 5.39 hours) |

---

## 1. Purpose of the Notebook

This notebook implements and benchmarks **SimCLR v1 (Simple Framework for Contrastive Learning of Visual Representations)** paired with a **Feed-Forward Deep Neural Network (`DNNBackbone`)** on **NinaPro Database 7 (DB7), Exercise B (gestures `G13`–`G29`)** under the **90:10** split protocol.

Within `Project_Code/SSL_Task4/` and the broader `CSE475_ML` capstone project, Task 4 investigates how well self-supervised learning (SSL) extracts generalizable sEMG + accelerometer gesture representations from **unlabeled** sliding windows before supervised probing or fine-tuning. Task 4 evaluates **four SSL methods** (`SimCLRv1`, `SimCLRv2`, `BYOL`, `TNC`) across **four neural backbones**:
1. **`SSL_With_ResNet1D/`** — 1D residual CNN operating directly on raw `(48, 400)` waveforms.
2. **`SSL_With_CustomCNN/`** — Custom 1D CNN operating directly on raw `(48, 400)` waveforms.
3. **`SSL_With_DNN/`** *(this folder)* — Lightweight `DNNBackbone` adapted from Sri-iesaranusorn et al. (2021), which extracts 6 hand-crafted EMG time-domain feature types (`336` scalars total) inside `forward()` before feeding a 3-hidden-layer MLP (`512 → 256 → 256 → 128`).
4. **`SSL_with_patchTST/`** — Transformer-based masked patching model.

This notebook uses the shared multi-SSL template (`SimCLRv1`, `SimCLRv2`, `BYOL`, and `TNC` are all defined), with **`RUN_SIMCLR = True`** and all other method flags set to `False`. It specifically evaluates how **contrastive instance discrimination (NT-Xent)** with symmetric strong augmentations shapes the geometry of a hand-crafted-feature MLP backbone when evaluated both **frozen** (linear, non-linear, and nearest-neighbor probes) and **fine-tuned**.

**Main Outcome / Takeaway:**
- **Consistent Contrastive Pre-training**: Over `250` epochs (`14,903.8 s` ≈ `248.4 min`), NT-Xent loss steadily decreases from `3.7968` (`Ep 10`) down to `0.4732` (`Ep 220`, train) and `0.2390` (`Ep 230`, val), reaching a best validation loss of **`0.2281`** and validation top-1 contrastive accuracy of **`0.9489`** (`Ep 250`).
- **Strong Non-Linear & Neighborhood Structure in Frozen Space**: Because NT-Xent pushes different windows apart on the unit hypersphere rather than collapsing representations, SimCLR v1's frozen `128`-D features retain substantially more discriminative structure than non-contrastive BYOL on the same DNN backbone—achieving **`75.29%`** cosine `k=1` nearest-neighbor accuracy, **`73.73%`** Random Forest accuracy, and **`73.41%`** shallow MLP accuracy (`0.9756` ROC-AUC), even though linear separability remains moderate (**`43.12%`** Linear Probe, **`-0.1208`** Silhouette score).
- **Full Fine-Tuning**: Unfreezing the encoder (`lr=1e-4`) alongside a new linear head (`lr=1e-3`) lifts test accuracy by **+43.57 percentage points** to **`86.69%`** (`0.8669` weighted F1, `0.9953` ROC-AUC)—outperforming `BYOL_DNN` (`85.53%`) and `SimCLRv2_DNN` (`86.57%`), though trailing `TNC_DNN` (`90.69%`), the supervised `Task_2/DNN` baseline (`92.83%`), and convolutional SSL backbones (`98.12%–98.33%` for SimCLR v1 on CustomCNN/ResNet1D).

---

## 2. Required Resources & Prerequisites (To Understand Every Cell & Output)

### Python Libraries & Frameworks
- **PyTorch (`torch`, `torch.nn`, `torch.nn.functional`, `torch.utils.data`, `Adam`, `CosineAnnealingLR`, `LambdaLR`)**: Powers GPU (`cuda`) tensor computation, memory-mapped `Dataset` / `DataLoader` pipelines, `DNNBackbone`, all four SSL model classes, differentiable hand-crafted feature extraction, FFT frequency masking (`torch.fft.rfft`/`irfft`), gradient accumulation, and fine-tuning.
- **NumPy (`numpy`)**: Handles memory-mapped `.npy` arrays (`np.load(..., mmap_mode='r')` and `np.lib.format.open_memmap`) so ~6.7 GB of raw/normalized windows stream from disk within Kaggle's RAM ceiling.
- **SciPy (`scipy.io.loadmat`, `scipy.signal.resample_poly`)**: Parses MATLAB `.mat` files from NinaPro DB7 and performs polyphase resampling of 148 Hz accelerometer channels to 2000 Hz.
- **scikit-learn (`StratifiedShuffleSplit`, `StandardScaler`, `LogisticRegression`, `LinearSVC`, `DecisionTreeClassifier`, `RandomForestClassifier`, `MLPClassifier`, `KNeighborsClassifier`, `PCA`, `TSNE`, `silhouette_score`, classification/ROC metrics)**: Implements stratified splitting, leakage-free feature scaling, all downstream probes on frozen embeddings, 2D projections, and metric calculations.
- **UMAP (`umap.UMAP`)**: Optional manifold dimensionality reduction (`HAS_UMAP = True` in the executed Kaggle container).
- **Pandas, Matplotlib (`Agg` non-interactive backend), Seaborn, `tqdm.auto`, `IPython.display`**: Builds result tables, saves high-DPI plots, shows progress bars, and renders inline PNGs.

### Dataset & Domain Concepts
- **NinaPro DB7 (Exercise B, Gestures `G13`–`G29`)**:
  - Covers **22 subjects** (`Subject_1` to `Subject_22`), pairing **12 surface EMG (sEMG) channels** at `2000 Hz` with **36 accelerometer (ACC) channels** (tri-axial `x/y/z` sensors) originally sampled at `148 Hz`.
  - Upsampling ACC to `2000 Hz` and concatenating along the channel axis gives **48 sensor channels** (`12 EMG + 36 ACC`).
  - Filtering to `13 <= restimulus <= 29` isolates **17 isometric/isotonic hand and wrist gestures** (`G13`–`G29`, remapped internally to `0`–`16`).
- **Sliding Window Segmentation**:
  - Continuous per-subject arrays are segmented into **400-sample windows** (`200 ms` at `2000 Hz`) with a **200-sample step** (`100 ms`), creating **50% overlap** between consecutive windows and **87,614** total windows of shape `(48, 400)`.
  - Each window takes its majority sample label via `np.bincount(...).argmax()`.
- **In-Model Hand-Crafted Feature Extraction (`_extract_features_torch`) & `DNNBackbone`**:
  - Unlike 1D CNN backbones that learn temporal convolution filters directly on `(B, 48, 400)` waveforms, `DNNBackbone` computes **6 deterministic time-domain features** per channel at the start of `forward()`:
    1. **RMS** (Root Mean Square): $\sqrt{\frac{1}{L}\sum x^2}$ (`1` value/ch).
    2. **MAV** (Mean Absolute Value): $\frac{1}{L}\sum |x|$ (`1` value/ch).
    3. **MAVSLP** (MAV Slope): Splits `L=400` into `3` sub-segments (`seg = 133`) and takes adjacent MAV differences (`2` values/ch).
    4. **ZC** (Zero Crossings): Count of sign changes with step magnitude $\ge T = 10^{-8}$ (`1` value/ch).
    5. **SSC** (Slope Sign Changes): Count of local peaks/troughs where adjacent step magnitudes meet $T = 10^{-8}$ (`1` value/ch).
    6. **WL** (Waveform Length): $\sum |x[t+1] - x[t]|$ (`1` value/ch).
  - Total extracted features: $48 \text{ channels} \times 7 \text{ scalars/channel} = \mathbf{336\text{ features}}$.
  - The MLP passes those `336` scalars through `[Linear → BatchNorm1d → ReLU → Dropout(0.20)]` (`512 → 256 → 256`) and a final `Linear(256, 128) → BatchNorm1d(128)` layer (`404,864` total parameters).
- **Signal Augmentations (`Aug.weak` vs. `Aug.strong`)**:
  - **Weak recipe**: Gaussian jitter ($\sigma = 0.03$) + per-channel scaling ($\sigma = 0.08$).
  - **Strong recipe** *(used symmetrically for **both** views in SimCLR v1)*: Gaussian jitter ($\sigma = 0.05$) + per-channel scaling ($\sigma = 0.15$) + time shift ($\pm 10\%$) + contiguous time masking (`10%` zeroed) + channel dropout ($p = 0.10$) + FFT frequency masking (`5%` bins zeroed).
- **Self-Supervised Objectives Defined in This Notebook**:
  - **SimCLR v1 (Active — `RUN_SIMCLR = True`)**:
    - Passes two strongly augmented views $(x_1, x_2)$ of the same window through `encoder` (`DNNBackbone`) and a 2-layer non-linear projection head (`128 → 256 (BN + ReLU) → 128`) to produce projections $z_1, z_2 \in \mathbb{R}^{N \times 128}$.
    - **NT-Xent Contrastive Loss**: Concatenates and L2-normalizes $z = [\hat{z}_1; \hat{z}_2] \in \mathbb{R}^{2N \times 128}$, computes temperature-scaled cosine similarity $S_{ij} = (z_i \cdot z_j) / \tau$ ($\tau = 0.07$), masks out the diagonal ($-10^9$), and applies `CrossEntropyLoss` treating each view's partner $(i \leftrightarrow i + N)$ as the single positive among `2N - 1 = 511` candidates (for `N = 256`).
    - For downstream tasks, the projection head is discarded and `encode(x)` returns the `128`-D `DNNBackbone` output $h$.
  - **Inactive Models Included in the Template**:
    - **SimCLRv2** (`RUN_SIMCLRV2 = False`): Deeper 3-layer projection head (`ft_proj_selector=1`) and knowledge distillation (`distill_fine_tune`).
    - **BYOL** (`RUN_BYOL = False`): Online/target EMA momentum encoder + predictor trained via cosine alignment without negative samples.
    - **TNC** (`RUN_TNC = False`): Temporal Neighbourhood Coding (`TNCTemporalDS`) distinguishing windows within $\pm 500\text{ ms}$ from distant non-neighbors via a binary discriminator.
- **Downstream Evaluation Probes**:
  - **Frozen Feature Probes**: Keep the pretrained `DNNBackbone` frozen and test representation quality via Linear Probe (`LogisticRegression` with validation $C$-sweep), Shallow Heads (`MLPClassifier`, `LinearSVC`, `DecisionTreeClassifier`, `RandomForestClassifier`), Cosine `k`-NN (`k = 1, 5, 20`), and Linear Label Efficiency (`1%`–`50%`).
  - **Unfrozen Fine-Tuning**: Adds `nn.Linear(128, 17)` and trains the full `DNNBackbone` (`lr = 1e-4`) + head (`lr = 1e-3`) on `1%`–`50%` and `100%` of the labeled training data.

### Evaluation Metrics & Output Reading Concepts
- **NT-Xent Loss & Top-1 Contrastive Accuracy**: With batch size `N = 256`, each anchor picks its matching augmented view out of `511` other views (`2N - 1`); random chance contrastive accuracy is $1/511 \approx 0.20\%$ and initial random NT-Xent loss is $\ln(511) \approx 6.24$. Reaching `val_acc = 0.9489` and `val_loss = 0.2397` means the projection space reliably matches augmented variants of the same window against `510` negatives.
- **Accuracy, Weighted Precision / Recall / F1**: `Accuracy` is the overall fraction of correct test predictions (`Recall (weighted)` equals accuracy in single-label multiclass evaluation). `Weighted F1` weights per-class F1 scores by test support (`415`–`647` windows per gesture).
- **ROC-AUC (One-vs-Rest, Weighted)**: Evaluates predicted class probability rankings across all 17 gestures (`NaN` for `LinearSVC` because it lacks `predict_proba`).
- **Silhouette Score**: Computed on `128`-D frozen test embeddings (range `[-1, +1]`); negative values indicate overlapping class clusters in Euclidean distance even when local `k`-NN neighborhoods are pure.
- **GFLOPs**: Estimated via PyTorch forward hooks on `Conv1d`, `Linear`, and `BatchNorm1d` layers for one `(1, 48, 400)` pass through `encode()`.

### Helpful External Reference Links
- [PyTorch `torch.nn` Documentation](https://pytorch.org/docs/stable/nn.html) — `Linear`, `BatchNorm1d`, `Dropout`, `CrossEntropyLoss`, `kaiming_uniform_`
- [PyTorch `torch.optim` Documentation](https://pytorch.org/docs/stable/optim.html) — `Adam`, `CosineAnnealingLR`, `LambdaLR`
- [scikit-learn API Reference](https://scikit-learn.org/stable/api/index.html) & [Model Evaluation Guide](https://scikit-learn.org/stable/modules/model_evaluation.html) — `LogisticRegression`, `LinearSVC`, `RandomForestClassifier`, `MLPClassifier`, `KNeighborsClassifier`, `PCA`, `TSNE`, `silhouette_score`, `roc_auc_score`
- [SciPy Signal & File I/O Reference](https://docs.scipy.org/doc/scipy/reference/signal.html) — `scipy.signal.resample_poly`, `scipy.io.loadmat`
- [UMAP Documentation](https://umap-learn.readthedocs.io/) — Uniform Manifold Approximation and Projection
- [NinaPro Database 7 (DB7) Official Documentation](https://ninapro.hevs.ch/instructions/DB7.html)
- [SimCLR v1 Paper (Chen et al., ICML 2020)](https://arxiv.org/abs/2002.05709) — *A Simple Framework for Contrastive Learning of Visual Representations*
- [SimCLR v2 Paper (Chen et al., NeurIPS 2020)](https://arxiv.org/abs/2006.10029) — *Big Self-Supervised Models are Strong Semi-Supervised Learners*
- [BYOL Paper (Grill et al., NeurIPS 2020)](https://arxiv.org/abs/2006.07733) — *Bootstrap Your Own Latent: A New Approach to Self-Supervised Learning*
- [TNC Paper (Tonekaboni et al., ICLR 2021)](https://arxiv.org/abs/2106.00750) — *Unsupervised Representation Learning for Time Series with Temporal Neighborhood Coding*
- [PaperDNN Reference (Sri-iesaranusorn et al., 2021)](https://doi.org/10.3389/fbioe.2021.548357) — *Classification of 41 Hand and Wrist Movements via Surface Electromyogram Using Deep Neural Network*

---

## 3. Complete Cell-by-Cell Explanation & Output Reading Guide

### Cell 0 (Markdown) — Section Header: Imports
- **What this cell does**: Markdown heading `## Imports` marking the start of library initialization.
- **Observed Output**: *None (Markdown cell).*
- **How to read & relate this output**: Structural heading preceding Cell 1.

---

### Cell 1 (Code, `exec=1`) — Library Imports, Headless Backend & Environment Setup
- **What this cell does**:
  - Imports Python standard modules (`os`, `gc`, `time`, `json`, `random`, `warnings`, `Path`, `deepcopy`, `gcd`), numerical/signal tools (`numpy`, `pandas`, `scipy.io`, `scipy.signal.resample_poly`), visualization utilities (`matplotlib` configured with `'Agg'` before `pyplot`, plus `seaborn` and `tqdm.auto`).
  - Imports PyTorch (`torch`, `nn`, `F`, `Dataset`, `DataLoader`, `Adam`, `CosineAnnealingLR`) and scikit-learn (`StratifiedShuffleSplit`, metrics, `LogisticRegression`, `LinearSVC`, `DecisionTreeClassifier`, `RandomForestClassifier`, `MLPClassifier`, `KNeighborsClassifier`, `PCA`, `TSNE`, `label_binarize`).
  - Probes optional `UMAP` import (`HAS_UMAP`), suppresses Python warnings, sets `TF_CPP_MIN_LOG_LEVEL='3'` and `CUDA_MODULE_LOADING='LAZY'`, and sets `'seaborn-v0_8-darkgrid'` + `'husl'` plotting defaults.
- **Observed Output**:
  ```text
  2026-04-07 04:40:21.399203: E external/local_xla/xla/stream_executor/cuda/cuda_fft.cc:467] Unable to register cuFFT factory: ...
  WARNING: All log messages before absl::InitializeLog() is called are written to STDERR
  ... (cuDNN / cuBLAS / computation_placer registration logs from Kaggle's XLA/TF runtime)
  UMAP available.
  Imports OK
  ```
- **How to read & relate this output**: The XLA/CUDA plugin registration messages on stderr are benign artifacts of Kaggle's container image; `UMAP available.` and `Imports OK` verify that all required dependencies (including `umap-learn`) loaded cleanly.

---

### Cell 2 (Markdown) — Section Header: Model Selection
- **What this cell does**: Markdown heading `## Model Selection`.
- **Observed Output**: *None (Markdown cell).*
- **How to read & relate this output**: Introduces the SSL selection flags in Cell 3.

---

### Cell 3 (Code, `exec=2`) — SSL Method Selection Flags (`RUN_SIMCLR = True`)
- **What this cell does**: Sets the four boolean switches controlling which SSL pre-training loops execute later:
  - `RUN_SIMCLR = True`
  - `RUN_SIMCLRV2 = False`
  - `RUN_BYOL = False`
  - `RUN_TNC = False`
  Collects enabled models into `selected` and raises a `ValueError` if empty.
- **Observed Output**:
  ```text
  Selected models: ['SimCLR']
  ```
- **How to read & relate this output**: Confirms only **SimCLR (v1)** is active in this run; Cells 65, 67, and 69 will print skip notices.

---

### Cell 4 (Markdown) — Section Header: Configuration
- **What this cell does**: Markdown heading `## Configuration`.
- **Observed Output**: *None (Markdown cell).*
- **How to read & relate this output**: Introduces path discovery, hyperparameters, and random seeding in Cell 5.

---

### Cell 5 (Code, `exec=3`) — Kaggle Path Discovery, `Config` Class, Seeds & Output Directories
- **What this cell does**:
  - Defines `_find_kaggle_input()`, which walks `/kaggle/input` up to depth `5` to locate a folder containing `subject_*` directories (falling back to `/kaggle/input/ninapro-db7/Dataset`).
  - Defines `Config` with:
    - **Paths** under `/kaggle/working`: `ckpts_ssl`, `cache_exB`, `splits`, `plots_ssl`, `results_ssl`.
    - **Dataset**: `SUBJECTS = 1..22`, `EMG_FS = 2000`, `ACC_FS = 148`, `TARGET_FS = 2000`, `EMG_KEY = 'emg'`, `ACC_KEY = 'acc'`, `LBL_KEY = 'restimulus'`, `GESTURE_MIN = 13`, `GESTURE_MAX = 29`, `N_CLASSES = 17`, `EMG_CH = 12`.
    - **Windowing**: `WIN_MS = 200` (`WIN_SAMPLES = 400`), `STEP_MS = 100` (`STEP_SAMPLES = 200`).
    - **Encoder / SSL Params**: `BASE_FILTERS = 64` (unused CNN template leftover), `FEAT_DIM = 128`, `PROJ_DIM = 128`, `PRED_DIM = 256`, `TEMPERATURE = 0.07`.
    - **DNN Backbone**: `ZC_SSC_THRESHOLD = 1e-8`, `MAVSLP_SEGMENTS = 3`, `DNN_HIDDEN = [512, 256, 256]`, `DNN_DROPOUT = 0.20`.
    - **SSL Pre-training**: `SSL_EPOCHS = 250`, `SSL_BATCH = 256`, `SSL_ACCUM = 4` (effective batch `1024`), `SSL_LR = 3e-4`, `SSL_WARMUP = 10`, `SSL_WD = 1e-4`.
    - **Fine-Tuning**: `FT_EPOCHS = 100`, `FT_BATCH = 256`, `FT_LR = 1e-3`, `FT_WD = 1e-4`, `FT_PATIENCE = 15`.
    - **Splits**: `TEST_FRAC = 0.10`, `VAL_FRAC = round(0.10 / 0.90, 4) = 0.1111` (creating an `80%` train / `10%` val / `10%` test partition under the `90:10` train+val vs. test convention).
    - **Misc**: `SEED = 42`, `NUM_WORKERS = 2`, `DEVICE = 'cuda'` if available.
  - Fixes Python, NumPy, and PyTorch/CUDA seeds and creates output directories.
- **Observed Output**:
  ```text
  Device      : cuda
  Window      : 400 samples  (200 ms @ 2000 Hz)
  Classes     : 17  (G13-G29)
  SSL epochs  : 250
  ```
- **How to read & relate this output**: Confirms CUDA GPU availability, `400`-sample windows, `17` gesture classes (`G13`–`G29`), and `250` SSL epochs.

---

### Cell 6 (Markdown) — Section Header: Data Loading & Windowing
- **What this cell does**: Markdown heading `## Data Loading & Windowing`.
- **Observed Output**: *None (Markdown cell).*
- **How to read & relate this output**: Introduces `EMGPreprocessor` and `DataManager` in Cell 7.

---

### Cell 7 (Code, `exec=4`) — `EMGPreprocessor` and Disk-Backed `DataManager`
- **What this cell does**:
  - **`EMGPreprocessor.load(mat_path)`**:
    - Case-insensitively matches `'emg'`, `'acc'` (or `'glove'`), and `'restimulus'` (or `'stimulus'`/`'label'`/`'labels'`) in `.mat` structs.
    - Casts `emg` to `float32` and `labels` to 1D `int32`.
    - Resamples 148 Hz `acc` to match `len(emg)` via `scipy.signal.resample_poly(acc, up // g, dn // g)` using `gcd(up, dn)` and pads/truncates to exact alignment.
    - Trims to `min(len(emg), len(labels))` and retains only Exercise B samples (`13 <= labels <= 29`).
  - **`DataManager`**:
    - `load_all()`: Loads Subjects `1..22`, caching compressed per-subject arrays to `cache_exB/subj_<sid>_exB.npz`.
    - `build_windows_to_disk(subjects, n_acc_ch)`: Two-pass memory-mapped window generator (`W=400`, `S=200`). Pass 1 counts windows; Pass 2 allocates `X_raw.npy` (`float32`, `[N, n_ch, 400]`), `y_raw.npy` (`int64`, `[N]`), and `X_meta.npy` (`int64`, `[N, 2]` storing `[subject_id, sample_offset]`) via `open_memmap`, computing majority labels with `np.bincount(...).argmax()`.
- **Observed Output**:
  ```text
  Data classes defined.
  ```
- **How to read & relate this output**: Confirms preprocessing classes compiled cleanly; they execute in Cells 53 and 55.

---

### Cell 8 (Markdown) — Augmentation Recipe Table
- **What this cell does**: Summarizes the weak/strong augmentation table (`Gaussian Jitter`, `Amplitude Scale`, `Time Shift`, `Time Mask`, `Channel Drop`, `Frequency Mask`) and notes export to `results_ssl/aug_recipe.json`.
- **Observed Output**: *None (Markdown cell).*
- **How to read & relate this output**: Documents the design of `Aug` implemented in Cell 9 (note that while the Markdown table explains both weak and strong views, SimCLR v1 in Cell 63 overrides `aug1` and `aug2` to both use `Aug.strong`).

---

### Cell 9 (Code, `exec=5`) — `Aug` Signal Augmentation Class & JSON Export
- **What this cell does**:
  - Defines `Aug.RECIPE`:
    - `"weak"`: `jitter(s=0.03)`, `scale(s=0.08)`
    - `"strong"`: `jitter(s=0.05)`, `scale(s=0.15)`, `time_shift(frac=0.10)`, `time_mask(frac=0.10)`, `chan_drop(p=0.10)`, `freq_mask(frac=0.05)`
  - Implements tensor-level augmentations on `(..., C, T)` windows: additive Gaussian noise (`jitter`), per-channel multiplicative gain (`scale`), zero-padded temporal translation (`time_shift`), contiguous temporal zero-masking of `40` samples (`time_mask`), independent channel dropping (`chan_drop`), and contiguous spectral bin zeroing via `torch.fft.rfft` / `irfft` (`freq_mask`).
  - Writes `Aug.RECIPE` to `/kaggle/working/results_ssl/aug_recipe.json`.
- **Observed Output**:
  ```text
  Augmentation recipe saved -> /kaggle/working/results_ssl/aug_recipe.json

  WEAK  view : ['jitter', 'scale']
  STRONG view: ['jitter', 'scale', 'time_shift', 'time_mask', 'chan_drop', 'freq_mask']
  Augmentations defined.
  ```
- **How to read & relate this output**: Confirms `Aug` is ready and saved; in Cell 63, **SimCLR v1** applies `Aug.strong` independently to **both** views (`x1`, `x2`) of every training and validation window.

---

### Cell 10 (Markdown) — Memory-Efficient Datasets Note
- **What this cell does**: Explains that dataset classes open `numpy.memmap` arrays so only active batches are paged into RAM instead of loading ~6.7 GB into memory.
- **Observed Output**: *None (Markdown cell).*
- **How to read & relate this output**: Introduces `MemmapDS` classes in Cell 11.

---

### Cell 11 (Code, `exec=6`) — `MemmapDS`, `LabeledMemmapDS`, `PairedViewMemmapDS` & Worker Init
- **What this cell does**:
  - **`MemmapDS`**: Opens `x_path` and `y_path` via `np.load(..., mmap_mode='r')`, re-initializes handles per worker via `_worker_init()`, and extracts `(x_float32, y_int)`.
  - **`LabeledMemmapDS`**: Returns `(x, torch.tensor(y, dtype=torch.long))` for downstream evaluation.
  - **`PairedViewMemmapDS`**: Applies `(self.aug1(x), self.aug2(x))`, defaulting to `Aug.weak`/`Aug.strong` unless overridden (as Cell 63 does with `aug1=Aug.strong, aug2=Aug.strong`).
  - **`_worker_init_fn`**: Ensures each PyTorch DataLoader subprocess opens its own memory-map handle.
- **Observed Output**:
  ```text
  Memory-efficient dataset classes defined.
  ```
- **How to read & relate this output**: Ensures multi-worker DataLoaders (`NUM_WORKERS = 2`) stream memmap windows without memory bloat or worker handle contention.

---

### Cell 12 (Markdown) — Section Header: Backbone: DNN
- **What this cell does**: Markdown heading `## Backbone: DNN` noting that the backbone is shared across all SSL methods.
- **Observed Output**: *None (Markdown cell).*
- **How to read & relate this output**: Introduces `_extract_features_torch` (Cell 13) and `DNNBackbone` (Cell 14).

---

### Cell 13 (Code, `exec=7`) — Vectorized PyTorch Feature Extractor (`_extract_features_torch`)
- **What this cell does**: Defines `_extract_features_torch(x, n_segments=3, T=1e-8)` taking raw `(B, C, L)` windows (`(B, 48, 400)`) and computing 6 time-domain EMG/ACC feature families directly in PyTorch:
  1. `rms`: `(B, C)` — Root Mean Square.
  2. `mav`: `(B, C)` — Mean Absolute Value.
  3. `mavslp`: `(B, C, 2)` — Difference of MAV across `3` sub-segments of `133` samples each.
  4. `zc`: `(B, C)` — Zero Crossings exceeding jump threshold `T = 1e-8`.
  5. `ssc`: `(B, C)` — Slope Sign Changes at local peaks/troughs exceeding `T = 1e-8`.
  6. `wl`: `(B, C)` — Waveform Length $\sum |x[t+1] - x[t]|$.
  Interleaves all 7 features per channel into shape `(B, 48 * 7)` = `(B, 336)`.
- **Observed Output**: *No stdout/display output.*
- **How to read & relate this output**: Because `_extract_features_torch` uses fixed mathematical formulas inside `forward()`, raw-window augmentations (`jitter`, `scale`, `time_shift`, `time_mask`, `chan_drop`, `freq_mask`) alter these `336` statistics, and only the downstream MLP layers (`336→512→256→256→128`) are learnable during SimCLR pre-training.

---

### Cell 14 (Code, `exec=8`) — `DNNBackbone` & Shared `mlp()` Helper
- **What this cell does**:
  - Defines **`DNNBackbone(nn.Module)`**:
    - Computes `n_feat = 48 * 7 = 336`.
    - Stacks three hidden blocks (`[512, 256, 256]`): `Linear(in_d, h) → BatchNorm1d(h) → ReLU(inplace=True) → Dropout(0.20)`.
    - Appends output projection `Linear(256, 128) → BatchNorm1d(128)`.
    - Initializes all `Linear` weights with He Uniform (`kaiming_uniform_`, `nonlinearity='relu'`) and zero biases.
    - Total trainable parameters for `48` channels: **404,864**.
  - Defines **`mlp(in_d, hid_d, out_d)`**: `Linear → BatchNorm1d → ReLU → Linear`, directly used as **SimCLR v1's projection head** in Cell 17.
- **Observed Output**:
  ```text
  DNNBackbone defined.
  ```
- **How to read & relate this output**: Note how `DNNBackbone` ends with `BatchNorm1d(128)` (no ReLU), outputting normalized `128`-D representations `h` that feed SimCLR's projection head during SSL and downstream classifiers during evaluation.

---

### Cell 15 (Markdown) — Section Header: SSL Model Definitions
- **What this cell does**: Markdown heading `## SSL Model Definitions`.
- **Observed Output**: *None (Markdown cell).*
- **How to read & relate this output**: Introduces the four SSL models in Cells 16–25.

---

### Cell 16 (Markdown) — Subsection Header: SimCLR
- **What this cell does**: Markdown heading `### SimCLR`.
- **Observed Output**: *None (Markdown cell).*
- **How to read & relate this output**: Introduces the active `SimCLR` model defined in Cell 17.

---

### Cell 17 (Code, `exec=9`) — `SimCLR` (v1) & NT-Xent Contrastive Loss (Active Model)
- **What this cell does**:
  - Defines `SimCLR(n_ch, feat_dim=128, proj_dim=128, temp=0.07)`:
    - `self.encoder = DNNBackbone(n_ch, feat_dim)` (`404,864` params).
    - `self.projector = mlp(128, 256, 128)` (`Linear(128, 256) → BatchNorm1d(256) → ReLU → Linear(256, 128)`).
    - `self.T = 0.07`.
  - **`_nt_xent(z1, z2)`**:
    - Concatenates `[z1, z2]` (`[2N, 128]`), L2-normalizes row vectors, and computes temperature-scaled cosine similarity matrix `sim = (z @ z.T) / 0.07` (`[2N, 2N]`).
    - Masks diagonal self-similarity with `-1e9`.
    - Sets positive targets `lbl = [N..2N-1, 0..N-1]` (pairing row $i$ with $i+N$ and vice versa) and computes `F.cross_entropy(sim, lbl)` plus top-1 contrastive accuracy `(sim.argmax(dim=1) == lbl).float().mean().item()`.
  - **`forward(x1, x2)`**: Passes both views through `encoder` and `projector` and returns `(loss, acc)`.
  - **`encode(x)`**: Discards `projector` and returns `self.encoder(x)` (`128`-D).
- **Observed Output**:
  ```text
  SimCLR v1 defined.
  ```
- **How to read & relate this output**: Implements Chen et al. (ICML 2020) Algorithm 1 faithfully: the non-linear `projector` absorbs augmentation-specific invariances during pre-training, while `encode(x)` retains richer gesture features in `h` (`128`-D) for downstream tasks.

---

### Cell 18 (Markdown) — Subsection Header: SimCLRv2
- **What this cell does**: Markdown heading `### SimCLRv2`.
- **Observed Output**: *None (Markdown cell).*
- **How to read & relate this output**: Introduces `SimCLRv2` and `distill_fine_tune` in Cell 19.

---

### Cell 19 (Code, `exec=10`) — `SimCLRv2` Class & `distill_fine_tune` Function (Inactive Here)
- **What this cell does**: Defines `SimCLRv2(nn.Module)` (3-layer projection head `128→256→256→128` where `ft_proj_selector=1` exposes block 0 for downstream encoding, plus KL-divergence `distill_loss`) and `distill_fine_tune(...)` (2-phase teacher warm-up + student distillation).
- **Observed Output**:
  ```text
  SimCLRv2 defined.
  ```
- **How to read & relate this output**: Defined for shared template compatibility across the four `SSL_With_DNN` notebooks; bypassed here since `RUN_SIMCLRV2 = False`.

---

### Cell 20 (Markdown) — Subsection Header: BYOL
- **What this cell does**: Markdown heading `### BYOL`.
- **Observed Output**: *None (Markdown cell).*
- **How to read & relate this output**: Introduces `BYOL` in Cell 21.

---

### Cell 21 (Code, `exec=11`) — `BYOL` Model & EMA Schedule Definition (Inactive Here)
- **What this cell does**: Defines `_byol_proj_mlp`, `_byol_pred_mlp`, and `BYOL(nn.Module)` with online encoder/projector/predictor, stop-gradient EMA target encoder/projector, cosine $\tau$ schedule (`0.996 → 1.0`), and symmetric cosine loss `2 - 2*cos(p, z)`.
- **Observed Output**:
  ```text
  BYOL defined.
  ```
- **How to read & relate this output**: Part of the shared template; skipped during execution because `RUN_BYOL = False`.

---

### Cell 22 (Markdown) — Subsection Header: TNCTemporalDS
- **What this cell does**: Markdown heading `### TNCTemporalDS`.
- **Observed Output**: *None (Markdown cell).*
- **How to read & relate this output**: Introduces `TNCTemporalDS` in Cell 23.

---

### Cell 23 (Code, `exec=12`) — `TNCTemporalDS` Temporal Neighborhood Dataset (Inactive Here)
- **What this cell does**: Defines `TNCTemporalDS(Dataset)` which uses `X_meta.npy` (`[subject_id, sample_offset]`) and `np.searchsorted` to sample local temporal neighbors (`±delta_steps * STEP_SAMPLES`) as positives and distant windows as negatives (`mc_sample=5`).
- **Observed Output**:
  ```text
  TNCTemporalDS defined.
  ```
- **How to read & relate this output**: Shared template class; unused because `RUN_TNC = False`.

---

### Cell 24 (Markdown) — Subsection Header: TNC — Temporal Neighbourhood Coding
- **What this cell does**: Markdown heading `### TNC — Temporal Neighbourhood Coding`.
- **Observed Output**: *None (Markdown cell).*
- **How to read & relate this output**: Introduces `TNC` in Cell 25.

---

### Cell 25 (Code, `exec=13`) — `TNC` Model Definition (Inactive Here)
- **What this cell does**: Defines `TNC(nn.Module)` combining `DNNBackbone` with a pairwise binary discriminator (`256 → 512 → ReLU → Dropout(0.5) → 1`) and optional debiased PU loss.
- **Observed Output**:
  ```text
  TNC defined.
  ```
- **How to read & relate this output**: Shared template class; skipped because `RUN_TNC = False`.

---

### Cell 26 (Markdown) — Section Header: SSL Trainer
- **What this cell does**: Markdown heading `## SSL Trainer`.
- **Observed Output**: *None (Markdown cell).*
- **How to read & relate this output**: Introduces `SSLTrainer` in Cell 27.

---

### Cell 27 (Code, `exec=14`) — `SSLTrainer` Class (Warmup + Cosine LR & Gradient Accumulation)
- **What this cell does**:
  - Defines `SSLTrainer(model, name)` using `Adam` (`lr=3e-4`, `weight_decay=1e-4`), linear warmup (`LambdaLR` over `10` epochs), and `CosineAnnealingLR(T_max=240, eta_min=1e-6)` over the remaining `240` epochs (`250` epochs total).
  - Accumulates gradients over `accum_steps = 4` physical batches (`256 × 4 = 1024` effective batch size) inside `_step`, logging average `train_loss`, `train_acc`, `val_loss`, and `val_acc` every 10 epochs.
  - Saves the best full checkpoint (`ckpts_ssl/simclr.pt`) whenever `val_loss < best`. Runs all `250` epochs (no early stopping break), reloads the best checkpoint, and exports `model.encoder.state_dict()` to `ckpts_ssl/simclr_encoder_frozen.pt`.
- **Observed Output**:
  ```text
  SSLTrainer defined.
  ```
- **How to read & relate this output**: Note how `SSLTrainer` directly executes SimCLR v1 in Cell 63; because `SimCLR` has no `_ema_update` attribute, the EMA hook is cleanly skipped.

---

### Cell 28 (Markdown) — Section Header: Downstream Evaluation Functions
- **What this cell does**: Markdown heading `## Downstream Evaluation Functions`.
- **Observed Output**: *None (Markdown cell).*
- **How to read & relate this output**: Introduces evaluation utilities in Cells 29–44.

---

### Cell 29 (Markdown) — Subsection Header: Extract Features
- **What this cell does**: Markdown heading `### Extract Features`.
- **Observed Output**: *None (Markdown cell).*
- **How to read & relate this output**: Introduces `extract_features` in Cell 30.

---

### Cell 30 (Code, `exec=15`) — `extract_features` Utility
- **What this cell does**: Defines `extract_features(model, x_path, y_path, indices, l2_norm=False)`: sets `model.eval()`, runs `torch.no_grad()` inference in batches of `512` via `model.encode(xb)`, returns an `(N, 128)` NumPy array, and optionally L2-normalizes each embedding vector.
- **Observed Output**: *No stdout/display output.*
- **How to read & relate this output**: Extracts frozen `DNNBackbone` embeddings (discarding SimCLR's projection head) for Linear Probe, Shallow Heads, `k`-NN (`l2_norm=True`), Label Efficiency, and 2D embedding plots.

---

### Cell 31 (Markdown) — Subsection Header: Estimate Gflops
- **What this cell does**: Markdown heading `### Estimate Gflops`.
- **Observed Output**: *None (Markdown cell).*
- **How to read & relate this output**: Introduces `estimate_gflops` in Cell 32.

---

### Cell 32 (Code, `exec=16`) — `estimate_gflops` Forward-Hook Estimator
- **What this cell does**: Attaches forward hooks to `nn.Conv1d`, `nn.Linear` (`2 * in * out`), and `nn.BatchNorm1d` (`2 * out.numel()`), executes one dummy `(1, n_ch, 400)` forward pass through `model.encode()`, and returns `total_ops / 1e9`.
- **Observed Output**: *No stdout/display output.*
- **How to read & relate this output**: Accounts for the `Linear` and `BatchNorm1d` layers in `DNNBackbone` ($805,120\text{ FLOPs} = \mathbf{0.000805\text{ GFLOPs}}$), while arithmetic inside `_extract_features_torch` is unhooked.

---

### Cell 33 (Markdown) — Subsection Header: Linear Probe
- **What this cell does**: Markdown heading `### Linear Probe`.
- **Observed Output**: *None (Markdown cell).*
- **How to read & relate this output**: Introduces `linear_probe` in Cell 34.

---

### Cell 34 (Code, `exec=17`) — `linear_probe` (Frozen Features + $C$ Sweep + Multinomial Logistic Regression)
- **What this cell does**:
  - Extracts frozen `128`-D train (`70,091`), val (`8,761`), and test (`8,762`) embeddings, fits `StandardScaler` on train only, sweeps $C \in \{0.001, 0.01, 0.1, 1.0, 10.0\}$ with `LogisticRegression(max_iter=2000, solver='lbfgs', multi_class='multinomial')`, selects best $C$ by validation accuracy, retrains on combined `train + val` standardized features (`78,852` rows), and reports test accuracy, weighted precision/recall/F1, and weighted OvR ROC-AUC.
- **Observed Output**: *No stdout/display output.*
- **How to read & relate this output**: Quantifies linear separability of SimCLR v1's frozen representations (`[A]` in Cell 73).

---

### Cell 35 (Markdown) — Subsection Header: Shallow Heads
- **What this cell does**: Markdown heading `### Shallow Heads`.
- **Observed Output**: *None (Markdown cell).*
- **How to read & relate this output**: Introduces `shallow_heads` in Cell 36.

---

### Cell 36 (Code, `exec=18`) — `shallow_heads` (MLP, LinearSVC, Decision Tree & Random Forest on Frozen Features)
- **What this cell does**: Scales frozen train/test embeddings using `StandardScaler` fit on train only, and evaluates four classifiers:
  - `'MLP'`: `MLPClassifier(hidden_layer_sizes=(256, 128), max_iter=300, early_stopping=True, n_iter_no_change=10)`
  - `'SVM'`: `LinearSVC(max_iter=3000, C=1.0)` (yields `roc_auc = NaN`)
  - `'DTree'`: `DecisionTreeClassifier(max_depth=20)`
  - `'RF'`: `RandomForestClassifier(n_estimators=100, n_jobs=-1)`
- **Observed Output**: *No stdout/display output.*
- **How to read & relate this output**: Reveals whether frozen SimCLR features encode gesture classes non-linearly (comparing `MLP`/`RF` vs. `LinearSVC`/Linear Probe).

---

### Cell 37 (Markdown) — Subsection Header: KNN
- **What this cell does**: Markdown heading `### KNN`.
- **Observed Output**: *None (Markdown cell).*
- **How to read & relate this output**: Introduces `knn_accuracy` in Cell 38.

---

### Cell 38 (Code, `exec=19`) — `knn_accuracy` (Cosine $k$-NN at $k \in \{1, 5, 20\}$)
- **What this cell does**: Extracts L2-normalized frozen embeddings (`l2_norm=True`) and computes cosine `KNeighborsClassifier` test accuracy for `k ∈ {1, 5, 20}` (`precision`, `recall`, `f1_w`, `roc_auc` recorded as `NaN`).
- **Observed Output**: *No stdout/display output.*
- **How to read & relate this output**: Directly evaluates local neighborhood purity in cosine space—an especially natural probe for SimCLR because NT-Xent optimizes normalized cosine similarity.

---

### Cell 39 (Markdown) — Subsection Header: Label Efficiency (Linear)
- **What this cell does**: Markdown heading `### Label Efficiency (Linear)`.
- **Observed Output**: *None (Markdown cell).*
- **How to read & relate this output**: Introduces `label_efficiency` in Cell 40.

---

### Cell 40 (Code, `exec=20`) — `label_efficiency` (Frozen Linear Probe at 1%, 5%, 10%, 25%, 50% Labels)
- **What this cell does**: Draws stratified subsets of sizes `1%, 5%, 10%, 25%, 50%` of `tr_idx` (`700` to `35,045` windows), scales features on each subset, fits `LogisticRegression(C=1.0, solver='saga', max_iter=2000 if frac<=0.05 else 1000)`, and records test accuracy.
- **Observed Output**: *No stdout/display output.*
- **How to read & relate this output**: Measures frozen-encoder performance when labeled annotations are scarce (`[D1]` in Cell 73).

---

### Cell 41 (Markdown) — Subsection Header: Label Efficiency (Fine-tuned)
- **What this cell does**: Markdown heading `### Label Efficiency (Fine-tuned)`.
- **Observed Output**: *None (Markdown cell).*
- **How to read & relate this output**: Introduces `label_efficiency_finetune` in Cell 42.

---

### Cell 42 (Code, `exec=21`) — `label_efficiency_finetune` (Unfrozen End-to-End Fine-Tuning at 1%–50% Labels)
- **What this cell does**: Stratified-subsamples `tr_idx` at `1%, 5%, 10%, 25%, 50%` and calls `fine_tune(deepcopy(model), ...)` on each subset while evaluating against the full validation (`8,761`) and test (`8,762`) sets.
- **Observed Output**: *No stdout/display output.*
- **How to read & relate this output**: Shows how quickly SimCLR-pretrained `DNNBackbone` adapts end-to-end as labeled data grows (`[D2]` in Cell 73).

---

### Cell 43 (Markdown) — Subsection Header: Fine-Tuning
- **What this cell does**: Markdown heading `### Fine-Tuning`.
- **Observed Output**: *None (Markdown cell).*
- **How to read & relate this output**: Introduces `fine_tune` in Cell 44.

---

### Cell 44 (Code, `exec=22`) — `fine_tune` (Differential-LR End-to-End Adaptation & Checkpoint Selection)
- **What this cell does**:
  - Attaches `nn.Linear(128, 17)` on top of `model.encode(xb)` and optimizes jointly with `Adam` (`ENC_LR = 1e-4`, `HEAD_LR = 1e-3`, `weight_decay = 1e-4`) and `CosineAnnealingLR(T_max=100, eta_min=1e-6)`.
  - Runs up to `100` epochs with `WARMUP_EP = 20` (resetting early-stop patience at Epoch 20, then patience `15` on validation cross-entropy loss), reloads best checkpoint `ckpts_ssl/<name>_ft_<tag>.pt`, and returns test metrics, ground truth, predictions, and softmax probabilities.
- **Observed Output**:
  ```text
  Evaluation functions defined.
  ```
- **How to read & relate this output**: Marks completion of all downstream evaluation utilities (`Cells 28–44`).

---

### Cell 45 (Markdown) — Section Header: Visualisation Functions
- **What this cell does**: Markdown heading `## Visualisation Functions`.
- **Observed Output**: *None (Markdown cell).*
- **How to read & relate this output**: Introduces the 6 plotting helpers in Cells 46–51.

---

### Cell 46 (Code, `exec=23`) — `plot_loss_curves` Function
- **What this cell does**: Plots SSL pre-training train (`solid`) and validation (`dashed`) loss curves and saves `/kaggle/working/plots_ssl/ssl_loss_curves.png` at 150 DPI.
- **Observed Output**: *No stdout/display output.*
- **How to read & relate this output**: Executed in Cell 71 and regenerated in Cell 78 (`main()`).

---

### Cell 47 (Code, `exec=24`) — `plot_bar_comparison` Function
- **What this cell does**: Renders side-by-side bar plots comparing `linear_probe` vs. `fine_tune` across `accuracy`, `f1_w`, and `roc_auc`, saving `/kaggle/working/plots_ssl/ssl_comparison.png`.
- **Observed Output**: *No stdout/display output.*
- **How to read & relate this output**: Invoked in Cell 78 (`main()`).

---

### Cell 48 (Code, `exec=25`) — `plot_cm` Confusion Matrix Plotter
- **What this cell does**: Saves side-by-side raw count and row-normalized 17×17 confusion matrix heatmaps to `/kaggle/working/plots_ssl/cm_<tag>.png`.
- **Observed Output**: *No stdout/display output.*
- **How to read & relate this output**: Called in Cell 73 for fine-tuned SimCLR (`cm_simclr_90_10.png`).

---

### Cell 49 (Code, `exec=26`) — `plot_roc` Multi-Class OvR ROC Curve Plotter
- **What this cell does**: Computes One-vs-Rest ROC curves and AUCs for all 17 classes (`G13`–`G29`) and saves `/kaggle/working/plots_ssl/roc_<tag>.png`.
- **Observed Output**: *No stdout/display output.*
- **How to read & relate this output**: Called in Cell 73 (`roc_simclr_90_10.png`).

---

### Cell 50 (Code, `exec=27`) — `plot_label_efficiency` Function
- **What this cell does**: Plots accuracy vs. `% Labelled Training Data` (`1%`–`50%`) comparing solid frozen Linear Probe curves against dashed Fine-Tune curves, saving `/kaggle/working/plots_ssl/label_efficiency.png`.
- **Observed Output**: *No stdout/display output.*
- **How to read & relate this output**: Invoked in Cell 75 and regenerated in Cell 78.

---

### Cell 51 (Code, `exec=28`) — `plot_embeddings` (PCA, t-SNE, UMAP & Silhouette Score)
- **What this cell does**: Subsamples up to `3,000` frozen test embeddings (`SEED=42`), generates 2D scatter plots via **PCA** (`pca_simclr.png`), **t-SNE** (`perplexity=40`, `tsne_simclr.png`), and **UMAP** (`umap_simclr.png`), and calculates `silhouette_score` in `128`-D space.
- **Observed Output**:
  ```text
  Visualisation functions defined.
  ```
- **How to read & relate this output**: Evaluates frozen embedding cluster structure in Cell 73 (`[E]`) and Cell 78.

---

### Cell 52 (Markdown) — Section Header: Load NinaPro DB7
- **What this cell does**: Markdown heading `## Load NinaPro DB7`.
- **Observed Output**: *None (Markdown cell).*
- **How to read & relate this output**: Introduces Step 1 data loading in Cell 53.

---

### Cell 53 (Code, `exec=29`) — Step 1: Load and Cache All 22 Subjects from NinaPro DB7
- **What this cell does**: Runs `DataManager().load_all()` across Subjects `1..22`, resampling 148 Hz ACC to 2000 Hz, filtering to `restimulus ∈ [13, 29]`, and caching per-subject `.npz` archives in `/kaggle/working/cache_exB/`.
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
- **How to read & relate this output**: All 22 DB7 subjects loaded cleanly with `12` EMG + `36` ACC channels (`601,704` to `1,043,164` sample rows per subject).

---

### Cell 54 (Markdown) — Section Header: Build Sliding Windows → Disk (Memory-Safe)
- **What this cell does**: Markdown note explaining that windows are streamed directly to disk as `numpy.memmap` files (peak RAM ≈ `1 GB`).
- **Observed Output**: *None (Markdown cell).*
- **How to read & relate this output**: Introduces Step 2 window building in Cell 55.

---

### Cell 55 (Code, `exec=30`) — Step 2: Build Memory-Mapped Sliding Windows (`87,614 × 48 × 400`)
- **What this cell does**: Executes `dm.build_windows_to_disk(sids, n_acc_ch)` to write `X_raw.npy`, `y_raw.npy`, and `X_meta.npy`, prints shapes and file path, and defines `class_names` (`G13`–`G29`).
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
- **How to read & relate this output**: Confirms `87,614` windows of shape `(48, 400)` across all 17 classes (`G13`–`G29`), stored as a ~6.73 GB float32 memory-mapped array.

---

### Cell 56 (Markdown) — Section Header: Index-Based Split + Online Normalisation Stats
- **What this cell does**: Explains index-only splitting and batch-wise online normalization computation (peak RAM < 0.5 GB).
- **Observed Output**: *None (Markdown cell).*
- **How to read & relate this output**: Introduces Step 3 in Cell 57.

---

### Cell 57 (Code, `exec=31`) — Step 3: Stratified Window Split & Online Training-Set Z-Score Statistics
- **What this cell does**: Performs nested `StratifiedShuffleSplit` (`SEED=42`) producing `tr_idx` (`70,091`), `vl_idx` (`8,761`), and `te_idx` (`8,762`), saves split indices and labels, and computes per-channel `norm_mean` and `norm_std` strictly over `tr_idx` in `2,000`-row chunks.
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
- **How to read & relate this output**: Confirms exact split sizes (`70,091 / 8,761 / 8,762`) and shows why standardization is essential prior to `_extract_features_torch`: channel standard deviations span three orders of magnitude (`0.0001` to `0.4111`) between sEMG and ACC channels.

---

### Cell 58 (Markdown) — Section Header: Write Normalised Splits to Disk
- **What this cell does**: Markdown heading `## Write Normalised Splits to Disk`.
- **Observed Output**: *None (Markdown cell).*
- **How to read & relate this output**: Introduces Cell 59.

---

### Cell 59 (Code, `exec=32`) — Write Normalized `X_tr_n.npy`, `X_vl_n.npy`, `X_te_n.npy` Memmaps
- **What this cell does**: Defines `write_normed_split` and writes standardized `float32` memmap arrays `X_tr_n.npy`, `X_vl_n.npy`, and `X_te_n.npy` using the training split's `norm_mean` and `norm_std`, setting up `tr_seq`, `vl_seq`, and `te_seq`.
- **Observed Output**:
  ```text
    Written: X_tr_n.npy (70,091 windows)
    Written: X_vl_n.npy (8,761 windows)
    Written: X_te_n.npy (8,762 windows)

    train=70,091  val=8,761  test=8,762
    All normalised splits ready.
  ```
- **How to read & relate this output**: Confirms all three normalized memmap datasets are ready for SimCLR pre-training and downstream evaluation.

---

### Cell 60 (Markdown) — Section Header: DataLoader Factory & Global Accumulators
- **What this cell does**: Markdown heading `## DataLoader Factory & Global Accumulators`.
- **Observed Output**: *None (Markdown cell).*
- **How to read & relate this output**: Introduces Cell 61.

---

### Cell 61 (Code, `exec=33`) — `mk_paired` Factory & Result Accumulator Dictionaries
- **What this cell does**: Defines `mk_paired(...)` helper and initializes global dictionaries/lists (`ssl_models`, `ssl_hist`, `ssl_times`, `all_results`, `le_results`, `ft_le_results`, `ft_cache`, `silhouette_scores`) along with `_yp_tr`, `_yp_vl`, `_yp_te`.
- **Observed Output**:
  ```text
  DataLoader factory ready.
    SSL train        : 70,091 windows
    SSL val          : 8,761 windows
    Downstream test  : 8,762 windows
  ```
- **How to read & relate this output**: Confirms split sizes; note that Cell 63 constructs its own `DataLoader` explicitly with `aug1=Aug.strong, aug2=Aug.strong` rather than calling `mk_paired` (which defaults to weak/strong).

---

### Cell 62 (Markdown) — Section Header: SimCLR
- **What this cell does**: Markdown heading `## SimCLR`.
- **Observed Output**: *None (Markdown cell).*
- **How to read & relate this output**: Introduces the active SimCLR v1 pre-training execution in Cell 63.

---

### Cell 63 (Code, `exec=34`) — SimCLR v1 SSL Pre-Training Execution (250 Epochs, Active)
- **What this cell does**:
  - Instantiates `SimCLR(n_ch=48, feat_dim=128, proj_dim=128, temp=0.07)` (`404,864` encoder params).
  - Builds symmetric `strong / strong` paired `DataLoader`s (`tr_dl` with `70,091` windows → `273` batches/epoch with `drop_last=True`; `vl_dl` with `8,761` windows → `34` batches/epoch).
  - Trains for `250` epochs via `SSLTrainer(m, 'simclr').fit(tr_dl, vl_dl)` with gradient accumulation `4` (effective batch `1024`), storing the best-val-loss model, history, and wall time in `ssl_models['SimCLR']`, `ssl_hist['SimCLR']`, and `ssl_times['SimCLR']`.
- **Observed Output**:
  ```text
  ======================================================================
    SimCLR v1 — SSL Pre-training
  ======================================================================
    Encoder params   : 404,864
    Augmentation     : strong / strong  (symmetric — Chen et al. Alg.1)
    Effective batch  : 1024  (256 × 4 accum steps)
    [simclr] Ep  10  train_loss=3.7968  train_acc=0.1411  lr=3.00e-04  val_loss=2.8897  val_acc=0.3659
    [simclr] Ep  20  train_loss=1.6570  train_acc=0.5605  lr=2.99e-04  val_loss=0.9991  val_acc=0.7769
    [simclr] Ep  30  train_loss=1.1694  train_acc=0.6881  lr=2.95e-04  val_loss=0.6868  val_acc=0.8441
    [simclr] Ep  40  train_loss=0.9714  train_acc=0.7418  lr=2.89e-04  val_loss=0.5466  val_acc=0.8741
    [simclr] Ep  50  train_loss=0.8523  train_acc=0.7748  lr=2.80e-04  val_loss=0.4808  val_acc=0.8898
    [simclr] Ep  60  train_loss=0.7679  train_acc=0.7968  lr=2.69e-04  val_loss=0.4286  val_acc=0.9022
    [simclr] Ep  70  train_loss=0.7080  train_acc=0.8128  lr=2.56e-04  val_loss=0.3853  val_acc=0.9125
    [simclr] Ep  80  train_loss=0.6663  train_acc=0.8238  lr=2.42e-04  val_loss=0.3640  val_acc=0.9146
    [simclr] Ep  90  train_loss=0.6280  train_acc=0.8339  lr=2.25e-04  val_loss=0.3461  val_acc=0.9191
    [simclr] Ep 100  train_loss=0.5949  train_acc=0.8433  lr=2.08e-04  val_loss=0.3195  val_acc=0.9257
    [simclr] Ep 110  train_loss=0.5719  train_acc=0.8499  lr=1.89e-04  val_loss=0.3028  val_acc=0.9315
    [simclr] Ep 120  train_loss=0.5513  train_acc=0.8560  lr=1.70e-04  val_loss=0.2889  val_acc=0.9362
    [simclr] Ep 130  train_loss=0.5370  train_acc=0.8585  lr=1.51e-04  val_loss=0.2835  val_acc=0.9365
    [simclr] Ep 140  train_loss=0.5235  train_acc=0.8629  lr=1.31e-04  val_loss=0.2712  val_acc=0.9387
    [simclr] Ep 150  train_loss=0.5167  train_acc=0.8649  lr=1.12e-04  val_loss=0.2719  val_acc=0.9388
    [simclr] Ep 160  train_loss=0.5038  train_acc=0.8689  lr=9.33e-05  val_loss=0.2618  val_acc=0.9407
    [simclr] Ep 170  train_loss=0.4946  train_acc=0.8695  lr=7.58e-05  val_loss=0.2559  val_acc=0.9421
    [simclr] Ep 180  train_loss=0.4862  train_acc=0.8722  lr=5.95e-05  val_loss=0.2463  val_acc=0.9456
    [simclr] Ep 190  train_loss=0.4851  train_acc=0.8747  lr=4.48e-05  val_loss=0.2522  val_acc=0.9419
    [simclr] Ep 200  train_loss=0.4738  train_acc=0.8762  lr=3.19e-05  val_loss=0.2516  val_acc=0.9425
    [simclr] Ep 210  train_loss=0.4757  train_acc=0.8771  lr=2.10e-05  val_loss=0.2440  val_acc=0.9450
    [simclr] Ep 220  train_loss=0.4732  train_acc=0.8760  lr=1.24e-05  val_loss=0.2488  val_acc=0.9463
    [simclr] Ep 230  train_loss=0.4734  train_acc=0.8760  lr=6.09e-06  val_loss=0.2390  val_acc=0.9469
    [simclr] Ep 240  train_loss=0.4778  train_acc=0.8752  lr=2.28e-06  val_loss=0.2456  val_acc=0.9430
    [simclr] Ep 250  train_loss=0.4786  train_acc=0.8745  lr=1.00e-06  val_loss=0.2397  val_acc=0.9489
    Done in 14903.8s  |  best=0.2281
    Frozen encoder saved -> /kaggle/working/ckpts_ssl/simclr_encoder_frozen.pt
  ```
- **How to read & relate this output**:
  1. Notice the healthy, monotonic contrastive convergence: `train_loss` falls from `3.7968` to `0.4732` (`train_acc`: `14.11% → 87.71%`), and `val_loss` drops to `0.2281` best (`0.2397` at Ep 250, `val_acc = 94.89%`)—meaning the model reliably distinguishes an augmented window's partner out of `511` negatives in the batch.
  2. Why is `val_loss` consistently roughly half of `train_loss`? In `train` mode, `DNNBackbone` applies `Dropout(0.20)` across all three hidden layers, adding stochastic discrepancy between the two views, whereas `eval` mode turns dropout off during validation.
  3. Notice pre-training took `14,903.8 s` (`248.4 min` ≈ `4.14 hours`)—about 53 minutes longer than BYOL on the same backbone, likely due to computing FFT-based `Aug.freq_mask` and `time_shift` on **both** views (`strong / strong` instead of `weak / strong`) plus `2N × 2N` matrix multiplication.

---

### Cell 64 (Markdown) — Section Header: SimCLRv2
- **What this cell does**: Markdown heading `## SimCLRv2`.
- **Observed Output**: *None (Markdown cell).*
- **How to read & relate this output**: Introduces Cell 65.

---

### Cell 65 (Code, `exec=35`) — Conditional SimCLRv2 Pre-training Block (Skipped)
- **What this cell does**: Evaluates `if RUN_SIMCLRV2:`, which is `False`, skipping SimCLRv2 training.
- **Observed Output**:
  ```text
  [SimCLRv2] Skipped (RUN_SIMCLRV2 = False)
  ```
- **How to read & relate this output**: Confirms SimCLRv2 did not run.

---

### Cell 66 (Markdown) — Section Header: BYOL
- **What this cell does**: Markdown heading `## BYOL`.
- **Observed Output**: *None (Markdown cell).*
- **How to read & relate this output**: Introduces Cell 67.

---

### Cell 67 (Code, `exec=36`) — Conditional BYOL Pre-training Block (Skipped)
- **What this cell does**: Evaluates `if RUN_BYOL:`, which is `False`, skipping BYOL training.
- **Observed Output**:
  ```text
  [BYOL] Skipped (RUN_BYOL = False)
  ```
- **How to read & relate this output**: Confirms BYOL did not run.

---

### Cell 68 (Markdown) — Section Header: TNC
- **What this cell does**: Markdown heading `## TNC`.
- **Observed Output**: *None (Markdown cell).*
- **How to read & relate this output**: Introduces Cell 69.

---

### Cell 69 (Code, `exec=37`) — Conditional TNC Pre-training Block (Skipped)
- **What this cell does**: Evaluates `if RUN_TNC:`, which is `False`, skipping TNC training.
- **Observed Output**:
  ```text
  [TNC] Skipped (RUN_TNC = False)
  ```
- **How to read & relate this output**: Confirms TNC did not run.

---

### Cell 70 (Markdown) — Section Header: Plot SSL Pre-training Loss Curves
- **What this cell does**: Markdown heading `## Plot SSL Pre-training Loss Curves`.
- **Observed Output**: *None (Markdown cell).*
- **How to read & relate this output**: Introduces Cell 71.

---

### Cell 71 (Code, `exec=38`) — Save SSL Pre-training Loss Curve Plot
- **What this cell does**: Invokes `plot_loss_curves(ssl_hist)` for `'SimCLR'`.
- **Observed Output**:
  ```text
    Saved -> /kaggle/working/plots_ssl/ssl_loss_curves.png
  ```
- **How to read & relate this output**: Saves the 250-epoch NT-Xent train/val loss curve to disk (displayed inline later in Cell 79).

---

### Cell 72 (Markdown) — Section Header: Downstream Evaluation
- **What this cell does**: Outlines evaluation steps `(A)` Linear Probe, `(B)` Shallow Heads, `(C)` `k`-NN, `(D)` Label-Efficiency Curves, `(E)` Embedding Analysis, and `(F)` Full Fine-Tune.
- **Observed Output**: *None (Markdown cell).*
- **How to read & relate this output**: Introduces Cell 73.

---

### Cell 73 (Code, `exec=39`) — Step 4: Complete Downstream Evaluation of Pretrained SimCLR Encoder
- **What this cell does**: Clones `ssl_models['SimCLR']`, confirms `fd = 128` (output of `DNNBackbone` without projection head), computes GFLOPs, and runs:
  - `(A)` `linear_probe`
  - `(B)` `shallow_heads` (`MLP`, `SVM`, `DTree`, `RF`)
  - `(C)` `knn_accuracy` (`k=1, 5, 20`)
  - `(D1)` `label_efficiency` (frozen Linear Probe at `1%, 5%, 10%, 25%, 50%`)
  - `(D2)` `label_efficiency_finetune` (unfrozen Fine-Tune at `1%, 5%, 10%, 25%, 50%`)
  - `(E)` `extract_features` + `plot_embeddings` (PCA, t-SNE, UMAP, Silhouette)
  - `(F)` Full `fine_tune` (`90:10`), saving `cm_simclr_90_10.png` and `roc_simclr_90_10.png`, plus printing the 17-class `classification_report`.
- **Observed Output**:
  - **GFLOPs**: `0.001` (`0.000805` exact).
  - **`[A]` Linear Probe**:
    - `C=0.001`: `val_acc=0.2928` | `C=0.01`: `val_acc=0.3373` | `C=0.1`: `val_acc=0.3840` | `C=1`: `val_acc=0.4199` | `C=10`: `val_acc=0.4260` (all converged without `lbfgs` warnings).
    - Test result: `Acc=0.4312`, `F1=0.4277`, `AUC=0.8894`, `best_C=10.0`, `t=308.6s`.
  - **`[B]` Shallow Heads (Frozen Features)**:
    - `MLP`: `Acc=0.7341`, `F1=0.7336`, `AUC=0.9756`, `t=211.9s`
    - `SVM`: `Acc=0.4168`, `F1=0.4076`, `AUC=nan`, `t=266.4s`
    - `DTree`: `Acc=0.5128`, `F1=0.5135`, `AUC=0.7840`, `t=31.4s`
    - `RF`: `Acc=0.7373`, `F1=0.7375`, `AUC=0.9707`, `t=67.2s`
  - **`[C]` Cosine `k`-NN (Frozen L2-Normalized Features)**:
    - `k=1`: **`Acc=0.7529`** (`t=12.5s`) | `k=5`: `Acc=0.7279` (`t=9.8s`) | `k=20`: `Acc=0.6804` (`t=9.8s`)
  - **`[D1]` Label Efficiency (Frozen Linear Probe — `saga` triggered `ConvergenceWarning` across all 5 fractions)**:
    - `1%` (`n=700`): `0.2892` | `5%` (`n=3,504`): `0.3406` | `10%` (`n=7,009`): `0.3557` | `25%` (`n=17,522`): `0.3829` | `50%` (`n=35,045`): `0.3880`
  - **`[D2]` Label Efficiency (Unfrozen Fine-Tune — ran full 100 epochs on every fraction)**:
    - `1%` (`n=700`): `Acc=0.2911`, `F1=0.2860`, `AUC=0.8069`, `t=115.1s`
    - `5%` (`n=3,504`): `Acc=0.4499`, `F1=0.4488`, `AUC=0.9033`, `t=138.7s`
    - `10%` (`n=7,009`): `Acc=0.5487`, `F1=0.5499`, `AUC=0.9381`, `t=165.5s`
    - `25%` (`n=17,522`): `Acc=0.6863`, `F1=0.6871`, `AUC=0.9702`, `t=256.5s`
    - `50%` (`n=35,045`): `Acc=0.7850`, `F1=0.7850`, `AUC=0.9865`, `t=401.9s`
  - **`[E]` Embedding Analysis**:
    - Saved `pca_simclr.png`, `tsne_simclr.png`, `umap_simclr.png`; **`Silhouette score [SimCLR] = -0.1208`**.
  - **`[F]` Full Fine-Tune (`90:10`, 100 epochs, `val_acc`: `0.6601` at Ep 10 → `0.8739` at Ep 90 → `0.8724` at Ep 100)**:
    - Test result: **`Acc=0.8669`**, **`F1=0.8669`**, **`AUC=0.9953`**, `t=699.2s`.
    - Saved `cm_simclr_90_10.png` and `roc_simclr_90_10.png`.
    - Per-class F1 highlights (`8,762` test windows): strongest on **`G15`** (`0.97`, prec `0.98`, rec `0.95`, support `415`), **`G27`** (`0.90`), **`G13`/`G21`/`G23`** (`0.89`), **`G24`** (`0.88`); weakest on **`G19`** (`0.80`, prec `0.81`, rec `0.80`, support `507`) and **`G20`/`G22`/`G26`** (`0.84`). Macro/weighted avg: `0.87` precision, recall, F1.
- **How to read & relate this output**:
  - Look at the contrast between linear and non-linear frozen probes: linear models (`Linear Probe = 43.12%`, `LinearSVC = 41.68%`) struggle because SimCLR's 2-layer non-linear projection head (`mlp`) creates a representation space `h` that is **curved/non-linearly organized rather than linearly separable**. Once non-linear or neighborhood classifiers are applied to the exact same frozen `128`-D features, performance jumps by >30 percentage points (`RF = 73.73%`, `MLP = 73.41%`, `k=1 k-NN = 75.29%`)!
  - Full fine-tuning (`86.69%`) further aligns those features to the 17 class boundaries, yielding the highest `k=1` accuracy among all `SSL_With_DNN` methods (`0.7529`, ahead of `SimCLRv2` `0.7354`, `TNC` `0.7242`, and `BYOL` `0.3198` per [`../report.md`](../report.md)).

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
- **How to read & relate this output**: Saves the dual-curve label-efficiency plot comparing SimCLR's frozen Linear Probe (`28.92%` → `38.80%`) against unfrozen Fine-Tuning (`29.11%` → `78.50%`) from `1%` to `50%` training labels.

---

### Cell 76 (Markdown) — Section Header: Final Summary & Full Report
- **What this cell does**: Markdown heading `## Final Summary & Full Report`.
- **Observed Output**: *None (Markdown cell).*
- **How to read & relate this output**: Introduces `main()` (Cell 77) and its execution (Cell 78).

---

### Cell 77 (Code, `exec=41`) — `main()` Comprehensive Reporting & Plot Regeneration Function
- **What this cell does**: Defines `main()` organized into `SECTION 0`–`SECTION 15` to summarize in-memory or disk-cached results, print GFLOPs, SSL wall times, all downstream tables, Linear Probe vs. Fine-Tune gains, label-efficiency tables, ASCII Silhouette bars, regenerate Plots 1–4, verify Plot 5, check output artifact existence on disk, and print a final executive summary.
- **Observed Output**: *No stdout/display output.* (Defines `main()` only; executed in Cell 78.)
- **How to read & relate this output**: Contains two minor reporting quirks observed when executed in Cell 78: Section 14 checks for `cm_simclr_main.png` / `roc_simclr_main.png` instead of `cm_simclr_90_10.png` / `roc_simclr_90_10.png` and looks for CSV/JSON files that are never exported by earlier cells.

---

### Cell 78 (Code, `exec=42`) — Execute `main()` Summary & Plot Regeneration
- **What this cell does**: Calls `main()` to print all summary sections and regenerate Plots 1–4.
- **Observed Output**:
  - **Sections 1–3**: Loaded `9` rows from memory for `['SimCLR']`; `GFLOPs = 0.0008` (`0.000805` in Sec 13); SSL pre-training wall time = **`14903.8 s` (`248.4 min`)**.
  - **Sections 4–8**: Confirms Linear Probe `0.4312` vs. Fine-Tune `0.8669` (`Acc Gain = +0.4357`, `F1 Gain = +0.4392`); Best Shallow Head `shallow_RF = 0.7373`; Best `k`-NN `knn_k1 = 0.7529`.
  - **Sections 9–10**: Prints frozen LP label efficiency (`1%: 0.2892`, `5%: 0.3406`, `10%: 0.3557`, `25%: 0.3829`, `50%: 0.3880`) and Silhouette score **`-0.1208` (`negative — overlapping clusters`)**.
  - **Section 12**: Regenerates `ssl_loss_curves.png`, `ssl_comparison.png`, `label_efficiency.png`, `pca_simclr.png`, `tsne_simclr.png`, `umap_simclr.png`, and verifies `[EXISTS]` for `cm_simclr_90_10.png` and `roc_simclr_90_10.png`.
  - **Section 14 (Checklist)**: Reports `[✓ EXISTS]` for `aug_recipe.json`, `ssl_loss_curves.png`, `ssl_comparison.png`, `label_efficiency.png`, `pca_simclr.png`, `tsne_simclr.png`, `umap_simclr.png`, and `simclr_encoder_frozen.pt`; reports `[✗ MISSING]` for `ssl_results.csv`, `label_efficiency.csv`, `full_report.json`, `cm_simclr_main.png`, and `roc_simclr_main.png`.
  - **Section 15 (Final Summary)**: `DNN 512→256→256 (404,864 params)`, `Feature dim: 128`, `SSL epochs: 250`, `Classes: 17 (G13–G29)`, `Train/Val/Test: 70,091 / 8,761 / 8,762`; Fine-Tune (`Acc=0.8669`, `F1=0.8669`, `Prec=0.8676`, `Rec=0.8669`, `AUC=0.9953`) vs. Linear Probe (`Acc=0.4312`, `F1=0.4277`, `AUC=0.8894`); `[✓] SimCLR`, `[—]` for SimCLRv2, BYOL, TNC.
- **How to read & relate this output**: Consolidates every metric from the SimCLR v1 run and verifies all 8 PNG plots and `simclr_encoder_frozen.pt` before Cell 79 renders them inline.

---

### Cell 79 (Code, `exec=43`) — Display All Saved Plots Inline
- **What this cell does**: Iterates through sorted `.png` files in `/kaggle/working/plots_ssl` and displays each via `IPython.display.Image`.
- **Observed Output**: Prints `Found 8 plots` and displays 8 inline PNG images:
  1. `CM SIMCLR 90 10` (`cm_simclr_90_10.png`)
  2. `LABEL EFFICIENCY` (`label_efficiency.png`)
  3. `PCA SIMCLR` (`pca_simclr.png`)
  4. `ROC SIMCLR 90 10` (`roc_simclr_90_10.png`)
  5. `SSL COMPARISON` (`ssl_comparison.png`)
  6. `SSL LOSS CURVES` (`ssl_loss_curves.png`)
  7. `TSNE SIMCLR` (`tsne_simclr.png`)
  8. `UMAP SIMCLR` (`umap_simclr.png`)
- **How to read & relate this output**: Visually confirms all diagnostic curves, confusion matrices, ROC plots, and embedding projections were written cleanly to disk and embedded in the notebook.

---

## 4. Important Notes, Caveats & Gotchas

1. **Window-Level Split & 50%-Overlap Data Leakage (Critical Caveat)**:
   - `DataManager.build_windows_to_disk` slices consecutive `400`-sample (`200 ms`) windows with a `200`-sample (`100 ms`) stride—meaning **adjacent windows overlap by 50% (200 shared samples)**—and Cell 57 splits pooled windows randomly via `StratifiedShuffleSplit`.
   - Because windows from the *same* gesture repetition and *same* subject can fall into train, val, and test simultaneously, test performance (including `75.29%` `k=1` k-NN and `86.69%` fine-tune) is optimistic compared to strict repetition-disjoint or Leave-One-Subject-Out (LOSO) evaluation.
2. **Sample Filtering Boundary Straddling**:
   - `EMGPreprocessor.load` removes rest (`0`) and non-Exercise-B samples *before* concatenating `.mat` files and sliding windows. Windows near file or gesture transitions can straddle two distinct repetitions, assigned one label via majority vote.
3. **Why Non-Linear Probes (`73.73%` RF / `75.29%` `k=1`) Beat Linear Probes (`43.12%`) on SimCLR `DNNBackbone`**:
   - `_extract_features_torch` compresses each raw `(48, 400)` window into `336` fixed time-domain features (with non-differentiable `ZC`/`SSC` counts) *before* any learnable weights.
   - SimCLR optimizes NT-Xent after a 2-layer non-linear projection head (`128→256→128`), allowing `DNNBackbone` output `h` to encode instance and gesture similarity along non-linear manifolds rather than linearly separable hyperplanes. Hence `Linear Probe` (`43.12%`) and `LinearSVC` (`41.68%`) lag substantially behind `RandomForest` (`73.73%`), `MLP` (`73.41%`), and `k=1` cosine `k`-NN (`75.29%`).
   - Still, `SimCLRv1_DNN` (`86.69%` fine-tune) trails supervised `Task_2/DNN` (`92.83%`, which trains directly on cross-entropy at `lr=0.005` with standardized features) and raw-signal convolutional SimCLRv1 models (`98.33%` ResNet1D, `98.12%` CustomCNN; see [`../report.md`](../report.md)).
4. **Hardcoded Kaggle Paths & Local Execution**:
   - `Config` hardcodes `/kaggle/input` and `/kaggle/working`. Local execution requires overriding `KAGGLE_INPUT` and `KAGGLE_WORKING` in Cell 5, and `num_workers=2` may need changing to `0` on some local machines.
5. **No Early Stopping in `SSLTrainer.fit`**:
   - Cell 27 tracks `pat` without any `break` check, so SSL pre-training always runs all `250` epochs (`14,903.8 s` ≈ `4.14 hours` on Tesla T4), though it reloads the best validation checkpoint (`val_loss = 0.2281`) at completion.
6. **Gradient Accumulation Boundary Behavior**:
   - With `70,091` train windows, `SSL_BATCH=256`, and `drop_last=True`, there are `273` batches/epoch (`273 = 68 × 4 + 1`). On batch `273`, `(i + 1) == len(loader)` triggers an optimizer step over just **1 batch** while still dividing loss by `4`. Note also that unlike BYOL, SimCLR's NT-Xent contrastive pool per physical forward pass is `N = 256` (`511` negatives)—gradient accumulation averages gradients across 4 batches of `256` rather than forming a true `1024`-sample (`2047`-negative) similarity matrix.
7. **Section 14 Output Checklist & Label-Efficiency Table Discrepancies**:
   - In Cell 78 (`main()`), Section 14 reports `[✗ MISSING]` for `ssl_results.csv`, `label_efficiency.csv`, and `full_report.json` (none of those files are ever written by the notebook), and checks `cm_simclr_main.png` / `roc_simclr_main.png` instead of the actual saved files `cm_simclr_90_10.png` / `roc_simclr_90_10.png`.
   - Section 9 prints only frozen Linear Probe label efficiency (`le_results`), omitting `ft_le_results` from the console table even though `plot_label_efficiency` plots both.
8. **SAGA `ConvergenceWarning` & Missing SVM AUC**:
   - In `[D1]` Label Efficiency, `LogisticRegression(..., solver='saga')` emitted `ConvergenceWarning` across all 5 fractions (`1%`–`50%`), meaning coefficients had not fully converged at `max_iter=1000/2000`. Additionally, `LinearSVC` has no `predict_proba`, yielding `roc_auc = NaN` for `shallow_SVM`.
9. **`GFLOPs` Underestimation**:
   - `estimate_gflops` (`0.000805` GFLOPs) only hooks `Conv1d`, `Linear`, and `BatchNorm1d`, excluding the cost of `_extract_features_torch`.
10. **Compute Budget & Reproducibility**:
    - Total Papermill runtime on a Kaggle Tesla T4 GPU was `19,407.21 s` (~`5.39 hr`), with `14,903.8 s` (`248.4 min`) spent in SimCLR pre-training alone. Seeds are fixed (`SEED=42`), without `torch.backends.cudnn.deterministic = True`.

---

## 5. Summary of Results & Related Files

### Final Metrics Summary (`SimCLR v1` + `DNNBackbone`, `90:10` Split)

**SSL Pre-training Summary (Cell 63):**
- **Best Validation NT-Xent Loss**: `0.2281` (Ep 250 logged `val_loss = 0.2397`, top-1 contrastive `val_acc = 0.9489`)
- **Final Epoch Train Metrics (Ep 250)**: `train_loss = 0.4786`, top-1 contrastive `train_acc = 0.8745`
- **Pre-training Wall Time**: `14,903.8 s` (`248.4 min`) | **Encoder Params**: `404,864` | **GFLOPs**: `0.000805` | **Silhouette Score**: `-0.1208`

**Downstream Evaluation Results (Cells 73 & 78):**

| Evaluation Method | Encoder State | Accuracy | Precision (W) | Recall (W) | F1 (W) | ROC-AUC (W) | Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `linear_probe` (`best_C=10.0`) | Frozen | 0.4312 | 0.4307 | 0.4312 | 0.4277 | 0.8894 | 308.59 |
| `shallow_MLP` | Frozen | 0.7341 | 0.7373 | 0.7341 | 0.7336 | **0.9756** | 211.93 |
| `shallow_SVM` (`LinearSVC`) | Frozen | 0.4168 | 0.4158 | 0.4168 | 0.4076 | — (`NaN`) | 266.39 |
| `shallow_DTree` | Frozen | 0.5128 | 0.5155 | 0.5128 | 0.5135 | 0.7840 | 31.37 |
| `shallow_RF` | Frozen | 0.7373 | 0.7416 | 0.7373 | 0.7375 | 0.9707 | 67.23 |
| `knn_k1` (Cosine) | Frozen | **0.7529** | — | — | — | — | 12.53 |
| `knn_k5` (Cosine) | Frozen | 0.7279 | — | — | — | — | 9.79 |
| `knn_k20` (Cosine) | Frozen | 0.6804 | — | — | — | — | 9.80 |
| **`fine_tune` (Full `90:10`)** | **Unfrozen** | **0.8669** | **0.8676** | **0.8669** | **0.8669** | **0.9953** | 699.25 |

**Label-Efficiency Results (`1%`–`50%` of Training Set, Cell 73):**

| Labeled Fraction | `N` Labeled | Frozen Linear Probe Acc | Fine-Tune Acc | Fine-Tune F1 (W) | Fine-Tune AUC (W) | Fine-Tune Time (s) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1%` | 700 | 0.2892 | 0.2911 | 0.2860 | 0.8069 | 115.1 |
| `5%` | 3,504 | 0.3406 | 0.4499 | 0.4488 | 0.9033 | 138.7 |
| `10%` | 7,009 | 0.3557 | 0.5487 | 0.5499 | 0.9381 | 165.5 |
| `25%` | 17,522 | 0.3829 | 0.6863 | 0.6871 | 0.9702 | 256.5 |
| `50%` | 35,045 | 0.3880 | 0.7850 | 0.7850 | 0.9865 | 401.9 |

### Related Files
- **Task 4 Master Report**: [`../report.md`](../report.md) — Cross-method comparison (`SimCLRv1`, `SimCLRv2`, `BYOL`, `TNC`) across `ResNet1D`, `DNN`, and `CustomCNN`.
- **Sibling `SSL_With_DNN` Notebooks**:
  - [`BYOL_DNN_(90_10).ipynb`](./BYOL_DNN_(90_10).ipynb) ([Study Notes](./BYOL_DNN_(90_10).md)) — BYOL with `DNNBackbone`.
  - [`SimCLRv2_DNN_(90_10).ipynb`](./SimCLRv2_DNN_(90_10).ipynb) — SimCLRv2 (3-layer projector + distillation) with `DNNBackbone`.
  - [`TNC_DNN_(90_10).ipynb`](./TNC_DNN_(90_10).ipynb) — Temporal Neighbourhood Coding with `DNNBackbone`.
- **Same SSL Method (`SimCLR v1`) on Other Backbones**:
  - [`../SSL_With_ResNet1D/SimCLRv1(90_10).ipynb`](../SSL_With_ResNet1D/SimCLRv1(90_10).ipynb) — SimCLRv1 with ResNet1D (`0.6095` LP, `0.9833` FT).
  - [`../SSL_With_CustomCNN/SimCLRv1_CustomCNN_(90_10).ipynb`](../SSL_With_CustomCNN/SimCLRv1_CustomCNN_(90_10).ipynb) — SimCLRv1 with Custom CNN (`0.5895` LP, `0.9812` FT).
- **Task 2 Supervised DNN Baseline**:
  - [`../../Task_2/DNN/readme.md`](../../Task_2/DNN/readme.md) & [`../../Task_2/DNN/DNN_Paper_90-80_80-20.ipynb`](../../Task_2/DNN/DNN_Paper_90-80_80-20.ipynb) ([Notes](../../Task_2/DNN/DNN_Paper_90-80_80-20.md)) — Supervised `PaperDNN` baseline (`92.83%` at 90:10).
