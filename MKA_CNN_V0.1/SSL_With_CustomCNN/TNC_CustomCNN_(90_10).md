# Study Notes: `TNC_CustomCNN_(90_10).ipynb`

| Property | Value |
| :--- | :--- |
| **Notebook** | [`TNC_CustomCNN_(90_10).ipynb`](./TNC_CustomCNN_(90_10).ipynb) |
| **Folder** | `Project_Code/SSL_Task4/SSL_With_CustomCNN/` |
| **Dataset / Task** | NinaPro DB7 (22 subjects), Exercise B gestures `G13`–`G29` (`17` classes), `48` channels (`12` sEMG + `36` ACC), `200 ms` windows (`400` samples @ `2000 Hz`, `50%` overlap, `87,614` total windows) |
| **Model / Backbone & SSL Method** | **Custom 1D CNN** (`CustomCNNEncoder`, aliased `ResNet1D`, `513,392` encoder params; `FEAT_DIM = 128`, `0.1487` GFLOPs) pre-trained with **TNC (Temporal Neighbourhood Coding)** (`±5`-window / `±500 ms` temporal neighborhood, `5` Monte-Carlo negatives per anchor, binary MLP discriminator, `250` epochs) |
| **Evaluation Split / Protocol** | Stratified random window-level `90:10` split (`78,852` train+val / `8,762` test; train+val further split into `70,091` train / `8,761` val); evaluated with Linear Probe, Shallow Heads (MLP, LinearSVC, Decision Tree, Random Forest), cosine k-NN (`k = 1, 5, 20`), Label-Efficiency curves (`1%`–`50%` frozen Linear Probe and unfrozen Fine-Tune), PCA/t-SNE/UMAP + Silhouette score, and Full Fine-Tuning (`100` epochs) |
| **Total Cells** | `81` (`Cell 0` to `Cell 80`: `37` Markdown cells, `44` Code cells) |
| **Execution Environment** | Kaggle Notebook (`nvidiaTeslaT4` GPU, CUDA enabled, Python `3.12.12`, Papermill run duration `34,872.88 s` ≈ `9 h 41 m` from `2026-04-09 19:13:44 UTC` to `2026-04-10 04:54:57 UTC`) |

---

## 1. Purpose of the Notebook

This notebook implements and benchmarks **Temporal Neighbourhood Coding (TNC)** self-supervised pre-training using a lightweight **Custom 1D Convolutional Neural Network with Squeeze-and-Excitation channel attention** (`CustomCNNEncoder`) on multimodal surface electromyography (sEMG) and accelerometer (ACC) gesture windows from **NinaPro DB7 (Exercise B, gestures `G13`–`G29`)** under a **`90:10` train+val / test split**.

Within [`Project_Code/SSL_Task4/`](../report.md), the repository compares **four SSL methods** (`SimCLRv1`, `SimCLRv2`, `BYOL`, `TNC`) across **three core encoder architectures** (`ResNet1D`, `DNN`, and `Custom CNN`) plus `PatchTST`. This notebook lives inside [`SSL_With_CustomCNN/`](./) and isolates **TNC** (`RUN_TNC = True`) within the shared multi-model pipeline so that its `250`-epoch pre-training (`~8 h 13 m` because each anchor encodes `7` windows: `1` anchor + `1` neighbor + `5` negatives) and full downstream benchmark (`~1 h 28 m`) complete within a single Kaggle GPU run.

**Main takeaway:**
- Among all SSL objectives trained on `CustomCNNEncoder`, **TNC yields by far the strongest frozen representations**: **`0.7424`** Linear Probe accuracy (vs `0.6875` SimCLRv2, `0.6645` BYOL, `0.5895` SimCLRv1), **`0.9642`** `1`-NN accuracy, **`0.9558`** Random Forest, and **`0.9506`** shallow MLP — all without updating a single backbone parameter.
- With **end-to-end fine-tuning** (`100` epochs), accuracy improves further by **`+24.44` percentage points** to **`0.9868`** (`F1_w = 0.9868`, `ROC-AUC = 0.9999`), outperforming both SimCLRv1 (`0.9812`) and SimCLRv2 (`0.9836`) on the same Custom CNN backbone (`0.1487` GFLOPs).

---

## 2. Required Resources & Prerequisites (To Understand Every Cell & Output)

### Python Libraries & Frameworks
- **PyTorch (`torch`, `torch.nn`, `torch.nn.functional`, `Dataset`, `DataLoader`, `Adam`, `LambdaLR`, `CosineAnnealingLR`, `torch.fft`)**: Implements the 1D CNN backbone, binary discriminator network, TNC neighborhood loss, weak/strong signal augmentations, gradient-accumulated pre-training, and downstream fine-tuning.
- **NumPy (`numpy`) & Pandas (`pandas`)**: Manage memory-mapped `.npy` arrays (`mmap_mode='r'`, `open_memmap`), binary search over sorted subject offsets (`np.searchsorted`), online normalization statistics, and evaluation tables.
- **SciPy (`scipy.io.loadmat`, `scipy.signal.resample_poly`)**: Reads NinaPro MATLAB `.mat` files and performs rational polyphase resampling to upsample accelerometer channels from `148 Hz` to `2000 Hz`.
- **scikit-learn (`StratifiedShuffleSplit`, `StandardScaler`, `LogisticRegression`, `LinearSVC`, `DecisionTreeClassifier`, `RandomForestClassifier`, `MLPClassifier`, `KNeighborsClassifier`, `PCA`, `TSNE`, `label_binarize`, metrics)**: Runs stratified splitting, scaling, all frozen-feature probes, 2D embeddings, Silhouette score, confusion matrices, classification reports, and OvR ROC-AUC.
- **UMAP (`umap.UMAP`)**: Optional manifold projection library installed and active (`HAS_UMAP = True`) for 2D embedding plots.
- **Matplotlib (`matplotlib`, `Agg` backend) & Seaborn (`seaborn`)**: Export high-resolution (`150 dpi`) PNG figures for loss curves, comparison bars, label-efficiency curves, confusion matrices, ROC curves, and PCA/t-SNE/UMAP scatter plots.
- **`tqdm.auto`**: Displays progress bars during subject caching, window counting/writing, and chunked normalization.

### Dataset & Domain Concepts
- **NinaPro DB7 (Exercise B: `G13`–`G29`)**: A public myoelectric prosthetic dataset recorded across **22 subjects** (`Subject_1`–`Subject_22`). Exercise B spans `17` wrist/hand/finger gestures (`restimulus` `13`–`29`), zero-indexed to `0`–`16` (`Config.GESTURE_MIN = 13`).
- **48 Multimodal Channels (`12` sEMG + `36` ACC)**:
  - `12` sEMG electrodes sampled at `2000 Hz`.
  - `36` accelerometer (ACC) channels (tri-axial sensors across 12 wireless modules) sampled at `148 Hz` and polyphase-resampled to align sample-for-sample with the `2000 Hz` sEMG recordings.
- **Sliding Windows & Memory-Mapped Disk Streaming**:
  - `200 ms` windows (`400` samples) with `100 ms` stride (`200` samples, `50%` overlap) yield **`87,614` windows** of shape `(87614, 48, 400)` (`~6.73 GB` as `float32`).
  - Memmap `.npy` files (`X_raw.npy`, `X_tr_n.npy`, `X_vl_n.npy`, `X_te_n.npy`) and metadata (`X_meta.npy`, `[87614, 2] = [subject_id, sample_offset]`) allow `DataLoader` workers to page in only active batches without exceeding Kaggle RAM limits.
- **Data Augmentation Recipe (`Aug`)**:
  - **Weak view** *(used by `TNCTemporalDS`)*: Gaussian jitter (`σ = 0.03`) + per-channel scaling (`±8%`).
  - **Strong view** *(defined for contrastive methods)*: Gaussian jitter (`σ = 0.05`) + scaling (`±15%`) + zero-padded time shift (`±10%`) + contiguous time masking (`10%`) + channel dropout (`p = 0.10`) + FFT frequency masking (`5%` of bins zeroed).
- **Temporal Neighbourhood Coding (TNC) Pretext Objective (Tonekaboni et al., ICLR 2021)**:
  - Exploits **local temporal stationarity** in continuous physiological signals: windows close together in time within the same subject recording are likely generated by the same underlying gesture state, whereas temporally distant windows represent distinct states.
  - **Neighborhood Sampler (`TNCTemporalDS`)**: Using `X_meta.npy`, searches sorted timestamps for the anchor's subject (`sid`) via `np.searchsorted`. Windows within `±DELTA_STEPS` (`±5` window steps = `±1,000` raw samples = **`±500 ms`**) form the neighborhood from which `1` positive neighbor `x_pos` is randomly drawn (excluding the anchor itself). `MC_SAMPLE = 5` negative windows `x_negs` are sampled from outside `±500 ms` (same subject first, falling back to non-neighbor split windows if needed). All `7` windows (`x_anchor`, `x_pos`, `5 × x_negs`) receive light `Aug.weak` perturbation.
  - **Encoder + Binary Discriminator (`TNC`)**: `CustomCNNEncoder` maps all `7` views per anchor into `128`-D representations ($z_a, z_p, z_{n,1..5}$). A binary MLP discriminator $D([z_a, z_b])$ (`Linear(256, 512) → ReLU → Dropout(0.5) → Linear(512, 1)`) predicts the probability that $(z_a, z_b)$ are temporal neighbors, trained with $-\log p_{\text{pos}} - \frac{1}{5}\sum_{m=1}^{5}\log(1 - p_{\text{neg},m})$. *(Note: unlike the original paper's adaptive ADF stationarity radius and PU-weighted debiased loss, this notebook uses a fixed `±500 ms` neighborhood and leaves `debiased = False`.)*
- **Downstream Evaluation Suite**:
  - **(A) Linear Probe**: `StandardScaler` + multinomial `LogisticRegression` tuned over `C ∈ (1e-3, 1e-2, 0.1, 1.0, 10.0)` on validation accuracy, retrained on `train + val`.
  - **(B) Shallow Heads**: `MLPClassifier(256, 128)`, `LinearSVC`, `DecisionTreeClassifier(max_depth=20)`, and `RandomForestClassifier(100)` fit on frozen scaled `128`-D features.
  - **(C) Cosine k-NN**: Non-parametric `KNeighborsClassifier(metric='cosine')` on L2-normalized features for `k ∈ {1, 5, 20}`.
  - **(D1/D2) Label Efficiency**: Stratified `1%`, `5%`, `10%`, `25%`, and `50%` subsets (`700` to `35,045` windows) evaluated under frozen Linear Probe (`saga` solver) and unfrozen Fine-Tuning.
  - **(E) Embedding Analysis**: PCA, t-SNE (`perplexity=40`), UMAP, and Euclidean `silhouette_score` on `3,000` sampled test embeddings.
  - **(F) Full Fine-Tuning**: Unfreezes `CustomCNNEncoder` (`LR = 1e-4`) alongside a new `Linear(128, 17)` head (`LR = 1e-3`) for up to `100` epochs with cosine decay and `15`-epoch early stopping after a `20`-epoch warmup.

### Evaluation Metrics & Output Reading Concepts
- **Balanced Discriminator Accuracy (`train_acc` / `val_acc` during TNC SSL)**: Computed as `0.5 * (P(p_pos > 0.5) + P(p_neg < 0.5))`. Reaching `~0.974` shows the encoder + discriminator cleanly distinguishes temporally adjacent (`±500 ms`) muscle/kinematic states from distant states across subjects.
- **Accuracy & Weighted Precision / Recall / F1 (`f1_w`)**: Weighted averages account for slight class support imbalances across the `17` gestures (`415` test samples in `G15` vs `647` in `G26`).
- **One-vs-Rest Weighted ROC-AUC**: Evaluates probability calibration and class ranking (`NaN` for `LinearSVC` because it outputs decision margins rather than probabilities).
- **Silhouette Score (`[-1, +1]`)**: Evaluates global Euclidean cluster tightness relative to nearest neighbor clusters. TNC scores `-0.0748` on raw frozen `128`-D embeddings yet achieves `0.9642` on `1`-NN and `0.9558` on Random Forest — showing that representations preserve tight local gesture neighborhoods across curved or subject-specific manifolds rather than collapsing all 22 subjects into single spherical Euclidean blobs per gesture.
- **GFLOPs**: Estimated compute (`2 × MACs / 1e9`) for a single `(1, 48, 400)` forward pass through `TNC.encode(x)` (`0.148669` GFLOPs).

### Helpful External Reference Links
- [TNC Paper — *Unsupervised Representation Learning for Time Series with Temporal Neighborhood Coding* (Tonekaboni et al., ICLR 2021)](https://arxiv.org/abs/2106.00750)
- [SimCLR v1 Paper — *A Simple Framework for Contrastive Learning of Visual Representations* (Chen et al., ICML 2020)](https://arxiv.org/abs/2002.05709)
- [SimCLRv2 Paper — *Big Self-Supervised Models are Strong Semi-Supervised Learners* (Chen et al., NeurIPS 2020)](https://arxiv.org/abs/2006.10029)
- [BYOL Paper — *Bootstrap Your Own Latent* (Grill et al., NeurIPS 2020)](https://arxiv.org/abs/2006.07733)
- [NinaPro Database Official Portal (DB7)](https://ninapro.hevs.ch/)
- [PyTorch `torch.nn` Documentation](https://pytorch.org/docs/stable/nn.html)
- [PyTorch `torch.fft` Documentation](https://pytorch.org/docs/stable/fft.html)
- [PyTorch `CosineAnnealingLR` Documentation](https://pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.CosineAnnealingLR.html)
- [SciPy `resample_poly` Documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.resample_poly.html)
- [scikit-learn Model Evaluation & Metrics](https://scikit-learn.org/stable/modules/model_evaluation.html)
- [UMAP Documentation](https://umap-learn.readthedocs.io/en/latest/)

---

## 3. Complete Cell-by-Cell Explanation & Output Reading Guide

### Cell 0 (Markdown) — Section Header: `## Imports`
- **What this cell does**: Renders the top-level heading `## Imports` to introduce all package imports.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Sets up the notebook layout prior to Cell 1.

---

### Cell 1 (Code) — Library Imports, Optional UMAP Check & Plot Styling (`exec=1`)
- **What this cell does**:
  - Imports Python standard libraries (`os`, `gc`, `time`, `json`, `random`, `warnings`, `Path`, `deepcopy`, `gcd`), numerical/signal tools (`numpy`, `pandas`, `scipy.io`, `scipy.signal.resample_poly`), Matplotlib (configuring `matplotlib.use('Agg')` before `pyplot` for headless PNG generation), Seaborn, and `tqdm.auto`.
  - Imports PyTorch (`torch`, `nn`, `F`, `Dataset`, `DataLoader`, `Adam`, `CosineAnnealingLR`) and scikit-learn (`StratifiedShuffleSplit`, evaluation metrics, linear/shallow classifiers, `PCA`, `TSNE`, `label_binarize`).
  - Attempts `from umap import UMAP` and sets `HAS_UMAP = True`.
  - Suppresses Python warnings, sets `TF_CPP_MIN_LOG_LEVEL=3` and `CUDA_MODULE_LOADING=LAZY`, and applies `seaborn-v0_8-darkgrid` style with palette `husl`.
- **Observed Output** (`imgs=0, widgets=0, errs=[]`):
  ```text
  2026-04-09 19:14:12.055263: E external/local_xla/xla/stream_executor/cuda/cuda_fft.cc:467] Unable to register cuFFT factory...
  WARNING: All log messages before absl::InitializeLog() is called are written to STDERR
  E0000 ... cuda_dnn.cc:8579 Unable to register cuDNN factory...
  E0000 ... cuda_blas.cc:1407 Unable to register cuBLAS factory...
  W0000 ... computation_placer.cc:177 computation placer already registered...
  UMAP available.
  Imports OK
  ```
- **How to read & relate this output**: The XLA/CUDA plugin registration logs originate harmlessly from Kaggle's preloaded C++ environment during library initialization (`umap`). `UMAP available.` confirms UMAP visualizations will execute in Step 4 `[E]`, and `Imports OK` confirms clean setup.

---

### Cell 2 (Markdown) — Section Header: `## Model Selection`
- **What this cell does**: Renders `## Model Selection`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces the boolean toggle switches in Cell 3.

---

### Cell 3 (Code) — SSL Method Toggle Flags (`exec=2`)
- **What this cell does**:
  - Sets `RUN_SIMCLR = False`, `RUN_SIMCLRV2 = False`, `RUN_BYOL = False`, `RUN_TNC = True`.
  - Validates that at least one flag is `True` and prints the selected model list.
- **Observed Output** (`imgs=0, widgets=0, errs=[]`):
  ```text
  Selected models: ['TNC']
  ```
- **How to read & relate this output**: Confirms only **TNC** is enabled; Cells 64 (`SimCLR`), 66 (`SimCLRv2`), and 68 (`BYOL`) will skip execution while Cell 70 (`TNC`) runs pre-training.

---

### Cell 4 (Markdown) — Section Header: `## Configuration`
- **What this cell does**: Renders `## Configuration`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces `Config` and deterministic seeding in Cell 5.

---

### Cell 5 (Code) — Path Discovery, `Config` Hyperparameters & Random Seeding (`exec=3`)
- **What this cell does**:
  - Defines `_find_kaggle_input()` to recursively search `/kaggle/input` (depth `≤ 5`) for `subject_*` directories, falling back to `/kaggle/input/ninapro-db7/Dataset`.
  - Defines `Config` containing:
    - Working directories under `/kaggle/working`: `ckpts_ssl`, `cache_exB`, `splits`, `plots_ssl`, `results_ssl`.
    - Dataset parameters: `SUBJECTS = 1..22`, `EMG_FS = 2000`, `ACC_FS = 148`, `TARGET_FS = 2000`, `EMG_KEY = 'emg'`, `ACC_KEY = 'acc'`, `LBL_KEY = 'restimulus'`, `GESTURE_MIN = 13`, `GESTURE_MAX = 29` (`N_CLASSES = 17`), `EMG_CH = 12`.
    - Windowing: `WIN_MS = 200` (`WIN_SAMPLES = 400`), `STEP_MS = 100` (`STEP_SAMPLES = 200`).
    - Backbone/projection settings: `BASE_FILTERS = 64`, `FEAT_DIM = 128`, `PROJ_DIM = 128`, `PRED_DIM = 256`, `TEMPERATURE = 0.07`.
    - SSL training: `SSL_EPOCHS = 250`, `SSL_BATCH = 256`, `SSL_ACCUM = 4` (effective batch `1024`), `SSL_LR = 3e-4`, `SSL_WARMUP = 10`, `SSL_WD = 1e-4`.
    - Fine-tuning: `FT_EPOCHS = 100`, `FT_BATCH = 256`, `FT_LR = 1e-3`, `FT_WD = 1e-4`, `FT_PATIENCE = 15`.
    - Split fractions: `TEST_FRAC = 0.10`, `VAL_FRAC = round(0.10 / (1.0 - 0.10), 4)` (`0.1111`, giving an `80%` train / `10%` val / `10%` test partition).
    - Misc: `SEED = 42`, `NUM_WORKERS = 2`, `DEVICE = cuda` if available.
  - Fixes seeds for `random`, `numpy`, `torch`, and `torch.cuda`, creates output directories, and prints configuration info.
- **Observed Output** (`imgs=0, widgets=0, errs=[]`):
  ```text
  Device      : cuda
  Window      : 400 samples  (200 ms @ 2000 Hz)
  Classes     : 17  (G13-G29)
  SSL epochs  : 250
  ```
- **How to read & relate this output**: Confirms CUDA GPU acceleration, `400`-sample (`200 ms`) windows, `17` target gesture classes (`G13`–`G29`), and `250` epochs for TNC pre-training.

---

### Cell 6 (Markdown) — Section Header: `## Data Loading & Windowing`
- **What this cell does**: Renders `## Data Loading & Windowing`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces `EMGPreprocessor` and `DataManager` in Cell 7.

---

### Cell 7 (Code) — `EMGPreprocessor` and `DataManager` Classes (`exec=4`)
- **What this cell does**:
  - **`EMGPreprocessor`**:
    - `_key()` resolves keys (`emg`, `acc`/`glove`, `restimulus`/`stimulus`/`label`/`labels`) case-insensitively from `.mat` dictionaries.
    - `load(mat_path)` casts `emg` (`float32`) and `labels` (`int32`), resamples `acc` from `148 Hz` to match `len(emg)` via `resample_poly` when lengths differ (trimming or zero-padding residuals), truncates to `min(len(emg), len(labels))`, and filters to rows with `13 <= labels <= 29`.
  - **`DataManager`**:
    - `load_all()` loads and compresses each subject (`1`–`22`) into `/kaggle/working/cache_exB/subj_XX_exB.npz`.
    - `build_windows_to_disk(subjects, n_acc_ch)` runs two passes: Pass 1 counts windows (`(len(emg) - 400) // 200 + 1` per subject), allocates `X_raw.npy` `(N, 48, 400)`, `y_raw.npy` `(N,)`, and **`X_meta.npy`** `(N, 2)` (`[subject_id, sample_offset]`); Pass 2 writes transposed `(48, 400)` windows, zero-indexed majority-vote gesture labels (`0..16`), and exact sample offsets `s` needed by `TNCTemporalDS` in Cell 24/70.
- **Observed Output** (`imgs=0, widgets=0, errs=[]`):
  ```text
  Data classes defined.
  ```
- **How to read & relate this output**: `X_meta.npy` is especially critical for **TNC**: unlike SimCLR/BYOL, TNC relies on `(subject_id, sample_offset)` to determine which windows lie inside or outside the `±500 ms` temporal neighborhood.

---

### Cell 8 (Markdown) — `## Augmentation Recipe` Summary Table
- **What this cell does**: Documents the **Weak view** (`Gaussian Jitter σ=0.03`, `Amplitude Scale ±8%`) and **Strong view** (`Gaussian Jitter σ=0.05`, `Amplitude Scale ±15%`, `Time Shift ±10%`, `Time Mask 10%`, `Channel Drop p=0.10`, `Frequency Mask 5% FFT bins`), noting the recipe is saved to `results_ssl/aug_recipe.json`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Documents the augmentation definitions coded in Cell 9; note that **TNC** uses the **Weak view** (`jitter` + `scale`) in Cell 70 so temporal neighborhoods are perturbed lightly without masking away local stationarity cues.

---

### Cell 9 (Code) — `Aug` Signal Augmentation Class & Recipe Export (`exec=5`)
- **What this cell does**:
  - Defines `class Aug` containing `RECIPE` and six static transforms on `(C, T)` tensors: `jitter`, `scale`, `time_shift`, `time_mask`, `freq_mask` (`torch.fft.rfft` / `irfft`), and `chan_drop`.
  - Exposes `Aug.weak(x)` and `Aug.strong(x)` and writes `Aug.RECIPE` to `/kaggle/working/results_ssl/aug_recipe.json`.
- **Observed Output** (`imgs=0, widgets=0, errs=[]`):
  ```text
  Augmentation recipe saved -> /kaggle/working/results_ssl/aug_recipe.json
  WEAK  view : ['jitter', 'scale']
  STRONG view: ['jitter', 'scale', 'time_shift', 'time_mask', 'chan_drop', 'freq_mask']
  Augmentations defined.
  ```
- **How to read & relate this output**: Confirms `Aug.weak` (`['jitter', 'scale']`) used by `TNCTemporalDS` in Cell 70 and writes `aug_recipe.json` (verified `[✓ EXISTS]` in Cell 79 Section 14).

---

### Cell 10 (Markdown) — Section Header: `## Memory-Efficient Datasets`
- **What this cell does**: Renders `## Memory-Efficient Datasets` and explains how `numpy.memmap` prevents loading the full `~6.7 GB` array into RAM.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces generic memmap dataset classes in Cell 11 (later extended by `TNCTemporalDS` in Cell 24).

---

### Cell 11 (Code) — `MemmapDS`, `LabeledMemmapDS`, `PairedViewMemmapDS` & `_worker_init_fn` (`exec=6`)
- **What this cell does**:
  - `MemmapDS`: Opens read-only memmaps for `X` and `y` and provides `_worker_init()` for safe PyTorch multiprocessing workers.
  - `LabeledMemmapDS`: Returns `(x, y_tensor)` for downstream feature extraction and fine-tuning.
  - `PairedViewMemmapDS`: Returns two augmented views `(aug1(x), aug2(x))` for SimCLR/BYOL.
  - `_worker_init_fn`: Calls `ds._worker_init()` inside DataLoader worker subprocesses (also used by `TNCTemporalDS`).
- **Observed Output** (`imgs=0, widgets=0, errs=[]`):
  ```text
  Memory-efficient dataset classes defined.
  ```
- **How to read & relate this output**: `LabeledMemmapDS` and `_worker_init_fn` serve all downstream evaluation phases in Cell 74, while `TNCTemporalDS` (Cell 24) mirrors the same `_worker_init` memmap pattern for TNC pre-training.

---

### Cell 12 (Markdown) — Section Header: `## Backbone: Custom 1D CNN`
- **What this cell does**: Renders `## Backbone: Custom 1D CNN`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces the 1D CNN layers defined across Cells 13–15.

---

### Cell 13 (Code) — `_ConvBlock` Module (`exec=7`)
- **What this cell does**:
  - Defines `_ConvBlock(in_ch, out_ch, kernel=3, pool=True)` consisting of two `Conv1d → BatchNorm1d → ReLU` layers (`padding=kernel // 2`, `bias=False`) followed by an optional `MaxPool1d(2)`.
- **Observed Output** (`imgs=0, widgets=0, errs=[]`): Empty (class definition only).
- **How to read & relate this output**: Provides the multi-scale temporal feature extraction blocks (`kernel=7, 5, 3`) assembled in Cell 15.

---

### Cell 14 (Code) — `_AttentionBlock` (Squeeze-and-Excitation) Module (`exec=8`)
- **What this cell does**:
  - Defines `_AttentionBlock(in_ch)`: `AdaptiveAvgPool1d(1) → Conv1d(in_ch, in_ch // 4, 1) → ReLU → Conv1d(in_ch // 4, in_ch, 1) → Sigmoid`, scaling input channels via `x * self.attention(x)`.
- **Observed Output** (`imgs=0, widgets=0, errs=[]`): Empty (class definition only).
- **How to read & relate this output**: Dynamically weights informative EMG/ACC feature channels before pooling.

---

### Cell 15 (Code) — `CustomCNNEncoder` Backbone (`ResNet1D` Alias) & `mlp` Helper (`exec=9`)
- **What this cell does**:
  - Defines `CustomCNNEncoder(n_channels, feat_dim=128, dropout=0.3)` (`dropout` parameter is accepted but unused inside the module):
    - `self.features`: `_ConvBlock(48, 64, k=7, pool=True)` → `_AttentionBlock(64)` → `_ConvBlock(64, 128, k=5, pool=True)` → `_AttentionBlock(128)` → `_ConvBlock(128, 256, k=3, pool=False)` (reducing temporal length `400 → 200 → 100`).
    - `self.pool = AdaptiveAvgPool1d(1)` → `self.head = Sequential(Flatten(), Linear(256, 128), BatchNorm1d(128))`.
    - `count_params()` totals **`513,392`** trainable parameters for `n_channels = 48, feat_dim = 128`.
  - Sets alias `ResNet1D = CustomCNNEncoder` and defines `mlp(in_d, hid_d, out_d)`.
- **Observed Output** (`imgs=0, widgets=0, errs=[]`):
  ```text
  Backbone (Custom CNN) defined.
  ```
- **How to read & relate this output**: Defines the exact `513,392`-parameter (`0.148669` GFLOPs) encoder directly wrapped and returned by `TNC.encode(x)`.

---

### Cell 16 (Markdown) — Section Header: `## SSL Model Definitions`
- **What this cell does**: Renders `## SSL Model Definitions`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces `SimCLR`, `SimCLRv2`, `BYOL`, and `TNC` in Cells 17–26.

---

### Cell 17 (Markdown) — Subsection Header: `### SimCLR`
- **What this cell does**: Renders `### SimCLR`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces `SimCLR` in Cell 18.

---

### Cell 18 (Code) — `SimCLR` (v1) Class Definition (`exec=10`)
- **What this cell does**:
  - Defines `SimCLR` using `ResNet1D` (`CustomCNNEncoder`), a 2-layer `mlp` projector, and NT-Xent contrastive loss (`_nt_xent`).
- **Observed Output** (`imgs=0, widgets=0, errs=[]`):
  ```text
  SimCLR v1 defined.
  ```
- **How to read & relate this output**: Part of the shared multi-SSL template; skipped in Cell 64 (`RUN_SIMCLR = False`).

---

### Cell 19 (Markdown) — Subsection Header: `### SimCLRv2`
- **What this cell does**: Renders `### SimCLRv2`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces `SimCLRv2` in Cell 20.

---

### Cell 20 (Code) — `SimCLRv2` Model & `distill_fine_tune` Function (`exec=11`)
- **What this cell does**:
  - Defines `SimCLRv2` (with 3-layer `ModuleList` projector, `ft_proj_selector=1`, NT-Xent loss, and `distill_loss`) plus `distill_fine_tune`.
- **Observed Output** (`imgs=0, widgets=0, errs=[]`):
  ```text
  SimCLRv2 defined.
  ```
- **How to read & relate this output**: Part of the shared multi-SSL template; skipped in Cell 66 (`RUN_SIMCLRV2 = False`).

---

### Cell 21 (Markdown) — Subsection Header: `### BYOL`
- **What this cell does**: Renders `### BYOL`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces `BYOL` in Cell 22.

---

### Cell 22 (Code) — `BYOL` Model & Helper MLPs (`exec=12`)
- **What this cell does**:
  - Defines `_byol_proj_mlp`, `_byol_pred_mlp`, and `BYOL` (online/target EMA encoders, cosine regression loss).
- **Observed Output** (`imgs=0, widgets=0, errs=[]`):
  ```text
  BYOL defined.
  ```
- **How to read & relate this output**: Part of the shared multi-SSL template; skipped in Cell 68 (`RUN_BYOL = False`).

---

### Cell 23 (Markdown) — Subsection Header: `### TNCTemporalDS`
- **What this cell does**: Renders `### TNCTemporalDS`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces the temporal neighborhood dataset sampler used by this notebook in Cell 24.

---

### Cell 24 (Code) — `TNCTemporalDS` Temporal Neighborhood Dataset (`exec=13`)
- **What this cell does**:
  - Defines `class TNCTemporalDS(x_normed_path, global_split_idx, meta_all_path, delta_steps=5, mc_sample=5, aug=None)`:
    - Opens the normalized split memmap (`X_tr_n.npy` or `X_vl_n.npy`) and extracts `self.meta = meta_all[global_split_idx].copy()` so row index `local_i` corresponds identically to `(subject_id, sample_offset)` for that split window.
    - Computes `delta_samples = delta_steps * STEP_SAMPLES` (`5 * 200 = 1,000` raw samples = `500 ms`).
    - Groups split indices by `sid` and sorts each subject's windows chronologically by `sample_offset`, storing `subj_offsets[sid]` and `subj_locals[sid]`.
    - In `__getitem__(i)`:
      - Uses binary search (`np.searchsorted`) to find `lo..hi` matching offsets within `[off - 1000, off + 1000]` in `O(log N)` time.
      - Samples `pos_i` uniformly from `locs[lo:hi]` excluding `i` (falling back to `[i]` if isolated).
      - Samples `mc_sample = 5` negative indices without replacement from `locs[:lo]` + `locs[hi:]` (same subject, outside `±500 ms`), supplementing from non-neighbor windows across the split only if `len(out_locs) < mc_sample`.
      - Loads `x_anchor`, `x_pos`, and stacked `x_negs` (`[5, 48, 400]`), applying `self.aug` (`Aug.weak`) independently to each of the `7` windows.
- **Observed Output** (`imgs=0, widgets=0, errs=[]`):
  ```text
  TNCTemporalDS defined.
  ```
- **How to read & relate this output**: Crucially, because `global_split_idx` restricts `TNCTemporalDS` strictly to `tr_idx` during training and `vl_idx` during validation, neighbors and negatives never cross split boundaries (`train`/`val`/`test`), while each `__getitem__` yields `7` windows (`1 + 1 + 5`), explaining TNC's heavier I/O and GPU load in Cell 70.

---

### Cell 25 (Markdown) — Subsection Header: `### TNC — Temporal Neighbourhood Coding`
- **What this cell does**: Renders `### TNC — Temporal Neighbourhood Coding`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces the **active SSL model** of this notebook (`TNC`) in Cell 26.

---

### Cell 26 (Code) — `TNC` Model & Discriminator Loss (`exec=14`)
- **What this cell does**:
  - Defines **`class TNC(n_ch, feat_dim=128, mc_sample=5, debiased=False, tau_plus=0.05)`**:
    - Instantiates `self.encoder = ResNet1D(n_ch, feat_dim)` (`CustomCNNEncoder`, `513,392` params).
    - Defines binary neighborhood discriminator `self.disc`: `Linear(256, 512) → ReLU → Dropout(0.5) → Linear(512, 1)`, operating on concatenated representation pairs `[z_a, z_b]`.
    - `forward(x_anchor, x_pos, x_negs)`: Encodes `x_anchor` (`(B, 128)`), `x_pos` (`(B, 128)`), and flattened `x_negs` (`(B * 5, 48, 400)` → reshaped `(B, 5, 128)`), then computes `_tnc_loss`:
      - `p_pos = sigmoid(disc([z_anchor, z_pos]))` (`(B,)`)
      - `p_neg = sigmoid(disc([z_anchor_expanded, z_negs]))` (`(B, 5)`)
      - `l_pos = -log(p_pos + 1e-8)`, `l_neg = -log(1 - p_neg + 1e-8).mean(dim=1)`, `loss = (l_pos + l_neg).mean()`.
      - Computes balanced discriminator accuracy `acc = 0.5 * ((p_pos > 0.5).mean() + (p_neg < 0.5).mean())`.
      - Also contains an optional `debiased` branch (`tau_plus = 0.05`), disabled here (`debiased=False`).
    - `encode(x)` directly returns `self.encoder(x)` (`(B, 128)`), discarding `self.disc` after pre-training.
- **Observed Output** (`imgs=0, widgets=0, errs=[]`):
  ```text
  TNC defined.
  ```
- **How to read & relate this output**: Because `self.disc` applies directly to `encoder(x)` features (no extra projection MLP discarded downstream, unlike SimCLR), the encoder is forced to make its `128`-D representations directly informative about temporal state transitions — which helps explain why frozen TNC embeddings outperform SimCLRv2 on downstream probes in Cell 74.

---

### Cell 27 (Markdown) — Section Header: `## SSL Trainer`
- **What this cell does**: Renders `## SSL Trainer`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces `SSLTrainer` in Cell 28.

---

### Cell 28 (Code) — `SSLTrainer` Pre-Training Loop (`exec=15`)
- **What this cell does**:
  - Defines `SSLTrainer(model, name)`:
    - `_step(loader, opt=None, accum_steps=1)` unpacks variable-length batch tuples (`3`-tuples `(x_anchor, x_pos, x_negs)` for TNC) via `self.model(*inputs)`, averages gradient steps across `SSL_ACCUM = 4` physical batches (`effective batch = 1024`), and aggregates sample-weighted loss and accuracy.
    - `fit(tr_dl, val_dl)` optimizes trainable parameters (`encoder + disc` for TNC) using `Adam(lr=3e-4, weight_decay=1e-4)` for `250` epochs with `10`-epoch linear `LambdaLR` warmup followed by `CosineAnnealingLR(T_max=240, eta_min=1e-6)`. Saves the lowest-`val_loss` checkpoint to `/kaggle/working/ckpts_ssl/tnc.pt` across all `250` epochs (no early stopping break), reloads that best checkpoint at completion, and exports `model.encoder.state_dict()` to `tnc_encoder_frozen.pt`.
- **Observed Output** (`imgs=0, widgets=0, errs=[]`):
  ```text
  SSLTrainer defined.
  ```
- **How to read & relate this output**: The generic `*inputs` unpacking allows `SSLTrainer` to seamlessly train `TNC` on `(anchor, pos, negs)` triplets without changing the trainer loop.

---

### Cell 29 (Markdown) — Section Header: `## Downstream Evaluation Functions`
- **What this cell does**: Renders `## Downstream Evaluation Functions`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces the downstream evaluation helpers across Cells 30–45.

---

### Cell 30 (Markdown) — Subsection Header: `### Extract Features`
- **What this cell does**: Renders `### Extract Features`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces `extract_features` in Cell 31.

---

### Cell 31 (Code) — `extract_features` Helper (`exec=16`)
- **What this cell does**:
  - Defines `extract_features(model, x_path, y_path, indices, l2_norm=False)`: Evaluates `model.encode(xb)` in batches of `512` over `LabeledMemmapDS` under `torch.no_grad()`, concatenates embeddings into `(N, 128)` NumPy arrays, and optionally L2-normalizes each row (for cosine k-NN).
- **Observed Output** (`imgs=0, widgets=0, errs=[]`): Empty (function definition only).
- **How to read & relate this output**: Extracts frozen `128`-D TNC features for Linear Probe, Shallow Heads, k-NN, Label Efficiency (Linear), and Embedding Visualization.

---

### Cell 32 (Markdown) — Subsection Header: `### Estimate Gflops`
- **What this cell does**: Renders `### Estimate Gflops`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces `estimate_gflops` in Cell 33.

---

### Cell 33 (Code) — `estimate_gflops` Forward-Hook Profiler (`exec=17`)
- **What this cell does**:
  - Registers forward hooks on `nn.Conv1d` (`2 * Cin * kH * Lout * Cout`), `nn.Linear` (`2 * in_features * out_features`), and `nn.BatchNorm1d` (`2 * out.numel()`), passes `(1, n_ch, 400)` through `model.encode`, cleans up hooks, and returns `total_ops / 1e9`.
- **Observed Output** (`imgs=0, widgets=0, errs=[]`): Empty (function definition only).
- **How to read & relate this output**: Produces TNC's exact `0.148669` GFLOPs (`0.149` rounded) per single-window inference pass in Cells 74 and 79.

---

### Cell 34 (Markdown) — Subsection Header: `### Linear Probe`
- **What this cell does**: Renders `### Linear Probe`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces `linear_probe` in Cell 35.

---

### Cell 35 (Code) — `linear_probe` Validation-Tuned Evaluator (`exec=18`)
- **What this cell does**:
  - Extracts frozen `Ztr`, `Zvl`, `Zte`, fits `StandardScaler` on `Ztr` only, sweeps `LogisticRegression(max_iter=2000, solver='lbfgs', multi_class='multinomial')` across `C ∈ (1e-3, 1e-2, 0.1, 1.0, 10.0)` on validation accuracy, retrains on `Ztr_s + Zvl_s` with `best_C`, and logs test `accuracy`, weighted `precision`/`recall`/`f1_w`, and weighted OvR `roc_auc`.
- **Observed Output** (`imgs=0, widgets=0, errs=[]`): Empty (function definition only).
- **How to read & relate this output**: Tests pure linear separability of frozen `128`-D TNC representations across all `17` gestures.

---

### Cell 36 (Markdown) — Subsection Header: `### Shallow Heads`
- **What this cell does**: Renders `### Shallow Heads`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces `shallow_heads` in Cell 37.

---

### Cell 37 (Code) — `shallow_heads` Evaluator on Frozen Features (`exec=19`)
- **What this cell does**:
  - Fits `StandardScaler` on `Ztr` and evaluates four frozen-feature classifiers on `Zte`:
    - `MLP`: `MLPClassifier(hidden_layer_sizes=(256, 128), max_iter=300, early_stopping=True, n_iter_no_change=10)`
    - `SVM`: `LinearSVC(max_iter=3000, C=1.0)` (no `predict_proba` → `roc_auc = NaN`)
    - `DTree`: `DecisionTreeClassifier(max_depth=20)`
    - `RF`: `RandomForestClassifier(n_estimators=100, n_jobs=-1)`
- **Observed Output** (`imgs=0, widgets=0, errs=[]`): Empty (function definition only).
- **How to read & relate this output**: Reveals how well non-linear shallow models (`MLP`, `RF`, `DTree`) exploit frozen TNC features relative to linear models (`LogisticRegression`, `LinearSVC`).

---

### Cell 38 (Markdown) — Subsection Header: `### KNN`
- **What this cell does**: Renders `### KNN`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces `knn_accuracy` in Cell 39.

---

### Cell 39 (Code) — `knn_accuracy` Non-Parametric Embedding Evaluator (`exec=20`)
- **What this cell does**:
  - Extracts L2-normalized features (`l2_norm=True`) and evaluates `KNeighborsClassifier(n_neighbors=k, metric='cosine', n_jobs=-1)` for `k ∈ (1, 5, 20)`.
- **Observed Output** (`imgs=0, widgets=0, errs=[]`): Empty (function definition only).
- **How to read & relate this output**: Directly measures cosine neighborhood purity in TNC's frozen `128`-D latent space without any learned classifier parameters.

---

### Cell 40 (Markdown) — Subsection Header: `### Label Efficiency (Linear)`
- **What this cell does**: Renders `### Label Efficiency (Linear)`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces `label_efficiency` in Cell 41.

---

### Cell 41 (Code) — `label_efficiency` Frozen Linear-Probe Curve (`exec=21`)
- **What this cell does**:
  - Draws stratified training subsets for `frac ∈ (0.01, 0.05, 0.10, 0.25, 0.50)` (`700` to `35,045` windows), fits `StandardScaler` per subset, trains `LogisticRegression(C=1.0, solver='saga', max_iter=2000 if frac<=0.05 else 1000)`, and records test accuracy.
- **Observed Output** (`imgs=0, widgets=0, errs=[]`): Empty (function definition only).
- **How to read & relate this output**: Measures frozen TNC linear separability across five label-scarcity regimes.

---

### Cell 42 (Markdown) — Subsection Header: `### Label Efficiency (Fine-tuned)`
- **What this cell does**: Renders `### Label Efficiency (Fine-tuned)`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces `label_efficiency_finetune` in Cell 43.

---

### Cell 43 (Code) — `label_efficiency_finetune` Unfrozen Curve (`exec=22`)
- **What this cell does**:
  - For each `frac ∈ (0.01, 0.05, 0.10, 0.25, 0.50)`, selects a stratified training index subset `sub_tr` and calls `fine_tune(deepcopy(model), ...)` (evaluating against full `vl_idx` and `te_idx`).
- **Observed Output** (`imgs=0, widgets=0, errs=[]`): Empty (function definition only).
- **How to read & relate this output**: Quantifies how rapidly TNC's pre-trained encoder adapts end-to-end when given `1%` to `50%` of labeled training windows.

---

### Cell 44 (Markdown) — Subsection Header: `### Fine-Tuning`
- **What this cell does**: Renders `### Fine-Tuning`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces `fine_tune` in Cell 45.

---

### Cell 45 (Code) — `fine_tune` End-to-End Classifier Trainer (`exec=23`)
- **What this cell does**:
  - Attaches `head = nn.Linear(128, 17)` and optimizes `model` (`ENC_LR = 1e-4`) and `head` (`HEAD_LR = 1e-3`) via `Adam(weight_decay=1e-4)` and `CosineAnnealingLR(T_max=100, eta_min=1e-6)` over `CrossEntropyLoss`.
  - Tracks best `val_loss` checkpoint, resets patience `pat = 0` at `WARMUP_EP = 20`, stops early if `ep > 20` and `pat >= 15`, restores the best checkpoint, and computes test `accuracy`, weighted `precision`/`recall`/`f1_w`, and weighted OvR `roc_auc`.
- **Observed Output** (`imgs=0, widgets=0, errs=[]`):
  ```text
  Evaluation functions defined.
  ```
- **How to read & relate this output**: Lower backbone LR (`1e-4`) vs head LR (`1e-3`) preserves TNC's temporal neighborhood representations while adapting decision boundaries to the `17` gesture classes.

---

### Cell 46 (Markdown) — Section Header: `## Visualisation Functions`
- **What this cell does**: Renders `## Visualisation Functions`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces the six plotting functions in Cells 47–52.

---

### Cell 47 (Code) — `plot_loss_curves` Function (`exec=24`)
- **What this cell does**:
  - Plots `train` (solid) and `val` (dashed) SSL pre-training loss curves and saves `/kaggle/working/plots_ssl/ssl_loss_curves.png` (`150 dpi`).
- **Observed Output** (`imgs=0, widgets=0, errs=[]`): Empty (function definition only).
- **How to read & relate this output**: Visualizes TNC's `250`-epoch discriminator loss convergence in Cell 72 and Cell 79.

---

### Cell 48 (Code) — `plot_bar_comparison` Function (`exec=25`)
- **What this cell does**:
  - Plots 3 grouped bar subplots comparing `accuracy`, `f1_w`, and `roc_auc` between `linear_probe` and `fine_tune`, saving `/kaggle/working/plots_ssl/ssl_comparison.png`.
- **Observed Output** (`imgs=0, widgets=0, errs=[]`): Empty (function definition only).
- **How to read & relate this output**: Called in Cell 79 (`Plot 2`) to highlight TNC's `+0.2444` accuracy lift from frozen Linear Probe (`0.7424`) to Fine-Tune (`0.9868`).

---

### Cell 49 (Code) — `plot_cm` Confusion Matrix Plotter (`exec=26`)
- **What this cell does**:
  - Saves side-by-side raw count and row-normalized `17 × 17` confusion matrices to `/kaggle/working/plots_ssl/cm_<tag>.png`.
- **Observed Output** (`imgs=0, widgets=0, errs=[]`): Empty (function definition only).
- **How to read & relate this output**: Produces `cm_tnc_90_10.png` in Cell 74 after full fine-tuning.

---

### Cell 50 (Code) — `plot_roc` Multi-Class OvR ROC Plotter (`exec=27`)
- **What this cell does**:
  - Binarizes `17` classes and plots One-vs-Rest ROC curves with per-class AUCs, saving `/kaggle/working/plots_ssl/roc_<tag>.png`.
- **Observed Output** (`imgs=0, widgets=0, errs=[]`): Empty (function definition only).
- **How to read & relate this output**: Produces `roc_tnc_90_10.png` in Cell 74.

---

### Cell 51 (Code) — `plot_label_efficiency` Function (`exec=28`)
- **What this cell does**:
  - Plots accuracy vs `% Labelled Training Data` (`1%`–`50%`) with solid lines for Linear Probe and dashed lines for Fine-Tune, saving `/kaggle/working/plots_ssl/label_efficiency.png`.
- **Observed Output** (`imgs=0, widgets=0, errs=[]`): Empty (function definition only).
- **How to read & relate this output**: Called in Cell 76 and Cell 79 (`Plot 3`).

---

### Cell 52 (Code) — `plot_embeddings` (PCA, t-SNE, UMAP & Silhouette) (`exec=29`)
- **What this cell does**:
  - Subsamples `3,000` test embeddings (seeded `42`), generates 2D **PCA**, **t-SNE** (`perplexity=40`), and **UMAP** scatter plots (`pca_tnc.png`, `tsne_tnc.png`, `umap_tnc.png`), and computes Euclidean `silhouette_score(Z, y)`.
- **Observed Output** (`imgs=0, widgets=0, errs=[]`):
  ```text
  Visualisation functions defined.
  ```
- **How to read & relate this output**: Assesses geometric clustering of frozen TNC test embeddings prior to fine-tuning.

---

### Cell 53 (Markdown) — Section Header: `## Load NinaPro DB7`
- **What this cell does**: Renders `## Load NinaPro DB7`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Step 1 data loading in Cell 54.

---

### Cell 54 (Code) — Execute Step 1: Load & Cache All 22 Subjects (`exec=30`)
- **What this cell does**:
  - Instantiates `dm = DataManager()` and runs `dm.load_all()` across Subjects `1`–`22`, resampling `148 Hz` ACC to `2000 Hz`, filtering to Exercise B (`G13`–`G29`), and caching per-subject `.npz` files.
- **Observed Output** (`imgs=0, widgets=0, errs=[]`):
  - All `22` subjects loaded cleanly with `EMG=12ch` and `ACC=36ch`:
    - `S01: 836,278 rows`, `S02: 981,857`, `S03: 793,505`, `S04: 1,030,056`, `S05: 727,456`, `S06: 791,365`, `S07: 633,593`, `S08: 740,815`, `S09: 802,119`, `S10: 723,376`, `S11: 1,043,164`, `S12: 750,726`, `S13: 830,746`, `S14: 803,185`, `S15: 818,191`, `S16: 801,268`, `S17: 734,520`, `S18: 792,861`, `S19: 724,143`, `S20: 714,657`, `S21: 854,172`, `S22: 601,704`.
  - Summary: `Subjects loaded : [1..22]`, `ACC channels : 36`.
- **How to read & relate this output**: Confirms complete, identical subject coverage across all `22` participants and `48` concatenated channels (`12` EMG + `36` ACC).

---

### Cell 55 (Markdown) — Section Header: `## Build Sliding Windows → Disk (Memory-Safe)`
- **What this cell does**: Renders `## Build Sliding Windows → Disk (Memory-Safe)` and notes peak RAM stays around `≈ 1 GB` by streaming to `numpy.memmap`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Step 2 windowing in Cell 56.

---

### Cell 56 (Code) — Execute Step 2: Build Sliding Windows to Disk (`exec=31`)
- **What this cell does**:
  - Executes `dm.build_windows_to_disk(sids, n_acc_ch)`, creating `X_raw.npy`, `y_raw.npy`, and `X_meta.npy` (`[subject_id, sample_offset]`), prints dimensions, and creates `class_names = ['G13', ..., 'G29']`.
- **Observed Output** (`imgs=0, widgets=0, errs=[]`):
  ```text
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
- **How to read & relate this output**: Confirms `87,614` windows of shape `(48, 400)` and verifies `mp` (`X_meta.npy` of shape `(87614, 2)`) is generated for `TNCTemporalDS` in Cell 70.

---

### Cell 57 (Markdown) — Section Header: `## Index-Based Split + Online Normalisation Stats`
- **What this cell does**: Renders `## Index-Based Split + Online Normalisation Stats` and notes peak RAM is `< 0.5 GB`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Step 3 splitting and channel stats in Cell 58.

---

### Cell 58 (Code) — Execute Step 3: Stratified `90:10` Split & Online Channel Stats (`exec=32`)
- **What this cell does**:
  - Performs two-stage `StratifiedShuffleSplit` (`SEED = 42`): `90% / 10%` train+val vs test (`78,852 / 8,762`), then `88.89% / 11.11%` train vs val (`70,091 / 8,761`), saving index and label arrays.
  - Accumulates batch-wise `float64` first/second moments over `tr_idx` (`70,091` windows) to save `norm_mean.npy` and `norm_std.npy` (`(48, 1)`).
- **Observed Output** (`imgs=0, widgets=0, errs=[]`):
  ```text
  train=70,091  val=8,761  test=8,762
  Computing normalisation stats (online, batch-by-batch)...
  norm_mean range : [-0.9288, 0.9082]
  norm_std range  : [0.0001,  0.4111]
  Split + normalisation stats saved.
  ```
- **How to read & relate this output**: Ensures test and validation windows never influence normalization parameters. Note that because `tr_idx` and `vl_idx` sample individual windows across time, `TNCTemporalDS` will sample temporal neighborhoods within each split (`tr_idx` or `vl_idx`) separately.

---

### Cell 59 (Markdown) — Section Header: `## Write Normalised Splits to Disk`
- **What this cell does**: Renders `## Write Normalised Splits to Disk`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces normalized split creation in Cell 60.

---

### Cell 60 (Code) — Materialize Normalized `X_tr_n.npy`, `X_vl_n.npy`, `X_te_n.npy` (`exec=33`)
- **What this cell does**:
  - Defines `write_normed_split()` and writes z-scored `float32` memmap arrays `X_tr_n.npy`, `X_vl_n.npy`, and `X_te_n.npy` in `2,000`-window chunks, along with sequential local indices `tr_seq`, `vl_seq`, `te_seq`.
- **Observed Output** (`imgs=0, widgets=0, errs=[]`):
  ```text
  Written: X_tr_n.npy (70,091 windows)
  Written: X_vl_n.npy (8,761 windows)
  Written: X_te_n.npy (8,762 windows)
  train=70,091  val=8,761  test=8,762
  All normalised splits ready.
  ```
- **How to read & relate this output**: Pre-normalized split arrays eliminate repeated normalization overhead across `250` epochs of `7`-window-per-sample TNC pre-training and downstream fine-tuning.

---

### Cell 61 (Markdown) — Section Header: `## DataLoader Factory & Global Accumulators`
- **What this cell does**: Renders `## DataLoader Factory & Global Accumulators`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces global tracking containers in Cell 62.

---

### Cell 62 (Code) — `mk_paired` Factory & Global Dictionaries (`exec=34`)
- **What this cell does**:
  - Defines `mk_paired()` (for two-view methods; unused by TNC) and initializes global dictionaries/lists (`ssl_models`, `ssl_hist`, `ssl_times`, `all_results`, `le_results`, `ft_le_results`, `ft_cache`, `silhouette_scores`) and label paths (`_yp_tr`, `_yp_vl`, `_yp_te`).
- **Observed Output** (`imgs=0, widgets=0, errs=[]`):
  ```text
  DataLoader factory ready.
    SSL train        : 70,091 windows
    SSL val          : 8,761 windows
    Downstream test  : 8,762 windows
  ```
- **How to read & relate this output**: Confirms dataset split counts and prepares global state for Cell 70 (`TNC`) and Cell 74 (evaluation).

---

### Cell 63 (Markdown) — Section Header: `## SimCLR`
- **What this cell does**: Renders `## SimCLR`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 64 (`SimCLR`).

---

### Cell 64 (Code) — Conditional SimCLR v1 Pre-Training (`exec=35`)
- **What this cell does**:
  - Checks `if RUN_SIMCLR:`; skips SimCLR v1 because `RUN_SIMCLR = False` in Cell 3.
- **Observed Output** (`imgs=0, widgets=0, errs=[]`):
  ```text
  [SimCLR] Skipped (RUN_SIMCLR = False)
  ```
- **How to read & relate this output**: Expected skip confirming only TNC trains in this notebook.

---

### Cell 65 (Markdown) — Section Header: `## SimCLRv2`
- **What this cell does**: Renders `## SimCLRv2`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 66 (`SimCLRv2`).

---

### Cell 66 (Code) — Conditional SimCLRv2 Pre-Training (`exec=36`)
- **What this cell does**:
  - Checks `if RUN_SIMCLRV2:`; skips SimCLRv2 because `RUN_SIMCLRV2 = False` in Cell 3.
- **Observed Output** (`imgs=0, widgets=0, errs=[]`):
  ```text
  [SimCLRv2] Skipped (RUN_SIMCLRV2 = False)
  ```
- **How to read & relate this output**: Expected skip leaving `ssl_models` clear for TNC.

---

### Cell 67 (Markdown) — Section Header: `## BYOL`
- **What this cell does**: Renders `## BYOL`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 68 (`BYOL`).

---

### Cell 68 (Code) — Conditional BYOL Pre-Training (`exec=37`)
- **What this cell does**:
  - Checks `if RUN_BYOL:`; skips BYOL because `RUN_BYOL = False` in Cell 3.
- **Observed Output** (`imgs=0, widgets=0, errs=[]`):
  ```text
  [BYOL] Skipped (RUN_BYOL = False)
  ```
- **How to read & relate this output**: Expected skip leaving `ssl_models` clear for TNC.

---

### Cell 69 (Markdown) — Section Header: `## TNC`
- **What this cell does**: Renders `## TNC`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces the primary TNC pre-training cell (Cell 70).

---

### Cell 70 (Code) — TNC SSL Pre-Training Execution (`exec=38`)
- **What this cell does**:
  - Since `RUN_TNC = True`, sets `DELTA_STEPS = 5` (`±5` windows = `±500 ms`) and `MC_SAMPLE = 5` negatives per anchor, instantiates `TNC(n_ch=48, feat_dim=128, mc_sample=5)`.
  - Instantiates `TNCTemporalDS` on `xp_tr` (`global_split_idx=tr_idx`, `aug=Aug.weak`) and `xp_vl` (`global_split_idx=vl_idx`, `aug=Aug.weak`), wrapped in `DataLoader(..., batch_size=256, drop_last=True)`.
  - Trains `SSLTrainer(m, 'tnc').fit(tr_dl, vl_dl)` for `250` epochs (`effective batch = 1024` via `4`-step accumulation) and records `ssl_models['TNC']`, `ssl_hist['TNC']`, and `ssl_times['TNC']`.
- **Observed Output** (`imgs=0, widgets=0, errs=[]`):
  - `Encoder params : 513,392` | `Neighbourhood δ : ±5 windows (±500 ms)` | `MC negatives/anchor : 5` | `Effective batch : 1024 (256 × 4 accum steps)` | `Train windows : 70,091  Val windows : 8,761`.
  - Selected epoch logs (printed every 10 epochs):
    - `Ep  10`: `train_loss=0.3896`, `train_acc=0.9269`, `lr=3.00e-04`, `val_loss=0.3274`, `val_acc=0.9394`
    - `Ep  50`: `train_loss=0.2740`, `train_acc=0.9512`, `lr=2.80e-04`, `val_loss=0.2455`, `val_acc=0.9563`
    - `Ep 100`: `train_loss=0.2192`, `train_acc=0.9621`, `lr=2.08e-04`, `val_loss=0.1995`, `val_acc=0.9660`
    - `Ep 150`: `train_loss=0.1909`, `train_acc=0.9677`, `lr=1.12e-04`, `val_loss=0.1727`, `val_acc=0.9710`
    - `Ep 200`: `train_loss=0.1676`, `train_acc=0.9724`, `lr=3.19e-05`, `val_loss=0.1636`, `val_acc=0.9728`
    - `Ep 250`: `train_loss=0.1606`, `train_acc=0.9736`, `lr=1.00e-06`, `val_loss=0.1587`, `val_acc=0.9741`
  - Completion: `Done in 29563.1s  |  best=0.1472` (`492.7 min` ≈ `8 h 12.7 m`)
  - Saved frozen encoder: `/kaggle/working/ckpts_ssl/tnc_encoder_frozen.pt`.
- **How to read & relate this output**: Validation loss (`0.1587` at Ep 250; `best = 0.1472` before Ep 250) stays consistently lower than training loss (`0.1606`) partly because `self.disc` uses `Dropout(0.5)` during training (`model.train(True)`) which is disabled during validation (`model.eval()`). Pre-training takes `~2.17×` longer than SimCLRv2 (`29,563.1 s` vs `13,606.9 s`) because every batch passes `7` views per anchor (`1 + 1 + 5`) through the `CustomCNNEncoder`.

---

### Cell 71 (Markdown) — Section Header: `## Plot SSL Pre-training Loss Curves`
- **What this cell does**: Renders `## Plot SSL Pre-training Loss Curves`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 72.

---

### Cell 72 (Code) — Save SSL Loss Curves Figure (`exec=39`)
- **What this cell does**:
  - Calls `plot_loss_curves(ssl_hist)` to render TNC's `250`-epoch train/val discriminator loss curves.
- **Observed Output** (`imgs=0, widgets=0, errs=[]`):
  ```text
    Saved -> /kaggle/working/plots_ssl/ssl_loss_curves.png
  ```
- **How to read & relate this output**: Saves the pre-training loss diagnostic to disk (displayed inline in Cell 80).

---

### Cell 73 (Markdown) — Section Header: `## Downstream Evaluation`
- **What this cell does**: Renders `## Downstream Evaluation` and enumerates evaluation stages `(A)`–`(F)`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Outlines the evaluation suite executed in Cell 74.

---

### Cell 74 (Code) — Execute Step 4: Full Downstream Evaluation Suite (`exec=40`)
- **What this cell does**:
  - Evaluates `ssl_models['TNC']` (`deepcopy` per stage) on `TAG = "90:10"`:
    - Verifies downstream feature dimension `fd = 128` (`TNC.encode(x)` outputs `self.encoder(x)`) and computes GFLOPs (`0.149`).
    - Runs `(A)` Linear Probe (`C` sweep + `train+val` retrain), `(B)` Shallow Heads (`MLP`, `SVM`, `DTree`, `RF`), `(C)` Cosine k-NN (`k = 1, 5, 20`), `(D1)` Label Efficiency (Linear Probe), `(D2)` Label Efficiency (Fine-Tune), `(E)` Embedding PCA/t-SNE/UMAP + Silhouette score, and `(F)` Full Fine-Tune (`100` epochs) + Confusion Matrix + OvR ROC Curves + Sklearn `classification_report`.
- **Observed Output** (`imgs=0, widgets=0, errs=[]`):
  - **GFLOPs**: `0.149` (`0.148669` exact).
  - **(A) Linear Probe**: `C` sweep `val_acc`: `C=0.001 → 0.3693`, `C=0.01 → 0.5368`, `C=0.1 → 0.6685`, `C=1 → 0.7282`, `C=10 → 0.7390` (best). Final test (`best_C=10.0`, `t=218.2s`): **`Acc=0.7424`, `F1=0.7418`, `AUC=0.9768`**.
  - **(B) Shallow Heads** on frozen `128`-D features:
    - `MLP`: **`Acc=0.9506`, `F1=0.9506`, `AUC=0.9992`** (`t=80.5s`)
    - `SVM`: `Acc=0.7005`, `F1=0.6983`, `AUC=nan` (`t=90.9s`)
    - `DTree`: `Acc=0.8232`, `F1=0.8237`, `AUC=0.9372` (`t=26.8s`)
    - `RF`: **`Acc=0.9558`, `F1=0.9558`, `AUC=0.9992`** (`t=55.8s`)
  - **(C) Cosine k-NN**: **`k=1 → 0.9642`** (`12.5s`), `k=5 → 0.9528` (`9.1s`), `k=20 → 0.9282` (`9.0s`).
  - **(D1) Label Efficiency (Linear Probe — `saga`)**: `1% (n=700) → 0.4395`, `5% (n=3,504) → 0.5921`, `10% (n=7,009) → 0.6427`, `25% (n=17,522) → 0.6938`, `50% (n=35,045) → 0.7084` (`ConvergenceWarning` at `50%` reaching `max_iter=1000`).
  - **(D2) Label Efficiency (Fine-Tune)**:
    - `1% (n=700)`: early stop at `Ep 48` → `Acc=0.5738`, `F1=0.5739`, `AUC=0.9162` (`55.7s`)
    - `5% (n=3,504)`: early stop at `Ep 47` → `Acc=0.8276`, `F1=0.8275`, `AUC=0.9873` (`81.6s`)
    - `10% (n=7,009)`: early stop at `Ep 75` → `Acc=0.8955`, `F1=0.8955`, `AUC=0.9953` (`184.0s`)
    - `25% (n=17,522)`: early stop at `Ep 96` → `Acc=0.9413`, `F1=0.9413`, `AUC=0.9981` (`442.5s`)
    - `50% (n=35,045)`: full `100` epochs → `Acc=0.9667`, `F1=0.9666`, `AUC=0.9994` (`814.9s`)
  - **(E) Embeddings**: Saved `pca_tnc.png`, `tsne_tnc.png`, `umap_tnc.png`; **`Silhouette score [TNC] = -0.0748`**.
  - **(F) Full Fine-Tune (`100` epochs)**: `val_acc` rose `0.9429` (Ep 10) → `0.9700` (Ep 40) → `0.9788` (Ep 60) → `0.9861` (Ep 100, `pat=2/15`). Test metrics (`t=1531.8s` ≈ `25.5 min`): **`Acc=0.9868`, `F1=0.9868`, `AUC=0.9999`**.
  - Saved `cm_tnc_90_10.png` and `roc_tnc_90_10.png`.
  - **Per-class Report (`8,762` test windows)**: Per-class F1 spans **`0.98`** (`G14, G16, G17, G23, G25, G28`) to **`1.00`** (`G18, G21`), with all remaining gestures at **`0.99`**, `macro avg = 0.99`, and `weighted avg = 0.99`.
- **How to read & relate this output**: Notice how **frozen** TNC features already exceed `95%` under `RF` (`95.58%`), `MLP` (`95.06%`), `k=5` (`95.28%`), and `k=1` (`96.42%`) — far ahead of SimCLRv1/SimCLRv2/BYOL on the same backbone — and full fine-tuning smoothly pushes test accuracy to **`98.68%`** (`0.9868`) with `≥ 0.98` F1 on every single gesture class. Also notice `best_C = 10.0` hit the top end of the Linear Probe C grid (`0.001..10.0`), suggesting less regularization helps linear boundaries on TNC features.

---

### Cell 75 (Markdown) — Section Header: `## Label-Efficiency Plot`
- **What this cell does**: Renders `## Label-Efficiency Plot`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 76.

---

### Cell 76 (Code) — Generate `label_efficiency.png` (`exec=41`)
- **What this cell does**:
  - Calls `plot_label_efficiency(le_results, ft_le_results)` to render frozen Linear Probe vs unfrozen Fine-Tune accuracy across `1%`–`50%` training labels.
- **Observed Output** (`imgs=0, widgets=0, errs=[]`):
  ```text
    Label-efficiency saved -> /kaggle/working/plots_ssl/label_efficiency.png
  ```
- **How to read & relate this output**: Saves the combined label-efficiency chart displayed inline in Cell 80.

---

### Cell 77 (Markdown) — Section Header: `## Final Summary & Full Report`
- **What this cell does**: Renders `## Final Summary & Full Report`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces `main()` in Cell 78.

---

### Cell 78 (Code) — `main()` Complete Reporter & Plot Regenerator (`exec=42`)
- **What this cell does**:
  - Defines `main()` across 16 numbered sections (`SECTION 0`–`SECTION 15`):
    - `0–1`: Global guards and loading `all_results` / `le_results` from RAM (with disk CSV/JSON fallback).
    - `2–7`: Prints GFLOPs, SSL wall times, Linear Probe, Shallow Heads, k-NN, and Fine-Tune tables.
    - `8–11`: Prints Linear Probe vs Fine-Tune gains, Label-Efficiency pivot + table (`le_results`), Silhouette ASCII bars, and `ft_cache` status.
    - `12`: Regenerates loss curves, bar comparison, label-efficiency plot, and PCA/t-SNE/UMAP embeddings, and verifies `cm_tnc_90_10.png` / `roc_tnc_90_10.png`.
    - `13–15`: Prints the complete 9-row table, checks expected output files on disk, and prints the final summary block.
- **Observed Output** (`imgs=0, widgets=0, errs=[]`): Empty (function definition only).
- **How to read & relate this output**: Defines the end-of-notebook reporting routine executed in Cell 79.

---

### Cell 79 (Code) — Execute `main()` (`exec=43`)
- **What this cell does**:
  - Invokes `main()` to display all 15 report sections and refresh plots.
- **Observed Output** (`imgs=0, widgets=0, errs=[]`):
  - **Results rows**: `9` (`TNC` across `linear_probe`, `shallow_MLP`, `shallow_SVM`, `shallow_DTree`, `shallow_RF`, `knn_k1`, `knn_k5`, `knn_k20`, `fine_tune`).
  - **Section 2 (GFLOPs)**: `TNC = 0.1487` (`0.148669` exact in Section 13).
  - **Section 3 (SSL Wall Time)**: `29,563.1 s` (`492.7 min`).
  - **Sections 4–7**: Exact unrounded numbers confirming `Linear Probe = 0.742410` (`218.16 s`), `shallow_MLP = 0.950582` (`80.49 s`), `shallow_SVM = 0.700525` (`90.91 s`), `shallow_DTree = 0.823214` (`26.82 s`), `shallow_RF = 0.955832` (`55.78 s`), `knn_k1 = 0.964163` (`12.45 s`), `knn_k5 = 0.952751` (`9.10 s`), `knn_k20 = 0.928213` (`9.00 s`), `fine_tune = 0.986761` (`F1 = 0.986757`, `AUC = 0.999869`, `1,531.81 s`).
  - **Section 8 (LP → FT Gain)**: Accuracy `+0.2444` (`0.7424 → 0.9868`), Weighted F1 `+0.2450` (`0.7418 → 0.9868`).
  - **Section 9 (Label Efficiency — Linear Probe)**: `1% (700) = 0.4395`, `5% (3,504) = 0.5921`, `10% (7,009) = 0.6427`, `25% (17,522) = 0.6938`, `50% (35,045) = 0.7084`.
  - **Section 10 (Silhouette)**: `-0.0748` (`negative — overlapping clusters`).
  - **Section 12 (Regenerated Plots)**: Regenerates `ssl_loss_curves.png`, `ssl_comparison.png`, `label_efficiency.png`, `pca_tnc.png`, `tsne_tnc.png`, `umap_tnc.png` (`Silhouette = -0.0748`), and confirms `cm_tnc_90_10.png` and `roc_tnc_90_10.png` `[EXISTS]`.
  - **Section 14 (Files Checklist)**: Marks `aug_recipe.json`, `ssl_loss_curves.png`, `ssl_comparison.png`, `label_efficiency.png`, `pca_tnc.png`, `tsne_tnc.png`, `umap_tnc.png`, and `tnc_encoder_frozen.pt` as `[✓ EXISTS]`, while marking `ssl_results.csv`, `label_efficiency.csv`, `full_report.json`, `cm_tnc_main.png`, and `roc_tnc_main.png` as `[✗ MISSING]`.
  - **Section 15 (Final Summary)**: Prints `Backbone: Custom CNN (513,392 params)`, `Feature dim: 128`, `SSL epochs: 250`, `Classes: 17 (G13–G29)`, `Train/Val/Test: 70,091 / 8,761 / 8,762`, Best FT (`0.9868`), Best LP (`0.7424`), and `[✓] TNC` (with SimCLR, SimCLRv2, BYOL marked `[—]`).
- **How to read & relate this output**: Confirms all metrics in one consolidated log. Note the minor checklist artifact in Section 14 (`[✗ MISSING]` for CSV/JSON exports that are never written by Cells 0–78, and `*_main.png` names where `*_90_10.png` was actually written).

---

### Cell 80 (Code) — Inline Display of Saved Plot Artifacts (`exec=44`)
- **What this cell does**:
  - Globs `/kaggle/working/plots_ssl/*.png` in sorted order and displays every plot inline via `IPython.display.Image`.
- **Observed Output** (`imgs=8, widgets=0, errs=[]`):
  - Displays all `8` saved figures:
    1. `CM TNC 90 10` (`cm_tnc_90_10.png`)
    2. `LABEL EFFICIENCY` (`label_efficiency.png`)
    3. `PCA TNC` (`pca_tnc.png`)
    4. `ROC TNC 90 10` (`roc_tnc_90_10.png`)
    5. `SSL COMPARISON` (`ssl_comparison.png`)
    6. `SSL LOSS CURVES` (`ssl_loss_curves.png`)
    7. `TSNE TNC` (`tsne_tnc.png`)
    8. `UMAP TNC` (`umap_tnc.png`)
- **How to read & relate this output**: Because Cell 1 sets the non-interactive `Agg` backend for speed and memory safety, Cell 80 renders all 8 saved visual diagnostics directly into the notebook output.

---

## 4. Important Notes, Caveats & Gotchas

1. **Window-Level Split Creates Both Data Leakage & Temporal Sampling Gaps (Critical Caveat)**:
   - Windows overlap by `50%` (`400` samples with `200`-sample hop) across all `22` subjects, and `StratifiedShuffleSplit` (Cell 58) assigns individual windows randomly to `train` (`80%`), `val` (`10%`), and `test` (`10%`).
   - First, because overlapping consecutive windows sharing `100 ms` of raw signal can fall into `train` and `test`, reported accuracies (`0.9868` fine-tune; `0.9642` `1`-NN) represent **subject-dependent, window-randomized upper bounds** rather than unseen-repetition or cross-subject generalization.
   - Second, because `TNCTemporalDS` receives `global_split_idx` (`tr_idx` or `vl_idx`), roughly `20%` of each subject's timeline is missing from `X_tr_n.npy`, introducing minor temporal gaps inside the `±500 ms` (`±5` step) neighborhood window (falling back to `[i]` if a window has zero remaining neighbors in its split).
2. **Fixed Neighborhood (`±500 ms`) & Disabled Debiasing vs. Original TNC Paper**:
   - Tonekaboni et al. (ICLR 2021) adaptively choose neighborhood size $\delta$ per window using Augmented Dickey-Fuller (ADF) stationarity tests and apply Positive-Unlabeled (PU) debiasing (`w` / `tau_plus`) to handle false negatives.
   - Here, `DELTA_STEPS = 5` (`±500 ms`) is fixed in Cell 70, and `TNC` is instantiated with `debiased=False` (leaving the implemented `debiased` loss branch unused). While `±500 ms` works well empirically for NinaPro gestures (~5 s repetitions), transition windows near gesture boundaries can pair across different labels.
3. **Pre-Window Filtering Creates Transition Boundary Windows**:
   - `EMGPreprocessor.load()` filters to `13 <= labels <= 29` *before* concatenating `.mat` files and sliding windows (`Cell 7`), so consecutive gestures become immediately adjacent in the filtered stream and a small number of windows straddle two gestures (assigned by majority vote).
4. **Best `C = 10.0` at Linear Probe Grid Boundary & `ConvergenceWarning`**:
   - In Cell 74 `[A]`, validation accuracy in `linear_probe` increased monotonically across the sweep (`0.3693 → 0.5368 → 0.6685 → 0.7282 → 0.7390`), hitting the maximum `C = 10.0` candidate. Extending the sweep to `C = 100.0` might yield slightly higher linear probe accuracy.
   - In Cell 74 `[D1]` (`label_efficiency`), `LogisticRegression(solver='saga', max_iter=1000)` triggered `ConvergenceWarning` at `50%` (`n = 35,045`). Raising `max_iter` would prevent early solver termination. Meanwhile, `LinearSVC` in `shallow_heads` lacks `predict_proba`, resulting in `roc_auc = NaN`.
5. **Negative Silhouette Score (`-0.0748`) Despite `96.42%` `1`-NN & `95.58%` RF**:
   - TNC's frozen `128`-D representations have a negative global Euclidean Silhouette score (`-0.0748`, even more negative than SimCLRv2's `-0.0228`) yet score `96.42%` on `1`-NN and `95.58%` on Random Forest. Why? TNC explicitly enforces **local temporal smoothness** rather than global class-centroid collapse across all 22 subjects, so gestures occupy subject-specific trajectories or curved sub-manifolds where local cosine neighbors share the same gesture cleanly while global Euclidean centroids overlap.
6. **Section 14 `[✗ MISSING]` Checklist Quirks (`_main.png` & CSV/JSON Exports) + Unused Code**:
   - Cell 79 Section 14 marks `ssl_results.csv`, `label_efficiency.csv`, `full_report.json`, `cm_tnc_main.png`, and `roc_tnc_main.png` as `[✗ MISSING]` because Cells 0–78 never write CSV/JSON result tables to disk and Cell 74 writes `cm_tnc_90_10.png` / `roc_tnc_90_10.png` rather than `*_main.png`. Also, Section 9 prints only `le_results` (Linear Probe) while omitting a printed table for `ft_le_results` (Fine-Tune), even though both are plotted in `label_efficiency.png`.
   - `CustomCNNEncoder`'s `dropout=0.3` argument (Cell 15), `Config.BASE_FILTERS = 64` (Cell 5), `mk_paired` (Cell 62), and `TNC`'s `debiased=True` path (Cell 26) are defined in the shared template but unused at runtime.
7. **Hardcoded Kaggle Paths, Compute Cost & GPU Requirement**:
   - Paths target `/kaggle/input/ninapro-db7/Dataset` (fallback) and `/kaggle/working/...`. Because TNC processes `7` views per anchor (`anchor + pos + 5 negs`), `250` epochs took **`29,563.1 s` (`8 h 12.7 m`)** and downstream evaluation took **`~5,310 s` (`1 h 28.5 m`)**, totaling **`9 h 41 m`** on an NVIDIA Tesla T4 GPU — nearly filling Kaggle's GPU session window.

---

## 5. Summary of Results & Related Files

### Observed Results in `TNC_CustomCNN_(90_10).ipynb`

#### Pre-Training & Complexity
| Metric | Value |
| :--- | :--- |
| **Backbone (`CustomCNNEncoder`)** | `513,392` trainable parameters |
| **Feature Dim** | `128` |
| **Forward Pass Compute** | `0.148669` GFLOPs (`0.149` rounded) |
| **SSL Pre-Training Time (`250` epochs, `7` views/anchor)** | `29,563.1 s` (`492.7 min`) |
| **Best SSL Validation Loss / Ep 250 Val Discriminator Acc** | `0.1472` / `0.9741` (`train_loss = 0.1606`, `train_acc = 0.9736` at Ep 250) |
| **Embedding Silhouette Score (`3,000` test samples)** | `-0.0748` |

#### Downstream Evaluations (`90:10` Split: `70,091` Train / `8,761` Val / `8,762` Test)
| Evaluator | Accuracy | Precision (W) | Recall (W) | F1 (W) | ROC-AUC (W) | Train Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Linear Probe (`LogisticRegression`, `C=10.0`)** | `0.7424` (`0.742410`) | `0.7418` | `0.7424` | `0.7418` | `0.9768` | `218.2` |
| **Shallow MLP `(256, 128)`** | `0.9506` (`0.950582`) | `0.9508` | `0.9506` | `0.9506` | `0.9992` | `80.5` |
| **Shallow SVM (`LinearSVC`)** | `0.7005` (`0.700525`) | `0.6992` | `0.7005` | `0.6983` | `NaN` | `90.9` |
| **Shallow Decision Tree (`max_depth=20`)** | `0.8232` (`0.823214`) | `0.8249` | `0.8232` | `0.8237` | `0.9372` | `26.8` |
| **Shallow Random Forest (`100` trees)** | `0.9558` (`0.955832`) | `0.9560` | `0.9558` | `0.9558` | `0.9992` | `55.8` |
| **Cosine `k`-NN (`k = 1`)** | `0.9642` (`0.964163`) | `—` | `—` | `—` | `—` | `12.5` |
| **Cosine `k`-NN (`k = 5`)** | `0.9528` (`0.952751`) | `—` | `—` | `—` | `—` | `9.1` |
| **Cosine `k`-NN (`k = 20`)** | `0.9282` (`0.928213`) | `—` | `—` | `—` | `—` | `9.0` |
| **Full Fine-Tune (`100` epochs)** | **`0.9868`** (`0.986761`) | **`0.9868`** | **`0.9868`** | **`0.9868`** | **`0.9999`** (`0.999869`) | `1,531.8` |

#### Label-Efficiency Curve (`1%` to `50%` Training Labels)
| Labeled Data % (`N` Windows) | Linear Probe Acc (Frozen) | Fine-Tune Acc (Unfrozen) | Fine-Tune F1 (W) | Fine-Tune AUC | Fine-Tune Time (s) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **`1%` (`700`)** | `0.4395` | `0.5738` | `0.5739` | `0.9162` | `55.7` (`early stop Ep 48`) |
| **`5%` (`3,504`)** | `0.5921` | `0.8276` | `0.8275` | `0.9873` | `81.6` (`early stop Ep 47`) |
| **`10%` (`7,009`)** | `0.6427` | `0.8955` | `0.8955` | `0.9953` | `184.0` (`early stop Ep 75`) |
| **`25%` (`17,522`)** | `0.6938` | `0.9413` | `0.9413` | `0.9981` | `442.5` (`early stop Ep 96`) |
| **`50%` (`35,045`)** | `0.7084` | `0.9667` | `0.9666` | `0.9994` | `814.9` (`100` epochs) |

### Related Files
- **SSL Task 4 Cross-Method & Cross-Backbone Report**: [`Project_Code/SSL_Task4/report.md`](../report.md)
- **Sibling Notebooks in `SSL_With_CustomCNN/`**:
  - [`SimCLRv1_CustomCNN_(90_10).ipynb`](./SimCLRv1_CustomCNN_(90_10).ipynb)
  - [`SimCLRv2_CustomCNN_(90_10).ipynb`](./SimCLRv2_CustomCNN_(90_10).ipynb) (Study notes: [`SimCLRv2_CustomCNN_(90_10).md`](./SimCLRv2_CustomCNN_(90_10).md))
  - [`BYOL_CustomCNN_(90_10).ipynb`](./BYOL_CustomCNN_(90_10).ipynb)
- **Same SSL Method on Other Backbones**:
  - [`TNC(90_10).ipynb`](../SSL_With_ResNet1D/TNC(90_10).ipynb) (`ResNet1D`)
  - [`TNC_DNN_(90_10).ipynb`](../SSL_With_DNN/TNC_DNN_(90_10).ipynb) (`DNN`)
  - [`SSL_with_patchTST/`](../SSL_with_patchTST/readme.mb) (`PatchTST`)
