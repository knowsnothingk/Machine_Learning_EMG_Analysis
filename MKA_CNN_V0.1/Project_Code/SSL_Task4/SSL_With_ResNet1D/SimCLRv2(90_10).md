# Study Notes — `SimCLRv2(90_10).ipynb`

| Metadata Field | Value |
|---|---|
| **Notebook** | [`SimCLRv2(90_10).ipynb`](./SimCLRv2(90_10).ipynb) |
| **Folder** | [`Project_Code/SSL_Task4/SSL_With_ResNet1D/`](./) |
| **Dataset & Task** | **NinaPro DB7 (Exercise B)** — 22 subjects (`S01`–`S22`), 17 hand/wrist gestures (`G13`–`G29`), 48 channels (`12` sEMG + `36` accelerometer), `87,614` sliding windows (`400` samples = `200 ms` @ `2000 Hz`, stride `200` samples = `100 ms`) |
| **Backbone & SSL Method** | **1D ResNet (`ResNet1D`)** (`564,608` trainable parameters) + **SimCLRv2** (3-layer projection head, symmetric NT-Xent contrastive loss, `ft_proj_selector=1` yielding 256-D downstream features) |
| **Evaluation Split / Protocol** | Window-level stratified **90:10** train+val vs. test split (`70,091` train / `8,761` val / `8,762` test windows — effectively 80% train / 10% val / 10% test); frozen-representation probes (Linear Probe, Shallow MLP/SVM/DTree/RF, Cosine k-NN $k \in \{1,5,20\}$, Label Efficiency at 1%–50%, PCA/t-SNE/UMAP + Silhouette) and End-to-End Fine-Tuning |
| **Total Cells** | **79** (`Cell 0` to `Cell 78`; 42 Code cells executed sequentially `1`–`42`, 37 Markdown cells) |
| **Execution Environment** | Kaggle Notebook (`nvidiaTeslaT4` GPU, Python `3.12.12`, Papermill `2.6.0`, PyTorch CUDA, total runtime `18,966.8 s` ≈ `5 h 16 m` from `2026-04-05 20:23:22 UTC` to `2026-04-06 01:39:29 UTC`) |

---

## 1. Purpose of the Notebook

This notebook implements and benchmarks **SimCLRv2** (Chen et al., NeurIPS 2020) for **self-supervised representation learning (SSL)** on multimodal upper-limb wearable sensor data (**NinaPro DB7, Exercise B**), using a **1D Residual Network (`ResNet1D`)** backbone.

### Why It Exists & What Problem It Solves
Training supervised deep neural networks from scratch on surface electromyography (sEMG) and inertial (accelerometer) signals typically requires large volumes of carefully segmented, human-labeled gesture recordings. Self-supervised learning addresses this bottleneck by first learning useful temporal and cross-channel features from **unlabeled** sensor windows (pre-training), and only afterward adapting or probing those representations with labeled gesture data (downstream evaluation).

Specifically, this notebook answers four core engineering and scientific questions:
1. **Contrastive Pre-training on Multimodal Biosignals:** How well does SimCLRv2's instance-discrimination objective (maximizing agreement between two strongly augmented views of the same 200 ms sensor window via NT-Xent loss) learn gesture-relevant features across 48 sEMG+ACC channels?
2. **Frozen Feature Quality vs. Full Adaptation:** How much discriminative information is directly accessible in the frozen `SimCLRv2.encode()` embeddings (tested via Linear Probe, shallow ML heads, and cosine $k$-NN), compared with unfreezing the encoder during end-to-end supervised fine-tuning?
3. **Label Efficiency:** How accurately can a pre-trained `SimCLRv2` encoder decode 17 gestures when given only `1%` (`700` windows), `5%` (`3,504`), `10%` (`7,009`), `25%` (`17,522`), or `50%` (`35,045`) of the labeled training set?
4. **Memory-Safe Execution at Scale:** Because `87,614 × 48 × 400` `float32` windows occupy ~`6.7 GB` uncompressed, the notebook avoids out-of-memory crashes on Kaggle by writing sliding windows directly to disk as `numpy.memmap` files and paging only mini-batches into RAM.

### How It Fits into `Project_Code/SSL_Task4/` and `CSE475_ML`
Within `CSE475_ML`, earlier supervised baselines in [`Project_Code/Task_2/`](../../Task_2/README.md) (such as `DeepCNN`, `PaperDNN`, `MKA 1D-CNN`, and `TinyMyo`) trained models directly from scratch across 90:10 to 10:90 splits. [`Project_Code/SSL_Task4/`](../report.md) extends this benchmark to **Self-Supervised Learning** across **four SSL algorithms** (`SimCLRv1`, `SimCLRv2`, `BYOL`, `TNC`) and **multiple encoder backbones** (`ResNet1D`, `CustomCNN`, `DNN`, and `PatchTST`).

This notebook belongs to the [`SSL_With_ResNet1D/`](./) family, where a shared multi-model pipeline script toggles one SSL method at a time (`RUN_SIMCLRV2 = True` here) so each long-running 250-epoch pre-training run fits safely within Kaggle session limits.

### Main Outcome & Key Takeaway
- **SSL Pre-training:** Converged smoothly over 250 epochs (`232.7 min` on a T4 GPU), lowering NT-Xent validation loss from `0.4621` (Epoch 10) to **`0.1231` (best)** and reaching **`96.78%` train / `96.62%` val** top-1 contrastive instance-discrimination accuracy.
- **Frozen Representations:** Achieved **`72.67%`** linear-probe accuracy, **`90.24%`** with a shallow MLP (`90.16%` Random Forest), and **`90.70%`** with 1-NN cosine similarity—demonstrating strong local neighborhood structure despite global multi-subject cluster overlap (Silhouette = `-0.0205`).
- **Full Fine-Tuning:** Unfreezing the encoder with differential learning rates (`1e-4` encoder, `1e-3` linear head) boosted test performance by **`+25.54` percentage points** to **`98.21%` accuracy (`0.9821` weighted F1, `0.9999` weighted OvR ROC-AUC)** across all 17 gestures (`G13`–`G29`).

---

## 2. Required Resources & Prerequisites (To Understand Every Cell & Output)

### Python Libraries & Frameworks
| Library / Module | Role in This Notebook |
|---|---|
| **PyTorch (`torch`, `torch.nn`, `F`, `Dataset`, `DataLoader`, `Adam`, `CosineAnnealingLR`)** | Builds `ResNet1D`, `SimCLRv2`, custom `MemmapDS` datasets, GPU mini-batch pre-training with gradient accumulation, and fine-tuning. |
| **SciPy (`scipy.io.loadmat`, `scipy.signal.resample_poly`)** | Reads MATLAB `.mat` files from NinaPro DB7 and polyphase-resamples `148 Hz` accelerometer signals up to `2000 Hz` to align with sEMG. |
| **NumPy (`numpy`)** | Memory-mapped array creation (`np.lib.format.open_memmap`, `mmap_mode='r'`), online channel-wise mean/variance accumulation, and label indexing. |
| **Scikit-learn (`sklearn`)** | `StratifiedShuffleSplit`, `StandardScaler`, downstream classifiers (`LogisticRegression`, `LinearSVC`, `DecisionTreeClassifier`, `RandomForestClassifier`, `MLPClassifier`, `KNeighborsClassifier`), evaluation metrics, `PCA`, `TSNE`, and `silhouette_score`. |
| **UMAP (`umap-learn`)** | Non-linear 2D manifold visualization of frozen embeddings (`HAS_UMAP = True` in this Kaggle runtime). |
| **Matplotlib & Seaborn (`matplotlib.use('Agg')`, `seaborn`)** | Headless figure generation (`150 dpi` PNGs) for loss curves, bar charts, confusion matrices, ROC curves, label efficiency, and embedding scatter plots. |
| **Pandas & tqdm (`pandas`, `tqdm.auto`)** | Structured summary tables and progress bars during subject loading, windowing, and normalization. |

### Dataset & Domain Concepts
1. **NinaPro DB7 (Exercise B, Gestures `G13`–`G29`):**
   - Contains recordings from **22 subjects** (`S01`–`S22`; 20 intact and 2 amputees in DB7) performing **17 isometric/isotonic hand and wrist gestures** (Exercise B, labels `13` to `29` in `restimulus`, remapped internally to `0`–`16`).
   - **48 Multimodal Channels:** **12 surface EMG (sEMG)** channels sampled at `2000 Hz` measuring forearm muscle electrical potentials, paired with **36 accelerometer (ACC)** channels (`12 sensors × 3 axes: X, Y, Z`) natively sampled at `148 Hz` and upsampled via rational polyphase filtering (`resample_poly`) to `2000 Hz`.
   - **Rest Removal:** Only time steps where `13 <= restimulus <= 29` are retained; rest periods (`0`) and other exercises are filtered out before windowing.
2. **Sliding Windows & Majority Labeling:**
   - Continuous subject signals (`[T_subj, 48]`) are sliced into **`400`-sample windows (`200 ms`)** every **`200` samples (`100 ms` stride -> 50% overlap)**, transposed to PyTorch channel-first shape **`[48, 400]`**.
   - Each window's label is the modal (most frequent) gesture inside that 400-sample span (`np.bincount(...).argmax()`).
3. **Channel-Wise Z-Score Standardization (Leakage-Free Stats):**
   - Computed strictly over the training split (`70,091` windows) in chunks of `2,000` windows (`float64` accumulation for numerical stability), yielding 48 channel means and 48 channel standard deviations (`var` floored at `1e-8`, so `min std = 0.0001`). Applied identically to `train`, `val`, and `test`.
4. **Domain-Specific Signal Augmentations (`Aug`):**
   - **Weak view** (defined for asymmetric methods like BYOL/TNC): Gaussian jitter ($\sigma = 0.03$) + per-channel random amplitude scaling ($\pm 8\%$).
   - **Strong view** (used symmetrically for both views in `SimCLRv2`): Gaussian jitter ($\sigma = 0.05$), per-channel amplitude scaling ($\pm 15\%$), random zero-padded time shift ($\pm 10\%$ = up to $\pm 40$ samples), contiguous time masking ($10\%$ = `40` samples zeroed), random channel dropout ($p = 0.10$ per channel), and spectral frequency masking ($5\%$ of `rfft` frequency bins zeroed before `irfft`).
5. **SimCLRv2 Pretext Objective & Architecture:**
   - **Encoder $f(\cdot)$ (`ResNet1D`):** 1D convolutional stem + 4 pre-activation residual blocks + global average pooling + `Linear(128, 128)` + `BatchNorm1d`, producing a `128`-D representation $h$.
   - **3-Layer Projection Head $g(\cdot)$:** Unlike SimCLRv1's 2-layer MLP, SimCLRv2 uses a deeper 3-layer MLP (`128 -> 256 -> 256 -> 128`, with `BatchNorm1d` and `ReLU` after blocks 0 and 1, and linear + `BatchNorm1d` at block 2).
   - **NT-Xent Contrastive Loss:** Given $N = 256$ pairs of augmented views $(x_i^{(1)}, x_i^{(2)})$, projections are $L_2$-normalized (`[2N, 128]`), all pairwise cosine similarities are divided by temperature $\tau = 0.07$, self-similarities on the diagonal are masked to `-1e9`, and cross-entropy trains each view to pick its positive partner out of $2N - 1 = 511$ candidates.
   - **Projection Layer Selection (`ft_proj_selector=1`):** Following Chen et al. (§3), instead of discarding the entire projection head after pre-training (`ft_proj_selector=0`), keeping the **first projection block** (`proj_layers[0]`, `128 -> 256` with BN+ReLU) preserves useful linear/non-linear information lost in deeper contrastive layers. Thus `SimCLRv2.encode(x)` outputs **`256`-D** embeddings (`[B, 256]`) for all downstream evaluations!
   - *(Note: `SimCLRv2` also implements `distill_loss` and `distill_fine_tune` for self-distillation, though the evaluation loop in Cell 72 calls standard `fine_tune`.)*

### Downstream Probes, Metrics & How to Read Outputs
- **Top-1 Contrastive Accuracy (`train_acc` / `val_acc` during SSL):** Fraction of the $2N = 512$ views in a batch whose highest-similarity neighbor (excluding itself) is its true positive counterpart. Chance level is $1 / 511 \approx 0.0020$.
- **Linear Probe (LP):** Fits multinomial `LogisticRegression` on standardized **frozen** encoder outputs. Because a linear classifier has low capacity, LP accuracy (`72.67%`) measures *linear separability* of the pre-trained representation.
- **Shallow Heads (MLP, LinearSVC, Decision Tree, Random Forest) & Cosine $k$-NN:** Test **non-linear** and **local neighborhood** separability on frozen features. High $k$-NN (`90.70%` at $k=1$) and MLP/RF (`~90.2%`) alongside moderate LP (`72.67%`) indicate that classes form clean *local* pockets (e.g., per-subject sub-clusters) even when not globally separable by a single hyperplane.
- **Full Fine-Tuning (FT):** Unfreezes the encoder (`lr=1e-4`) alongside a new linear classifier (`lr=1e-3`). Measures how well pre-trained weights serve as an initialization for end-to-end task adaptation (`98.21%`).
- **Weighted Metrics (`precision`, `recall`, `f1_w`, `roc_auc`):** Weighted by class support across all 17 classes (`G13`–`G29`) on the `8,762` test windows. For multi-class `roc_auc`, One-vs-Rest (OvR) AUC is weighted across classes.
- **Silhouette Score ($[-1, +1]$):** Computed in 256-D Euclidean feature space over test embeddings (`-0.0205`). Negative values occur when a class splits into multiple sub-clusters (such as 22 distinct subjects performing the same gesture), making within-class global Euclidean scatter overlap neighboring classes.
- **GFLOPs (`estimate_gflops`):** Counts multiply-add operations ($2 \times \text{MACs}$) across `Conv1d`, `Linear`, and `BatchNorm1d` layers during a single `[1, 48, 400]` `encode()` forward pass (`0.113776 GFLOPs`).

### Helpful External References
- **SimCLRv2 Paper (Chen et al., NeurIPS 2020):** [*Big Self-Supervised Models are Strong Semi-Supervised Learners*](https://arxiv.org/abs/2006.10029)
- **SimCLRv1 Paper (Chen et al., ICML 2020):** [*A Simple Framework for Contrastive Learning of Visual Representations*](https://arxiv.org/abs/2002.05709)
- **NinaPro DB7 Dataset (Krasoulis et al., 2017):** [NinaPro DB7 Official Documentation](https://ninapro.hevs.ch/DB7)
- **PyTorch Official Documentation:** [pytorch.org/docs/stable](https://pytorch.org/docs/stable/index.html)
- **SciPy Polyphase Resampling (`resample_poly`):** [SciPy `resample_poly` Reference](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.resample_poly.html)
- **Scikit-learn User Guide:** [scikit-learn.org/stable/user_guide](https://scikit-learn.org/stable/user_guide.html)
- **UMAP Documentation:** [umap-learn.readthedocs.io](https://umap-learn.readthedocs.io/)

---

## 3. Complete Cell-by-Cell Explanation & Output Reading Guide

### Cell 0 (Markdown) — Section Header: Imports
- **What this cell does:** Displays the `## Imports` section heading introducing the library import block.
- **Observed Output:** None (Markdown cell).
- **How to read & relate this output:** Marks the beginning of the notebook environment setup before Cell 1 loads all Python packages.

### Cell 1 (Code, `exec=1`) — Library Imports, Backend Setup & Optional UMAP Check
- **What this cell does:**
  - Imports standard utilities (`os`, `gc`, `time`, `json`, `random`, `warnings`, `Path`, `deepcopy`, `gcd`), array/signal tools (`numpy`, `pandas`, `scipy.io`, `scipy.signal.resample_poly`), and PyTorch modules (`torch`, `nn`, `F`, `Dataset`, `DataLoader`, `Adam`, `CosineAnnealingLR`).
  - Sets Matplotlib backend to `'Agg'` **before** importing `pyplot` so plots render off-screen in headless Kaggle execution without GUI crashes, and configures `seaborn-v0_8-darkgrid` (fallback `ggplot`) + `husl` palette.
  - Imports `scikit-learn` tools (`StratifiedShuffleSplit`, classification/ROC/silhouette metrics, `LogisticRegression`, `LinearSVC`, `DecisionTreeClassifier`, `RandomForestClassifier`, `MLPClassifier`, `KNeighborsClassifier`, `PCA`, `TSNE`, `label_binarize`).
  - Checks if `umap-learn` is installed (`HAS_UMAP`), suppresses Python warnings, and sets `TF_CPP_MIN_LOG_LEVEL=3` and `CUDA_MODULE_LOADING=LAZY`.
- **Observed Output:**
  - TensorFlow/XLA C++ initialization warnings printed to `stderr` (`Unable to register cuFFT/cuDNN/cuBLAS factory...`, `computation placer already registered...`).
  - `UMAP available.`
  - `Imports OK`
- **How to read & relate this output:** The CUDA/XLA factory lines are harmless Kaggle container startup logs emitted before `os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')` runs (and PyTorch does not use XLA/TF here). `UMAP available.` confirms Cell 50 and Cell 72 will generate UMAP plots alongside PCA and t-SNE.

### Cell 2 (Markdown) — Section Header: Model Selection
- **What this cell does:** Displays the `## Model Selection` heading.
- **Observed Output:** None (Markdown cell).
- **How to read & relate this output:** Introduces the boolean model-dispatch switches in Cell 3.

### Cell 3 (Code, `exec=2`) — SSL Method Toggle Flags (`RUN_SIMCLRV2 = True`)
- **What this cell does:** Defines four boolean flags (`RUN_SIMCLR = False`, `RUN_SIMCLRV2 = True`, `RUN_BYOL = False`, `RUN_TNC = False`) inside the shared multi-SSL template, builds `selected`, and raises `ValueError` if all flags are `False`.
- **Observed Output:**
  - `Selected models: ['SimCLRv2']`
- **How to read & relate this output:** Confirms only the **SimCLRv2** training block (Cell 64) will execute, while Cells 62 (`SimCLR`), 66 (`BYOL`), and 68 (`TNC`) will print skip messages.

### Cell 4 (Markdown) — Section Header: Configuration
- **What this cell does:** Displays the `## Configuration` heading.
- **Observed Output:** None (Markdown cell).
- **How to read & relate this output:** Introduces global hyperparameters, paths, and random seeding in Cell 5.

### Cell 5 (Code, `exec=3`) — Path Auto-Discovery, `Config`, Deterministic Seeding & Directories
- **What this cell does:**
  - Defines `_find_kaggle_input()` to recursively search `/kaggle/input` (up to depth 5) for a folder containing `subject_*` subdirectories, falling back to `/kaggle/input/ninapro-db7/Dataset`.
  - Defines `Config` with:
    - Working dirs under `/kaggle/working`: `ckpts_ssl`, `cache_exB`, `splits`, `plots_ssl`, `results_ssl`.
    - Dataset parameters: `SUBJECTS = 1..22`, `EMG_FS = 2000`, `ACC_FS = 148`, `TARGET_FS = 2000`, `LBL_KEY = 'restimulus'`, `GESTURE_MIN = 13`, `GESTURE_MAX = 29` (`N_CLASSES = 17`), `EMG_CH = 12`.
    - Windowing: `WIN_MS = 200` (`WIN_SAMPLES = 400`), `STEP_MS = 100` (`STEP_SAMPLES = 200`).
    - Architecture/SSL params: `BASE_FILTERS = 64`, `FEAT_DIM = 128`, `PROJ_DIM = 128`, `PRED_DIM = 256`, `TEMPERATURE = 0.07`.
    - Pre-training schedule: `SSL_EPOCHS = 250`, `SSL_BATCH = 256`, `SSL_ACCUM = 4` (effective batch = `1024`), `SSL_LR = 3e-4`, `SSL_WARMUP = 10`, `SSL_WD = 1e-4`.
    - Fine-tuning schedule: `FT_EPOCHS = 100`, `FT_BATCH = 256`, `FT_LR = 1e-3`, `FT_WD = 1e-4`, `FT_PATIENCE = 15`.
    - Split fractions: `TEST_FRAC = 0.10`, `VAL_FRAC = round(0.10 / 0.90, 4) = 0.1111` (so 10% of the total dataset becomes validation and ~80% becomes training).
    - Reproducibility: seeds Python `random`, `numpy`, and PyTorch CPU/CUDA with `SEED = 42`, sets `NUM_WORKERS = 2`, detects `DEVICE`, and creates all output folders.
- **Observed Output:**
  - `Device      : cuda`
  - `Window      : 400 samples  (200 ms @ 2000 Hz)`
  - `Classes     : 17  (G13-G29)`
  - `SSL epochs  : 250`
- **How to read & relate this output:** Confirms CUDA GPU acceleration is active, each input window has `400` time steps (`200 ms`), and `SimCLRv2` will pre-train for `250` epochs with effective batch size `1024`.

### Cell 6 (Markdown) — Section Header: Data Loading & Windowing
- **What this cell does:** Displays the `## Data Loading & Windowing` heading.
- **Observed Output:** None (Markdown cell).
- **How to read & relate this output:** Precedes the preprocessing and disk-backed memmap windowing classes in Cell 7.

### Cell 7 (Code, `exec=4`) — `EMGPreprocessor` and `DataManager` Classes
- **What this cell does:**
  - **`EMGPreprocessor.load(mat_path)`:** Loads a `.mat` file via `scipy.io.loadmat`, locates EMG (`'emg'`), ACC (`'acc'` or `'glove'`), and label (`'restimulus'`, `'stimulus'`, `'label'`, or `'labels'`) keys case-insensitively. If `len(acc) != len(emg)`, computes rational resampling ratio `up // g`, `dn // g` (`up = round(len(emg)/len(acc) * 148)`, `dn = 148`) and upsamples ACC to match EMG length using `resample_poly`, then truncates or zero-pads to exact `len(emg)`. Truncates all arrays to `min(len(emg), len(labels))` and filters strictly for Exercise B gestures `13 <= labels <= 29`.
  - **`DataManager.load_all()`:** Iterates over `SUBJECTS` (`1..22`), caches per-subject compressed arrays (`subj_XX_exB.npz` containing `emg`, `acc`, `labels`, `n_acc_ch`, `n_rows`) in `cache_exB/` to avoid repeating `.mat` parsing/resampling on reruns, and returns available subject IDs and ACC channel count.
  - **`DataManager.build_windows_to_disk(subjects, n_acc_ch)`:** Uses a **two-pass streaming strategy** to keep RAM low:
    - *Pass 1:* Counts total sliding windows across cached subjects (`max(0, (len(emg) - 400) // 200 + 1)`).
    - *Pass 2:* Allocates three disk-backed memmap `.npy` files (`X_raw.npy` shape `[N, n_ch, 400]` `float32`, `y_raw.npy` shape `[N]` `int64`, `X_meta.npy` shape `[N, 2]` `int64` storing `[subject_id, sample_offset]`), concatenates `[emg, acc]`, slices overlapping `400`-sample windows every `200` samples, assigns the modal class (`0..16` via `np.bincount(lbls - 13).argmax()`), transposes each window to `[n_ch, 400]`, and writes directly to disk.
- **Observed Output:**
  - `Data classes defined.`
- **How to read & relate this output:** Only defines the data pipeline classes; execution happens later in Cells 52 (`load_all`) and 54 (`build_windows_to_disk`).

### Cell 8 (Markdown) — Augmentation Recipe Reference Table
- **What this cell does:** Documents the weak vs. strong signal augmentation hyperparameters and rationale in a Markdown table (Jitter $\sigma=0.03/0.05$, Scale $\pm 8\% / \pm 15\%$, Time Shift $\pm 10\%$, Time Mask $10\%$, Channel Drop $p=0.10$, Frequency Mask $5\%$ FFT bins), noting MoCo-v3/SimCLRv2 convention and output path `results_ssl/aug_recipe.json`.
- **Observed Output:** None (Markdown cell).
- **How to read & relate this output:** Serves as human-readable documentation for the `Aug` class defined immediately below in Cell 9.

### Cell 9 (Code, `exec=5`) — `Aug` Augmentation Pipeline & JSON Export
- **What this cell does:**
  - Implements `Aug` with six static PyTorch tensor transforms expecting `[..., C, T]` tensors:
    - `jitter(x, s)`: additive i.i.d. Gaussian noise $s \cdot \mathcal{N}(0, 1)$.
    - `scale(x, s)`: multiplies each channel independently by $1 + s \cdot \mathcal{N}(0, 1)$ of shape `[n_ch, 1]`.
    - `time_shift(x, frac=0.1)`: shifts the entire window left or right by random integer $k \in [-\text{frac}\cdot T, +\text{frac}\cdot T]$, zero-padding vacated edges.
    - `time_mask(x, frac=0.1)`: zeroes out a contiguous temporal segment of length `int(0.1 * T) = 40` samples across all channels.
    - `freq_mask(x, frac=0.05)`: applies real FFT (`torch.fft.rfft`), zeroes `max(1, int(0.05 * 201)) = 10` consecutive frequency bins, and transforms back (`torch.fft.irfft`).
    - `chan_drop(x, p=0.1)`: independently zeroes each channel with probability `p=0.10`.
  - Registers `"weak"` (`jitter`, `scale`) and `"strong"` (all 6 operations in sequence) inside `Aug.RECIPE` and dumps it to `/kaggle/working/results_ssl/aug_recipe.json`.
- **Observed Output:**
  - `Augmentation recipe saved -> /kaggle/working/results_ssl/aug_recipe.json`
  - `WEAK  view : ['jitter', 'scale']`
  - `STRONG view: ['jitter', 'scale', 'time_shift', 'time_mask', 'chan_drop', 'freq_mask']`
  - `Augmentations defined.`
- **How to read & relate this output:** Confirms the JSON artifact exists (later verified `[✓ EXISTS]` in Cell 77 Section 14). Notice that in Cell 64, `SimCLRv2` overrides `PairedViewMemmapDS`'s default `weak`/`strong` pair to apply **`Aug.strong` / `Aug.strong`** symmetrically.

### Cell 10 (Markdown) — Section Header: Memory-Efficient Datasets
- **What this cell does:** Explains that dataset classes use `numpy.memmap` so only active mini-batches enter RAM rather than the ~6.7 GB window tensor.
- **Observed Output:** None (Markdown cell).
- **How to read & relate this output:** Introduces the `Dataset` subclasses in Cell 11.

### Cell 11 (Code, `exec=6`) — `MemmapDS`, `LabeledMemmapDS`, `PairedViewMemmapDS` & Worker Init
- **What this cell does:**
  - **`MemmapDS`:** Stores file paths and split indices, opens `mmap_mode='r'` handles (`_X`, `_y`), provides `_worker_init()` to re-open memmap handles safely inside DataLoader worker processes, and returns `(float32 tensor [C, T], int label)`.
  - **`LabeledMemmapDS`:** Returns `(x, torch.tensor(y, dtype=torch.long))` for linear probing, feature extraction, and fine-tuning.
  - **`PairedViewMemmapDS`:** Returns `(aug1(x), aug2(x))` defaulting to `(Aug.weak, Aug.strong)` (though SimCLR/SimCLRv2 in Cells 62/64 explicitly pass `aug1=Aug.strong, aug2=Aug.strong`).
  - **`_worker_init_fn`:** Hook passed to PyTorch `DataLoader` so forked workers reinitialize file-backed memmaps cleanly.
- **Observed Output:**
  - `Memory-efficient dataset classes defined.`
- **How to read & relate this output:** Provides the memory-safe I/O layer used by every PyTorch `DataLoader` from Cell 26 through Cell 72.

### Cell 12 (Markdown) — Section Header: Backbone: 1D ResNet
- **What this cell does:** Summarizes the shared `ResNet1D` architecture (`Stem -> 4 Residual blocks -> AdaptiveAvgPool -> MLP head -> 128-dim`).
- **Observed Output:** None (Markdown cell).
- **How to read & relate this output:** Introduces `ResBlock1D` and `ResNet1D` in Cell 13.

### Cell 13 (Code, `exec=7`) — `ResBlock1D`, `ResNet1D` & `mlp` Helper
- **What this cell does:**
  - **`ResBlock1D(in_ch, out_ch, kernel=7)`:** Pre-activation 1D residual block (`BN -> ReLU -> Conv1d(k=7, pad=3)` $\times 2$) plus a `1×1 Conv1d + BN` projection shortcut whenever `in_ch != out_ch`, or `Identity()` otherwise.
  - **`ResNet1D(n_channels, feat_dim=128, base_filters=64, n_blocks=4)`:**
    - `stem`: `Conv1d(n_channels, 64, k=7, stride=2, pad=3) -> BN(64) -> ReLU -> MaxPool1d(k=3, stride=2, pad=1)`. Input `[B, 48, 400]` becomes `[B, 64, 100]`.
    - `res_layers`: 4 `ResBlock1D` layers with channel progression `64 -> 64 -> 64 -> 128 -> 128` (`out_ch = in_ch * 2` at `i=2`), keeping temporal length `100` (`[B, 128, 100]`).
    - `bn_final` + `ReLU` + `AdaptiveAvgPool1d(1)` -> `[B, 128, 1]`.
    - `head`: `Flatten -> Linear(128, 128) -> BatchNorm1d(128)` -> `[B, 128]`.
    - `count_params()`: counts trainable parameters (later verified as `564,608` for `n_channels=48`).
  - **`mlp(in_d, hid_d, out_d)`:** 2-layer MLP (`Linear -> BN -> ReLU -> Linear`) used by `SimCLR` v1.
- **Observed Output:**
  - `Backbone defined.`
- **How to read & relate this output:** `ResNet1D` is instantiated inside `SimCLRv2` (`Cell 18`) and accounts for all `564,608` encoder parameters reported in Cell 64 and Cell 77.

### Cell 14 (Markdown) — Section Header: SSL Model Definitions
- **What this cell does:** Displays the `## SSL Model Definitions` section divider.
- **Observed Output:** None (Markdown cell).
- **How to read & relate this output:** Groups the four SSL model definitions (`SimCLR`, `SimCLRv2`, `BYOL`, `TNC`) in Cells 15–24.

### Cell 15 (Markdown) — Subsection Header: SimCLR
- **What this cell does:** Displays `### SimCLR`.
- **Observed Output:** None (Markdown cell).
- **How to read & relate this output:** Precedes Cell 16 (`SimCLR` v1 class).

### Cell 16 (Code, `exec=8`) — `SimCLR` (v1) Class Definition
- **What this cell does:** Defines `SimCLR` with `ResNet1D` encoder (`128`-D), 2-layer `mlp(128, 256, 128)` projector, temperature `T=0.07`, NT-Xent contrastive loss `_nt_xent` returning `(loss, top1_acc)`, `forward(x1, x2)`, and `encode(x)` (which returns raw `encoder(x)`).
- **Observed Output:**
  - `SimCLR v1 defined.`
- **How to read & relate this output:** Defined for template completeness alongside `SimCLRv2`, `BYOL`, and `TNC`; not instantiated here because `RUN_SIMCLR = False`.

### Cell 17 (Markdown) — Subsection Header: SimCLRv2
- **What this cell does:** Displays `### SimCLRv2`.
- **Observed Output:** None (Markdown cell).
- **How to read & relate this output:** Precedes Cell 18, which implements the active `SimCLRv2` model for this notebook.

### Cell 18 (Code, `exec=9`) — `SimCLRv2` Class & `distill_fine_tune` Function
- **What this cell does:**
  - **`SimCLRv2(n_ch, feat_dim=128, proj_dim=128, temp=0.07, ft_proj_selector=1)`:**
    - Instantiates `self.encoder = ResNet1D(n_ch, feat_dim)`.
    - Replaces SimCLRv1's 2-layer projector with a **3-layer `nn.ModuleList` (`self.proj_layers`)** with `hid = 256`:
      - Block 0: `Linear(128, 256) -> BatchNorm1d(256) -> ReLU`
      - Block 1: `Linear(256, 256) -> BatchNorm1d(256) -> ReLU`
      - Block 2: `Linear(256, 128) -> BatchNorm1d(128)` (no trailing ReLU, matching Chen et al. §2).
    - **`_nt_xent(z1, z2)`:** Concatenates `[z1, z2]` (`[2N, 128]`), $L_2$-normalizes along `dim=1`, computes scaled cosine similarity matrix `sim = (z @ z.T) / 0.07` (`[2N, 2N]`), masks diagonal with `-1e9`, assigns labels pointing view $i$ to $i+N$ and $i+N$ to $i$, and computes `F.cross_entropy(sim, lbl)` plus top-1 contrastive accuracy `acc`.
    - **`forward(x1, x2)`:** Passes both views through `encoder` and all 3 projection blocks, returning `_nt_xent(z1, z2)`.
    - **`encode(x)` (critical design detail):** If `ft_proj_selector == 0`, returns `h` (`128`-D); with the default **`ft_proj_selector == 1`**, returns the output of `proj_layers[0]`, a **`256`-D** ReLU-activated feature vector!
    - **`distill_loss(student_logits, teacher_logits, T_distill=4.0)`:** Computes temperature-scaled KL divergence $T^2 \cdot \mathrm{KL}(\log p_{\text{stu}} \| p_{\text{tch}})$ with stopped gradients on teacher logits.
  - **`distill_fine_tune(...)`:** Implements SimCLRv2's two-phase semi-supervised self-distillation (Phase 1: 10-epoch linear-head warmup on frozen teacher; Phase 2: student fine-tuning minimizing $(1 - \lambda_d)\mathcal{L}_{\text{CE}} + \lambda_d \mathcal{L}_{\text{KD}}$ with $\lambda_d=0.5, T=4.0$).
- **Observed Output:**
  - `SimCLRv2 defined.`
- **How to read & relate this output:** Because `ft_proj_selector=1` by default, every downstream call to `model.encode(xb)` in Cell 72 produces **`256`-D** embeddings (explaining why `SimCLRv2` GFLOPs is `0.113776` instead of `0.113710`, and why `fd` in Cell 72 dynamically sets linear/fine-tune heads to `256` inputs). Note that `distill_fine_tune` is defined here but **not invoked** in Cell 72, which runs standard `fine_tune` instead.

### Cell 19 (Markdown) — Subsection Header: BYOL
- **What this cell does:** Displays `### BYOL`.
- **Observed Output:** None (Markdown cell).
- **How to read & relate this output:** Precedes Cell 20 (`BYOL` definition).

### Cell 20 (Code, `exec=10`) — `BYOL` Model & EMA Helper Definitions
- **What this cell does:** Defines `_byol_proj_mlp`, `_byol_pred_mlp`, and `BYOL` (online encoder/projector/predictor + stop-grad EMA target encoder/projector with cosine $\tau$ schedule from `0.996 -> 1.0`, symmetric cosine regression loss $2 - 2\cos(p, z)$).
- **Observed Output:**
  - `BYOL defined.`
- **How to read & relate this output:** Part of the shared multi-SSL template; skipped in execution because `RUN_BYOL = False`.

### Cell 21 (Markdown) — Subsection Header: `TNCTemporalDS`
- **What this cell does:** Displays `### TNCTemporalDS`.
- **Observed Output:** None (Markdown cell).
- **How to read & relate this output:** Precedes Cell 22 (`TNCTemporalDS` dataset).

### Cell 22 (Code, `exec=11`) — `TNCTemporalDS` Dataset Definition
- **What this cell does:** Defines `TNCTemporalDS`, which maps `global_split_idx` onto `X_meta.npy` (`[subject_id, sample_offset]`), sorts each subject's windows by sample offset, uses `np.searchsorted` to find neighbors within `±delta_steps * 200` samples, samples 1 positive neighbor and `mc_sample` out-of-neighborhood negatives, and applies `Aug.weak`.
- **Observed Output:**
  - `TNCTemporalDS defined.`
- **How to read & relate this output:** Part of the shared template; unused in this notebook because `RUN_TNC = False`.

### Cell 23 (Markdown) — Subsection Header: TNC — Temporal Neighbourhood Coding
- **What this cell does:** Displays `### TNC — Temporal Neighbourhood Coding`.
- **Observed Output:** None (Markdown cell).
- **How to read & relate this output:** Precedes Cell 24 (`TNC` model).

### Cell 24 (Code, `exec=12`) — `TNC` Model Definition
- **What this cell does:** Defines `TNC` (`ResNet1D` encoder + `Linear(256, 512) -> ReLU -> Dropout(0.5) -> Linear(512, 1)` binary discriminator + BCE/debiased neighborhood loss).
- **Observed Output:**
  - `TNC defined.`
- **How to read & relate this output:** Part of the shared template; unused here because `RUN_TNC = False`.

### Cell 25 (Markdown) — Section Header: SSL Trainer
- **What this cell does:** Displays `## SSL Trainer`.
- **Observed Output:** None (Markdown cell).
- **How to read & relate this output:** Precedes the generic pre-training harness in Cell 26.

### Cell 26 (Code, `exec=13`) — `SSLTrainer` Class Definition
- **What this cell does:**
  - **`_step(loader, opt=None, accum_steps=1)`:** Unpacks any batch tuple (`*inputs`) into `self.model(*inputs)`, divides loss by `accum_steps`, runs `.backward()`, steps `Adam` and clears gradients every `accum_steps = 4` micro-batches (yielding effective batch `256 × 4 = 1024`), triggers `_ema_update()` if present, and accumulates weighted epoch loss and accuracy.
  - **`fit(tr_dl, val_dl=None)`:**
    - Uses `Adam(lr=3e-4, weight_decay=1e-4)` over trainable parameters.
    - Schedules learning rate with 10-epoch linear warmup (`LambdaLR`: starts at `3e-5` on Epoch 1 via constructor `step(0)`, reaches `3e-4` by Epoch 10) followed by `CosineAnnealingLR(T_max=240, eta_min=1e-6)` across Epochs 11–250.
    - Tracks `hist = {'train', 'val', 'train_acc', 'val_acc'}`, saves full model weights to `/kaggle/working/ckpts_ssl/simclrv2.pt` whenever `val_loss < best` (no early stopping during SSL), prints progress every 10 epochs, reloads the best checkpoint at Epoch 250, and exports encoder-only weights to `/kaggle/working/ckpts_ssl/simclrv2_encoder_frozen.pt`.
- **Observed Output:**
  - `SSLTrainer defined.`
- **How to read & relate this output:** Handles the entire 250-epoch `SimCLRv2` optimization loop invoked in Cell 64. Note that `simclrv2_encoder_frozen.pt` saves `self.model.encoder.state_dict()` (`ResNet1D`), whereas `self.model` in memory (with `proj_layers[0]`) is passed to Cell 72 for evaluation.

### Cell 27 (Markdown) — Section Header: Downstream Evaluation Functions
- **What this cell does:** Displays `## Downstream Evaluation Functions`.
- **Observed Output:** None (Markdown cell).
- **How to read & relate this output:** Groups all downstream evaluation routines defined in Cells 28–43.

### Cell 28 (Markdown) — Subsection Header: Extract Features
- **What this cell does:** Displays `### Extract Features`.
- **Observed Output:** None (Markdown cell).
- **How to read & relate this output:** Precedes Cell 29 (`extract_features`).

### Cell 29 (Code, `exec=14`) — `extract_features` Utility
- **What this cell does:** Evaluates `model.eval()` over `LabeledMemmapDS` (`batch_size=512, shuffle=False, num_workers=2`) inside `torch.no_grad()`, calls `model.encode(xb)` (producing `256`-D vectors for `SimCLRv2`), stacks into a NumPy array `[N, 256]`, and optionally $L_2$-normalizes rows (`l2_norm=True` for cosine $k$-NN).
- **Observed Output:** None (function definition only).
- **How to read & relate this output:** Called by `linear_probe`, `shallow_heads`, `knn_accuracy`, `label_efficiency`, Cell 72 `[E]`, and `main()` Plot 4.

### Cell 30 (Markdown) — Subsection Header: Estimate Gflops
- **What this cell does:** Displays `### Estimate Gflops`.
- **Observed Output:** None (Markdown cell).
- **How to read & relate this output:** Precedes Cell 31 (`estimate_gflops`).

### Cell 31 (Code, `exec=15`) — `estimate_gflops` Forward-Hook FLOP Counter
- **What this cell does:** Attaches forward hooks to every `nn.Conv1d` ($2 \cdot C_{\text{in}}/g \cdot k \cdot L_{\text{out}} \cdot C_{\text{out}}$), `nn.Linear` ($2 \cdot d_{\text{in}} \cdot d_{\text{out}}$), and `nn.BatchNorm1d` ($2 \cdot \text{numel}$), runs a single dummy tensor `[1, n_ch, 400]` through `model.encode()`, removes hooks, and returns `total_ops / 1e9`.
- **Observed Output:** None (function definition only).
- **How to read & relate this output:** Because `SimCLRv2.encode()` runs `ResNet1D` (`0.113710` GFLOPs) **plus** `proj_layers[0]` (`Linear(128, 256) + BN(256)` = `0.000066` GFLOPs), this hook reports **`0.113776` GFLOPs** (`0.1138` / `0.114` rounded) in Cell 72 and Cell 77.

### Cell 32 (Markdown) — Subsection Header: Linear Probe
- **What this cell does:** Displays `### Linear Probe`.
- **Observed Output:** None (Markdown cell).
- **How to read & relate this output:** Precedes Cell 33 (`linear_probe`).

### Cell 33 (Code, `exec=16`) — `linear_probe` (Multinomial Logistic Regression with `C` Sweep)
- **What this cell does:** Extracts frozen train/val/test features, fits `StandardScaler` on `Ztr` only (zero leakage), sweeps `C in (1e-3, 1e-2, 0.1, 1.0, 10.0)` using multinomial `LogisticRegression(solver='lbfgs', max_iter=2000)` monitoring `ConvergenceWarning` and validation accuracy, retrains at `best_C` on combined `train + val`, and evaluates test Accuracy, weighted Precision/Recall/F1, and weighted OvR ROC-AUC.
- **Observed Output:** None (function definition only).
- **How to read & relate this output:** Invoked in Cell 72 `[A]`. Combining `train + val` after selecting `best_C` maximizes data available to the final linear classifier without leaking test data.

### Cell 34 (Markdown) — Subsection Header: Shallow Heads
- **What this cell does:** Displays `### Shallow Heads`.
- **Observed Output:** None (Markdown cell).
- **How to read & relate this output:** Precedes Cell 35 (`shallow_heads`).

### Cell 35 (Code, `exec=17`) — `shallow_heads` (MLP, LinearSVC, Decision Tree, Random Forest)
- **What this cell does:** Extracts frozen train/test features (`Ztr`, `Zte`), fits `StandardScaler` on `Ztr`, and trains four scikit-learn heads:
  - `'MLP'`: `MLPClassifier((256, 128), max_iter=300, early_stopping=True, n_iter_no_change=10)`
  - `'SVM'`: `LinearSVC(max_iter=3000, C=1.0)`
  - `'DTree'`: `DecisionTreeClassifier(max_depth=20)`
  - `'RF'`: `RandomForestClassifier(n_estimators=100, n_jobs=-1)`
  Computes Accuracy, weighted Precision/Recall/F1, and OvR ROC-AUC whenever `predict_proba` is supported (`NaN` for `LinearSVC`).
- **Observed Output:** None (function definition only).
- **How to read & relate this output:** Contrasts linear boundaries (`LinearSVC`) with non-linear shallow boundaries (`MLP`, `DTree`, `RF`) on identical frozen `256`-D `SimCLRv2` features.

### Cell 36 (Markdown) — Subsection Header: KNN
- **What this cell does:** Displays `### KNN`.
- **Observed Output:** None (Markdown cell).
- **How to read & relate this output:** Precedes Cell 37 (`knn_accuracy`).

### Cell 37 (Code, `exec=18`) — `knn_accuracy` (Cosine $k$-Nearest Neighbors)
- **What this cell does:** Extracts $L_2$-normalized frozen features (`l2_norm=True`) for train and test splits and evaluates `KNeighborsClassifier(n_neighbors=k, metric='cosine', n_jobs=-1)` at $k \in \{1, 5, 20\}$, recording accuracy and fit/predict wall time (`precision/recall/f1_w/roc_auc` stored as `NaN`).
- **Observed Output:** None (function definition only).
- **How to read & relate this output:** Non-parametric probe measuring whether nearby points in cosine embedding space share the same gesture label.

### Cell 38 (Markdown) — Subsection Header: Label Efficiency (Linear)
- **What this cell does:** Displays `### Label Efficiency (Linear)`.
- **Observed Output:** None (Markdown cell).
- **How to read & relate this output:** Precedes Cell 39 (`label_efficiency`).

### Cell 39 (Code, `exec=19`) — `label_efficiency` (Frozen Linear Probe at 1%–50% Labels)
- **What this cell does:** Extracts frozen `Ztr_full` and `Zte`, draws stratified training subsets (`StratifiedShuffleSplit` with fallback random choice) at `fracs = (0.01, 0.05, 0.10, 0.25, 0.50)`, fits `StandardScaler` on each subset, trains `LogisticRegression(solver='saga', C=1.0, max_iter=2000 if frac<=0.05 else 1000)`, and evaluates on the full test set.
- **Observed Output:** None (function definition only).
- **How to read & relate this output:** Invoked in Cell 72 `[D1]` to construct the solid line in `label_efficiency.png`. Notice `max_iter=1000` with `saga` can trigger `ConvergenceWarning` on larger fractions (`10%`, `25%`, `50%`).

### Cell 40 (Markdown) — Subsection Header: Label Efficiency (Fine-tuned)
- **What this cell does:** Displays `### Label Efficiency (Fine-tuned)`.
- **Observed Output:** None (Markdown cell).
- **How to read & relate this output:** Precedes Cell 41 (`label_efficiency_finetune`).

### Cell 41 (Code, `exec=20`) — `label_efficiency_finetune` (End-to-End Fine-Tuning at 1%–50% Labels)
- **What this cell does:** For each `frac in (0.01, 0.05, 0.10, 0.25, 0.50)`, selects a stratified training subset `sub_tr` (`700` to `35,045` windows), clones the pre-trained model (`deepcopy(model)`), and calls `fine_tune(...)` against the validation/test sets, returning test accuracies per fraction.
- **Observed Output:** None (function definition only).
- **How to read & relate this output:** Invoked in Cell 72 `[D2]` to construct the dashed fine-tuning curve in `label_efficiency.png`.

### Cell 42 (Markdown) — Subsection Header: Fine-Tuning
- **What this cell does:** Displays `### Fine-Tuning`.
- **Observed Output:** None (Markdown cell).
- **How to read & relate this output:** Precedes Cell 43 (`fine_tune`).

### Cell 43 (Code, `exec=21`) — `fine_tune` (Differential-LR End-to-End Fine-Tuning)
- **What this cell does:**
  - Attaches a fresh `nn.Linear(feat_dim, n_classes)` classification head (`feat_dim=256` for `SimCLRv2`).
  - Uses `Adam` with differential learning rates: **`ENC_LR = 1e-4`** for `model.parameters()` (protecting pre-trained weights) and **`HEAD_LR = 1e-3`** for the randomly initialized head (`weight_decay=1e-4`), decayed via `CosineAnnealingLR(T_max=100, eta_min=1e-6)`.
  - Trains up to `100` epochs with a **`WARMUP_EP = 20`** grace period before early stopping (`pat` resets to `0` at Epoch 20, stopping if `val_loss` does not improve for `15` consecutive epochs afterward). Saves best `val_loss` checkpoint to `ckpts_ssl/{name}_ft_{tag}.pt`, reloads it, and returns metrics + test `(trues, preds, probas)`.
- **Observed Output:**
  - `Evaluation functions defined.`
- **How to read & relate this output:** Marks completion of all downstream evaluation utilities before visualization helpers begin.

### Cell 44 (Markdown) — Section Header: Visualisation Functions
- **What this cell does:** Displays `## Visualisation Functions`.
- **Observed Output:** None (Markdown cell).
- **How to read & relate this output:** Groups the six plotting functions defined across Cells 45–50.

### Cell 45 (Code, `exec=22`) — `plot_loss_curves` Definition
- **What this cell does:** Plots `train` (solid) and `val` (dashed) SSL pre-training loss curves across epochs for each model in `histories` and saves `/kaggle/working/plots_ssl/ssl_loss_curves.png` at `150 dpi`.
- **Observed Output:** None (function definition only).
- **How to read & relate this output:** Called in Cell 70 and regenerated in Cell 77 Section 12.

### Cell 46 (Code, `exec=23`) — `plot_bar_comparison` Definition
- **What this cell does:** Filters `df` to `linear_probe` and `fine_tune` rows and plots a 3-panel grouped bar chart (`ACCURACY`, `F1_W`, `ROC_AUC`), saving `/kaggle/working/plots_ssl/ssl_comparison.png`.
- **Observed Output:** None (function definition only).
- **How to read & relate this output:** Called in Cell 77 (`main()` Section 12) rather than Cell 72.

### Cell 47 (Code, `exec=24`) — `plot_cm` Definition
- **What this cell does:** Computes raw count and row-normalized confusion matrices across `G13`–`G29` and saves side-by-side Seaborn heatmaps to `/kaggle/working/plots_ssl/cm_{tag}.png`.
- **Observed Output:** None (function definition only).
- **How to read & relate this output:** Called in Cell 72 with `safe_tag = 'simclrv2_90_10'`.

### Cell 48 (Code, `exec=25`) — `plot_roc` Definition
- **What this cell does:** Binarizes test labels into 17 One-vs-Rest indicators, computes per-class ROC curves (`roc_curve`) and per-class AUCs, and saves `/kaggle/working/plots_ssl/roc_{tag}.png`.
- **Observed Output:** None (function definition only).
- **How to read & relate this output:** Called in Cell 72 with `safe_tag = 'simclrv2_90_10'`.

### Cell 49 (Code, `exec=26`) — `plot_label_efficiency` Definition
- **What this cell does:** Plots test accuracy vs. `% Labelled Training Data` (`1%` to `50%`) comparing solid lines (Linear Probe, circles) and dashed lines (Fine-Tune, squares), saving `/kaggle/working/plots_ssl/label_efficiency.png`.
- **Observed Output:** None (function definition only).
- **How to read & relate this output:** Called in Cell 74 and regenerated in Cell 77 Section 12.

### Cell 50 (Code, `exec=27`) — `plot_embeddings` (PCA, t-SNE, UMAP & Silhouette Score)
- **What this cell does:** Subsamples up to `n_samples=3000` test embeddings (using `SEED=42`), generates 2D scatter plots via `PCA(n_components=2)` (recording `%` variance explained in title), `TSNE(perplexity=40)`, and `UMAP()`, saves `pca_simclrv2.png`, `tsne_simclrv2.png`, and `umap_simclrv2.png`, and computes `silhouette_score(Z, y)` in original embedding space (`256`-D on the subsampled `3000` points).
- **Observed Output:**
  - `Visualisation functions defined.`
- **How to read & relate this output:** Note that `Z, y = Z[idx], y[idx]` at the top overwrites `Z, y` to `3,000` samples before PCA, t-SNE, UMAP, and `silhouette_score`, keeping t-SNE/Silhouette fast and tractable.

### Cell 51 (Markdown) — Section Header: Load NinaPro DB7
- **What this cell does:** Displays `## Load NinaPro DB7`.
- **Observed Output:** None (Markdown cell).
- **How to read & relate this output:** Marks the start of pipeline execution (`STEP 1`).

### Cell 52 (Code, `exec=28`) — Load All 22 Subjects (`DataManager.load_all()`)
- **What this cell does:** Instantiates `DataManager()` and runs `load_all()` over `S01`–`S22`, loading Exercise B `.mat` files, polyphase-resampling 36 ACC channels to `2000 Hz`, filtering `13 <= restimulus <= 29`, and saving compressed `.npz` caches.
- **Observed Output:**
  - All 22 subjects loaded with `EMG=12ch`, `ACC=36ch`:
    - `S01`: `836,278` rows | `S02`: `981,857` | `S03`: `793,505` | `S04`: `1,030,056` | `S05`: `727,456` | `S06`: `791,365` | `S07`: `633,593` | `S08`: `740,815` | `S09`: `802,119` | `S10`: `723,376` | `S11`: `1,043,164` | `S12`: `750,726` | `S13`: `830,746` | `S14`: `803,185` | `S15`: `818,191` | `S16`: `801,268` | `S17`: `734,520` | `S18`: `792,861` | `S19`: `724,143` | `S20`: `714,657` | `S21`: `854,172` | `S22`: `601,704`
  - `Subjects loaded : [1, 2, ..., 22]`
  - `ACC channels    : 36`
- **How to read & relate this output:** Confirms zero missing/corrupted subjects (`22/22` present) and consistent `48`-channel alignment (`12 + 36`), summing to ~`17.53M` raw gesture samples across the cohort.

### Cell 53 (Markdown) — Section Header: Build Sliding Windows → Disk
- **What this cell does:** Displays `## Build Sliding Windows → Disk (Memory-Safe)` noting peak RAM stays near `~1 GB`.
- **Observed Output:** None (Markdown cell).
- **How to read & relate this output:** Precedes Cell 54 (`STEP 2`).

### Cell 54 (Code, `exec=29`) — Construct Memmap Window Arrays (`X_raw.npy`, `y_raw.npy`, `X_meta.npy`)
- **What this cell does:** Calls `dm.build_windows_to_disk(sids, n_acc_ch)` to slice `400`-sample windows (`200`-sample stride) directly into disk-backed memmaps and creates `class_names = ['G13', ..., 'G29']`.
- **Observed Output:**
  - `Total windows: 87,614  n_ch=48`
  - `Windowed: X=(87614, 48, 400)  y=(87614,)  meta=(87614, 2)`
  - `Windows  : 87,614`
  - `Shape    : (87614, 48, 400)  (N x channels x time)`
  - `Channels : 48  (EMG=12, ACC=36)`
  - `File     : /kaggle/working/splits/X_raw.npy`
  - `Classes  : ['G13', ..., 'G29']`
- **How to read & relate this output:** Confirms exact dataset tensor geometry: `87,614` windows $\times 48$ channels $\times 400$ time steps (`~6.73 GB` raw float32 on disk), matching the dataset dimensions used across `CSE475_ML`.

### Cell 55 (Markdown) — Section Header: Index-Based Split + Online Normalisation Stats
- **What this cell does:** Explains that splitting operates on integer indices first and channel statistics are accumulated batch-by-batch (`< 0.5 GB` peak RAM).
- **Observed Output:** None (Markdown cell).
- **How to read & relate this output:** Precedes Cell 56 (`STEP 3`).

### Cell 56 (Code, `exec=30`) — Stratified 90:10 Split & Online Channel-Wise Mean/Std
- **What this cell does:**
  - Performs two nested `StratifiedShuffleSplit` calls (`SEED=42`): first holds out `10%` (`te_idx = 8,762`), then splits the remaining `90%` (`78,852`) using `VAL_FRAC = 0.1111` into `tr_idx = 70,091` and `vl_idx = 8,761`.
  - Saves `tr_idx.npy`, `vl_idx.npy`, `te_idx.npy`, `y_tr.npy`, `y_vl.npy`, `y_te.npy`.
  - Streams `tr_idx` in chunks of `2,000` windows (`float64` sums of $x$ and $x^2$) to compute per-channel `norm_mean` and `norm_std` (variance floored at `1e-8`).
- **Observed Output:**
  - `train=70,091  val=8,761  test=8,762`
  - `norm_mean range : [-0.9288, 0.9082]`
  - `norm_std range  : [0.0001,  0.4111]`
  - `Split + normalisation stats saved.`
- **How to read & relate this output:** Notice the minimum `std` hits `0.0001` ($\sqrt{10^{-8}}$), showing why the variance floor is vital to avoid division-by-zero on low-variance channels. Notice also that `StratifiedShuffleSplit` splits *windows* randomly rather than *subjects* or *repetitions* (see Section 4 caveats).

### Cell 57 (Markdown) — Section Header: Write Normalised Splits to Disk
- **What this cell does:** Displays `## Write Normalised Splits to Disk`.
- **Observed Output:** None (Markdown cell).
- **How to read & relate this output:** Precedes Cell 58, which materializes standardized memmaps for fast GPU data loading.

### Cell 58 (Code, `exec=31`) — Materialize `X_tr_n.npy`, `X_vl_n.npy`, `X_te_n.npy`
- **What this cell does:** Defines `write_normed_split` and writes standardized `float32` memmaps `(X - norm_mean) / norm_std` to `splits/X_tr_n.npy`, `splits/X_vl_n.npy`, and `splits/X_te_n.npy` in `2,000`-window chunks, along with sequential index arrays `tr_seq`, `vl_seq`, `te_seq`.
- **Observed Output:**
  - `Written: X_tr_n.npy (70,091 windows)`
  - `Written: X_vl_n.npy (8,761 windows)`
  - `Written: X_te_n.npy (8,762 windows)`
  - `train=70,091  val=8,761  test=8,762`
  - `All normalised splits ready.`
- **How to read & relate this output:** Pre-materializing normalized splits eliminates repeated division overhead across 250 SSL epochs and multiple downstream runs.

### Cell 59 (Markdown) — Section Header: DataLoader Factory & Global Accumulators
- **What this cell does:** Displays `## DataLoader Factory & Global Accumulators`.
- **Observed Output:** None (Markdown cell).
- **How to read & relate this output:** Precedes Cell 60.

### Cell 60 (Code, `exec=32`) — `mk_paired` Factory & Result Containers
- **What this cell does:** Defines `mk_paired` (wrapping `PairedViewMemmapDS` with `batch_size=256, drop_last=True, pin_memory=True`) and initializes shared dictionaries/lists (`ssl_models`, `ssl_hist`, `ssl_times`, `all_results`, `le_results`, `ft_le_results`, `ft_cache`, `silhouette_scores`) plus label file paths `_yp_tr`, `_yp_vl`, `_yp_te`.
- **Observed Output:**
  - `DataLoader factory ready.`
  - `SSL train        : 70,091 windows`
  - `SSL val          : 8,761 windows`
  - `Downstream test  : 8,762 windows`
- **How to read & relate this output:** Initializes all tracking structures populated by Cell 64 (`ssl_*`) and Cell 72 (`all_results`, `le_results`, `ft_le_results`, `ft_cache`, `silhouette_scores`).

### Cell 61 (Markdown) — Section Header: SimCLR
- **What this cell does:** Displays `## SimCLR`.
- **Observed Output:** None (Markdown cell).
- **How to read & relate this output:** Precedes Cell 62.

### Cell 62 (Code, `exec=33`) — Conditional `SimCLR` v1 Pre-training Block (Skipped)
- **What this cell does:** Checks `if RUN_SIMCLR:`; since `RUN_SIMCLR = False` in Cell 3, skips training.
- **Observed Output:**
  - `[SimCLR] Skipped (RUN_SIMCLR = False)`
- **How to read & relate this output:** Confirms SimCLRv1 did not run in this notebook.

### Cell 63 (Markdown) — Section Header: SimCLRv2
- **What this cell does:** Displays `## SimCLRv2`.
- **Observed Output:** None (Markdown cell).
- **How to read & relate this output:** Precedes the active SSL pre-training execution in Cell 64.

### Cell 64 (Code, `exec=34`) — Active `SimCLRv2` 250-Epoch SSL Pre-training
- **What this cell does:**
  - Executes because `RUN_SIMCLRV2 = True`.
  - Instantiates `SimCLRv2(n_ch=48, feat_dim=128, proj_dim=128, temp=0.07)`.
  - Builds symmetric strong-view dataloaders (`PairedViewMemmapDS(..., aug1=Aug.strong, aug2=Aug.strong)`, `batch_size=256`, `drop_last=True` -> `273` train batches/epoch and `34` val batches/epoch, with `SSL_ACCUM=4` giving effective batch `1024`).
  - Runs `SSLTrainer(m, 'simclrv2').fit(tr_dl, vl_dl)` for `250` epochs, reloads best `val_loss` checkpoint, stores model/history/wall-time into `ssl_models['SimCLRv2']`, `ssl_hist['SimCLRv2']`, `ssl_times['SimCLRv2']`, and exports frozen encoder weights.
- **Observed Output:**
  - `Encoder params   : 564,608`
  - `Augmentation     : strong / strong  (symmetric — same as SimCLRv1)`
  - `Effective batch  : 1024  (256 × 4 accum steps)`
  - Checkpoint milestones every 10 epochs:
    - `Ep  10`: `train_loss=0.4834  train_acc=0.8585  lr=3.00e-04  val_loss=0.4621  val_acc=0.8679`
    - `Ep  20`: `train_loss=0.3384  train_acc=0.9041  lr=2.99e-04  val_loss=0.3410  val_acc=0.9030`
    - `Ep  50`: `train_loss=0.2502  train_acc=0.9302  lr=2.80e-04  val_loss=0.2538  val_acc=0.9295`
    - `Ep 100`: `train_loss=0.1828  train_acc=0.9483  lr=2.08e-04  val_loss=0.1859  val_acc=0.9496`
    - `Ep 150`: `train_loss=0.1467  train_acc=0.9597  lr=1.12e-04  val_loss=0.1572  val_acc=0.9565`
    - `Ep 200`: `train_loss=0.1313  train_acc=0.9642  lr=3.19e-05  val_loss=0.1359  val_acc=0.9619`
    - `Ep 240`: `train_loss=0.1258  train_acc=0.9654  lr=2.28e-06  val_loss=0.1243  val_acc=0.9681`
    - `Ep 250`: `train_loss=0.1214  train_acc=0.9678  lr=1.00e-06  val_loss=0.1270  val_acc=0.9662`
  - `Done in 13962.6s  |  best=0.1231`
  - `Frozen encoder saved -> /kaggle/working/ckpts_ssl/simclrv2_encoder_frozen.pt`
- **How to read & relate this output:** NT-Xent loss falls monotonically with virtually no train/val gap, showing the `ResNet1D` + 3-layer projector generalizes cleanly on instance discrimination (`~96.8%` contrastive top-1 accuracy out of `511` distractors per view). Total SSL pre-training took `13,962.6 s` (`232.7 min` ≈ `3 h 53 m`).

### Cell 65 (Markdown) — Section Header: BYOL
- **What this cell does:** Displays `## BYOL`.
- **Observed Output:** None (Markdown cell).
- **How to read & relate this output:** Precedes Cell 66.

### Cell 66 (Code, `exec=35`) — Conditional `BYOL` Pre-training Block (Skipped)
- **What this cell does:** Checks `if RUN_BYOL:`; skips because `RUN_BYOL = False`.
- **Observed Output:**
  - `[BYOL] Skipped (RUN_BYOL = False)`
- **How to read & relate this output:** Confirms BYOL did not run in this notebook.

### Cell 67 (Markdown) — Section Header: TNC
- **What this cell does:** Displays `## TNC`.
- **Observed Output:** None (Markdown cell).
- **How to read & relate this output:** Precedes Cell 68.

### Cell 68 (Code, `exec=36`) — Conditional `TNC` Pre-training Block (Skipped)
- **What this cell does:** Checks `if RUN_TNC:`; skips because `RUN_TNC = False`.
- **Observed Output:**
  - `[TNC] Skipped (RUN_TNC = False)`
- **How to read & relate this output:** Confirms TNC did not run in this notebook (see [`TNC(90_10).ipynb`](./TNC(90_10).ipynb) for the TNC run).

### Cell 69 (Markdown) — Section Header: Plot SSL Pre-training Loss Curves
- **What this cell does:** Displays `## Plot SSL Pre-training Loss Curves`.
- **Observed Output:** None (Markdown cell).
- **How to read & relate this output:** Precedes Cell 70.

### Cell 70 (Code, `exec=37`) — Render & Save Pre-training Loss Curve
- **What this cell does:** Calls `plot_loss_curves(ssl_hist)` to plot SimCLRv2's 250-epoch train vs. val NT-Xent loss curves.
- **Observed Output:**
  - `Saved -> /kaggle/working/plots_ssl/ssl_loss_curves.png`
- **How to read & relate this output:** Saves the curve file later rendered inline in Cell 78.

### Cell 71 (Markdown) — Section Header: Downstream Evaluation
- **What this cell does:** Lists the 6 downstream evaluation stages `(A)`–`(F)` executed in Cell 72.
- **Observed Output:** None (Markdown cell).
- **How to read & relate this output:** Serves as the roadmap for Cell 72.

### Cell 72 (Code, `exec=38`) — Complete Downstream Evaluation Suite (`(A)` through `(F)`)
- **What this cell does:**
  - Iterates over `ssl_models` (`['SimCLRv2']`), clones the model, detects `fd = enc.encode(zeros).shape[-1]` (`256` because `ft_proj_selector=1`), computes encoder GFLOPs, and runs:
    - **(A) Linear Probe:** LogisticRegression `C` sweep + `train+val` refit.
    - **(B) Shallow Heads:** MLP, LinearSVC, Decision Tree, Random Forest on standardized frozen features.
    - **(C) Cosine $k$-NN:** $k \in \{1, 5, 20\}$ on $L_2$-normalized frozen features.
    - **(D1) Label Efficiency (Linear Probe):** SAGA LogisticRegression at `1%, 5%, 10%, 25%, 50%`.
    - **(D2) Label Efficiency (Fine-Tune):** End-to-end `fine_tune` at `1%, 5%, 10%, 25%, 50%`.
    - **(E) Embedding Analysis:** PCA, t-SNE, UMAP, and Silhouette score on `3,000` sampled test embeddings.
    - **(F) Full Fine-Tune:** Unfrozen `fine_tune` on full training set, plus Confusion Matrix (`cm_simclrv2_90_10.png`), ROC (`roc_simclrv2_90_10.png`), and 17-class `classification_report`.
- **Observed Output:**
  - `GFLOPs (single encoder forward): 0.114`
  - **[A] Linear Probe:**
    - `C=0.001`: `val_acc=0.6068` | `C=0.01`: `0.7055` | `C=0.1`: `0.7274` | `C=1`: `0.7302` | `C=10`: `0.7311` (Best `C=10.0`)
    - Test: `Acc=0.7267  F1=0.7260  AUC=0.9721  best_C=10.0  t=105.7s`
  - **[B] Shallow Heads:**
    - `MLP`: `Acc=0.9024  F1=0.9025  AUC=0.9971  t=65.1s`
    - `SVM`: `Acc=0.7039  F1=0.7023  AUC=nan  t=142.5s`
    - `DTree`: `Acc=0.7157  F1=0.7171  AUC=0.8847  t=26.0s`
    - `RF`: `Acc=0.9016  F1=0.9015  AUC=0.9958  t=40.8s`
  - **[C] Cosine k-NN:** `k=1`: `0.9070` (`12.4s`) | `k=5`: `0.8828` (`9.5s`) | `k=20`: `0.8400` (`9.5s`)
  - **[D1] Label-Efficiency (Linear Probe):** `1%` (`n=700`): `0.4554` | `5%` (`n=3,504`): `0.6020` | `10%` (`n=7,009`): `0.6576` *(SAGA `ConvergenceWarning`)* | `25%` (`n=17,522`): `0.6995` *(SAGA `ConvergenceWarning`)* | `50%` (`n=35,045`): `0.7149` *(SAGA `ConvergenceWarning`)*
  - **[D2] Label-Efficiency (Fine-Tune):**
    - `1%` (`n=700`): early stop Ep `58` -> `Acc=0.4959  F1=0.4978  AUC=0.8963  t=67.0s`
    - `5%` (`n=3,504`): early stop Ep `45` -> `Acc=0.7480  F1=0.7480  AUC=0.9790  t=73.0s`
    - `10%` (`n=7,009`): early stop Ep `76` -> `Acc=0.8467  F1=0.8465  AUC=0.9915  t=167.0s`
    - `25%` (`n=17,522`): early stop Ep `79` -> `Acc=0.9174  F1=0.9173  AUC=0.9974  t=308.7s`
    - `50%` (`n=35,045`): ran all `100` epochs (`Ep 100 val_acc=0.9606`) -> `Acc=0.9556  F1=0.9556  AUC=0.9993  t=673.6s`
  - **[E] Embeddings:** `PCA/t-SNE/UMAP saved`, `Silhouette score [SimCLRv2] = -0.0205`
  - **[F] Full Fine-Tune:** Ran all `100` epochs (`Ep 10 val_acc=0.9208`, `Ep 50=0.9708`, `Ep 90=0.9820`, `Ep 100=0.9815, pat=13/15`). Test: `Acc=0.9821  F1=0.9821  AUC=0.9999  t=1239.5s`. Per-class F1 spans `0.97` (`G16, G17, G19, G25, G28`) to `1.00` (`G15`), with `macro avg = 0.98` and `weighted avg = 0.98` across `8,762` test windows.
- **How to read & relate this output:**
  - The large jump from Linear Probe (`72.67%`) to Shallow MLP (`90.24%`), RF (`90.16%`), and `k=1` k-NN (`90.70%`) reveals that frozen `SimCLRv2` embeddings encode rich **non-linear, locally clustered** gesture structure across subjects, even though linear hyperplanes and global Euclidean Silhouette (`-0.0205`) struggle when one gesture forms multiple subject-specific sub-clusters.
  - With just **`25%` labels (`17,522` windows)**, fine-tuned `SimCLRv2` already reaches **`91.74%`**, surpassing all frozen probes, and full fine-tuning reaches **`98.21%`**.

### Cell 73 (Markdown) — Section Header: Label-Efficiency Plot
- **What this cell does:** Displays `## Label-Efficiency Plot`.
- **Observed Output:** None (Markdown cell).
- **How to read & relate this output:** Precedes Cell 74.

### Cell 74 (Code, `exec=39`) — Render Label-Efficiency Curves
- **What this cell does:** Calls `plot_label_efficiency(le_results, ft_le_results)` comparing frozen linear-probe vs. unfrozen fine-tune label efficiency from `1%` to `50%`.
- **Observed Output:**
  - `Label-efficiency saved -> /kaggle/working/plots_ssl/label_efficiency.png`
- **How to read & relate this output:** Saves the comparative curve displayed later in Cell 78.

### Cell 75 (Markdown) — Section Header: Final Summary & Full Report
- **What this cell does:** Displays `## Final Summary & Full Report`.
- **Observed Output:** None (Markdown cell).
- **How to read & relate this output:** Introduces the consolidated reporting helper `main()` defined in Cell 76 and invoked in Cell 77.

### Cell 76 (Code, `exec=40`) — Define Consolidated Reporter `main()`
- **What this cell does:** Defines `main()` comprising 16 numbered sections (`SECTION 0` through `SECTION 15`): loads results from memory (or fallback CSV/JSON if executed in a fresh kernel), prints formatted tables for GFLOPs, SSL wall time, Linear Probe, Shallow Heads, k-NN, Full Fine-Tune, LP-vs-FT gains, Label Efficiency, and Silhouette scores, regenerates Plots 1–4, checks CM/ROC existence, prints the complete 9-row table, verifies expected output file paths, and prints the executive summary.
- **Observed Output:** None (function definition only).
- **How to read & relate this output:** Executed immediately in Cell 77. Notice two subtle coding quirks inside `main()` visible in its output: Section 14 checks for `cm_simclrv2_main.png` / `roc_simclrv2_main.png` (whereas Cell 72 saved `*_90_10.png`), and `ssl_results.csv` / `label_efficiency.csv` / `full_report.json` are read as fallbacks without ever having been written to disk.

### Cell 77 (Code, `exec=41`) — Execute `main()` Consolidated Report
- **What this cell does:** Invokes `main()` to print all numerical summary tables, regenerate Plots 1–4, verify file paths, and output the final benchmark summary.
- **Observed Output:**
  - **Results Loaded:** `9` evaluation rows for `['SimCLRv2']`.
  - **Section 2 (GFLOPs):** `SimCLRv2 = 0.1138` (`0.113776` in Section 13).
  - **Section 3 (Wall Time):** `SimCLRv2 = 13962.6 s` (`232.7 min`).
  - **Sections 4–8:** Linear Probe `0.726661` vs. Fine-Tune `0.982082` (`Acc Gain = +0.2554`, `F1 Gain = +0.2561`), Best Shallow Head `shallow_MLP = 0.9024`, Best k-NN `knn_k1 = 0.9070`.
  - **Section 9 (Label Efficiency LP):** `1%: 0.4554`, `5%: 0.6020`, `10%: 0.6576`, `25%: 0.6995`, `50%: 0.7149`.
  - **Section 10 (Silhouette):** `-0.0205 (negative — overlapping clusters)`.
  - **Section 12 (Regenerated Plots):** Re-saves `ssl_loss_curves.png`, `ssl_comparison.png`, `label_efficiency.png`, `pca_simclrv2.png`, `tsne_simclrv2.png`, `umap_simclrv2.png`, and verifies `cm_simclrv2_90_10.png` & `roc_simclrv2_90_10.png` `[EXISTS]`.
  - **Section 14 (Checklist):** Marks `aug_recipe.json`, `ssl_loss_curves.png`, `ssl_comparison.png`, `label_efficiency.png`, `pca_simclrv2.png`, `tsne_simclrv2.png`, `umap_simclrv2.png`, and `simclrv2_encoder_frozen.pt` as `[✓ EXISTS]`, and flags `ssl_results.csv`, `label_efficiency.csv`, `full_report.json`, `cm_simclrv2_main.png`, `roc_simclrv2_main.png` as `[✗ MISSING]`.
  - **Section 15 (Final Summary):** Prints `Backbone: 1D ResNet (564,608 params)`, `Feature dim: 128`, `SSL epochs: 250`, `Classes: 17 (G13–G29)`, `Train/Val/Test: 70,091 / 8,761 / 8,762`, Best FT `Acc=0.9821 / F1=0.9821 / AUC=0.9999`, Best LP `Acc=0.7267 / F1=0.7260 / AUC=0.9721`, and `[✓] SimCLRv2`.
- **How to read & relate this output:** Provides the single consolidated numerical audit of the entire notebook. Note that Section 15 prints `Feature dim : 128` from `Config.FEAT_DIM`, whereas downstream heads actually operated on `256`-D features because `SimCLRv2.ft_proj_selector == 1` (confirmed by exact `GFLOPs = 0.113776`).

### Cell 78 (Code, `exec=42`) — Display All 8 Generated Plots Inline
- **What this cell does:** Globs all `*.png` files in `/kaggle/working/plots_ssl` sorted alphabetically and displays each inside the notebook output via `IPython.display.Image`.
- **Observed Output:** Found and rendered **8 PNG images**:
  1. **`CM SIMCLRV2 90 10` (`cm_simclrv2_90_10.png`):** 17×17 count and row-normalized confusion matrices after fine-tuning. Strong diagonal (`0.96`–`1.00` per-class normalized recall). `G15` reaches `414/415` (`1.00`), `G18` reaches `488/490` (`1.00`), `G13` reaches `465/470` (`0.99`). Highest off-diagonal confusion is `G17 -> G16` (`15` windows, `0.03`), followed by `G20 -> G19` (`8`, `0.02`), `G14 -> G13` (`7`, `0.02`), `G25 -> G24` (`7`, `0.01`), `G29 -> G28` (`7`, `0.01`), and `G16 -> G17` (`6`, `0.01`).
  2. **`LABEL EFFICIENCY` (`label_efficiency.png`):** Plots `1%`–`50%` labeled training data vs. test accuracy. Both curves rise sharply from `1%` to `10%` and flatten toward `50%`, with Fine-Tune (`dashed`, `49.59% -> 74.80% -> 84.67% -> 91.74% -> 95.56%`) outperforming frozen Linear Probe (`solid`, `45.54% -> 60.20% -> 65.76% -> 69.95% -> 71.49%`) by `+4.05` pp at `1%` up to `+24.07` pp at `50%`.
  3. **`PCA SIMCLRV2` (`pca_simclrv2.png`):** 2D linear projection capturing only **`var=14.7%`** of total variance across `3,000` test embeddings, showing a broadly isotropic, overlapping cloud across all 17 classes.
  4. **`ROC SIMCLRV2 90 10` (`roc_simclrv2_90_10.png`):** 17 One-vs-Rest ROC curves tightly hugging the top-left corner `(0, 1)`, with every gesture class displaying rounded `AUC=1.00` (weighted `0.9999`).
  5. **`SSL COMPARISON` (`ssl_comparison.png`):** Three-panel grouped bar chart comparing `linear_probe` vs. `fine_tune` on `ACCURACY` (`0.7267` vs. `0.9821`), `F1_W` (`0.7260` vs. `0.9821`), and `ROC_AUC` (`0.9721` vs. `0.9999`).
  6. **`SSL LOSS CURVES` (`ssl_loss_curves.png`):** 250-epoch NT-Xent loss curve dropping steeply from `~1.93` (train) / `~1.46` (val) at Epoch 0 to `~0.34` by Epoch 20, then decaying smoothly to `0.1214` (train) / `0.1270` (val) with tight train/val overlap throughout.
  7. **`TSNE SIMCLRV2` (`tsne_simclrv2.png`):** Reveals dozens of small, locally coherent colored pockets of same-gesture windows scattered across the 2D plane.
  8. **`UMAP SIMCLRV2` (`umap_simclrv2.png`):** Similarly reveals fragmented local gesture clusters/strands (consistent with 22 distinct subjects splitting each gesture into multiple local neighborhoods).
- **How to read & relate this output:** Together, the 8 plots visually confirm the numerical story: SimCLRv2 learns strong local manifold structure (high `k=1` k-NN `90.70%`, visible local t-SNE/UMAP pockets) inside a spread-out `256`-D space (`14.7%` PCA variance, `-0.0205` global Silhouette), which adapts rapidly when fine-tuned (`98.21%` test accuracy, clean diagonal confusion matrix).

---

## 4. Important Notes, Caveats & Gotchas

1. **Window-Level Split & Overlap Leakage Risk:**
   - Windows are `400` samples (`200 ms`) with `200`-sample stride (`100 ms`), creating **50% temporal overlap** between adjacent windows.
   - Cell 56 splits the `87,614` windows randomly (`StratifiedShuffleSplit` stratified only on gesture class `y`), ignoring `X_meta.npy` (`subject_id` and `sample_offset`). Consequently, overlapping windows from the same subject and same gesture repetition can appear in both `train` and `val`/`test`. Thus, reported accuracies (especially `k=1` k-NN = `90.70%` and Fine-Tune = `98.21%`) reflect **within-cohort random-window generalization**, not strict unseen-subject (LOSO) or unseen-repetition generalization.
2. **SimCLRv2 `ft_proj_selector=1` Uses `256`-D Downstream Features:**
   - Because `SimCLRv2.__init__` defaults to `ft_proj_selector=1`, `SimCLRv2.encode(x)` passes `ResNet1D` (`128`-D) through `proj_layers[0]` (`Linear(128, 256) -> BN(256) -> ReLU`) and returns **`256`-D** embeddings.
   - Cell 72 handles this dynamically (`fd = enc.encode(...).shape[-1]` -> `256`), and `estimate_gflops` accurately counts `0.113776` GFLOPs (vs. `0.113710` for `ResNet1D` alone). However, Section 15 in `main()` prints `Feature dim : 128` from `Config.FEAT_DIM`, which describes the backbone output `h` rather than the `256`-D probed space.
3. **Self-Distillation (`distill_fine_tune`) Is Defined but Not Run:**
   - Cell 18 implements SimCLRv2's signature semi-supervised KL-divergence self-distillation (`distill_loss` and `distill_fine_tune`), but Cell 72 invokes the unified `fine_tune` function across all models for fair cross-method benchmarking.
4. **Hardcoded Kaggle Paths:**
   - Cell 5 searches `/kaggle/input` and hardcodes outputs to `/kaggle/working/...`. Running outside Kaggle requires editing `Config.KAGGLE_INPUT` and `Config.KAGGLE_WORKING`.
5. **Section 14 `[✗ MISSING]` Checklist Quirks in `main()`:**
   - `ssl_results.csv`, `label_efficiency.csv`, and `full_report.json` show `[✗ MISSING]` because the notebook keeps results in RAM (`all_results`, `le_results`) and never executes `to_csv` / `json.dump` for them.
   - `cm_simclrv2_main.png` and `roc_simclrv2_main.png` show `[✗ MISSING]` due to a naming mismatch in Section 14 (`_main.png`), whereas the actual plots were successfully saved as `cm_simclrv2_90_10.png` and `roc_simclrv2_90_10.png` (and displayed in Cell 78).
6. **Convergence Warnings & Missing ROC-AUC on Certain Evaluators:**
   - In `[D1]` (`label_efficiency`), `LogisticRegression(solver='saga', max_iter=1000)` emits `ConvergenceWarning` at `10%`, `25%`, and `50%` data fractions; increasing `max_iter` or using `lbfgs` (as in Cell 33) avoids incomplete optimization.
   - `shallow_SVM` (`LinearSVC`) reports `roc_auc = NaN` because `LinearSVC` lacks `predict_proba()`.
7. **Negative Silhouette (`-0.0205`) vs. High k-NN (`90.70%`) & Non-Linear Probes (`90.24%`):**
   - Because 22 subjects have distinct EMG/ACC amplitudes and electrode offsets, each gesture class fractures into multiple subject-local sub-clusters in embedding space (seen in t-SNE/UMAP). Nearest neighbors (`k=1` cosine) find same-subject/same-gesture matches (`90.70%`), whereas global Euclidean centroids overlap across gestures (`Silhouette = -0.0205`) and linear boundaries drop to `72.67%`.
8. **Compute & Runtime Requirements:**
   - Pre-training 250 epochs with gradient accumulation (`256 × 4`) took `13,962.6 s` (`232.7 min`) on a Tesla T4 GPU; total notebook execution was `18,966.8 s` (~`5.27 hours`) and requires ~`10+ GB` free disk space in `/kaggle/working` for raw + normalized memmaps (`X_raw.npy` + `X_tr_n.npy`/`X_vl_n.npy`/`X_te_n.npy`).

---

## 5. Summary of Results & Related Files

### Final Quantitative Results (`SimCLRv2` + `ResNet1D`, 90:10 Split, `N_test = 8,762`)

| Evaluation Strategy | Representation State | Accuracy | Weighted Precision | Weighted Recall | Weighted F1 | Weighted OvR ROC-AUC | Train/Eval Time (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Linear Probe (`LogisticRegression`, best `C=10.0`)** | Frozen (`256`-D) | `0.7267` | `0.7262` | `0.7267` | `0.7260` | `0.9721` | `105.7` |
| **Shallow MLP (`256, 128`)** | Frozen (`256`-D) | `0.9024` | `0.9034` | `0.9024` | `0.9025` | `0.9971` | `65.1` |
| **Shallow SVM (`LinearSVC`, `C=1.0`)** | Frozen (`256`-D) | `0.7039` | `0.7044` | `0.7039` | `0.7023` | `NaN` | `142.5` |
| **Shallow Decision Tree (`max_depth=20`)** | Frozen (`256`-D) | `0.7157` | `0.7231` | `0.7157` | `0.7171` | `0.8847` | `26.0` |
| **Shallow Random Forest (`100` trees)** | Frozen (`256`-D) | `0.9016` | `0.9022` | `0.9016` | `0.9015` | `0.9958` | `40.8` |
| **Cosine $k$-NN ($k=1$)** | Frozen (`256`-D, $L_2$) | `0.9070` | `—` | `—` | `—` | `—` | `12.4` |
| **Cosine $k$-NN ($k=5$)** | Frozen (`256`-D, $L_2$) | `0.8828` | `—` | `—` | `—` | `—` | `9.5` |
| **Cosine $k$-NN ($k=20$)** | Frozen (`256`-D, $L_2$) | `0.8400` | `—` | `—` | `—` | `—` | `9.5` |
| **Full Fine-Tune (`ResNet1D + proj_layers[0] + Linear`)** | Unfrozen (`lr=1e-4 / 1e-3`) | **`0.9821`** | **`0.9822`** | **`0.9821`** | **`0.9821`** | **`0.9999`** | `1239.5` |

#### Label-Efficiency Accuracy Summary (`%` of `70,091` Training Windows)

| Labeled Fraction (`n_labeled`) | `1%` (`700`) | `5%` (`3,504`) | `10%` (`7,009`) | `25%` (`17,522`) | `50%` (`35,045`) |
|---|---:|---:|---:|---:|---:|
| **Linear Probe (Frozen)** | `0.4554` | `0.6020` | `0.6576` | `0.6995` | `0.7149` |
| **Fine-Tune (Unfrozen)** | `0.4959` | `0.7480` | `0.8467` | `0.9174` | `0.9556` |

- **Pre-training Summary:** `250` epochs in `13,962.6 s` (`232.7 min`), best `val_loss = 0.1231`, `GFLOPs = 0.113776` (`0.1138`), `Silhouette = -0.0205`.

### Related Files & Sibling Notebooks
- **This Notebook:** [`SimCLRv2(90_10).ipynb`](./SimCLRv2(90_10).ipynb)
- **SSL Task 4 Cross-Architecture Benchmark Report:** [`Project_Code/SSL_Task4/report.md`](../report.md)
- **Task 2 Supervised Baselines README:** [`Project_Code/Task_2/README.md`](../../Task_2/README.md)
- **Repository Root README (placeholder):** [`README.md`](../../../README.md)
- **Sibling `ResNet1D` SSL Notebooks (`Project_Code/SSL_Task4/SSL_With_ResNet1D/`):**
  - [`SimCLRv1(90_10).ipynb`](./SimCLRv1(90_10).ipynb)
  - [`BYOL(90_10).ipynb`](./BYOL(90_10).ipynb)
  - [`TNC(90_10).ipynb`](./TNC(90_10).ipynb) ([Study Notes: `TNC(90_10).md`](./TNC(90_10).md))
- **Sibling Backbone Directories:**
  - [`SSL_With_CustomCNN/`](../SSL_With_CustomCNN/) (`SimCLRv2_CustomCNN_(90_10).ipynb`, `TNC_CustomCNN_(90_10).ipynb`, etc.)
  - [`SSL_With_DNN/`](../SSL_With_DNN/) (`SimCLRv2_DNN_(90_10).ipynb`, `TNC_DNN_(90_10).ipynb`, etc.)
  - [`SSL_with_patchTST/`](../SSL_with_patchTST/) (`ssl-patchtst-90-10-pt1.ipynb`, `ssl-patchtst-90-10-pt2.ipynb`)
