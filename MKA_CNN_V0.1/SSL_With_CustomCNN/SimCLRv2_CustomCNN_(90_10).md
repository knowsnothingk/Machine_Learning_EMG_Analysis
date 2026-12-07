# Study Notes: `SimCLRv2_CustomCNN_(90_10).ipynb`

| Property | Value |
| :--- | :--- |
| **Notebook** | [`SimCLRv2_CustomCNN_(90_10).ipynb`](./SimCLRv2_CustomCNN_(90_10).ipynb) |
| **Folder** | `Project_Code/SSL_Task4/SSL_With_CustomCNN/` |
| **Dataset / Task** | NinaPro DB7 (22 subjects), Exercise B gestures `G13`–`G29` (`17` classes), `48` channels (`12` sEMG + `36` ACC), `200 ms` windows (`400` samples @ `2000 Hz`, `50%` overlap, `87,614` total windows) |
| **Model / Backbone & SSL Method** | **Custom 1D CNN** (`CustomCNNEncoder`, aliased `ResNet1D`, `513,392` encoder params; `FEAT_DIM = 128`, downstream `SimCLRv2.encode` output dim = `256` via `ft_proj_selector=1`, `0.1487` GFLOPs) pre-trained with **SimCLRv2** (3-layer MLP projection head + NT-Xent contrastive loss, `T = 0.07`, `250` epochs) |
| **Evaluation Split / Protocol** | Stratified random window-level `90:10` split (`78,852` train+val / `8,762` test; train+val further split into `70,091` train / `8,761` val); evaluated with Linear Probe, Shallow Heads (MLP, LinearSVC, Decision Tree, Random Forest), cosine k-NN (`k = 1, 5, 20`), Label-Efficiency curves (`1%`–`50%` frozen Linear Probe and unfrozen Fine-Tune), PCA/t-SNE/UMAP + Silhouette score, and Full Fine-Tuning (`100` epochs) |
| **Total Cells** | `81` (`Cell 0` to `Cell 80`: `37` Markdown cells, `44` Code cells) |
| **Execution Environment** | Kaggle Notebook (`nvidiaTeslaT4` GPU, CUDA enabled, Python `3.12.12`, Papermill run duration `19,106.23 s` ≈ `5 h 18 m` from `2026-04-09 18:30:55 UTC` to `23:49:21 UTC`) |

---

## 1. Purpose of the Notebook

This notebook implements and benchmarks **SimCLRv2** self-supervised pre-training using a lightweight **Custom 1D Convolutional Neural Network with Squeeze-and-Excitation channel attention** (`CustomCNNEncoder`) on multimodal surface electromyography (sEMG) and accelerometer (ACC) gesture windows from **NinaPro DB7 (Exercise B, gestures `G13`–`G29`)** under a **`90:10` train+val / test split**.

Within [`Project_Code/SSL_Task4/`](../report.md), the project systematically compares **four SSL frameworks** (`SimCLRv1`, `SimCLRv2`, `BYOL`, `TNC`) across **three backbone families** (`ResNet1D`, `DNN`, and `Custom CNN`) plus `PatchTST`. This notebook belongs to [`SSL_With_CustomCNN/`](./) and shares a unified multi-model template in which only `RUN_SIMCLRV2 = True` is enabled so that SimCLRv2 can run cleanly within a single Kaggle GPU session (`~3.78 h` for `250` epochs of SSL pre-training plus `~1.4 h` for all downstream probes, label-efficiency sweeps, and full fine-tuning).

**Main takeaway:**
- SimCLRv2 pre-training converges smoothly over `250` epochs (`best val_loss = 0.0866`, `Ep 250 val_acc = 0.9813` contrastive top-1 accuracy).
- On **frozen** SimCLRv2 features (`256`-D via `ft_proj_selector=1`), linear separability is moderate (**`0.6875`** Linear Probe accuracy; `0.6667` LinearSVC), whereas local/non-linear evaluators reach **`0.9114`** (`1`-NN), **`0.8859`** (Random Forest), and **`0.8823`** (shallow MLP).
- With **end-to-end fine-tuning** (`100` epochs), accuracy jumps by **`+29.61` percentage points** to **`0.9836`** (`F1_w = 0.9836`, `ROC-AUC = 0.9999`), outperforming SimCLRv1 Custom CNN fine-tuning (`0.9812` in [`report.md`](../report.md)) while keeping inference compact at **`0.1487` GFLOPs** per window.

---

## 2. Required Resources & Prerequisites (To Understand Every Cell & Output)

### Python Libraries & Frameworks
- **PyTorch (`torch`, `torch.nn`, `torch.nn.functional`, `Dataset`, `DataLoader`, `Adam`, `LambdaLR`, `CosineAnnealingLR`, `torch.fft`)**: Defines the 1D CNN backbone, projection heads, NT-Xent contrastive objective, FFT-based frequency masking augmentations, gradient-accumulated pre-training loop, and downstream fine-tuning.
- **NumPy (`numpy`) & Pandas (`pandas`)**: Power memory-mapped `.npy` arrays (`np.load(..., mmap_mode='r')`, `np.lib.format.open_memmap`), online channel-wise mean/standard deviation accumulation, index slicing, and structured result tables.
- **SciPy (`scipy.io.loadmat`, `scipy.signal.resample_poly`)**: Reads NinaPro MATLAB `.mat` files and performs rational polyphase resampling to upsample accelerometer signals from `148 Hz` to `2000 Hz`.
- **scikit-learn (`StratifiedShuffleSplit`, `StandardScaler`, `LogisticRegression`, `LinearSVC`, `DecisionTreeClassifier`, `RandomForestClassifier`, `MLPClassifier`, `KNeighborsClassifier`, `PCA`, `TSNE`, `label_binarize`, metrics)**: Handles stratified splitting, feature scaling, all frozen-feature probes, 2D dimensionality reduction, Silhouette clustering scores, confusion matrices, classification reports, and OvR ROC-AUC calculations.
- **UMAP (`umap.UMAP`)**: Optional non-linear manifold projection installed and active (`HAS_UMAP = True`) for 2D embedding plots.
- **Matplotlib (`matplotlib`, `Agg` backend) & Seaborn (`seaborn`)**: Render and export high-DPI (`150 dpi`) PNG diagnostics (loss curves, comparison bars, label-efficiency curves, confusion matrices, ROC curves, and PCA/t-SNE/UMAP scatter plots).
- **`tqdm.auto`**: Provides subject-loading and chunked-normalization progress bars.

### Dataset & Domain Concepts
- **NinaPro DB7 (Exercise B: `G13`–`G29`)**: A multimodal prosthetic hand-gesture benchmark covering **22 subjects** (`Subject_1` through `Subject_22`). Exercise B captures `17` wrist/hand/finger gestures (`restimulus` integer labels `13` to `29`), zero-indexed to `0`–`16` (`Config.GESTURE_MIN = 13`).
- **48 Multimodal Channels (`12` sEMG + `36` ACC)**:
  - `12` surface electromyography (sEMG) channels sampled at `2000 Hz`.
  - `36` accelerometer (ACC) channels (tri-axial accelerometers across 12 wireless sensors) originally sampled at `148 Hz` and polyphase-resampled to match the `2000 Hz` EMG sample count before concatenation.
- **Sliding Windowing & Memory Mapping**:
  - Windows span `WIN_MS = 200 ms` (`400` samples) with `STEP_MS = 100 ms` (`200` samples, `50%` overlap), yielding **`87,614` windows** of shape `(87614, 48, 400)`.
  - Because `87,614 × 48 × 400 × 4 bytes ≈ 6.73 GB`, windows and normalized splits are written to disk as `float32` NumPy memory-mapped arrays (`X_raw.npy`, `X_tr_n.npy`, `X_vl_n.npy`, `X_te_n.npy`) so only active mini-batches page into RAM.
- **Data Augmentation Recipe (`Aug`)**:
  - **Weak view**: Gaussian jitter (`σ = 0.03`) + per-channel random amplitude scaling (`±8%`).
  - **Strong view**: Gaussian jitter (`σ = 0.05`) + channel scaling (`±15%`) + circular-truncated zero-padded time shift (`±10%` of `400` samples) + contiguous time masking (`10%` of window zeroed) + channel dropout (`p = 0.10` per channel) + FFT frequency band masking (`5%` of `rfft` bins zeroed).
- **SimCLRv2 Pretext Objective (Chen et al., NeurIPS 2020)**:
  - Takes a raw normalized window $x$ and creates **two independent `strong` augmented views** $(x_1, x_2)$ (symmetric augmentation, just like SimCLRv1).
  - Encodes both through `CustomCNNEncoder` ($h = f(x) \in \mathbb{R}^{128}$) and passes them through a **3-layer MLP projection head** ($g(h) = \text{Block}_2(\text{Block}_1(\text{Block}_0(h))) \in \mathbb{R}^{128}$ with intermediate hidden dim `256` and no final ReLU) to obtain $z_1, z_2$.
  - Minimizes **NT-Xent (Normalized Temperature-scaled Cross-Entropy)** loss with temperature $\tau = 0.07$ across the `2N = 512` normalized embeddings in each physical mini-batch (using `4`-step gradient accumulation for an effective batch size of `1024`).
  - **Middle-layer Projection Retention (`ft_proj_selector = 1`)**: Following SimCLRv2 §3, instead of discarding the entire projection head (`ft_proj_selector = 0`) after pre-training, `SimCLRv2.encode(x)` retains **Block 0** of the projection MLP (`Linear(128, 256) → BatchNorm1d(256) → ReLU`), producing a **`256`-dimensional** downstream feature vector. *(Note: `distill_loss` and `distill_fine_tune` from SimCLRv2 Stage 3 are also defined in Cell 20, though not invoked in this notebook's evaluation loop.)*
- **Downstream Evaluation Suite**:
  - **(A) Linear Probe**: `StandardScaler` (fit on train only) + multinomial `LogisticRegression` with validation C-sweep over `(1e-3, 1e-2, 0.1, 1.0, 10.0)`, retrained on `train + val` at best `C`.
  - **(B) Shallow Heads**: `MLPClassifier(256, 128)`, `LinearSVC`, `DecisionTreeClassifier(max_depth=20)`, and `RandomForestClassifier(100)` fit on frozen scaled features.
  - **(C) Cosine k-NN**: Non-parametric `KNeighborsClassifier(metric='cosine')` on L2-normalized frozen features for `k ∈ {1, 5, 20}`.
  - **(D1/D2) Label Efficiency**: Stratified subsampling of `1%`, `5%`, `10%`, `25%`, and `50%` of training labels (`700` to `35,045` windows) evaluated under both frozen Linear Probe (`saga` solver) and unfrozen Fine-Tuning.
  - **(E) Embedding Analysis**: PCA, t-SNE (`perplexity=40`), UMAP, and Euclidean `silhouette_score` on `3,000` sampled test embeddings.
  - **(F) Full Fine-Tuning**: Unfreezes the encoder (`LR = 1e-4`) and trains a new `Linear(256, 17)` head (`LR = 1e-3`) for up to `100` epochs with cosine annealing and `15`-epoch patience after a `20`-epoch warmup.

### Evaluation Metrics & Output Reading Concepts
- **Contrastive Top-1 Accuracy (`train_acc` / `val_acc` during SSL)**: Measures how often each view $z_i$ finds its true partner $z_{i+N}$ (out of `2N - 1 = 511` candidates in the physical batch) via maximum cosine similarity. Rising toward `0.98` indicates the encoder reliably matches augmented versions of the same `200 ms` window.
- **Accuracy & Weighted Precision / Recall / F1 (`f1_w`)**: Weighted averages account for slight gesture class count differences (`415` test windows for `G15` vs `647` for `G26`).
- **One-vs-Rest Weighted ROC-AUC**: Evaluates probability ranking quality across all 17 classes (`NaN` for `LinearSVC`, which lacks `predict_proba`).
- **Silhouette Score (`[-1, +1]`)**: Measures Euclidean cluster compactness vs nearest-cluster distance. A slightly negative score (`-0.0228`) in raw SSL embedding space indicates inter-subject spread or curved manifolds where same-gesture windows from 22 subjects do not collapse into single tight spherical clusters, even when local `1`-NN (`91.14%`) and non-linear classifiers (`88.59%`) remain highly accurate.
- **GFLOPs**: Estimated floating-point operations (`2 × MACs / 1e9`) for one single-window `(1, 48, 400)` forward pass through `model.encode(x)`.

### Helpful External Reference Links
- [SimCLRv2 Paper — *Big Self-Supervised Models are Strong Semi-Supervised Learners* (Chen et al., NeurIPS 2020)](https://arxiv.org/abs/2006.10029)
- [SimCLR v1 Paper — *A Simple Framework for Contrastive Learning of Visual Representations* (Chen et al., ICML 2020)](https://arxiv.org/abs/2002.05709)
- [BYOL Paper — *Bootstrap Your Own Latent* (Grill et al., NeurIPS 2020)](https://arxiv.org/abs/2006.07733)
- [TNC Paper — *Unsupervised Representation Learning for Time Series with Temporal Neighborhood Coding* (Tonekaboni et al., ICLR 2021)](https://arxiv.org/abs/2106.00750)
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
- **What this cell does**: Renders the top-level Markdown heading `## Imports` to introduce the dependency import block.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Marks the entry point of the notebook before executing Cell 1.

---

### Cell 1 (Code) — Library Imports, Optional UMAP Check & Plot Styling (`exec=1`)
- **What this cell does**:
  - Imports Python standard libraries (`os`, `gc`, `time`, `json`, `random`, `warnings`, `Path`, `deepcopy`, `gcd`), numerical/signal tools (`numpy`, `pandas`, `scipy.io`, `scipy.signal.resample_poly`), Matplotlib (explicitly setting `matplotlib.use('Agg')` before importing `pyplot` for headless Kaggle PNG saving), Seaborn, and `tqdm.auto`.
  - Imports PyTorch (`torch`, `nn`, `F`, `Dataset`, `DataLoader`, `Adam`, `CosineAnnealingLR`) and scikit-learn (`StratifiedShuffleSplit`, evaluation metrics, linear/shallow classifiers, `PCA`, `TSNE`, `label_binarize`).
  - Probes for `umap.UMAP`, setting `HAS_UMAP = True` if available.
  - Suppresses Python warnings, sets `TF_CPP_MIN_LOG_LEVEL=3` and `CUDA_MODULE_LOADING=LAZY`, and applies `seaborn-v0_8-darkgrid` style with palette `husl`.
- **Observed Output** (`imgs=0, widgets=0, errs=[]`):
  ```text
  2026-04-09 18:31:24.300676: E external/local_xla/xla/stream_executor/cuda/cuda_fft.cc:467] Unable to register cuFFT factory...
  WARNING: All log messages before absl::InitializeLog() is called are written to STDERR
  E0000 ... cuda_dnn.cc:8579 Unable to register cuDNN factory...
  E0000 ... cuda_blas.cc:1407 Unable to register cuBLAS factory...
  W0000 ... computation_placer.cc:177 computation placer already registered...
  UMAP available.
  Imports OK
  ```
- **How to read & relate this output**: The XLA/CUDA plugin registration messages come from Kaggle's preloaded C++ CUDA environment when importing `umap` (which touches TensorFlow/CUDA libs if present) and are harmless. `UMAP available.` confirms UMAP visualizations will run in Step 4 `[E]`, and `Imports OK` confirms all packages loaded cleanly.

---

### Cell 2 (Markdown) — Section Header: `## Model Selection`
- **What this cell does**: Renders `## Model Selection`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces the boolean toggle switches in Cell 3 that control which SSL method runs.

---

### Cell 3 (Code) — SSL Method Toggle Flags (`exec=2`)
- **What this cell does**:
  - Sets `RUN_SIMCLR = False`, `RUN_SIMCLRV2 = True`, `RUN_BYOL = False`, `RUN_TNC = False`.
  - Builds `selected` list and raises `ValueError` if no flag is `True`, then prints the active list.
- **Observed Output** (`imgs=0, widgets=0, errs=[]`):
  ```text
  Selected models: ['SimCLRv2']
  ```
- **How to read & relate this output**: Confirms this notebook is configured solely for **SimCLRv2** pre-training and evaluation; Cells 64 (`SimCLR`), 68 (`BYOL`), and 70 (`TNC`) will print skip messages while Cell 66 (`SimCLRv2`) executes.

---

### Cell 4 (Markdown) — Section Header: `## Configuration`
- **What this cell does**: Renders `## Configuration`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces `Config` and reproducibility setup in Cell 5.

---

### Cell 5 (Code) — Path Discovery, `Config` Hyperparameters & Random Seeding (`exec=3`)
- **What this cell does**:
  - Defines `_find_kaggle_input()` to recursively search `/kaggle/input` (up to depth `5`) for a directory containing `subject_*` folders, falling back to `/kaggle/input/datasets/rayaanraza1/ninapro-db7`.
  - Defines `Config` with:
    - Working subdirectories under `/kaggle/working`: `ckpts_ssl`, `cache_exB`, `splits`, `plots_ssl`, `results_ssl`.
    - Dataset params: `SUBJECTS = 1..22`, `EMG_FS = 2000`, `ACC_FS = 148`, `TARGET_FS = 2000`, `EMG_KEY = 'emg'`, `ACC_KEY = 'acc'`, `LBL_KEY = 'restimulus'`, `GESTURE_MIN = 13`, `GESTURE_MAX = 29` (`N_CLASSES = 17`), `EMG_CH = 12`.
    - Windowing: `WIN_MS = 200` (`WIN_SAMPLES = 400`), `STEP_MS = 100` (`STEP_SAMPLES = 200`).
    - Architecture: `BASE_FILTERS = 64`, `FEAT_DIM = 128`, `PROJ_DIM = 128`, `PRED_DIM = 256`, `TEMPERATURE = 0.07`.
    - SSL pre-training: `SSL_EPOCHS = 250`, `SSL_BATCH = 256`, `SSL_ACCUM = 4` (effective batch `1024`), `SSL_LR = 3e-4`, `SSL_WARMUP = 10`, `SSL_WD = 1e-4`.
    - Downstream fine-tuning: `FT_EPOCHS = 100`, `FT_BATCH = 256`, `FT_LR = 1e-3`, `FT_WD = 1e-4`, `FT_PATIENCE = 15`.
    - Split fractions: `TEST_FRAC = 0.10`, `VAL_FRAC = round(0.10 / (1.0 - 0.10), 4)` (`0.1111`, so `10%` of total becomes `val`, `10%` becomes `test`, `80%` becomes `train`).
    - Misc: `SEED = 42`, `NUM_WORKERS = 2`, `DEVICE = cuda` if available.
  - Seeds Python `random`, `numpy`, `torch`, and `torch.cuda`, creates the working directories, and prints summary info.
- **Observed Output** (`imgs=0, widgets=0, errs=[]`):
  ```text
  Device      : cuda
  Window      : 400 samples  (200 ms @ 2000 Hz)
  Classes     : 17  (G13-G29)
  SSL epochs  : 250
  ```
- **How to read & relate this output**: Confirms CUDA GPU acceleration is active, window geometry is `400` samples (`200 ms` @ `2000 Hz`), `17` gestures (`G13`–`G29`) are targeted, and SSL pre-training will run for `250` epochs.

---

### Cell 6 (Markdown) — Section Header: `## Data Loading & Windowing`
- **What this cell does**: Renders `## Data Loading & Windowing`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces `EMGPreprocessor` and `DataManager` in Cell 7.

---

### Cell 7 (Code) — `EMGPreprocessor` and `DataManager` Classes (`exec=4`)
- **What this cell does**:
  - **`EMGPreprocessor`**:
    - `_key(data, names)` performs case-insensitive key lookup inside loaded `.mat` dictionaries.
    - `load(mat_path)` reads `emg` (`float32`), `restimulus` (`int32`), and `acc` (or `'glove'`). If `len(acc) != len(emg)`, computes `up = round(len(emg) / len(acc) * 148)` and resamples `acc` via `scipy.signal.resample_poly(acc, up // g, 148 // g, axis=0)`, then trims or zero-pads to match `len(emg)`. Truncates all arrays to `min(len(emg), len(labels))` and filters rows to `(labels >= 13) & (labels <= 29)` **before** returning `(emg[mask], acc[mask], labels[mask])`.
  - **`DataManager`**:
    - `load_all()` iterates over Subjects `1`–`22`, loads/caches each subject's concatenated Exercise B arrays into `/kaggle/working/cache_exB/subj_XX_exB.npz`, and returns `(available_sids, n_acc_ch)`.
    - `build_windows_to_disk(subjects, n_acc_ch)` runs a memory-safe two-pass pipeline:
      - Pass 1 counts total windows `max(0, (len(emg) - 400) // 200 + 1)` across subjects.
      - Allocates memory-mapped files `X_raw.npy` `(N, n_ch, 400)` (`float32`), `y_raw.npy` `(N,)` (`int64`), and `X_meta.npy` `(N, 2)` (`int64`, storing `[subject_id, sample_offset]`).
      - Pass 2 slices each subject's concatenated `[emg, acc]` signal with `W = 400` and stride `S = 200`, transposes each window to `(n_ch, 400)`, assigns the majority-vote zero-indexed label `np.bincount(lbls - 13, minlength=17).argmax()`, writes metadata, and trims files if `actual < total_wins`.
- **Observed Output** (`imgs=0, widgets=0, errs=[]`):
  ```text
  Data classes defined.
  ```
- **How to read & relate this output**: Confirms class definitions succeeded without syntax errors; they will be instantiated and executed in Cells 54 and 56.

---

### Cell 8 (Markdown) — `## Augmentation Recipe` Summary Table
- **What this cell does**: Presents a structured Markdown table contrasting the **Weak view** (`Gaussian Jitter σ=0.03`, `Amplitude Scale ±8%`) and **Strong view** (`Gaussian Jitter σ=0.05`, `Amplitude Scale ±15%`, `Time Shift ±10%`, `Time Mask 10%`, `Channel Drop p=0.10`, `Frequency Mask 5% FFT bins`), along with the rationale for each transform and noting the recipe is saved to `results_ssl/aug_recipe.json`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Serves as the conceptual reference for the `Aug` implementation in Cell 9. *(Note that while the table mentions asymmetric weak/strong convention, SimCLRv2 in Cell 66 actually uses `strong / strong` symmetric augmentations, matching SimCLRv1, whereas `PairedViewMemmapDS` defaults to `weak` / `strong` for BYOL.)*

---

### Cell 9 (Code) — `Aug` Signal Augmentation Class & Recipe Export (`exec=5`)
- **What this cell does**:
  - Defines `class Aug` with `RECIPE` dictionary and static tensor transformations operating on `(C, T)` windows:
    - `jitter(x, s)`: adds i.i.d. Gaussian noise `s * torch.randn_like(x)`.
    - `scale(x, s)`: multiplies each channel independently by `1 + s * N(0, 1)`.
    - `time_shift(x, frac=0.1)`: draws random shift `k ∈ [-0.1T, +0.1T]` (`±40` samples) and zero-pads the shifted edge.
    - `time_mask(x, frac=0.1)`: zeros a contiguous `40`-sample (`10%`) temporal block at a random start index.
    - `freq_mask(x, frac=0.05)`: computes `torch.fft.rfft(x, dim=-1)`, zeros `5%` of frequency bins (`max(1, int(0.05 * 201)) = 10` bins), and reconstructs via `torch.fft.irfft(..., n=T)`.
    - `chan_drop(x, p=0.1)`: drops each channel independently with Bernoulli probability `p = 0.10`.
  - Provides class methods `weak(x)` and `strong(x)` that sequentially apply `RECIPE['weak']` and `RECIPE['strong']`.
  - Serializes `Aug.RECIPE` to `/kaggle/working/results_ssl/aug_recipe.json`.
- **Observed Output** (`imgs=0, widgets=0, errs=[]`):
  ```text
  Augmentation recipe saved -> /kaggle/working/results_ssl/aug_recipe.json
  WEAK  view : ['jitter', 'scale']
  STRONG view: ['jitter', 'scale', 'time_shift', 'time_mask', 'chan_drop', 'freq_mask']
  Augmentations defined.
  ```
- **How to read & relate this output**: Confirms both augmentation pipelines and the saved JSON artifact (`aug_recipe.json`, later verified as `[✓ EXISTS]` in Cell 79 Section 14).

---

### Cell 10 (Markdown) — Section Header: `## Memory-Efficient Datasets`
- **What this cell does**: Renders `## Memory-Efficient Datasets` and explains that reading from `numpy.memmap` pages only the active batch into RAM rather than loading the entire `~6.7 GB` dataset at once.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces the `Dataset` subclasses defined in Cell 11.

---

### Cell 11 (Code) — `MemmapDS`, `LabeledMemmapDS`, `PairedViewMemmapDS` & `_worker_init_fn` (`exec=6`)
- **What this cell does**:
  - `MemmapDS(x_path, y_path, indices)`: opens `X` and `y` in read-only `'r'` mmap mode, implements `_worker_init()` so multi-process DataLoader workers re-open independent file handles cleanly, and provides `_get_xy(i)` returning a `float32` tensor `(48, 400)` and integer label.
  - `LabeledMemmapDS`: returns `(x, torch.tensor(y, dtype=torch.long))` for feature extraction and supervised downstream evaluation.
  - `PairedViewMemmapDS`: returns `(aug1(x), aug2(x))` for two-view SSL methods (defaulting to `Aug.weak`, `Aug.strong`, though overridden to `Aug.strong, Aug.strong` for SimCLRv2 in Cell 66).
  - `_worker_init_fn(worker_id)`: calls `ds._worker_init()` inside PyTorch DataLoader subprocesses.
- **Observed Output** (`imgs=0, widgets=0, errs=[]`):
  ```text
  Memory-efficient dataset classes defined.
  ```
- **How to read & relate this output**: Confirms safe multiprocessing dataset wrappers are ready for SSL pre-training and downstream evaluation.

---

### Cell 12 (Markdown) — Section Header: `## Backbone: Custom 1D CNN`
- **What this cell does**: Renders `## Backbone: Custom 1D CNN`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces the building blocks of `CustomCNNEncoder` in Cells 13–15.

---

### Cell 13 (Code) — `_ConvBlock` Module (`exec=7`)
- **What this cell does**:
  - Defines `_ConvBlock(in_ch, out_ch, kernel=3, pool=True)`:
    - `Conv1d(in_ch, out_ch, kernel, padding=kernel // 2, bias=False)` → `BatchNorm1d` → `ReLU(inplace=True)`
    - `Conv1d(out_ch, out_ch, kernel, padding=kernel // 2, bias=False)` → `BatchNorm1d` → `ReLU(inplace=True)`
    - Appends `MaxPool1d(2)` when `pool=True`, halving the temporal sequence length.
- **Observed Output** (`imgs=0, widgets=0, errs=[]`): Empty (class definition only).
- **How to read & relate this output**: Forms the 3 convolutional stages used inside `CustomCNNEncoder` (Cell 15).

---

### Cell 14 (Code) — `_AttentionBlock` (Squeeze-and-Excitation) Module (`exec=8`)
- **What this cell does**:
  - Defines `_AttentionBlock(in_ch)`:
    - Global average pooling (`AdaptiveAvgPool1d(1)`) squeezes temporal dimension to `1`.
    - Two `1×1` `Conv1d` layers form a bottleneck (`in_ch → in_ch // 4 → in_ch`) with `ReLU` and `Sigmoid`, outputting channel-wise attention weights in `(0, 1)` multiplied element-wise onto `x`.
- **Observed Output** (`imgs=0, widgets=0, errs=[]`): Empty (class definition only).
- **How to read & relate this output**: Enables dynamic channel re-weighting across the `48` EMG/ACC-derived feature maps in `CustomCNNEncoder`.

---

### Cell 15 (Code) — `CustomCNNEncoder` Backbone (`ResNet1D` Alias) & `mlp` Helper (`exec=9`)
- **What this cell does**:
  - Defines `CustomCNNEncoder(n_channels, feat_dim=128, dropout=0.3)` (note: `dropout` is an unused signature argument):
    - `self.features`:
      1. `_ConvBlock(48, 64, kernel=7, pool=True)` → `(B, 64, 200)`
      2. `_AttentionBlock(64)` → `(B, 64, 200)`
      3. `_ConvBlock(64, 128, kernel=5, pool=True)` → `(B, 128, 100)`
      4. `_AttentionBlock(128)` → `(B, 128, 100)`
      5. `_ConvBlock(128, 256, kernel=3, pool=False)` → `(B, 256, 100)`
    - `self.pool = AdaptiveAvgPool1d(1)` → `(B, 256, 1)`
    - `self.head = Sequential(Flatten(), Linear(256, 128), BatchNorm1d(128))` → `(B, 128)`
    - `count_params()` returns total trainable parameters (`513,392` for `n_channels = 48, feat_dim = 128`).
  - Aliases `ResNet1D = CustomCNNEncoder` so the shared SSL model definitions require no renaming.
  - Defines `mlp(in_d, hid_d, out_d)`: 2-layer MLP (`Linear → BatchNorm1d → ReLU → Linear`).
- **Observed Output** (`imgs=0, widgets=0, errs=[]`):
  ```text
  Backbone (Custom CNN) defined.
  ```
- **How to read & relate this output**: Establishes the shared `513,392`-parameter encoder that all four SSL model classes in Cells 18–26 wrap.

---

### Cell 16 (Markdown) — Section Header: `## SSL Model Definitions`
- **What this cell does**: Renders `## SSL Model Definitions`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces the four SSL implementations (`SimCLR`, `SimCLRv2`, `BYOL`, `TNC`) in Cells 17–26.

---

### Cell 17 (Markdown) — Subsection Header: `### SimCLR`
- **What this cell does**: Renders `### SimCLR`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces `SimCLR` (v1) in Cell 18.

---

### Cell 18 (Code) — `SimCLR` (v1) Class Definition (`exec=10`)
- **What this cell does**:
  - Defines `SimCLR(n_ch, feat_dim=128, proj_dim=128, temp=0.07)` using `ResNet1D` (`CustomCNNEncoder`) and a 2-layer `mlp(128, 256, 128)` projector.
  - Implements `_nt_xent(z1, z2)` (L2-normalizes concatenated `[z1, z2]` of shape `[2N, 128]`, divides cosine similarity matrix by `T = 0.07`, masks diagonal with `-1e9`, computes `F.cross_entropy` against partner indices `[N..2N-1, 0..N-1]`, and returns `(loss, contrastive_top1_acc)`).
  - `encode(x)` returns `self.encoder(x)`.
- **Observed Output** (`imgs=0, widgets=0, errs=[]`):
  ```text
  SimCLR v1 defined.
  ```
- **How to read & relate this output**: Defined for template completeness; skipped at runtime in Cell 64 because `RUN_SIMCLR = False`.

---

### Cell 19 (Markdown) — Subsection Header: `### SimCLRv2`
- **What this cell does**: Renders `### SimCLRv2`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces the **active SSL model** of this notebook (`SimCLRv2`) and its optional distillation helper in Cell 20.

---

### Cell 20 (Code) — `SimCLRv2` Model & `distill_fine_tune` Function (`exec=11`)
- **What this cell does**:
  - Defines **`class SimCLRv2(n_ch, feat_dim=128, proj_dim=128, temp=0.07, ft_proj_selector=1)`**:
    - Instantiates `self.encoder = ResNet1D(n_ch, feat_dim)` (`CustomCNNEncoder`, `513,392` params).
    - Builds a **3-layer MLP projection head** (`self.proj_layers` as `nn.ModuleList`, `hid = 256`):
      - Block 0: `Linear(128, 256) → BatchNorm1d(256) → ReLU`
      - Block 1: `Linear(256, 256) → BatchNorm1d(256) → ReLU`
      - Block 2: `Linear(256, 128) → BatchNorm1d(128)` (no final ReLU, matching SimCLRv2 paper)
    - `_project(h)` runs all 3 blocks sequentially during SSL pre-training; `_nt_xent(z1, z2)` computes NT-Xent loss (`T = 0.07`) and top-1 contrastive accuracy across `[2N, 128]` embeddings (`2N = 512` per physical batch).
    - **`encode(x)`**: Computes `h = self.encoder(x)`. Because `ft_proj_selector = 1` by default (SimCLRv2 §3), `encode(x)` passes `h` through **Block 0** of `self.proj_layers` and returns a **`256`-dimensional** vector (rather than the `128`-D raw encoder output obtained when `ft_proj_selector == 0`).
    - Static method `distill_loss(student_logits, teacher_logits, T_distill=4.0)`: Computes temperature-scaled KL divergence (`F.kl_div(log_p_stu, p_teacher.detach(), reduction='batchmean') * (T_distill ** 2)`).
  - Defines **`distill_fine_tune(...)`**: Two-phase self-distillation routine (Phase 1 warms up a frozen-encoder teacher linear head for `10` epochs; Phase 2 trains a student copy using `(1 - λ_d) * CE + λ_d * KD` with `λ_d = 0.5, T = 4.0`). *(Defined as a SimCLRv2 library helper, though not called in Cell 74.)*
- **Observed Output** (`imgs=0, widgets=0, errs=[]`):
  ```text
  SimCLRv2 defined.
  ```
- **How to read & relate this output**: Crucial to understanding Cell 74 outputs: because `ft_proj_selector = 1`, every downstream evaluator in Cell 74 receives `256`-D features (`fd = 256`) and counts Block 0 inside `estimate_gflops` (`0.148735` GFLOPs vs `0.148669` for raw `CustomCNNEncoder`), whereas `SSLTrainer` in Cell 66 saves only `model.encoder.state_dict()` to `simclrv2_encoder_frozen.pt`.

---

### Cell 21 (Markdown) — Subsection Header: `### BYOL`
- **What this cell does**: Renders `### BYOL`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces `BYOL` in Cell 22.

---

### Cell 22 (Code) — `BYOL` Model & Helper MLPs (`exec=12`)
- **What this cell does**:
  - Defines `_byol_proj_mlp` (`Linear → BN → ReLU → Linear → BN`), `_byol_pred_mlp` (`Linear → BN → ReLU → Linear`), and `class BYOL` with online encoder/projector/predictor and stop-gradient EMA target encoder/projector (`ema_base = 0.996` cosine-annealed to `1.0`), symmetrized cosine regression loss `2 - 2 * cos(p, z)`, and `encode(x)` returning `self.online_enc(x)`.
- **Observed Output** (`imgs=0, widgets=0, errs=[]`):
  ```text
  BYOL defined.
  ```
- **How to read & relate this output**: Included in the shared template; skipped in Cell 68 (`RUN_BYOL = False`).

---

### Cell 23 (Markdown) — Subsection Header: `### TNCTemporalDS`
- **What this cell does**: Renders `### TNCTemporalDS`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces the temporal neighborhood sampler in Cell 24.

---

### Cell 24 (Code) — `TNCTemporalDS` Dataset Class (`exec=13`)
- **What this cell does**:
  - Defines `class TNCTemporalDS(Dataset)` which uses `X_meta.npy` (`[subject_id, sample_offset]`) and `np.searchsorted` to sample a random neighbor window within `±delta_steps * STEP_SAMPLES` of the same subject as positive `x_pos`, plus `mc_sample` windows outside that radius as negatives `x_negs`, augmenting each with `Aug.weak`.
- **Observed Output** (`imgs=0, widgets=0, errs=[]`):
  ```text
  TNCTemporalDS defined.
  ```
- **How to read & relate this output**: Defined for TNC; unused in this notebook because `RUN_TNC = False` in Cell 70.

---

### Cell 25 (Markdown) — Subsection Header: `### TNC — Temporal Neighbourhood Coding`
- **What this cell does**: Renders `### TNC — Temporal Neighbourhood Coding`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces the `TNC` class in Cell 26.

---

### Cell 26 (Code) — `TNC` Model Class (`exec=14`)
- **What this cell does**:
  - Defines `class TNC` wrapping `ResNet1D` (`CustomCNNEncoder`) and a binary MLP discriminator `self.disc` (`Linear(2d, 4d) → ReLU → Dropout(0.5) → Linear(4d, 1)`) predicting whether `(z_anchor, z_candidate)` are temporal neighbors, with BCE-like neighborhood loss, balanced discriminator accuracy, and optional debiasing controlled by `debiased`/`tau_plus`.
- **Observed Output** (`imgs=0, widgets=0, errs=[]`):
  ```text
  TNC defined.
  ```
- **How to read & relate this output**: Defined in template; skipped in Cell 70 (`RUN_TNC = False`).

---

### Cell 27 (Markdown) — Section Header: `## SSL Trainer`
- **What this cell does**: Renders `## SSL Trainer`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces `SSLTrainer` in Cell 28.

---

### Cell 28 (Code) — `SSLTrainer` Pre-Training Loop (`exec=15`)
- **What this cell does**:
  - Defines `SSLTrainer(model, name)`:
    - `_step(loader, opt=None, accum_steps=1)`: Unpacks each batch via `self.model(*inputs)` (receiving `(loss, acc)`), scales loss by `1 / accum_steps`, steps `Adam` every `4` batches (or at epoch end), triggers `_ema_update()` if defined, and returns sample-weighted `(mean_loss, mean_acc)`.
    - `fit(tr_dl, val_dl)`: Uses `Adam(lr=3e-4, weight_decay=1e-4)` across `250` epochs with `LambdaLR` linear warmup for `10` epochs (`ep 1..10`) followed by `CosineAnnealingLR` (`T_max = 240`, `eta_min = 1e-6`). Tracks `train`, `val`, `train_acc`, and `val_acc`, saves the lowest `val_loss` checkpoint to `/kaggle/working/ckpts_ssl/simclrv2.pt` (no early stopping break — runs all `250` epochs), reloads that best checkpoint at completion, and exports `model.encoder.state_dict()` to `simclrv2_encoder_frozen.pt`.
- **Observed Output** (`imgs=0, widgets=0, errs=[]`):
  ```text
  SSLTrainer defined.
  ```
- **How to read & relate this output**: Establishes the unified optimization schedule executed for SimCLRv2 in Cell 66.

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
  - Defines `extract_features(model, x_path, y_path, indices, l2_norm=False)`: Sets `model.eval()`, streams batches of `512` windows from `LabeledMemmapDS` under `torch.no_grad()`, calls `model.encode(xb)`, stacks outputs into a NumPy matrix `(len(indices), feat_dim)`, and optionally L2-normalizes each row (used by cosine k-NN).
- **Observed Output** (`imgs=0, widgets=0, errs=[]`): Empty (function definition only).
- **How to read & relate this output**: Used by Linear Probe, Shallow Heads, k-NN, Label Efficiency (Linear), and Embedding Visualization to extract frozen `256`-D SimCLRv2 representations.

---

### Cell 32 (Markdown) — Subsection Header: `### Estimate Gflops`
- **What this cell does**: Renders `### Estimate Gflops`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces `estimate_gflops` in Cell 33.

---

### Cell 33 (Code) — `estimate_gflops` Forward-Hook Profiler (`exec=17`)
- **What this cell does**:
  - Defines `estimate_gflops(model, n_ch)`: Registers forward hooks on `nn.Conv1d` (`2 * Cin * kH * Lout * Cout`), `nn.Linear` (`2 * in_features * out_features`), and `nn.BatchNorm1d` (`2 * out.numel()`), executes `model.encode` on a dummy tensor `(1, n_ch, 400)`, removes hooks, and returns `total_ops / 1e9`.
- **Observed Output** (`imgs=0, widgets=0, errs=[]`): Empty (function definition only).
- **How to read & relate this output**: Directly accounts for why SimCLRv2 logs `0.148735` GFLOPs in Cell 74/79: it measures `CustomCNNEncoder` (`0.148669` GFLOPs) plus `proj_layers[0]` (`Linear(128, 256) + BN(256)` = `0.000066` GFLOPs).

---

### Cell 34 (Markdown) — Subsection Header: `### Linear Probe`
- **What this cell does**: Renders `### Linear Probe`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces `linear_probe` in Cell 35.

---

### Cell 35 (Code) — `linear_probe` Validation-Tuned Evaluator (`exec=18`)
- **What this cell does**:
  - Extracts frozen `Ztr`, `Zvl`, `Zte` via `extract_features`, fits `StandardScaler` on `Ztr` only (avoiding scaling leakage), sweeps `LogisticRegression(max_iter=2000, solver='lbfgs', multi_class='multinomial')` across `C ∈ (1e-3, 1e-2, 0.1, 1.0, 10.0)` on `Zvl_s`, selects `best_C` by validation accuracy, retrains on `Ztr_s + Zvl_s`, and evaluates test `accuracy`, weighted `precision`/`recall`/`f1_w`, and weighted OvR `roc_auc`.
- **Observed Output** (`imgs=0, widgets=0, errs=[]`): Empty (function definition only).
- **How to read & relate this output**: Standard protocol testing how linearly separable the frozen SSL embeddings are across all `17` gestures.

---

### Cell 36 (Markdown) — Subsection Header: `### Shallow Heads`
- **What this cell does**: Renders `### Shallow Heads`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces `shallow_heads` in Cell 37.

---

### Cell 37 (Code) — `shallow_heads` Evaluator on Frozen Features (`exec=19`)
- **What this cell does**:
  - Extracts `Ztr` and `Zte` (`StandardScaler` fit on `Ztr`), then trains and evaluates four classifiers on frozen representations:
    - `MLP`: `MLPClassifier(hidden_layer_sizes=(256, 128), max_iter=300, early_stopping=True, n_iter_no_change=10)`
    - `SVM`: `LinearSVC(max_iter=3000, C=1.0)` (no `predict_proba` → `roc_auc = NaN`)
    - `DTree`: `DecisionTreeClassifier(max_depth=20)`
    - `RF`: `RandomForestClassifier(n_estimators=100, n_jobs=-1)`
- **Observed Output** (`imgs=0, widgets=0, errs=[]`): Empty (function definition only).
- **How to read & relate this output**: Comparing `MLP`/`RF` (non-linear) against `LogisticRegression`/`LinearSVC` (linear) reveals whether gesture information is present in frozen SimCLRv2 embeddings in a non-linearly separable form.

---

### Cell 38 (Markdown) — Subsection Header: `### KNN`
- **What this cell does**: Renders `### KNN`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces `knn_accuracy` in Cell 39.

---

### Cell 39 (Code) — `knn_accuracy` Non-Parametric Embedding Evaluator (`exec=20`)
- **What this cell does**:
  - Extracts L2-normalized frozen features (`l2_norm=True`) for `train` and `test`, fits `KNeighborsClassifier(n_neighbors=k, metric='cosine', n_jobs=-1)` for `k ∈ (1, 5, 20)`, and logs test accuracy and runtime (`precision`, `recall`, `f1_w`, `roc_auc` recorded as `NaN`).
- **Observed Output** (`imgs=0, widgets=0, errs=[]`): Empty (function definition only).
- **How to read & relate this output**: Tests local neighborhood consistency in cosine embedding space without training any extra classifier weights.

---

### Cell 40 (Markdown) — Subsection Header: `### Label Efficiency (Linear)`
- **What this cell does**: Renders `### Label Efficiency (Linear)`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces `label_efficiency` in Cell 41.

---

### Cell 41 (Code) — `label_efficiency` Frozen Linear-Probe Curve (`exec=21`)
- **What this cell does**:
  - Extracts `Ztr_full` and `Zte`, then for `frac ∈ (0.01, 0.05, 0.10, 0.25, 0.50)` draws a stratified training subset (`n_sub = max(34, int(frac * len(y_tr)))`), fits `StandardScaler` on the subset, trains `LogisticRegression(C=1.0, solver='saga', max_iter=2000 if frac<=0.05 else 1000)`, and records test accuracy.
- **Observed Output** (`imgs=0, widgets=0, errs=[]`): Empty (function definition only).
- **How to read & relate this output**: Quantifies how quickly frozen SimCLRv2 representations generalize as labeled data scales from `700` (`1%`) to `35,045` (`50%`) windows.

---

### Cell 42 (Markdown) — Subsection Header: `### Label Efficiency (Fine-tuned)`
- **What this cell does**: Renders `### Label Efficiency (Fine-tuned)`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces `label_efficiency_finetune` in Cell 43.

---

### Cell 43 (Code) — `label_efficiency_finetune` Unfrozen Curve (`exec=22`)
- **What this cell does**:
  - For each `frac ∈ (0.01, 0.05, 0.10, 0.25, 0.50)`, takes the exact same stratified subset `sub_tr` of training windows and calls `fine_tune(deepcopy(model), ...)` (full `vl_idx` and `te_idx` used for validation and test), returning accuracy at each label budget.
- **Observed Output** (`imgs=0, widgets=0, errs=[]`): Empty (function definition only).
- **How to read & relate this output**: Measures end-to-end label efficiency when the pre-trained backbone adapts jointly with a linear classifier under scarce labels.

---

### Cell 44 (Markdown) — Subsection Header: `### Fine-Tuning`
- **What this cell does**: Renders `### Fine-Tuning`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces `fine_tune` in Cell 45.

---

### Cell 45 (Code) — `fine_tune` End-to-End Classifier Trainer (`exec=23`)
- **What this cell does**:
  - Attaches a fresh `nn.Linear(feat_dim, 17)` classification head (`feat_dim = 256` for SimCLRv2) and trains both `model` (`ENC_LR = 1e-4`) and `head` (`HEAD_LR = 1e-3`) with `Adam(weight_decay=1e-4)` and `CosineAnnealingLR(T_max=100, eta_min=1e-6)` over `CrossEntropyLoss`.
  - Runs up to `100` epochs, saving the lowest `val_loss` checkpoint to `/kaggle/working/ckpts_ssl/<name>_ft_<tag>.pt`. Resets early-stopping patience `pat = 0` at `WARMUP_EP = 20` and stops if `ep > 20` and `pat >= 15`.
  - Reloads best validation checkpoint, predicts on test set, computes `accuracy`, weighted `precision`/`recall`/`f1_w`, and weighted OvR `roc_auc`, returning `(metrics_dict, trues, preds, probas)`.
- **Observed Output** (`imgs=0, widgets=0, errs=[]`):
  ```text
  Evaluation functions defined.
  ```
- **How to read & relate this output**: Differential learning rates (`1e-4` backbone vs `1e-3` randomly initialized head) prevent catastrophic forgetting of SimCLRv2 features early in fine-tuning.

---

### Cell 46 (Markdown) — Section Header: `## Visualisation Functions`
- **What this cell does**: Renders `## Visualisation Functions`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces six plotting utilities in Cells 47–52.

---

### Cell 47 (Code) — `plot_loss_curves` Function (`exec=24`)
- **What this cell does**:
  - Plots `train` (solid) and `val` (dashed) SSL loss per epoch for each trained model in `histories` and saves to `/kaggle/working/plots_ssl/ssl_loss_curves.png` (`150 dpi`).
- **Observed Output** (`imgs=0, widgets=0, errs=[]`): Empty (function definition only).
- **How to read & relate this output**: Called in Cell 72 and Cell 78 (`Plot 1`) to diagnose SSL convergence and train/validation alignment.

---

### Cell 48 (Code) — `plot_bar_comparison` Function (`exec=25`)
- **What this cell does**:
  - Filters `df` to `linear_probe` and `fine_tune` rows and renders 3 side-by-side grouped bar charts (`accuracy`, `f1_w`, `roc_auc`) saved to `/kaggle/working/plots_ssl/ssl_comparison.png`.
- **Observed Output** (`imgs=0, widgets=0, errs=[]`): Empty (function definition only).
- **How to read & relate this output**: Visually highlights the gap between frozen Linear Probe (`0.6875`) and full Fine-Tune (`0.9836`) when called in Cell 78 (`Plot 2`).

---

### Cell 49 (Code) — `plot_cm` Confusion Matrix Plotter (`exec=26`)
- **What this cell does**:
  - Saves side-by-side raw count (`fmt='d'`) and row-normalized (`fmt='.2f'`) `17 × 17` Seaborn heatmaps to `/kaggle/working/plots_ssl/cm_<tag>.png`.
- **Observed Output** (`imgs=0, widgets=0, errs=[]`): Empty (function definition only).
- **How to read & relate this output**: Called in Cell 74 after full fine-tuning (`cm_simclrv2_90_10.png`) to inspect per-gesture errors.

---

### Cell 50 (Code) — `plot_roc` Multi-Class OvR ROC Plotter (`exec=27`)
- **What this cell does**:
  - Binarizes test labels (`17` columns via `label_binarize`), computes per-class ROC curves and AUC values, overlays a diagonal random baseline, and saves to `/kaggle/working/plots_ssl/roc_<tag>.png`.
- **Observed Output** (`imgs=0, widgets=0, errs=[]`): Empty (function definition only).
- **How to read & relate this output**: Called in Cell 74 (`roc_simclrv2_90_10.png`) to display per-gesture separability.

---

### Cell 51 (Code) — `plot_label_efficiency` Function (`exec=28`)
- **What this cell does**:
  - Plots accuracy vs `% Labelled Training Data` (`1%`–`50%`), drawing frozen Linear Probe curves as solid lines (`marker='o'`) and unfrozen Fine-Tune curves as dashed lines (`marker='s'`), saved to `/kaggle/working/plots_ssl/label_efficiency.png`.
- **Observed Output** (`imgs=0, widgets=0, errs=[]`): Empty (function definition only).
- **How to read & relate this output**: Called in Cell 76 and Cell 78 (`Plot 3`) to show how fine-tuning amplifies scarce-label accuracy (`+8.53` pp at `1%` up to `+27.85` pp at `50%`).

---

### Cell 52 (Code) — `plot_embeddings` (PCA, t-SNE, UMAP & Silhouette) (`exec=29`)
- **What this cell does**:
  - Subsamples up to `n_samples = 3000` test embeddings (seeded with `42`), fits and plots 2D **PCA** (displaying total explained variance %), **t-SNE** (`perplexity=40`), and **UMAP** (since `HAS_UMAP = True`) colored by `G13`–`G29`, saving `pca_simclrv2.png`, `tsne_simclrv2.png`, and `umap_simclrv2.png`.
  - Computes Euclidean `silhouette_score(Z, y)` on the `3,000` `256`-D frozen embeddings and returns it.
- **Observed Output** (`imgs=0, widgets=0, errs=[]`):
  ```text
  Visualisation functions defined.
  ```
- **How to read & relate this output**: Evaluates intrinsic cluster geometry of the frozen pre-trained representations prior to fine-tuning.

---

### Cell 53 (Markdown) — Section Header: `## Load NinaPro DB7`
- **What this cell does**: Renders `## Load NinaPro DB7`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Step 1 execution in Cell 54.

---

### Cell 54 (Code) — Execute Step 1: Load & Cache All 22 Subjects (`exec=30`)
- **What this cell does**:
  - Instantiates `dm = DataManager()` and executes `dm.load_all()`, loading `.mat` recordings for Subjects `1`–`22`, resampling `148 Hz` ACC to `2000 Hz`, filtering to Exercise B (`G13`–`G29`), and saving per-subject `.npz` caches.
- **Observed Output** (`imgs=0, widgets=0, errs=[]`):
  - All `22` subjects loaded cleanly with `EMG=12ch` and `ACC=36ch`:
    - `S01: 836,278 rows`, `S02: 981,857`, `S03: 793,505`, `S04: 1,030,056`, `S05: 727,456`, `S06: 791,365`, `S07: 633,593`, `S08: 740,815`, `S09: 802,119`, `S10: 723,376`, `S11: 1,043,164`, `S12: 750,726`, `S13: 830,746`, `S14: 803,185`, `S15: 818,191`, `S16: 801,268`, `S17: 734,520`, `S18: 792,861`, `S19: 724,143`, `S20: 714,657`, `S21: 854,172`, `S22: 601,704`.
  - Summary: `Subjects loaded : [1..22]`, `ACC channels : 36`.
- **How to read & relate this output**: Confirms zero missing subjects or failed files; total Exercise B rows span ~`17.5M` samples across `48` total sensor channels (`12 + 36`).

---

### Cell 55 (Markdown) — Section Header: `## Build Sliding Windows → Disk (Memory-Safe)`
- **What this cell does**: Renders `## Build Sliding Windows → Disk (Memory-Safe)` and notes peak RAM remains `≈ 1 GB` by streaming one subject at a time to memmap.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Step 2 execution in Cell 56.

---

### Cell 56 (Code) — Execute Step 2: Build Sliding Windows to Disk (`exec=31`)
- **What this cell does**:
  - Calls `dm.build_windows_to_disk(sids, n_acc_ch)` to create `X_raw.npy`, `y_raw.npy`, and `X_meta.npy`, inspects memory-mapped shapes, and builds `class_names = ['G13', ..., 'G29']`.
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
- **How to read & relate this output**: Verifies exact dataset dimensions (`87,614` windows of `48 × 400`) and confirms zero-indexed labels map cleanly to all `17` gestures.

---

### Cell 57 (Markdown) — Section Header: `## Index-Based Split + Online Normalisation Stats`
- **What this cell does**: Renders `## Index-Based Split + Online Normalisation Stats` and notes peak RAM is `< 0.5 GB` via batch-wise online statistics.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Step 3 in Cell 58.

---

### Cell 58 (Code) — Execute Step 3: Stratified `90:10` Split & Online Channel Stats (`exec=32`)
- **What this cell does**:
  - Splits `all_idx` (`87,614`) via `StratifiedShuffleSplit` (`TEST_FRAC = 0.10`, `SEED = 42`) into `trv_idx` (`90%`) and `te_idx` (`10%`), then splits `trv_idx` (`VAL_FRAC = 0.1111`, `SEED = 42`) into `tr_idx` and `vl_idx`.
  - Saves split index and label arrays (`tr_idx.npy`, `vl_idx.npy`, `te_idx.npy`, `y_tr.npy`, `y_vl.npy`, `y_te.npy`).
  - Scans `X_raw.npy[tr_idx]` in `2,000`-window chunks in `float64` to compute exact training-set per-channel mean (`(48, 1)`) and standard deviation (`(48, 1)`, variance floor `1e-8`), saving `norm_mean.npy` and `norm_std.npy`.
- **Observed Output** (`imgs=0, widgets=0, errs=[]`):
  ```text
  train=70,091  val=8,761  test=8,762
  Computing normalisation stats (online, batch-by-batch)...
  norm_mean range : [-0.9288, 0.9082]
  norm_std range  : [0.0001,  0.4111]
  Split + normalisation stats saved.
  ```
- **How to read & relate this output**: Confirms an exact `80% / 10% / 10%` split (`70,091 + 8,761 + 8,762 = 87,614`) and leak-free normalization statistics computed solely from `train`. The wide `norm_std` span (`0.0001` for low-amplitude sEMG vs `0.4111` for ACC channels) shows why per-channel z-scoring is essential before feeding both modalities into shared 1D convolutions.

---

### Cell 59 (Markdown) — Section Header: `## Write Normalised Splits to Disk`
- **What this cell does**: Renders `## Write Normalised Splits to Disk`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces normalized memmap serialization in Cell 60.

---

### Cell 60 (Code) — Materialize Normalized `X_tr_n.npy`, `X_vl_n.npy`, `X_te_n.npy` (`exec=33`)
- **What this cell does**:
  - Defines `write_normed_split()` and writes z-scored `float32` memmap arrays `X_tr_n.npy`, `X_vl_n.npy`, and `X_te_n.npy` in `2,000`-window chunks, creating sequential local index arrays `tr_seq`, `vl_seq`, `te_seq`.
- **Observed Output** (`imgs=0, widgets=0, errs=[]`):
  ```text
  Written: X_tr_n.npy (70,091 windows)
  Written: X_vl_n.npy (8,761 windows)
  Written: X_te_n.npy (8,762 windows)
  train=70,091  val=8,761  test=8,762
  All normalised splits ready.
  ```
- **How to read & relate this output**: Materializing pre-normalized split files avoids normalizing inside `__getitem__` during `250` SSL epochs and `100+` fine-tuning epochs, drastically reducing CPU overhead.

---

### Cell 61 (Markdown) — Section Header: `## DataLoader Factory & Global Accumulators`
- **What this cell does**: Renders `## DataLoader Factory & Global Accumulators`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces global tracking containers in Cell 62.

---

### Cell 62 (Code) — `mk_paired` Factory & Global Dictionaries (`exec=34`)
- **What this cell does**:
  - Defines `mk_paired()` (uses `PairedViewMemmapDS` with default `weak`/`strong` views; primarily intended for BYOL).
  - Initializes empty global trackers: `ssl_models`, `ssl_hist`, `ssl_times`, `all_results`, `le_results`, `ft_le_results`, `ft_cache`, `silhouette_scores`, plus split label file paths `_yp_tr`, `_yp_vl`, `_yp_te`.
- **Observed Output** (`imgs=0, widgets=0, errs=[]`):
  ```text
  DataLoader factory ready.
    SSL train        : 70,091 windows
    SSL val          : 8,761 windows
    Downstream test  : 8,762 windows
  ```
- **How to read & relate this output**: Confirms all split sizes match Cell 60 before starting SSL pre-training in Cells 64–70.

---

### Cell 63 (Markdown) — Section Header: `## SimCLR`
- **What this cell does**: Renders `## SimCLR`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 64 (`SimCLR v1`).

---

### Cell 64 (Code) — Conditional SimCLR v1 Pre-Training (`exec=35`)
- **What this cell does**:
  - Checks `if RUN_SIMCLR:`; since `RUN_SIMCLR = False` (Cell 3), skips instantiation and training.
- **Observed Output** (`imgs=0, widgets=0, errs=[]`):
  ```text
  [SimCLR] Skipped (RUN_SIMCLR = False)
  ```
- **How to read & relate this output**: Expected skip confirming only SimCLRv2 executes in this notebook.

---

### Cell 65 (Markdown) — Section Header: `## SimCLRv2`
- **What this cell does**: Renders `## SimCLRv2`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces the primary SSL training cell (Cell 66).

---

### Cell 66 (Code) — SimCLRv2 SSL Pre-Training Execution (`exec=36`)
- **What this cell does**:
  - Since `RUN_SIMCLRV2 = True`, instantiates `SimCLRv2(n_ch=48, feat_dim=128, proj_dim=128, temp=0.07)` (default `ft_proj_selector=1`).
  - Builds `PairedViewMemmapDS` loaders for `tr_seq` (`shuffle=True`) and `vl_seq` (`shuffle=False`) using symmetric **`Aug.strong / Aug.strong`** views (`batch_size=256`, `drop_last=True`, `SSL_ACCUM=4` → effective batch `1024`).
  - Runs `SSLTrainer(m, 'simclrv2').fit(tr_dl, vl_dl)` for `250` epochs and records `ssl_models['SimCLRv2']`, `ssl_hist['SimCLRv2']`, and `ssl_times['SimCLRv2']`.
- **Observed Output** (`imgs=0, widgets=0, errs=[]`):
  - `Encoder params : 513,392` | `Augmentation : strong / strong` | `Effective batch : 1024 (256 × 4 accum steps)`.
  - Selected epoch checkpoints logged every 10 epochs:
    - `Ep  10`: `train_loss=0.4638`, `train_acc=0.8635`, `lr=3.00e-04`, `val_loss=0.4644`, `val_acc=0.8707`
    - `Ep  50`: `train_loss=0.2230`, `train_acc=0.9389`, `lr=2.80e-04`, `val_loss=0.2363`, `val_acc=0.9348`
    - `Ep 100`: `train_loss=0.1504`, `train_acc=0.9624`, `lr=2.08e-04`, `val_loss=0.1504`, `val_acc=0.9636`
    - `Ep 150`: `train_loss=0.1091`, `train_acc=0.9750`, `lr=1.12e-04`, `val_loss=0.1190`, `val_acc=0.9725`
    - `Ep 200`: `train_loss=0.0929`, `train_acc=0.9791`, `lr=3.19e-05`, `val_loss=0.0963`, `val_acc=0.9797`
    - `Ep 250`: `train_loss=0.0849`, `train_acc=0.9811`, `lr=1.00e-06`, `val_loss=0.0904`, `val_acc=0.9813`
  - Completion: `Done in 13606.9s  |  best=0.0866` (`226.8 min` ≈ `3 h 46.8 m`)
  - Saved frozen encoder: `/kaggle/working/ckpts_ssl/simclrv2_encoder_frozen.pt`.
- **How to read & relate this output**: Train and validation NT-Xent losses descend in lockstep from `~0.464` at Ep 10 to `0.0849 / 0.0904` at Ep 250 (reaching `best val_loss = 0.0866` between Ep 241–249), with top-1 contrastive matching accuracy climbing from `86.35%` to `98.13%` without overfitting.

---

### Cell 67 (Markdown) — Section Header: `## BYOL`
- **What this cell does**: Renders `## BYOL`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 68 (`BYOL`).

---

### Cell 68 (Code) — Conditional BYOL Pre-Training (`exec=37`)
- **What this cell does**:
  - Checks `if RUN_BYOL:`; skips BYOL since `RUN_BYOL = False`.
- **Observed Output** (`imgs=0, widgets=0, errs=[]`):
  ```text
  [BYOL] Skipped (RUN_BYOL = False)
  ```
- **How to read & relate this output**: Expected skip leaving only `SimCLRv2` in `ssl_models`.

---

### Cell 69 (Markdown) — Section Header: `## TNC`
- **What this cell does**: Renders `## TNC`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 70 (`TNC`).

---

### Cell 70 (Code) — Conditional TNC Pre-Training (`exec=38`)
- **What this cell does**:
  - Checks `if RUN_TNC:`; skips TNC since `RUN_TNC = False`.
- **Observed Output** (`imgs=0, widgets=0, errs=[]`):
  ```text
  [TNC] Skipped (RUN_TNC = False)
  ```
- **How to read & relate this output**: Confirms only SimCLRv2 pre-training was executed in this notebook.

---

### Cell 71 (Markdown) — Section Header: `## Plot SSL Pre-training Loss Curves`
- **What this cell does**: Renders `## Plot SSL Pre-training Loss Curves`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces loss curve plotting in Cell 72.

---

### Cell 72 (Code) — Save SSL Loss Curves Figure (`exec=39`)
- **What this cell does**:
  - Calls `plot_loss_curves(ssl_hist)` to plot SimCLRv2's `250`-epoch train/val NT-Xent loss curves.
- **Observed Output** (`imgs=0, widgets=0, errs=[]`):
  ```text
    Saved -> /kaggle/working/plots_ssl/ssl_loss_curves.png
  ```
- **How to read & relate this output**: Confirms the curve PNG was generated on disk (displayed inline later in Cell 80).

---

### Cell 73 (Markdown) — Section Header: `## Downstream Evaluation`
- **What this cell does**: Renders `## Downstream Evaluation` and lists the six evaluation tracks `(A)` through `(F)`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Serves as the roadmap for the evaluation pipeline executed in Cell 74.

---

### Cell 74 (Code) — Execute Step 4: Full Downstream Evaluation Suite (`exec=40`)
- **What this cell does**:
  - Evaluates `ssl_models['SimCLRv2']` (`deepcopy` per stage so earlier probes never mutate the pre-trained checkpoint) on `TAG = "90:10"`:
    - Detects downstream feature dimension `fd` (`256`, because `ft_proj_selector = 1`) and estimates GFLOPs (`0.149`).
    - Runs `(A)` Linear Probe (`C` sweep + `train+val` fit), `(B)` Shallow Heads (`MLP`, `SVM`, `DTree`, `RF`), `(C)` Cosine k-NN (`k = 1, 5, 20`), `(D1)` Linear Probe Label Efficiency (`1%`–`50%`), `(D2)` Fine-Tune Label Efficiency (`1%`–`50%`), `(E)` Embedding PCA/t-SNE/UMAP + Silhouette score, and `(F)` Full Fine-Tune (`100` epochs) + Confusion Matrix + OvR ROC Curves + Sklearn `classification_report`.
- **Observed Output** (`imgs=0, widgets=0, errs=[]`):
  - **GFLOPs**: `0.149` (`0.148735` exact).
  - **(A) Linear Probe**: `C` sweep `val_acc`: `C=0.001 → 0.5937`, `C=0.01 → 0.6675`, `C=0.1 → 0.6845` (best), `C=1 → 0.6823`, `C=10 → 0.6813`. Final test (`best_C=0.1`, `t=97.2s`): **`Acc=0.6875`, `F1=0.6863`, `AUC=0.9654`**.
  - **(B) Shallow Heads** on frozen `256`-D features:
    - `MLP`: `Acc=0.8823`, `F1=0.8823`, `AUC=0.9962` (`t=37.1s`)
    - `SVM`: `Acc=0.6667`, `F1=0.6643`, `AUC=nan` (`t=123.2s`)
    - `DTree`: `Acc=0.6485`, `F1=0.6496`, `AUC=0.8620` (`t=27.4s`)
    - `RF`: **`Acc=0.8859`, `F1=0.8857`, `AUC=0.9946`** (`t=41.2s`)
  - **(C) Cosine k-NN**: `k=1 → 0.9114` (`11.8s`), `k=5 → 0.8798` (`9.4s`), `k=20 → 0.8376` (`9.2s`).
  - **(D1) Label Efficiency (Linear Probe — `saga`)**: `1% (n=700) → 0.4344`, `5% (n=3,504) → 0.5692`, `10% (n=7,009) → 0.6275`, `25% (n=17,522) → 0.6648`, `50% (n=35,045) → 0.6778` (with `ConvergenceWarning` at `10%`, `25%`, `50%` reaching `max_iter=1000`).
  - **(D2) Label Efficiency (Fine-Tune)**:
    - `1% (n=700)`: early stop at `Ep 55` → `Acc=0.5197`, `F1=0.5213`, `AUC=0.9015` (`63.4s`)
    - `5% (n=3,504)`: early stop at `Ep 52` → `Acc=0.7604`, `F1=0.7604`, `AUC=0.9797` (`89.6s`)
    - `10% (n=7,009)`: early stop at `Ep 74` → `Acc=0.8468`, `F1=0.8467`, `AUC=0.9909` (`181.8s`)
    - `25% (n=17,522)`: full `100` epochs → `Acc=0.9202`, `F1=0.9202`, `AUC=0.9972` (`457.8s`)
    - `50% (n=35,045)`: full `100` epochs → `Acc=0.9563`, `F1=0.9563`, `AUC=0.9990` (`808.3s`)
  - **(E) Embeddings**: Saved `pca_simclrv2.png`, `tsne_simclrv2.png`, `umap_simclrv2.png`; **`Silhouette score [SimCLRv2] = -0.0228`**.
  - **(F) Full Fine-Tune (`100` epochs)**: `val_acc` rose `0.9252` (Ep 10) → `0.9661` (Ep 40) → `0.9774` (Ep 60) → `0.9839` (Ep 100, `pat=1/15`). Test metrics (`t=1518.6s` ≈ `25.3 min`): **`Acc=0.9836`, `F1=0.9836`, `AUC=0.9999`**.
  - Saved `cm_simclrv2_90_10.png` and `roc_simclrv2_90_10.png`.
  - **Per-class Report (`8,762` test windows)**: Per-class F1 scores span **`0.97`** (`G17`, precision `0.97` / recall `0.97`) to **`0.99`** (`G13, G15, G18, G20, G21, G24, G26, G27, G29`), with `macro avg = 0.98` and `weighted avg = 0.98`.
- **How to read & relate this output**: Notice the stark contrast between frozen linear probes (`68.75%`) and frozen non-linear/local probes (`88.59%` RF, `91.14%` `1`-NN): SimCLRv2 learns highly discriminative local neighborhoods (`91.14%` `1`-NN), though classes are arranged on curved or multi-subject manifolds rather than linearly separable hyperplanes (`-0.0228` Silhouette). Once unfrozen during fine-tuning, the backbone rapidly aligns those manifolds into linearly separable gesture clusters (`98.36%`).

---

### Cell 75 (Markdown) — Section Header: `## Label-Efficiency Plot`
- **What this cell does**: Renders `## Label-Efficiency Plot`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 76.

---

### Cell 76 (Code) — Generate `label_efficiency.png` (`exec=41`)
- **What this cell does**:
  - Calls `plot_label_efficiency(le_results, ft_le_results)` to plot frozen Linear Probe vs unfrozen Fine-Tune accuracy across `1%`–`50%` training labels.
- **Observed Output** (`imgs=0, widgets=0, errs=[]`):
  ```text
    Label-efficiency saved -> /kaggle/working/plots_ssl/label_efficiency.png
  ```
- **How to read & relate this output**: Persists the combined label-efficiency chart later shown in Cell 80.

---

### Cell 77 (Markdown) — Section Header: `## Final Summary & Full Report`
- **What this cell does**: Renders `## Final Summary & Full Report`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces `main()` in Cell 78.

---

### Cell 78 (Code) — `main()` Complete Reporter & Plot Regenerator (`exec=42`)
- **What this cell does**:
  - Defines `main()` organized into 16 numbered sections (`SECTION 0`–`SECTION 15`):
    - `0–1`: Global guards and loading in-memory results (or disk fallback `ssl_results.csv`, `label_efficiency.csv`, `full_report.json`).
    - `2–7`: Prints GFLOPs, SSL wall times, Linear Probe, Shallow Heads, k-NN, and Fine-Tune tables.
    - `8–11`: Prints Linear Probe vs Fine-Tune gains, Label-Efficiency pivot + table (`le_results`), Silhouette ASCII bars, and `ft_cache` check.
    - `12`: Regenerates loss curves, bar comparison, label-efficiency plot, and PCA/t-SNE/UMAP embeddings, and verifies `cm_simclrv2_90_10.png` / `roc_simclrv2_90_10.png`.
    - `13–15`: Prints the consolidated 9-row table, checks expected output filenames on disk, and prints the final summary banner.
- **Observed Output** (`imgs=0, widgets=0, errs=[]`): Empty (function definition only).
- **How to read & relate this output**: Defines the reporting routine executed immediately in Cell 79.

---

### Cell 79 (Code) — Execute `main()` (`exec=43`)
- **What this cell does**:
  - Calls `main()` to print all 15 summary sections and regenerate plots.
- **Observed Output** (`imgs=0, widgets=0, errs=[]`):
  - **Results rows**: `9` (`SimCLRv2` across `linear_probe`, `shallow_MLP`, `shallow_SVM`, `shallow_DTree`, `shallow_RF`, `knn_k1`, `knn_k5`, `knn_k20`, `fine_tune`).
  - **Section 2 (GFLOPs)**: `SimCLRv2 = 0.1487` (`0.148735` in Section 13).
  - **Section 3 (SSL Wall Time)**: `13,606.9 s` (`226.8 min`).
  - **Sections 4–7**: Exact unrounded metrics confirming `Linear Probe = 0.687514` (`97.22 s`), `shallow_RF = 0.885871` (`41.19 s`), `shallow_MLP = 0.882333` (`37.12 s`), `shallow_SVM = 0.666743` (`123.19 s`), `shallow_DTree = 0.648482` (`27.36 s`), `knn_k1 = 0.911436` (`11.82 s`), `knn_k5 = 0.879822` (`9.38 s`), `knn_k20 = 0.837594` (`9.25 s`), `fine_tune = 0.983565` (`F1 = 0.983558`, `AUC = 0.999866`, `1,518.60 s`).
  - **Section 8 (LP → FT Gain)**: Accuracy `+0.2961` (`0.6875 → 0.9836`), Weighted F1 `+0.2972` (`0.6863 → 0.9836`).
  - **Section 9 (Label Efficiency — Linear Probe)**: `1% (700) = 0.4344`, `5% (3,504) = 0.5692`, `10% (7,009) = 0.6275`, `25% (17,522) = 0.6648`, `50% (35,045) = 0.6778`.
  - **Section 10 (Silhouette)**: `-0.0228` (`negative — overlapping clusters`).
  - **Section 12 (Regenerated Plots)**: Regenerates `ssl_loss_curves.png`, `ssl_comparison.png`, `label_efficiency.png`, `pca_simclrv2.png`, `tsne_simclrv2.png`, `umap_simclrv2.png` (`Silhouette = -0.0228`), and confirms `cm_simclrv2_90_10.png` and `roc_simclrv2_90_10.png` `[EXISTS]`.
  - **Section 14 (Files Checklist)**: Marks `aug_recipe.json`, `ssl_loss_curves.png`, `ssl_comparison.png`, `label_efficiency.png`, `pca_simclrv2.png`, `tsne_simclrv2.png`, `umap_simclrv2.png`, and `simclrv2_encoder_frozen.pt` as `[✓ EXISTS]`, while marking `ssl_results.csv`, `label_efficiency.csv`, `full_report.json`, `cm_simclrv2_main.png`, and `roc_simclrv2_main.png` as `[✗ MISSING]`.
  - **Section 15 (Final Summary)**: Prints `Backbone: Custom CNN (513,392 params)`, `Feature dim: 128`, `SSL epochs: 250`, `Classes: 17 (G13–G29)`, `Train/Val/Test: 70,091 / 8,761 / 8,762`, Best FT (`0.9836`), Best LP (`0.6875`), and `[✓] SimCLRv2` (with SimCLR, BYOL, TNC marked `[—]`).
- **How to read & relate this output**: Aggregates the entire run cleanly into one reference printout. Note two minor reporting quirks visible here (explained further in Section 4): Section 14 checks for `cm_simclrv2_main.png` instead of the `cm_simclrv2_90_10.png` actually written, and Section 15 prints `Config.FEAT_DIM = 128` even though `ft_proj_selector = 1` produces `256`-D features downstream.

---

### Cell 80 (Code) — Inline Display of Saved Plot Artifacts (`exec=44`)
- **What this cell does**:
  - Scans `/kaggle/working/plots_ssl/*.png` in sorted order and displays every plot inline via `IPython.display.Image`.
- **Observed Output** (`imgs=8, widgets=0, errs=[]`):
  - Displays all `8` saved figures:
    1. `CM SIMCLRV2 90 10` (`cm_simclrv2_90_10.png`)
    2. `LABEL EFFICIENCY` (`label_efficiency.png`)
    3. `PCA SIMCLRV2` (`pca_simclrv2.png`)
    4. `ROC SIMCLRV2 90 10` (`roc_simclrv2_90_10.png`)
    5. `SSL COMPARISON` (`ssl_comparison.png`)
    6. `SSL LOSS CURVES` (`ssl_loss_curves.png`)
    7. `TSNE SIMCLRV2` (`tsne_simclrv2.png`)
    8. `UMAP SIMCLRV2` (`umap_simclrv2.png`)
- **How to read & relate this output**: Because Cell 1 configured `matplotlib.use('Agg')` for fast off-screen rendering, Cell 80 provides the final visual inspection of all 8 figures generated during Cells 72, 74, 76, and 79.

---

## 4. Important Notes, Caveats & Gotchas

1. **Window-Level Split & Subject/Overlap Leakage (Critical Methodological Caveat)**:
   - Windows are generated with `50%` overlap (`400` samples with `200`-sample hop) across all `22` subjects, and `StratifiedShuffleSplit` (Cell 58) splits randomly at the **individual window** level rather than grouping by **repetition** or **subject**.
   - As a result, adjacent overlapping windows sharing `200` identical samples (`100 ms`) from the same subject and gesture repetition can land on opposite sides of `train`/`val`/`test`. Thus, **`0.9836` fine-tune accuracy represents an upper bound under random window-level splitting**, not strict leave-one-subject-out or unseen-repetition generalization.
2. **Pre-Window Label Filtering Creates Boundary Windows**:
   - `EMGPreprocessor.load()` discards rest (`0`) and non-Exercise-B samples *before* concatenating `.mat` files and sliding windows (`Cell 7`), so a few boundary windows span transitions between two adjacent gestures and receive the majority-vote label.
3. **`SimCLRv2.encode` Returns `256`-D Features (`ft_proj_selector = 1`) While `Section 15` Prints `128`**:
   - Because `SimCLRv2.__init__` defaults to `ft_proj_selector = 1` (retaining Block 0 of the 3-layer projection head, following Chen et al. §3), `SimCLRv2.encode(x)` outputs **`256`-D** embeddings (`Linear(128, 256) → BN → ReLU`), which is verified by Cell 74's `fd = 256` and GFLOPs (`0.148735` vs `0.148669` for raw `CustomCNNEncoder`).
   - However, `Section 15` hard-prints `Config.FEAT_DIM` (`128`), and `SSLTrainer` saves only `model.encoder.state_dict()` (`128`-D backbone weights, excluding `proj_layers[0]`) to `simclrv2_encoder_frozen.pt`. Anyone reloading `simclrv2_encoder_frozen.pt` without `proj_layers[0]` will obtain `128`-D features rather than the `256`-D features evaluated here.
4. **Defined-but-Unused SimCLRv2 Self-Distillation & Unused Template Artifacts**:
   - `SimCLRv2.distill_loss` and `distill_fine_tune` (Cell 20) implement Stage 3 teacher-student distillation from the SimCLRv2 paper, **but neither is called** in Cell 66 or Cell 74.
   - Similarly, `dropout=0.3` in `CustomCNNEncoder.__init__` (Cell 15), `Config.BASE_FILTERS = 64` (Cell 5), and `mk_paired` (Cell 62) are unused template definitions (`SimCLRv2` builds its own `strong / strong` DataLoaders in Cell 66).
5. **Section 14 `[✗ MISSING]` Checklist Quirks (`_main.png` & CSV/JSON Exports)**:
   - Cell 79 Section 14 reports `ssl_results.csv`, `label_efficiency.csv`, `full_report.json`, `cm_simclrv2_main.png`, and `roc_simclrv2_main.png` as `[✗ MISSING]`.
   - Nowhere in Cells 0–80 does the notebook write `ssl_results.csv`, `label_efficiency.csv`, or `full_report.json` to disk (`main()` reads `all_results` and `le_results` from RAM), and Cell 74 saves `cm_simclrv2_90_10.png` / `roc_simclrv2_90_10.png` (`TAG = "90:10"`) rather than `*_main.png`. Furthermore, Section 9 prints only the Linear Probe label-efficiency table even though Fine-Tune label-efficiency (`ft_le_results`) was computed and plotted in `label_efficiency.png`.
6. **`ConvergenceWarning` & Missing `LinearSVC` AUC**:
   - In Cell 74 `[D1]` (`label_efficiency`), `LogisticRegression(solver='saga', max_iter=1000)` emitted `ConvergenceWarning` at `10%`, `25%`, and `50%` data fractions; increasing `max_iter` (e.g., `2000`–`5000`) would ensure full optimization convergence.
   - `LinearSVC` in `shallow_heads` lacks `predict_proba`, so its `roc_auc` is intentionally `NaN`.
7. **Negative Silhouette Score (`-0.0228`) Despite Strong `k`-NN (`91.14%`)**:
   - A negative Euclidean Silhouette score does not mean the frozen representations lack gesture information; rather, the 22 subjects introduce intra-class multi-modality/curvature in `256`-D space, hurting linear hyperplanes (`68.75%`) and centroid compactness while leaving local cosine neighborhoods (`1`-NN `91.14%`) and tree/MLP boundaries (`88.59%` / `88.23%`) crisp.
8. **Hardcoded Kaggle Paths, Runtime & Hardware Requirements**:
   - All inputs and outputs reference `/kaggle/input/...` and `/kaggle/working/...`. Pre-training `250` epochs took **`13,606.9 s` (`3 h 46.8 m`)** and full downstream evaluation + fine-tuning took **`~5,499 s` (`1 h 31.6 m`)**, totaling **`5 h 18 m`** on an NVIDIA Tesla T4 GPU. Running on CPU is impractical.

---

## 5. Summary of Results & Related Files

### Observed Results in `SimCLRv2_CustomCNN_(90_10).ipynb`

#### Pre-Training & Complexity
| Metric | Value |
| :--- | :--- |
| **Backbone (`CustomCNNEncoder`)** | `513,392` trainable parameters |
| **Downstream Feature Dim (`ft_proj_selector=1`)** | `256` (`encoder` raw dim = `128`) |
| **Forward Pass Compute** | `0.148735` GFLOPs (`0.149` rounded) |
| **SSL Pre-Training Time (`250` epochs)** | `13,606.9 s` (`226.8 min`) |
| **Best SSL Validation Loss / Ep 250 Val Contrastive Acc** | `0.0866` / `0.9813` (`train_loss = 0.0849`, `train_acc = 0.9811` at Ep 250) |
| **Embedding Silhouette Score (`3,000` test samples)** | `-0.0228` |

#### Downstream Evaluations (`90:10` Split: `70,091` Train / `8,761` Val / `8,762` Test)
| Evaluator | Accuracy | Precision (W) | Recall (W) | F1 (W) | ROC-AUC (W) | Train Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Linear Probe (`LogisticRegression`, `C=0.1`)** | `0.6875` (`0.687514`) | `0.6864` | `0.6875` | `0.6863` | `0.9654` | `97.2` |
| **Shallow MLP `(256, 128)`** | `0.8823` (`0.882333`) | `0.8831` | `0.8823` | `0.8823` | `0.9962` | `37.1` |
| **Shallow SVM (`LinearSVC`)** | `0.6667` (`0.666743`) | `0.6651` | `0.6667` | `0.6643` | `NaN` | `123.2` |
| **Shallow Decision Tree (`max_depth=20`)** | `0.6485` (`0.648482`) | `0.6554` | `0.6485` | `0.6496` | `0.8620` | `27.4` |
| **Shallow Random Forest (`100` trees)** | `0.8859` (`0.885871`) | `0.8867` | `0.8859` | `0.8857` | `0.9946` | `41.2` |
| **Cosine `k`-NN (`k = 1`)** | `0.9114` (`0.911436`) | `—` | `—` | `—` | `—` | `11.8` |
| **Cosine `k`-NN (`k = 5`)** | `0.8798` (`0.879822`) | `—` | `—` | `—` | `—` | `9.4` |
| **Cosine `k`-NN (`k = 20`)** | `0.8376` (`0.837594`) | `—` | `—` | `—` | `—` | `9.2` |
| **Full Fine-Tune (`100` epochs)** | **`0.9836`** (`0.983565`) | **`0.9836`** | **`0.9836`** | **`0.9836`** | **`0.9999`** (`0.999866`) | `1,518.6` |

#### Label-Efficiency Curve (`1%` to `50%` Training Labels)
| Labeled Data % (`N` Windows) | Linear Probe Acc (Frozen) | Fine-Tune Acc (Unfrozen) | Fine-Tune F1 (W) | Fine-Tune AUC | Fine-Tune Time (s) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **`1%` (`700`)** | `0.4344` | `0.5197` | `0.5213` | `0.9015` | `63.4` (`early stop Ep 55`) |
| **`5%` (`3,504`)** | `0.5692` | `0.7604` | `0.7604` | `0.9797` | `89.6` (`early stop Ep 52`) |
| **`10%` (`7,009`)** | `0.6275` | `0.8468` | `0.8467` | `0.9909` | `181.8` (`early stop Ep 74`) |
| **`25%` (`17,522`)** | `0.6648` | `0.9202` | `0.9202` | `0.9972` | `457.8` (`100` epochs) |
| **`50%` (`35,045`)** | `0.6778` | `0.9563` | `0.9563` | `0.9990` | `808.3` (`100` epochs) |

### Related Files
- **SSL Task 4 Cross-Method & Cross-Backbone Report**: [`Project_Code/SSL_Task4/report.md`](../report.md)
- **Sibling Notebooks in `SSL_With_CustomCNN/`**:
  - [`SimCLRv1_CustomCNN_(90_10).ipynb`](./SimCLRv1_CustomCNN_(90_10).ipynb)
  - [`BYOL_CustomCNN_(90_10).ipynb`](./BYOL_CustomCNN_(90_10).ipynb)
  - [`TNC_CustomCNN_(90_10).ipynb`](./TNC_CustomCNN_(90_10).ipynb) (Study notes: [`TNC_CustomCNN_(90_10).md`](./TNC_CustomCNN_(90_10).md))
- **Same SSL Method on Other Backbones**:
  - [`SimCLRv2(90_10).ipynb`](../SSL_With_ResNet1D/SimCLRv2(90_10).ipynb) (`ResNet1D`)
  - [`SimCLRv2_DNN_(90_10).ipynb`](../SSL_With_DNN/SimCLRv2_DNN_(90_10).ipynb) (`DNN`)
  - [`SSL_with_patchTST/`](../SSL_with_patchTST/readme.mb) (`PatchTST`)
