# Study Notes: `SimCLRv1(90_10).ipynb` — Contrastive Self-Supervised Gesture Recognition with SimCLR & 1D ResNet

| Property | Details |
| :--- | :--- |
| **Notebook File** | [`SimCLRv1(90_10).ipynb`](./SimCLRv1(90_10).ipynb) |
| **Folder** | `Project_Code/SSL_Task4/SSL_With_ResNet1D/` |
| **Dataset & Task** | **NinaPro DB7**, Exercise B (17 hand/wrist gestures, `G13`–`G29`), 22 subjects, 48 channels (12 sEMG + 36 ACC), 200 ms (`400`-sample) windows @ 2,000 Hz |
| **Backbone & SSL Method** | **1D ResNet** (`564,608` trainable encoder params, `128`-D features, `0.1137` GFLOPs/pass) + **SimCLR v1** (NT-Xent contrastive loss, $\tau = 0.07$, symmetric `strong / strong` views) |
| **Evaluation Split / Protocol** | **90:10 window-level stratified split** — Train: `70,091` (~80%), Val: `8,761` (~10%), Test: `8,762` (10%); Linear Probe, Shallow Heads (MLP/SVM/DTree/RF), Cosine k-NN (`k=1,5,20`), Label Efficiency (`1%`–`50%`), Embedding Geometry, and Full Fine-Tuning |
| **Total Cells** | **79 cells** (`Cell 0` through `Cell 78`; 28 Markdown, 51 Code, all code cells executed `1`–`42`) |
| **Execution Environment** | Kaggle GPU (`NVIDIA Tesla T4`), Python `3.12.12`, Papermill `2.6.0` (run `2026-04-05 14:00:53`–`18:54:42 UTC`, total runtime `17,629.2 s` ≈ 4 h 54 min) |

---

## 1. Purpose of the Notebook

This notebook trains and evaluates **SimCLR v1** (A Simple Framework for Contrastive Learning of Visual Representations, adapted to 1D multichannel biosignals) as a self-supervised learning (SSL) pretext task on **NinaPro DB7 Exercise B**, using a **1D ResNet** backbone under the **90:10** evaluation protocol.

### Why It Exists & What Problem It Solves
Labeling large-scale surface electromyography (sEMG) and inertial accelerometer datasets across dozens of participants is expensive and brittle. Contrastive self-supervised learning addresses this by training the backbone without gesture labels to pull two differently augmented views of the **same** 200 ms signal window together in a projected hypersphere while pushing them apart from all **other** windows in the mini-batch. SimCLR v1 establishes the canonical contrastive baseline against non-contrastive (BYOL), deeper-projector/distillation (SimCLRv2), and temporal-neighborhood (TNC) SSL approaches.

### How It Fits into `SSL_Task4` and `CSE475_ML`
Within `CSE475_ML`:
- [`Project_Code/Task_2/README.md`](../../Task_2/README.md) documents purely supervised baselines (DNN, DeepCNN, MKA 1D-CNN, TinyMyo) on the identical 87,614-window NinaPro DB7 Exercise B dataset.
- `Project_Code/SSL_Task4/` investigates **Task 4: Self-Supervised Learning**, benchmarking **SimCLR v1**, **SimCLRv2**, **BYOL**, and **TNC** across four encoder backbones (`ResNet1D`, `CustomCNN`, `DNN`, `PatchTST`).
- This notebook isolates **SimCLR v1 + ResNet1D** (enabling `RUN_SIMCLR = True` in Cell 3 within the shared four-method template) and contributes the SimCLRv1 ResNet1D column to [`../report.md`](../report.md).

### Main Outcome & Takeaway
- **Pre-training**: Over 250 epochs (`13,142.2 s` ≈ 219.0 min), NT-Xent contrastive loss fell smoothly from `~1.92` to a best validation loss of `0.1244`, reaching `96.77%` top-1 contrastive instance-discrimination accuracy (`val_acc`) among `511` candidate pairs per anchor.
- **Strong Local Frozen Geometry (`k-NN` & Nonlinear Probes)**: Even with the encoder completely frozen, SimCLR's `128`-D representations achieved **`90.98%` accuracy under cosine 1-NN** (`k=1`), **`90.10%` under a shallow MLP**, and **`89.91%` under Random Forest**—noticeably outperforming BYOL on those frozen local/nonlinear metrics (`83.11%` 1-NN, `81.86%` MLP, `86.35%` RF).
- **Linear Separability vs. Fine-Tuning**: However, frozen **Linear Probe** scored **`60.94%`** (`0.60945`) and **LinearSVC** scored **`58.17%`**, with a negative global **Silhouette score (`-0.0224`)**. This gap proves SimCLR creates locally pure micro-neighborhoods (often grouped by subject/session manifolds, visible in t-SNE/UMAP) that are not globally linearly separable until fine-tuning. Once unfrozen, **Full Fine-Tuning** reached **`98.33%` accuracy** (`0.9833` weighted F1, `0.9999` OvR ROC-AUC), surpassing supervised DeepCNN (`98.03%`) and TinyMyo (`97.81%`) at the 90:10 split.

---

## 2. Required Resources & Prerequisites (To Understand Every Cell & Output)

### A. Python Libraries & Frameworks
- **Deep Learning (`torch`)**: PyTorch `nn.Module`, `Dataset`, `DataLoader`, `Adam`, `CosineAnnealingLR`, `LambdaLR`, `torch.fft.rfft`/`irfft` (for spectral frequency masking), and forward hooks (`register_forward_hook`) for GFLOP calculation.
- **Numerical & Signal Processing (`numpy`, `scipy`, `pandas`)**:
  - `scipy.io.loadmat` to parse NinaPro DB7 MATLAB `.mat` files.
  - `scipy.signal.resample_poly` + `math.gcd` for rational polyphase resampling of 148 Hz accelerometer channels up to 2,000 Hz.
  - `numpy.memmap` / `numpy.lib.format.open_memmap` to write and stream ~6.7 GB window arrays directly from disk with low CPU RAM.
  - `pandas` to organize evaluation tables and label-efficiency summaries.
- **Classical ML & Evaluation (`scikit-learn`, `umap-learn`)**:
  - `StratifiedShuffleSplit`, `StandardScaler`, `LogisticRegression` (`lbfgs` and `saga`), `LinearSVC`, `DecisionTreeClassifier`, `RandomForestClassifier`, `MLPClassifier`, `KNeighborsClassifier`, `PCA`, `TSNE`, `UMAP`, and evaluation metrics (`accuracy_score`, `precision_score`, `recall_score`, `f1_score`, `roc_auc_score`, `roc_curve`, `confusion_matrix`, `silhouette_score`, `classification_report`).
- **Visualization & Logging (`matplotlib`, `seaborn`, `tqdm`)**: Headless `'Agg'` backend for saving 150 dpi `.png` figures, plus `IPython.display.Image` in Cell 78.

### B. Dataset & Domain Concepts
1. **NinaPro DB7 (Exercise B: `G13`–`G29`)**:
   - Recordings from **22 subjects** (`S01`–`S22`) performing **17 functional hand/wrist gestures** (`restimulus` labels `13`–`29`, zero-indexed to `0`–`16`).
   - **48 sensor channels** per window: **12 surface EMG (sEMG)** channels at **2,000 Hz** plus **36 accelerometer (ACC)** channels (tri-axial sensors across 12 placements) originally at **148 Hz**, upsampled to **2,000 Hz** and aligned sample-for-sample.
2. **Sliding Window Segmentation**:
   - Window size = `200 ms` (`400` samples @ `2,000 Hz`), step = `100 ms` (`200` samples) $\rightarrow$ **50% overlap** between consecutive windows.
   - Each window has shape `[48, 400]` (`channels × time`) and is labeled by majority vote (`np.bincount(lbls - 13).argmax()`).
3. **Symmetric Signal Augmentations (`Strong / Strong` in SimCLR)**:
   - Unlike BYOL (which uses `weak / strong`), SimCLR applies the **Strong** augmentation pipeline **independently twice** to each window (`aug1=Aug.strong, aug2=Aug.strong`), matching Chen et al. Algorithm 1:
     - Gaussian jitter ($\sigma = 0.05$)
     - Per-channel random amplitude scaling ($\sigma = 0.15$)
     - Random temporal shift ($\pm 10\%$, zero-padded)
     - Contiguous time masking (`10%` of 400 samples = `40` samples zeroed)
     - Channel dropout ($p = 0.10$ per channel)
     - FFT frequency masking (`5%` of `rfft` bins zeroed)
4. **SimCLR v1 Pretext Objective (NT-Xent Contrastive Loss)**:
   - Each mini-batch of $N = 256$ windows yields $2N = 512$ augmented views $(x_1, x_2)$ passed through `ResNet1D` ($h = f(x) \in \mathbb{R}^{128}$) and a 2-layer MLP `projector` ($z = g(h) \in \mathbb{R}^{128}$).
   - Views are L2-normalized ($\hat{z}_k = z_k / \|z_k\|_2$), and all pairwise temperature-scaled cosine similarities $s_{i,j} = (\hat{z}_i^\top \hat{z}_j)/T$ with $T = 0.07$ are computed in a `[2N, 2N]` matrix with self-similarity on the diagonal masked to `-1e9`.
   - For each view $i \in \{0, \dots, 2N-1\}$, its positive partner is $(i + N) \bmod 2N$ and the remaining $2N - 2 = 510$ views in the batch act as negatives. Minimizing cross-entropy (`F.cross_entropy(sim, lbl)`) optimizes the Normalized Temperature-scaled Cross-Entropy (**NT-Xent**) objective:
     $$\ell_i = -\log \frac{\exp(\operatorname{sim}(\hat{z}_i, \hat{z}_{p(i)}) / T)}{\sum_{k \neq i}^{2N} \exp(\operatorname{sim}(\hat{z}_i, \hat{z}_k) / T)}$$
   - After pre-training, the projection head $g(\cdot)$ is **discarded**, and downstream probes use `encode(x) = encoder(x)` ($h \in \mathbb{R}^{128}$).
   - *(Note: The shared template also defines `SimCLRv2`, `BYOL`, and `TNC` in Cells 18–24, which are skipped when `RUN_SIMCLR = True`.)*
5. **Downstream Evaluation Probes**:
   - **Linear Probe**: `LogisticRegression` on standardized frozen `128`-D features, tuning $C$ on validation and retraining on `train + val`.
   - **Shallow Heads**: `MLP (256, 128)`, `LinearSVC`, `DecisionTree (max_depth=20)`, and `RandomForest (100 trees)` on frozen features.
   - **Cosine k-NN ($K \in \{1, 5, 20\}$)**: Nearest-neighbor classification on L2-normalized frozen embeddings using cosine distance.
   - **Label Efficiency (`1%`–`50%`)**: Compares frozen Linear Probe vs. unfrozen Fine-Tuning at `1%`, `5%`, `10%`, `25%`, and `50%` of training labels.
   - **Full Fine-Tuning**: Unfreezes `ResNet1D` (`lr = 1e-4`) and trains a new `Linear(128, 17)` head (`lr = 1e-3`) on all `70,091` training windows.

### C. Evaluation Metrics & Output Reading Concepts
- **Contrastive Pretext Loss & Top-1 Contrastive Accuracy (`train_acc` / `val_acc`)**:
  - In `SimCLR._nt_xent`, initial random chance over $2N - 1 = 511$ non-self candidates is $1/511 \approx 0.20\%$ accuracy and $\ln(511) \approx 6.24$ loss. Logged `val_acc = 0.9677` means the model correctly matches two strongly augmented views of the exact same window against 510 distractors `96.77%` of the time. This is **instance-discrimination** accuracy, not 17-class gesture accuracy.
- **Accuracy, Weighted Precision / Recall / F1, Weighted OvR ROC-AUC**: Standard supervised classification metrics on the `8,762` held-out test windows (`G13`–`G29`).
- **Silhouette Score & 2D Projections (PCA, t-SNE, UMAP)**: Evaluates cluster separation of frozen `128`-D test features across the 17 gesture labels (`[-1, +1]`; higher means tighter same-gesture clusters relative to nearest other-gesture clusters).

### D. Helpful External References
- **SimCLR v1 Paper**: [A Simple Framework for Contrastive Learning of Visual Representations (Chen et al., ICML 2020)](https://arxiv.org/abs/2002.05709)
- **SimCLRv2, BYOL & TNC Papers** *(for template classes)*: [SimCLRv2 (Chen et al., NeurIPS 2020)](https://arxiv.org/abs/2006.10029) | [BYOL (Grill et al., NeurIPS 2020)](https://arxiv.org/abs/2006.07733) | [TNC (Tonekaboni et al., ICLR 2021)](https://arxiv.org/abs/2106.00750)
- **NinaPro DB7 Dataset**: [NinaPro Database 7 Official Portal](https://ninapro.hevs.ch/DB7)
- **Framework Docs**: [PyTorch Documentation](https://pytorch.org/docs/stable/) | [scikit-learn Documentation](https://scikit-learn.org/stable/) | [SciPy Signal (`resample_poly`)](https://docs.scipy.org/doc/scipy/) | [UMAP Documentation](https://umap-learn.readthedocs.io/)

---

## 3. Complete Cell-by-Cell Explanation & Output Reading Guide

> Every cell from `Cell 0` to `Cell 78` is documented sequentially below.

### Cell 0 (Markdown) — Section Header: Imports
- **What this cell does**: Displays the Markdown heading `## Imports`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Marks the beginning of environment setup before Cell 1.

### Cell 1 (Code) — Library Imports, Backend Configuration & Optional UMAP Check
- **What this cell does**: Imports core Python utilities (`os`, `gc`, `time`, `json`, `random`, `warnings`, `Path`, `deepcopy`, `gcd`), numerical/signal tools (`numpy`, `pandas`, `scipy.io`, `resample_poly`), visualization (`matplotlib` set to headless `'Agg'` backend before importing `pyplot`, `seaborn`, `tqdm.auto`), PyTorch (`torch`, `nn`, `F`, `Dataset`, `DataLoader`, `Adam`, `CosineAnnealingLR`), and scikit-learn models, metrics, and projections (`PCA`, `TSNE`). Checks whether `umap-learn` is installed (`HAS_UMAP`), suppresses Python warnings and TensorFlow/CUDA duplicate-plugin logs, and applies the `seaborn-v0_8-darkgrid` style with `husl` colors.
- **Observed Output**:
  - TensorFlow/XLA C++ registration warnings on stderr (`cuFFT`, `cuDNN`, `cuBLAS`, `computation_placer` already registered — benign Kaggle container stderr output).
  - `UMAP available.`
  - `Imports OK`
- **How to read & relate this output**: Confirms all packages including `umap-learn` are ready and that Matplotlib can safely render PNG files off-screen in Cells 45–50.

### Cell 2 (Markdown) — Section Header: Model Selection
- **What this cell does**: Displays the Markdown heading `## Model Selection`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces the execution switch flags in Cell 3.

### Cell 3 (Code) — SSL Method Toggle Flags (`RUN_SIMCLR = True`)
- **What this cell does**: Sets `RUN_SIMCLR = True`, `RUN_SIMCLRV2 = False`, `RUN_BYOL = False`, `RUN_TNC = False`, validates at least one flag is `True`, and prints `selected`.
- **Observed Output**:
  - `Selected models: ['SimCLR']`
- **How to read & relate this output**: Directs the notebook to execute **only** SimCLR v1 in Cell 62 while skipping SimCLRv2 (`Cell 64`), BYOL (`Cell 66`), and TNC (`Cell 68`).

### Cell 4 (Markdown) — Section Header: Configuration
- **What this cell does**: Displays the Markdown heading `## Configuration`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Precedes the `Config` definition and seed setup in Cell 5.

### Cell 5 (Code) — Kaggle Dataset Discovery, `Config` Hyperparameters & Seeding
- **What this cell does**:
  - Defines `_find_kaggle_input()` to locate the `subject_*` data directory under `/kaggle/input` (falling back to `/kaggle/input/ninapro-db7/Dataset`).
  - Defines `Config` containing working directories under `/kaggle/working/`, dataset specs (`22` subjects, `EMG_FS=2000`, `ACC_FS=148`, `GESTURE_MIN=13`–`GESTURE_MAX=29` $\rightarrow$ `N_CLASSES=17`, `EMG_CH=12`), window geometry (`WIN_MS=200` $\rightarrow$ `400` samples, `STEP_MS=100` $\rightarrow$ `200` samples), model parameters (`BASE_FILTERS=64`, `FEAT_DIM=128`, `PROJ_DIM=128`, `PRED_DIM=256`, `TEMPERATURE=0.07`), SSL training settings (`SSL_EPOCHS=250`, `SSL_BATCH=256`, `SSL_ACCUM=4`, `SSL_LR=3e-4`, `SSL_WARMUP=10`, `SSL_WD=1e-4`), fine-tuning settings (`FT_EPOCHS=100`, `FT_BATCH=256`, `FT_LR=1e-3`, `FT_WD=1e-4`, `FT_PATIENCE=15`), split fractions (`TEST_FRAC=0.10`, `VAL_FRAC=0.1111`), and `SEED=42`, `NUM_WORKERS=2`, `DEVICE`.
  - Seeds `random`, `numpy`, `torch`, and `torch.cuda`, and creates output directories.
- **Observed Output**:
  - `Device      : cuda`
  - `Window      : 400 samples  (200 ms @ 2000 Hz)`
  - `Classes     : 17  (G13-G29)`
  - `SSL epochs  : 250`
- **How to read & relate this output**: Confirms CUDA GPU availability (`NVIDIA Tesla T4`), `400`-sample window size, `17` target gesture classes, and the `0.07` NT-Xent temperature + `256` batch size used by SimCLR. Notice `VAL_FRAC = round(0.10 / (1.0 - 0.10), 4) = 0.1111` makes the nested validation split equal `10%` of the entire dataset (`80% train / 10% val / 10% test`).

### Cell 6 (Markdown) — Section Header: Data Loading & Windowing
- **What this cell does**: Displays `## Data Loading & Windowing`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces `EMGPreprocessor` and `DataManager` in Cell 7.

### Cell 7 (Code) — `EMGPreprocessor` and `DataManager` Classes
- **What this cell does**:
  - `EMGPreprocessor.load(mat_path)`: Loads MATLAB files via `scipy.io.loadmat`, resolves `emg`, `acc`/`glove`, and `restimulus`/`stimulus`/`label` keys, upsamples `acc` from `148 Hz` to `2000 Hz` via `resample_poly` (using `gcd` for exact rational ratio) with length trimming/zero-padding to match `emg`, and keeps only active Exercise B samples (`13 <= label <= 29`).
  - `DataManager.load_all()`: Iterates across subjects `1..22`, concatenates `.mat` recordings per subject, caches `subj_XX_exB.npz` in `CACHE_DIR`, and returns valid subject IDs and ACC channel count.
  - `DataManager.build_windows_to_disk(subjects, n_acc_ch)`: Streams sliding windows directly to disk via two passes into `X_raw.npy` (`[N, 48, 400]`, `float32`), `y_raw.npy` (`[N]`, `int64`), and `X_meta.npy` (`[N, 2]`, `[subject_id, sample_offset]`). Each window takes the majority-vote gesture label (`np.bincount(lbls - 13).argmax()`).
- **Observed Output**:
  - `Data classes defined.`
- **How to read & relate this output**: Prepares the memory-safe ingestion pipeline later executed in Cells 52 and 54.

### Cell 8 (Markdown) — Augmentation Recipe Summary Table
- **What this cell does**: Presents a Markdown table summarizing the 6 signal augmentations (`Gaussian Jitter`, `Amplitude Scale`, `Time Shift`, `Time Mask`, `Channel Drop`, `Frequency Mask`), their weak vs. strong parameters, and physiological justification, noting automatic export to `results_ssl/aug_recipe.json`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Explains the domain logic behind Cell 9. Note that while the table lists both Weak and Strong recipes, SimCLR (`Cell 62`) passes **two Strong views** (`strong / strong`) to force strong invariance in the contrastive task.

### Cell 9 (Code) — `Aug` Signal Augmentation Class & Recipe JSON Export
- **What this cell does**: Implements six PyTorch tensor augmentations on `[48, 400]` windows:
  - `jitter(x, s)`: Additive zero-mean Gaussian noise ($\sigma = s$).
  - `scale(x, s)`: Independent per-channel multiplicative gain `1 + s * N(0,1)`.
  - `time_shift(x, frac)`: Random temporal shift within `±frac * T` (`±40` samples) with zero-padding.
  - `time_mask(x, frac)`: Zeros a contiguous `int(frac * T)` (`40`-sample) segment across all channels.
  - `freq_mask(x, frac)`: Applies `torch.fft.rfft`, zeros `max(1, int(frac * F))` (`10` out of `201`) frequency bins, and applies `irfft`.
  - `chan_drop(x, p)`: Randomly drops whole channels with probability `p`.
  - Saves `Aug.RECIPE` (`"weak"` = `[jitter, scale]`, `"strong"` = all 6 transforms) to `/kaggle/working/results_ssl/aug_recipe.json`.
- **Observed Output**:
  - `Augmentation recipe saved -> /kaggle/working/results_ssl/aug_recipe.json`
  - `WEAK  view : ['jitter', 'scale']`
  - `STRONG view: ['jitter', 'scale', 'time_shift', 'time_mask', 'chan_drop', 'freq_mask']`
  - `Augmentations defined.`
- **How to read & relate this output**: Confirms all 6 augmentations are registered and saved. Notice `freq_mask` performs FFT + inverse FFT on CPU inside each DataLoader worker—which is invoked twice per sample in SimCLR's `strong / strong` setup (`Cell 62`).

### Cell 10 (Markdown) — Memory-Efficient Datasets Overview
- **What this cell does**: Explains how `numpy.memmap` paging keeps RAM usage low instead of loading the entire ~6.7 GB array at once.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Motivates Cell 11.

### Cell 11 (Code) — `MemmapDS`, `LabeledMemmapDS`, `PairedViewMemmapDS` & Worker Init
- **What this cell does**:
  - `MemmapDS`: Opens `.npy` arrays with `mmap_mode='r'` and implements `_worker_init()` for safe multi-worker PyTorch DataLoader handles.
  - `LabeledMemmapDS`: Returns `(window_tensor, label_tensor)` for downstream probes and fine-tuning.
  - `PairedViewMemmapDS`: Takes an unlabeled window `x` and returns `(self.aug1(x), self.aug2(x))`. Cell 62 overrides the defaults to `aug1=Aug.strong, aug2=Aug.strong`.
  - `_worker_init_fn`: Initializes memmap pointers per DataLoader worker.
- **Observed Output**:
  - `Memory-efficient dataset classes defined.`
- **How to read & relate this output**: Enables streaming 70,091 training windows on demand during SimCLR pre-training and downstream evaluation.

### Cell 12 (Markdown) — Backbone Architecture Summary
- **What this cell does**: Summarizes the shared **1D ResNet** encoder: `Stem (Conv1D + BN + ReLU + MaxPool) -> 4 Residual blocks -> AdaptiveAvgPool -> MLP head -> 128-dim feature vector`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Precedes Cell 13.

### Cell 13 (Code) — `ResBlock1D`, `ResNet1D` & `mlp` Helper
- **What this cell does**:
  - `ResBlock1D(in_ch, out_ch, kernel=7)`: Pre-activation 1D residual block (`BN -> ReLU -> Conv1d(k=7, pad=3) -> BN -> ReLU -> Conv1d(k=7, pad=3)`) summed with an identity shortcut (or `1x1 Conv1d + BN` projection when channels change).
  - `ResNet1D(n_channels, feat_dim=128, base_filters=64, n_blocks=4)`:
    - `stem`: `Conv1d(48 -> 64, k=7, stride=2, pad=3)` $\rightarrow$ `BN` $\rightarrow$ `ReLU` $\rightarrow$ `MaxPool1d(k=3, stride=2, pad=1)` (sequence length `400 -> 100`).
    - `res_layers`: 4 `ResBlock1D` blocks (`64->64`, `64->64`, `64->128`, `128->128`).
    - `bn_final` + `ReLU` $\rightarrow$ `AdaptiveAvgPool1d(1)` $\rightarrow$ `Flatten` $\rightarrow$ `Linear(128, 128)` $\rightarrow$ `BatchNorm1d(128)`.
    - `count_params()` reports `564,608` trainable parameters for 48 input channels.
  - `mlp(in_d, hid_d, out_d)`: Two-layer projection MLP (`Linear -> BN -> ReLU -> Linear`).
- **Observed Output**:
  - `Backbone defined.`
- **How to read & relate this output**: `ResNet1D` is the feature extractor inside `SimCLR` (`Cell 16`). Importantly, `BatchNorm1d(128)` at the end of `ResNet1D.head` normalizes the 128-D representation `h` used downstream.

### Cell 14 (Markdown) — Section Header: SSL Model Definitions
- **What this cell does**: Displays `## SSL Model Definitions`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces all four SSL model classes (`Cells 15–24`).

### Cell 15 (Markdown) — Subsection Header: SimCLR
- **What this cell does**: Displays `### SimCLR`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Precedes the active `SimCLR` model class in Cell 16.

### Cell 16 (Code) — `SimCLR` v1 Model & NT-Xent Contrastive Loss
- **What this cell does**:
  - `__init__(n_ch, feat_dim=128, proj_dim=128, temp=0.07)`: Instantiates `self.encoder = ResNet1D(n_ch, feat_dim)` and `self.projector = mlp(128, 256, 128)`, storing temperature `self.T = 0.07`.
  - `_nt_xent(z1, z2)`: Concatenates `[z1, z2]` (`[2N, 128]`), L2-normalizes each row, computes the `[2N, 2N]` temperature-scaled cosine similarity matrix `sim = (z @ z.T) / 0.07`, masks self-similarities on the diagonal with `-1e9`, builds positive partner indices `[N..2N-1, 0..N-1]`, and computes `F.cross_entropy(sim, lbl)` plus top-1 contrastive accuracy `(sim.argmax(dim=1) == lbl).float().mean().item()`.
  - `forward(x1, x2)`: Encodes and projects both views (`z1 = projector(encoder(x1))`, `z2 = projector(encoder(x2))`) and returns `(loss, acc)`.
  - `encode(x)`: Returns `self.encoder(x)` (`h`, discarding the nonlinear `projector` per Chen et al.).
- **Observed Output**:
  - `SimCLR v1 defined.`
- **How to read & relate this output**: Core model trained in Cell 62. Notice why discarding `projector` matters: `projector` learns invariance to the aggressive `strong` augmentations (such as channel drops and frequency masks), while `encoder` retains richer gesture/signal information for downstream tasks.

### Cell 17 (Markdown) — Subsection Header: SimCLRv2
- **What this cell does**: Displays `### SimCLRv2`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Precedes Cell 18.

### Cell 18 (Code) — `SimCLRv2` Class & `distill_fine_tune` (Template Reference; Not Run Here)
- **What this cell does**: Defines `SimCLRv2` (3-layer projection head with middle-layer `ft_proj_selector=1` extraction, `distill_loss` via KL divergence at `T_distill=4.0`) and `distill_fine_tune` (teacher warmup + student distillation).
- **Observed Output**:
  - `SimCLRv2 defined.`
- **How to read & relate this output**: Defined as part of the shared template, though skipped during execution (`RUN_SIMCLRV2 = False`).

### Cell 19 (Markdown) — Subsection Header: BYOL
- **What this cell does**: Displays `### BYOL`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Precedes Cell 20.

### Cell 20 (Code) — `BYOL` Class Definition (Template Reference; Not Run Here)
- **What this cell does**: Defines `_byol_proj_mlp`, `_byol_pred_mlp`, and `BYOL` (online encoder/projector/predictor + stop-gradient EMA target encoder/projector with cosine $\tau$ schedule and symmetrized normalized MSE loss).
- **Observed Output**:
  - `BYOL defined.`
- **How to read & relate this output**: Retained for template compatibility; never instantiated here (`RUN_BYOL = False`).

### Cell 21 (Markdown) — Subsection Header: TNCTemporalDS
- **What this cell does**: Displays `### TNCTemporalDS`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Precedes Cell 22.

### Cell 22 (Code) — `TNCTemporalDS` Class (Template Reference; Not Run Here)
- **What this cell does**: Defines `TNCTemporalDS` using `X_meta.npy` binary search (`np.searchsorted`) to sample same-subject temporal neighborhood positives and outside-neighborhood negatives.
- **Observed Output**:
  - `TNCTemporalDS defined.`
- **How to read & relate this output**: Retained for template compatibility (`RUN_TNC = False`).

### Cell 23 (Markdown) — Subsection Header: TNC — Temporal Neighbourhood Coding
- **What this cell does**: Displays `### TNC — Temporal Neighbourhood Coding`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Precedes Cell 24.

### Cell 24 (Code) — `TNC` Class (Template Reference; Not Run Here)
- **What this cell does**: Defines `TNC` with `ResNet1D` and a binary MLP discriminator `disc` classifying temporal neighborhood vs. non-neighborhood pairs (with optional debiasing).
- **Observed Output**:
  - `TNC defined.`
- **How to read & relate this output**: Retained for template compatibility (`RUN_TNC = False`).

### Cell 25 (Markdown) — Section Header: SSL Trainer
- **What this cell does**: Displays `## SSL Trainer`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces the training loop class in Cell 26.

### Cell 26 (Code) — `SSLTrainer` Class (Gradient Accumulation, LR Warmup/Cosine & Checkpointing)
- **What this cell does**:
  - `_step(loader, opt=None, accum_steps=1)`: Unpacks `(x1, x2)` into `self.model(*inputs)` returning `(loss, acc)`. During training, scales loss by `1 / accum_steps`, accumulates gradients over `4` batches (`256 × 4 = 1,024`), steps `Adam` (`lr=3e-4`, `wd=1e-4`), zeroes gradients, and triggers `_ema_update()` if defined (no-op for SimCLR).
  - `fit(tr_dl, val_dl)`: Applies `10` epochs of linear warmup (`LambdaLR`: `0.1 -> 1.0` of base LR) followed by `240` epochs of `CosineAnnealingLR` down to `eta_min=1e-6`. Monitors validation loss across all `250` epochs (increments `pat`, with no `break`), saves the lowest-`val_loss` checkpoint to `ckpts_ssl/simclr.pt`, reloads best weights after epoch 250, and exports `model.encoder` weights to `ckpts_ssl/simclr_encoder_frozen.pt`.
- **Observed Output**:
  - `SSLTrainer defined.`
- **How to read & relate this output**: Orchestrates SimCLR pre-training in Cell 62. Important subtlety: gradient accumulation scales optimizer steps to effective batch `1,024`, but NT-Xent negatives inside `SimCLR._nt_xent` are still computed per `256`-sample micro-batch (`510` negatives per view).

### Cell 27 (Markdown) — Section Header: Downstream Evaluation Functions
- **What this cell does**: Displays `## Downstream Evaluation Functions`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Opens the downstream evaluation helper cells (`Cells 28–43`).

### Cell 28 (Markdown) — Subsection Header: Extract Features
- **What this cell does**: Displays `### Extract Features`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Precedes Cell 29.

### Cell 29 (Code) — `extract_features` Helper Function
- **What this cell does**: Evaluates `model.encode(xb)` (`ResNet1D` output) in `eval()` mode under `torch.no_grad()` over `LabeledMemmapDS` (`batch_size=512`, `shuffle=False`), returning `[N, 128]` NumPy embeddings with optional row-wise L2 normalization.
- **Observed Output**: None (function definition only).
- **How to read & relate this output**: Supplies frozen embeddings for Linear Probe (`Cell 33`), Shallow Heads (`Cell 35`), k-NN (`Cell 37`), Linear Label Efficiency (`Cell 39`), and Embeddings (`Cell 50`).

### Cell 30 (Markdown) — Subsection Header: Estimate Gflops
- **What this cell does**: Displays `### Estimate Gflops`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Precedes Cell 31.

### Cell 31 (Code) — `estimate_gflops` Profiling Function
- **What this cell does**: Hooks `Conv1d`, `Linear`, and `BatchNorm1d` layers during a single `[1, 48, 400]` forward pass of `model.encode(...)`, accumulates floating-point operations (`2 * MACs` + `2 * numel` for BN), cleans up hooks, and returns GFLOPs (`total_ops / 1e9`).
- **Observed Output**: None (function definition only).
- **How to read & relate this output**: Reports `0.1137` GFLOPs when executed in Cell 72.

### Cell 32 (Markdown) — Subsection Header: Linear Probe
- **What this cell does**: Displays `### Linear Probe`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Precedes Cell 33.

### Cell 33 (Code) — `linear_probe` Evaluation Function
- **What this cell does**: Extracts frozen `[N, 128]` features for train, val, and test; fits `StandardScaler` on training features only; sweeps `LogisticRegression(solver='lbfgs', multi_class='multinomial', max_iter=2000)` over `C in (1e-3, 1e-2, 0.1, 1.0, 10.0)` on validation accuracy; retrains at `best_C` on standardized `train + val` combined (`78,852` windows); and evaluates test accuracy, weighted precision/recall/F1, and weighted OvR ROC-AUC.
- **Observed Output**: None (function definition only).
- **How to read & relate this output**: Tests how linearly separable SimCLR's frozen `128`-D features are across the 17 gestures.

### Cell 34 (Markdown) — Subsection Header: Shallow Heads
- **What this cell does**: Displays `### Shallow Heads`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Precedes Cell 35.

### Cell 35 (Code) — `shallow_heads` Non-Linear / Classical Evaluators
- **What this cell does**: Standardizes frozen train/test features (`StandardScaler` on train) and fits four classifiers:
  1. `MLP`: `MLPClassifier((256, 128), max_iter=300, early_stopping=True)`
  2. `SVM`: `LinearSVC(C=1.0, max_iter=3000)` (`roc_auc=nan` since no `predict_proba`)
  3. `DTree`: `DecisionTreeClassifier(max_depth=20)`
  4. `RF`: `RandomForestClassifier(n_estimators=100)`
- **Observed Output**: None (function definition only).
- **How to read & relate this output**: Reveals whether frozen SimCLR embeddings encode gesture boundaries non-linearly (`MLP`, `RF`) even if a single linear hyperplane (`LinearSVC`, `LogisticRegression`) underperforms.

### Cell 36 (Markdown) — Subsection Header: KNN
- **What this cell does**: Displays `### KNN`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Precedes Cell 37.

### Cell 37 (Code) — `knn_accuracy` Function
- **What this cell does**: Extracts L2-normalized frozen train/test embeddings (`l2_norm=True`) and evaluates `KNeighborsClassifier(n_neighbors=k, metric='cosine')` for `k in (1, 5, 20)`.
- **Observed Output**: None (function definition only).
- **How to read & relate this output**: Especially informative for SimCLR because NT-Xent directly optimizes **cosine similarity** on the unit sphere (via the projector), making cosine k-NN a natural test of local representation quality.

### Cell 38 (Markdown) — Subsection Header: Label Efficiency (Linear)
- **What this cell does**: Displays `### Label Efficiency (Linear)`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Precedes Cell 39.

### Cell 39 (Code) — `label_efficiency` (Frozen Linear Probe Subset Evaluation)
- **What this cell does**: Takes stratified training subsets of size `1%, 5%, 10%, 25%, 50%` (`700` to `35,045` samples), standardizes each subset independently, fits `LogisticRegression(C=1.0, solver='saga', max_iter=2000 if frac<=0.05 else 1000)`, and records test accuracy.
- **Observed Output**: None (function definition only).
- **How to read & relate this output**: Generates the frozen Linear Probe curve (`solid` line in `label_efficiency.png`) and Section 9 data in `main()`.

### Cell 40 (Markdown) — Subsection Header: Label Efficiency (Fine-tuned)
- **What this cell does**: Displays `### Label Efficiency (Fine-tuned)`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Precedes Cell 41.

### Cell 41 (Code) — `label_efficiency_finetune` (Unfrozen Subset Fine-Tuning)
- **What this cell does**: For each fraction `(0.01, 0.05, 0.10, 0.25, 0.50)`, draws a stratified training subset and runs `fine_tune(deepcopy(model), ...)` (using full `vl_idx` for early stopping and `te_idx` for evaluation).
- **Observed Output**: None (function definition only).
- **How to read & relate this output**: Generates the unfrozen Fine-Tune label-efficiency curve (`dashed` line in `label_efficiency.png`).

### Cell 42 (Markdown) — Subsection Header: Fine-Tuning
- **What this cell does**: Displays `### Fine-Tuning`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Precedes Cell 43.

### Cell 43 (Code) — `fine_tune` End-to-End Adaptation Function
- **What this cell does**: Attaches a randomly initialized `nn.Linear(128, 17)` classification head on top of `model.encode(xb)` and optimizes with `Adam` using differential learning rates (`ENC_LR = 1e-4` for the pretrained backbone, `HEAD_LR = 1e-3` for the linear head) and `CosineAnnealingLR` (`T_max=100`, `eta_min=1e-6`). Trains up to `100` epochs with patience reset at `WARMUP_EP = 20` and early stopping (`FT_PATIENCE = 15`) on validation cross-entropy loss, reloads the best validation checkpoint, evaluates test metrics, and returns `(metrics_dict, trues, preds, probas)`.
- **Observed Output**:
  - `Evaluation functions defined.`
- **How to read & relate this output**: Completes all downstream evaluation building blocks invoked in Cell 72.

### Cell 44 (Markdown) — Section Header: Visualisation Functions
- **What this cell does**: Displays `## Visualisation Functions`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Precedes plotting helpers in Cells 45–50.

### Cell 45 (Code) — `plot_loss_curves`
- **What this cell does**: Plots SSL train (`solid`) and validation (`dashed`) loss curves per model and saves `/kaggle/working/plots_ssl/ssl_loss_curves.png`.
- **Observed Output**: None (function definition only).
- **How to read & relate this output**: Called in Cell 70 and Cell 77.

### Cell 46 (Code) — `plot_bar_comparison`
- **What this cell does**: Draws grouped bars comparing `linear_probe` vs `fine_tune` across `accuracy`, `f1_w`, and `roc_auc`, saving `/kaggle/working/plots_ssl/ssl_comparison.png`.
- **Observed Output**: None (function definition only).
- **How to read & relate this output**: Called inside `main()` (Cell 77).

### Cell 47 (Code) — `plot_cm`
- **What this cell does**: Renders side-by-side raw-count and row-normalized 17×17 Seaborn confusion matrices (`G13`–`G29`) and saves `/kaggle/working/plots_ssl/cm_{tag}.png`.
- **Observed Output**: None (function definition only).
- **How to read & relate this output**: Called in Cell 72 to create `cm_simclr_90_10.png`.

### Cell 48 (Code) — `plot_roc`
- **What this cell does**: Plots all 17 One-vs-Rest ROC curves with per-class AUC values and saves `/kaggle/working/plots_ssl/roc_{tag}.png`.
- **Observed Output**: None (function definition only).
- **How to read & relate this output**: Called in Cell 72 to create `roc_simclr_90_10.png`.

### Cell 49 (Code) — `plot_label_efficiency`
- **What this cell does**: Plots Accuracy vs `% Labelled Training Data` (`1%`–`50%`), comparing solid `Linear Probe` curves against dashed `Fine-Tune` curves and saving `/kaggle/working/plots_ssl/label_efficiency.png`.
- **Observed Output**: None (function definition only).
- **How to read & relate this output**: Called in Cell 74 and Cell 77.

### Cell 50 (Code) — `plot_embeddings` (PCA, t-SNE, UMAP & Silhouette Score)
- **What this cell does**: Subsamples up to `3,000` test embeddings (`SEED=42`), generates 2D scatter plots colored by gesture (`G13`–`G29`) for **PCA** (`pca_simclr.png` with explained variance %), **t-SNE** (`perplexity=40`, `tsne_simclr.png`), and **UMAP** (`umap_simclr.png`), and computes the 128-D **Silhouette score** (`silhouette_score(Z, y)`).
- **Observed Output**:
  - `Visualisation functions defined.`
- **How to read & relate this output**: Called in Cell 72 and Cell 77 to inspect how SimCLR organizes frozen representations.

### Cell 51 (Markdown) — Section Header: Load NinaPro DB7
- **What this cell does**: Displays `## Load NinaPro DB7`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Marks the start of pipeline execution (`Cells 52–78`).

### Cell 52 (Code) — Execute Subject Loading & Resampling (`Step 1`)
- **What this cell does**: Instantiates `DataManager()` and executes `dm.load_all()`, loading all 22 subjects (`S01`–`S22`), upsampling 148 Hz ACC to 2,000 Hz, filtering to gestures `13`–`29`, and saving compressed `.npz` subject caches.
- **Observed Output**:
  - Per-subject Exercise B row counts (identical to dataset source):
    - `S01: 836,278`, `S02: 981,857`, `S03: 793,505`, `S04: 1,030,056`, `S05: 727,456`, `S06: 791,365`, `S07: 633,593`, `S08: 740,815`, `S09: 802,119`, `S10: 723,376`, `S11: 1,043,164`, `S12: 750,726`, `S13: 830,746`, `S14: 803,185`, `S15: 818,191`, `S16: 801,268`, `S17: 734,520`, `S18: 792,861`, `S19: 724,143`, `S20: 714,657`, `S21: 854,172`, `S22: 601,704` rows (`EMG=12ch ACC=36ch`).
  - `Subjects loaded : [1, 2, ..., 22]`
  - `ACC channels    : 36`
- **How to read & relate this output**: Confirms clean ingestion of all 22 subjects (`17,529,757` samples total) with zero failed or skipped files and 48 aligned channels (`12` EMG + `36` ACC).

### Cell 53 (Markdown) — Section Header: Build Sliding Windows
- **What this cell does**: Notes that windows are written directly to disk as `numpy.memmap` arrays (~1 GB peak RAM).
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Precedes Cell 54.

### Cell 54 (Code) — Execute Two-Pass Disk Windowing (`Step 2`)
- **What this cell does**: Executes `dm.build_windows_to_disk(sids, n_acc_ch)` to segment all 22 subjects into 200 ms (`400`-sample) windows with 100 ms (`200`-sample) stride, printing shape details and `class_names`.
- **Observed Output**:
  - `Total windows: 87,614  n_ch=48`
  - `Windowed: X=(87614, 48, 400)  y=(87614,)  meta=(87614, 2)`
  - `Shape    : (87614, 48, 400)  (N x channels x time)`
  - `Channels : 48  (EMG=12, ACC=36)`
  - `File     : /kaggle/working/splits/X_raw.npy`
  - `Classes  : ['G13', 'G14', ..., 'G29']`
- **How to read & relate this output**: Confirms the full `87,614`-window corpus (`~6.73 GB` raw float32) in PyTorch `Conv1d` `(N, C, T)` shape.

### Cell 55 (Markdown) — Section Header: Index-Based Split + Online Normalisation Stats
- **What this cell does**: Notes index-only splitting and online training-set statistics computation (`< 0.5 GB` peak RAM).
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Precedes Cell 56.

### Cell 56 (Code) — Stratified 80/10/10 Split & Online Mean/Std Computation (`Step 3`)
- **What this cell does**: Splits `87,614` indices into train/val/test via two nested `StratifiedShuffleSplit` calls (`SEED=42`), saves indices and labels, and computes channel-wise mean and standard deviation across **training windows only** (`tr_idx`) in 2,000-row batches.
- **Observed Output**:
  - `train=70,091  val=8,761  test=8,762`
  - `norm_mean range : [-0.9288, 0.9082]`
  - `norm_std range  : [0.0001,  0.4111]`
  - `Split + normalisation stats saved.`
- **How to read & relate this output**: Verifies exact split counts (`70,091 / 8,761 / 8,762`) matching the `90:10` protocol and ensures test/validation statistics never leak into z-score normalization. Because raw EMG amplitudes can have `std ~ 0.0001` while ACC axes have `std ~ 0.41`, channel standardization prevents accelerometer channels from dominating `Conv1d` and `Aug.jitter` gradients.

### Cell 57 (Markdown) — Section Header: Write Normalised Splits to Disk
- **What this cell does**: Displays `## Write Normalised Splits to Disk`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Precedes Cell 58.

### Cell 58 (Code) — Materialize Normalized Memmap Split Files (`X_tr_n.npy`, `X_vl_n.npy`, `X_te_n.npy`)
- **What this cell does**: Normalizes and writes `X_tr_n.npy`, `X_vl_n.npy`, and `X_te_n.npy` in 2,000-window chunks, sets sequential index arrays `tr_seq`, `vl_seq`, `te_seq`, and loads `y_tr`, `y_vl`, `y_te`.
- **Observed Output**:
  - `Written: X_tr_n.npy (70,091 windows)`
  - `Written: X_vl_n.npy (8,761 windows)`
  - `Written: X_te_n.npy (8,762 windows)`
  - `train=70,091  val=8,761  test=8,762`
  - `All normalised splits ready.`
- **How to read & relate this output**: Pre-normalizing onto memmap eliminates CPU scaling overhead across the 250 epochs of SimCLR pre-training and downstream experiments.

### Cell 59 (Markdown) — Section Header: DataLoader Factory & Global Accumulators
- **What this cell does**: Displays `## DataLoader Factory & Global Accumulators`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Precedes Cell 60.

### Cell 60 (Code) — `mk_paired` Factory & Result Accumulator Initialization
- **What this cell does**: Defines `mk_paired` (used by BYOL, though Cell 62 constructs explicit `PairedViewMemmapDS(..., aug1=Aug.strong, aug2=Aug.strong)` DataLoaders for SimCLR) and initializes global results containers (`ssl_models`, `ssl_hist`, `ssl_times`, `all_results`, `le_results`, `ft_le_results`, `ft_cache`, `silhouette_scores`) and label paths.
- **Observed Output**:
  - `DataLoader factory ready.`
  - `SSL train        : 70,091 windows`
  - `SSL val          : 8,761 windows`
  - `Downstream test  : 8,762 windows`
- **How to read & relate this output**: Initializes the empty registries populated during Cells 62, 70, 72, 74, and 77.

### Cell 61 (Markdown) — Section Header: SimCLR
- **What this cell does**: Displays `## SimCLR`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces the active SimCLR pre-training execution in Cell 62.

### Cell 62 (Code) — SimCLR v1 Self-Supervised Pre-training (250 Epochs)
- **What this cell does**: Since `RUN_SIMCLR = True`, instantiates `SimCLR(n_ch=48, feat_dim=128, proj_dim=128, temp=0.07)`, builds symmetric **strong / strong** `PairedViewMemmapDS` DataLoaders (`aug1=Aug.strong, aug2=Aug.strong`, `batch_size=256`, `drop_last=True`), trains via `SSLTrainer(m, 'simclr').fit(tr_dl, vl_dl)` for 250 epochs (`SSL_ACCUM=4`, effective gradient step batch `1,024`), and saves the trained model, training history, and wall time into `ssl_models['SimCLR']`, `ssl_hist['SimCLR']`, and `ssl_times['SimCLR']`.
- **Observed Output**:
  - `Encoder params   : 564,608`
  - `Augmentation     : strong / strong  (symmetric — Chen et al. Alg.1)`
  - `Effective batch  : 1024  (256 × 4 accum steps)`
  - Selected epoch checkpoints logged:
    - `Ep  10`: `train_loss=0.4725  train_acc=0.8626  lr=3.00e-04  val_loss=0.4802  val_acc=0.8633`
    - `Ep  50`: `train_loss=0.2517  train_acc=0.9294  lr=2.80e-04  val_loss=0.2538  val_acc=0.9261`
    - `Ep 100`: `train_loss=0.1863  train_acc=0.9479  lr=2.08e-04  val_loss=0.1928  val_acc=0.9473`
    - `Ep 150`: `train_loss=0.1544  train_acc=0.9578  lr=1.12e-04  val_loss=0.1529  val_acc=0.9576`
    - `Ep 200`: `train_loss=0.1344  train_acc=0.9643  lr=3.19e-05  val_loss=0.1325  val_acc=0.9648`
    - `Ep 250`: `train_loss=0.1290  train_acc=0.9655  lr=1.00e-06  val_loss=0.1246  val_acc=0.9677`
  - `Done in 13142.2s  |  best=0.1244`
  - `Frozen encoder saved -> /kaggle/working/ckpts_ssl/simclr_encoder_frozen.pt`
- **How to read & relate this output**:
  - Pre-training took `13,142.2 s` (~3 h 39 min)—about 21 minutes longer than BYOL's `11,893.6 s` because both views apply all 6 `strong` transforms (including two CPU FFT `rfft`/`irfft` spectral masks per sample).
  - NT-Xent loss dropped cleanly without collapse from `0.4802` (`Ep 10`) to `0.1244` best validation loss, and validation top-1 instance-matching accuracy (`val_acc`) climbed from `86.33%` to `96.77%` (`train` and `val` stayed tightly aligned, showing zero overfitting to the pre-training window set).
  - Note: Because gradient accumulation averages gradients across 4 micro-batches of 256 rather than gathering embeddings across micro-batches, each NT-Xent softmax operates over `2 × 256 - 2 = 510` negative distractors rather than `2,046`.

### Cell 63 (Markdown) — Section Header: SimCLRv2
- **What this cell does**: Displays `## SimCLRv2`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Precedes Cell 64.

### Cell 64 (Code) — Conditional SimCLRv2 Pre-training Block (Skipped)
- **What this cell does**: Checks `if RUN_SIMCLRV2:`; skips because `RUN_SIMCLRV2 = False`.
- **Observed Output**:
  - `[SimCLRv2] Skipped (RUN_SIMCLRV2 = False)`
- **How to read & relate this output**: Expected skip behavior confirming only SimCLR v1 runs in this notebook.

### Cell 65 (Markdown) — Section Header: BYOL
- **What this cell does**: Displays `## BYOL`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Precedes Cell 66.

### Cell 66 (Code) — Conditional BYOL Pre-training Block (Skipped)
- **What this cell does**: Checks `if RUN_BYOL:`; skips because `RUN_BYOL = False`.
- **Observed Output**:
  - `[BYOL] Skipped (RUN_BYOL = False)`
- **How to read & relate this output**: Expected skip behavior.

### Cell 67 (Markdown) — Section Header: TNC
- **What this cell does**: Displays `## TNC`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Precedes Cell 68.

### Cell 68 (Code) — Conditional TNC Pre-training Block (Skipped)
- **What this cell does**: Checks `if RUN_TNC:`; skips because `RUN_TNC = False`.
- **Observed Output**:
  - `[TNC] Skipped (RUN_TNC = False)`
- **How to read & relate this output**: Expected skip behavior leaving `ssl_models = {'SimCLR': m}`.

### Cell 69 (Markdown) — Section Header: Plot SSL Pre-training Loss Curves
- **What this cell does**: Displays `## Plot SSL Pre-training Loss Curves`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Precedes Cell 70.

### Cell 70 (Code) — Render & Save SSL Loss Curve
- **What this cell does**: Calls `plot_loss_curves(ssl_hist)` to generate SimCLR's 250-epoch train/val NT-Xent loss figure.
- **Observed Output**:
  - `Saved -> /kaggle/working/plots_ssl/ssl_loss_curves.png`
- **How to read & relate this output**: Saves the loss curve displayed inline in Cell 78.

### Cell 71 (Markdown) — Section Header: Downstream Evaluation
- **What this cell does**: Lists downstream stages `(A)` Linear Probe, `(B)` Shallow Heads, `(C)` k-NN, `(D)` Label-efficiency, `(E)` Embeddings + Silhouette, and `(F)` Full fine-tune.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Roadmaps Cell 72.

### Cell 72 (Code) — Execute Complete Downstream Evaluation Suite (`Step 4`)
- **What this cell does**: Evaluates `ssl_models['SimCLR']` across all downstream probes using fresh `deepcopy(model)` copies, computes GFLOPs, plots confusion matrix and ROC curves, and prints the 17-class test `classification_report`.
- **Observed Output**:
  - **GFLOPs**: `0.114` (`0.11371` exact) per single `[1, 48, 400]` encoder pass.
  - **[A] Linear Probe**: C-sweep val accuracies: `C=0.001: 0.4612`, `C=0.01: 0.5478`, `C=0.1: 0.5908`, `C=1: 0.6067`, `C=10: 0.6110` (best `C=10.0`). Test result: **`Acc=0.6094`** (`0.609450`), **`F1=0.6086`** (`0.608557`), **`AUC=0.9466`** (`0.946604`), `t=126.9s`.
  - **[B] Shallow Heads (frozen features)**:
    - `MLP`: **`Acc=0.9010`** (`0.901050`), **`F1=0.9010`**, **`AUC=0.9969`**, `t=58.9s`
    - `SVM (LinearSVC)`: `Acc=0.5817`, `F1=0.5793`, `AUC=nan`, `t=341.8s`
    - `DTree`: `Acc=0.6758`, `F1=0.6778`, `AUC=0.8758`, `t=27.0s`
    - `RF`: `Acc=0.8991`, `F1=0.8989`, `AUC=0.9958`, `t=54.8s`
  - **[C] Cosine k-NN (L2-normalized embeddings)**:
    - `k=1`: **`Acc=0.9098`** (`0.909838`, `t=10.5s`) | `k=5`: `Acc=0.8875` (`t=8.5s`) | `k=20`: `Acc=0.8442` (`t=8.5s`)
  - **[D1] Label Efficiency — Linear Probe (`saga`, `C=1.0`, converged without warnings)**:
    - `1%` (`n=700`): `0.3840` | `5%` (`n=3,504`): `0.5266` | `10%` (`n=7,009`): `0.5640` | `25%` (`n=17,522`): `0.5929` | `50%` (`n=35,045`): `0.5984`
  - **[D2] Label Efficiency — Fine-Tune (unfrozen)**:
    - `1%` (`n=700`): early stop Ep `53` $\rightarrow$ `Acc=0.4831`, `F1=0.4850`, `AUC=0.8839` (`57.6s`)
    - `5%` (`n=3,504`): early stop Ep `49` $\rightarrow$ `Acc=0.7505`, `F1=0.7504`, `AUC=0.9775` (`75.4s`)
    - `10%` (`n=7,009`): early stop Ep `58` $\rightarrow$ `Acc=0.8404`, `F1=0.8402`, `AUC=0.9905` (`122.8s`)
    - `25%` (`n=17,522`): ran 100 epochs $\rightarrow$ `Acc=0.9239`, `F1=0.9238`, `AUC=0.9975` (`376.5s`)
    - `50%` (`n=35,045`): ran 100 epochs $\rightarrow$ `Acc=0.9562`, `F1=0.9561`, `AUC=0.9992` (`649.8s`)
  - **[E] Embedding Analysis**: Saved `pca_simclr.png`, `tsne_simclr.png`, `umap_simclr.png`; **`Silhouette score [SimCLR] = -0.0224`**.
  - **[F] Full Fine-Tune (`90:10`)**: Ran 100 epochs (`val_acc`: `0.9276` Ep 10 $\rightarrow$ `0.9864` Ep 90, `0.9857` Ep 100). Test result: **`Acc=0.9833`**, **`F1=0.9833`**, **`AUC=0.9999`** (`0.999879`), `t=1205.5s`. Saved `cm_simclr_90_10.png` and `roc_simclr_90_10.png`.
  - **Per-Class Classification Report (`8,762` test windows)**: Every gesture `G13`–`G29` scored between `0.97` F1 (`G16`, `G17`) and `1.00` F1 (`G15`), with overall accuracy, macro avg, and weighted avg all at `0.98`.
- **How to read & relate this output**:
  - Look at the huge `~30`-percentage-point jump between linear frozen heads (`LP=60.94%`, `SVM=58.17%`) and local/nonlinear frozen heads (`1-NN=90.98%`, `MLP=90.10%`, `RF=89.91%`): NT-Xent places augmented views of each recording window tightly together on the hypersphere (`1-NN = 90.98%`!), creating crisp **local** gesture neighborhoods even though **global** linear class separation (`60.94%`, Silhouette `-0.0224`) is hindered by cross-subject variance and by evaluating pre-projector (`encoder`) features.
  - Also notice `saga` in `[D1]` converged cleanly on SimCLR embeddings without any `ConvergenceWarning` (unlike BYOL), likely because SimCLR's contrastive feature distribution is more isotropic (confirmed by PCA variance explained `14.5%` vs BYOL's `28.9%`).

### Cell 73 (Markdown) — Section Header: Label-Efficiency Plot
- **What this cell does**: Displays `## Label-Efficiency Plot`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Precedes Cell 74.

### Cell 74 (Code) — Render Label-Efficiency Plot
- **What this cell does**: Calls `plot_label_efficiency(le_results, ft_le_results)` to draw SimCLR's frozen Linear Probe (`solid`) and unfrozen Fine-Tune (`dashed`) label-efficiency curves.
- **Observed Output**:
  - `Label-efficiency saved -> /kaggle/working/plots_ssl/label_efficiency.png`
- **How to read & relate this output**: Saves the dual-curve comparison later displayed in Cell 78.

### Cell 75 (Markdown) — Section Header: Final Summary & Full Report
- **What this cell does**: Displays `## Final Summary & Full Report`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Precedes `main()` definition (`Cell 76`) and invocation (`Cell 77`).

### Cell 76 (Code) — `main()` Reporting, Plot Regeneration & File Audit Function
- **What this cell does**: Defines `main()` across 15 structured sections (`SECTION 0`–`SECTION 15`): loads metric lists from memory (with CSV/JSON disk fallback), formats summary tables (GFLOPs, SSL wall time, Linear Probe, Shallow Heads, k-NN, Fine-Tune, LP-vs-FT delta, Label Efficiency, Silhouette score), regenerates plots 1–4, checks confusion matrix and ROC plot existence, prints the complete 9-row table (`Sec 13`), runs an output-file checklist (`Sec 14`), and prints the final summary (`Sec 15`).
- **Observed Output**: None (function definition only).
- **How to read & relate this output**: Sets up the reporting pipeline executed immediately in Cell 77.

### Cell 77 (Code) — Execute `main()` Summary Report
- **What this cell does**: Executes `main()` to display all aggregated metrics and verify saved artifacts.
- **Observed Output**:
  - `Results loaded from memory.` (`9` rows, `['SimCLR']`)
  - **Sec 2–3**: `GFLOPs = 0.1137`, `Wall Time = 13142.2 s (219.0 min)`.
  - **Sec 4–7**: Full 6-decimal metrics matching Cell 72: LP `0.609450`, MLP `0.901050`, SVM `0.581717`, DTree `0.675759`, RF `0.899110`, kNN-1 `0.909838`, kNN-5 `0.887469`, kNN-20 `0.844214`, Fine-Tune `0.983337` (AUC `0.999879`).
  - **Sec 8 (LP vs FT Gain)**: `LP Acc=0.6094`, `FT Acc=0.9833`, **`Acc Gain=+0.3739`**; `LP F1=0.6086`, `FT F1=0.9833`, **`F1 Gain=+0.3748`**.
  - **Sec 9**: Linear Probe LE (`1%: 0.3840`, `5%: 0.5266`, `10%: 0.5640`, `25%: 0.5929`, `50%: 0.5984`).
  - **Sec 10**: Silhouette `SimCLR = -0.0224 | (negative — overlapping clusters)`.
  - **Sec 12**: Regenerated `ssl_loss_curves.png`, `ssl_comparison.png`, `label_efficiency.png`, `pca_simclr.png`, `tsne_simclr.png`, `umap_simclr.png`; confirmed `cm_simclr_90_10.png` & `roc_simclr_90_10.png` `[EXISTS]`.
  - **Sec 14 (File Checklist)**: 8 files `[✓ EXISTS]` (`aug_recipe.json`, 6 plots, `simclr_encoder_frozen.pt`); 5 files `[✗ MISSING]` (`ssl_results.csv`, `label_efficiency.csv`, `full_report.json` which are never written to disk by the notebook, plus `cm_simclr_main.png` and `roc_simclr_main.png` due to Cell 72 naming them `*_90_10.png`).
  - **Sec 15**: Confirms `1D ResNet (564,608 params)`, `Feature dim: 128`, `SSL epochs: 250`, `Classes: 17 (G13–G29)`, `[✓] SimCLR`.
- **How to read & relate this output**: Serves as the canonical results summary referenced by [`../report.md`](../report.md) and flags the Section 14 checklist path discrepancy (`*_main.png` vs `*_90_10.png` and un-saved CSV/JSON outputs).

### Cell 78 (Code) — Inline Display of All Generated Plots
- **What this cell does**: Finds all `*.png` files inside `/kaggle/working/plots_ssl` sorted alphabetically and renders them inline in the notebook output via `IPython.display.Image`.
- **Observed Output**: `Found 8 plots` and 8 rendered PNG figures:
  1. `CM SIMCLR 90 10` (`cm_simclr_90_10.png`): Crisp dark diagonal across all 17 gestures (`415/415` on `G15`, `488/490` on `G18`, `464/470` on `G13`, `641/646` on `G24`; normalized diagonal `0.96`–`1.00`). Largest off-diagonal confusion is `G17 -> G16` (`16` windows, normalized `0.04`), followed by `G16 -> G17` (`8`), `G20 -> G19` (`8`), and `G25 -> G24` (`7`).
  2. `LABEL EFFICIENCY` (`label_efficiency.png`): Solid Linear Probe curve climbs from `0.384` (`1%`) and plateaus near `0.598` (`50%`); dashed Fine-Tune curve starts higher (`0.483` at `1%`) and rises steeply to `0.956` (`50%`).
  3. `PCA SIMCLR` (`pca_simclr.png`): First two principal components capture only **`14.5%`** of variance, showing an isotropic, roughly circular scatter cloud spanning `[-7, +8] × [-6, +9]` with all 17 colors broadly distributed—consistent with NT-Xent's uniformity objective spreading representations across all embedding axes.
  4. `ROC SIMCLR 90 10` (`roc_simclr_90_10.png`): All 17 OvR ROC curves hug the `(0, 1)` upper-left corner with every legend item reporting `AUC=1.00`.
  5. `SSL COMPARISON` (`ssl_comparison.png`): Grouped bars showing the large gap between `linear_probe` (`~0.61` Acc/F1, `~0.95` AUC) and `fine_tune` (`~0.98` Acc/F1, `1.00` AUC).
  6. `SSL LOSS CURVES` (`ssl_loss_curves.png`): Smooth NT-Xent decay from `~1.92` (`Train`) / `~1.49` (`Val`) at Epoch 0 down to `~0.125` by Epoch 250, with Train and Val curves practically indistinguishable after Epoch 10.
  7. `TSNE SIMCLR` (`tsne_simclr.png`): Forms a rich mosaic of numerous tiny, tight local sub-clusters/filaments scattered across `[-50, +58] × [-65, +65]`. Within small local neighborhoods, identical gesture colors frequently cluster tightly together (explaining `1-NN = 90.98%`), even though same-gesture sub-clusters appear in multiple distant regions across subjects.
  8. `UMAP SIMCLR` (`umap_simclr.png`): Shows curved local chains and small fragmented sub-clusters where local points share colors while global clusters remain multi-modal across subjects (`Silhouette = -0.0224`).
- **How to read & relate this output**: The PCA (`14.5%` variance), t-SNE, and UMAP plots visually tie together every metric in Cell 72: SimCLR spreads information evenly across dimensions (uniformity) and groups locally similar windows tightly (yielding `90.98%` 1-NN and `90.10%` MLP accuracy), while cross-subject multi-modality prevents a single global linear hyperplane (`60.94%`) from separating gestures until fine-tuning unifies the sub-clusters (`98.33%`).

---

## 4. Important Notes, Caveats & Gotchas

1. **Hardcoded Kaggle Paths**:
   - `Config` expects `/kaggle/input/...` and `/kaggle/working/...`. Running outside Kaggle requires editing `_find_kaggle_input()` and `KAGGLE_WORKING` in Cell 5.
2. **Window-Level Stratified Split & 50% Overlap Leakage Risk**:
   - Sliding windows (`400` samples, stride `200`) overlap adjacent neighbors by **50%** (`100 ms`).
   - Cell 56 partitions windows randomly via `StratifiedShuffleSplit` stratified only by gesture label—not grouped by subject or repetition. Neighboring overlapping windows from the same gesture repetition can therefore appear across `train`, `val`, and `test`, making `Fine-Tune` (`98.33%`) and especially `1-NN` (`90.98%`) substantially easier than unseen-subject (LOSO) or unseen-trial evaluation.
3. **Effective Contrastive Batch vs. Gradient Accumulation (`Cell 26` & `Cell 62`)**:
   - `SSL_BATCH = 256` with `SSL_ACCUM = 4` produces an effective optimizer batch size of `1,024` for weight updates, **but** `_nt_xent` runs independently inside each `256`-window forward pass. Thus SimCLR optimizes over `510` in-batch negatives per view rather than `2,046`, which may slightly limit contrastive hardness compared to true `1,024`-batch all-gather training.
4. **Frozen vs. Fine-Tuned Geometry (`1-NN = 90.98%` vs. `LP = 60.94%`)**:
   - Evaluating `encoder(x)` (before the 2-layer MLP projector) gives `1-NN = 90.98%`, `MLP = 90.10%`, and `RF = 89.91%`, yet `Linear Probe = 60.94%` and `Silhouette = -0.0224`. Gesture classes form multiple subject-conditioned sub-clusters rather than 17 single linearly separable blobs; nonlinear heads or fine-tuning easily resolve those sub-clusters, while a single linear layer cannot.
5. **Notebook Code Quirks & Anomalies Observed**:
   - **No early stopping in SSL pre-training (`Cell 26`)**: `SSLTrainer.fit` increments `pat` without any `break` check, so pre-training always executes all `250` epochs (`~3.65 hours`).
   - **Section 14 checklist mismatches (`Cell 77`)**: `main()` checks for `ssl_results.csv`, `label_efficiency.csv`, `full_report.json` (none of which are written to disk) and `cm_simclr_main.png` / `roc_simclr_main.png` (whereas Cell 72 writes `cm_simclr_90_10.png` and `roc_simclr_90_10.png`), causing 5 `[✗ MISSING]` flags despite complete execution.
   - **Section 9 omits Fine-Tune Label Efficiency**: `main()` Section 9 prints only `le_results` (Linear Probe LE), though `ft_le_results` (Fine-Tune LE) was computed in Cell 72 and rendered in `label_efficiency.png`.
   - **Unused projector parameters in `fine_tune` (`Cell 43`)**: `fine_tune` passes `model.parameters()` (including `self.projector`) to `Adam`, though `model.encode(xb)` only calls `self.encoder(xb)`, leaving `projector` gradients zero.
6. **Compute, RAM, and Disk Requirements**:
   - Total Kaggle Tesla T4 runtime: `17,629.2 s` (~4 h 54 min), including `13,142.2 s` (~3 h 39 min) for 250-epoch SimCLR pre-training (slightly slower than BYOL due to dual `strong` augmentations with two CPU FFT/iFFT frequency masks per sample).
   - Disk usage in `/kaggle/working/splits/`: `~6.73 GB` for `X_raw.npy` + `~6.73 GB` for normalized splits (`X_tr_n.npy`, `X_vl_n.npy`, `X_te_n.npy`), read lazily via `np.memmap`.
7. **Reproducibility**:
   - `SEED = 42` seeds Python, NumPy, PyTorch, and CUDA; however, exact determinism is not enforced (`cudnn.deterministic` is unset, and multi-worker `Aug` RNG + `TSNE`/`UMAP` can vary across hardware).

---

## 5. Summary of Results & Related Files

### Complete Results Summary (`SimCLR v1` + `ResNet1D`, `90:10` Split, `8,762` Test Windows)

| Evaluation / Probe | Accuracy | Precision (W) | Recall (W) | F1 (W) | ROC-AUC (W) | Wall Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Linear Probe** (`C=10.0`, frozen) | 0.6095 | 0.6095 | 0.6095 | 0.6086 | 0.9466 | 126.9 |
| **Shallow MLP** (`256, 128`, frozen) | **0.9011** | **0.9020** | **0.9011** | **0.9010** | **0.9969** | 58.9 |
| **Shallow SVM** (`LinearSVC`, frozen) | 0.5817 | 0.5821 | 0.5817 | 0.5793 | — (`NaN`) | 341.8 |
| **Shallow Decision Tree** (`depth=20`, frozen) | 0.6758 | 0.6837 | 0.6758 | 0.6778 | 0.8758 | 27.0 |
| **Shallow Random Forest** (`100 trees`, frozen) | 0.8991 | 0.8998 | 0.8991 | 0.8989 | 0.9958 | 54.8 |
| **Cosine k-NN (`K=1`, frozen)** | **0.9098** | — | — | — | — | 10.5 |
| **Cosine k-NN (`K=5`, frozen)** | 0.8875 | — | — | — | — | 8.5 |
| **Cosine k-NN (`K=20`, frozen)** | 0.8442 | — | — | — | — | 8.5 |
| **Full Fine-Tune (unfrozen)** | **0.9833** | **0.9834** | **0.9833** | **0.9833** | **0.9999** | 1,205.5 |

**Label-Efficiency Summary (`1%`–`50%` of `70,091` Training Windows)**

| Labeled % (`n`) | Linear Probe Acc (Frozen) | Fine-Tune Acc (Unfrozen) | Fine-Tune F1 (W) | Fine-Tune AUC |
| :---: | :---: | :---: | :---: | :---: |
| `1%` (`700`) | 0.3840 | 0.4831 | 0.4850 | 0.8839 |
| `5%` (`3,504`) | 0.5266 | 0.7505 | 0.7504 | 0.9775 |
| `10%` (`7,009`) | 0.5640 | 0.8404 | 0.8402 | 0.9905 |
| `25%` (`17,522`) | 0.5929 | 0.9239 | 0.9238 | 0.9975 |
| `50%` (`35,045`) | 0.5984 | 0.9562 | 0.9561 | 0.9992 |

- **SSL Pre-training Wall Time**: `13,142.2 s` (`219.0 min`) | **Encoder Compute**: `0.1137 GFLOPs` | **Silhouette Score**: `-0.0224`

### Related Project Files
- **Task 4 Aggregate Report**: [`../report.md`](../report.md)
- **Supervised Baselines (Task 2)**: [`../../Task_2/README.md`](../../Task_2/README.md)
- **Sibling `ResNet1D` SSL Notebooks**:
  - [`BYOL(90_10).ipynb`](./BYOL(90_10).ipynb) ([Study Notes](./BYOL(90_10).md))
  - [`SimCLRv2(90_10).ipynb`](./SimCLRv2(90_10).ipynb)
  - [`TNC(90_10).ipynb`](./TNC(90_10).ipynb)
- **Cross-Backbone Sibling Folders**:
  - [`../SSL_With_CustomCNN/SimCLRv1_CustomCNN_(90_10).ipynb`](../SSL_With_CustomCNN/SimCLRv1_CustomCNN_(90_10).ipynb)
  - [`../SSL_With_DNN/SimCLRv1_DNN_(90_10).ipynb`](../SSL_With_DNN/SimCLRv1_DNN_(90_10).ipynb)
  - [`../SSL_with_patchTST/ssl-patchtst-90-10-pt1.ipynb`](../SSL_with_patchTST/ssl-patchtst-90-10-pt1.ipynb)
