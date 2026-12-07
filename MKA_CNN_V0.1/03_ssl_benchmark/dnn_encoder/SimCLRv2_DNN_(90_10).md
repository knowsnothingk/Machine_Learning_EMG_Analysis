# Study Notes: `SimCLRv2_DNN_(90_10).ipynb`

| Field | Details |
| :--- | :--- |
| **Notebook** | [`SimCLRv2_DNN_(90_10).ipynb`](./SimCLRv2_DNN_(90_10).ipynb) |
| **Folder** | `Project_Code/SSL_Task4/SSL_With_DNN/` |
| **Dataset / Task** | NinaPro DB7 (22 subjects), Exercise B — 17 hand/wrist gestures (`G13`–`G29`, `restimulus` 13–29), 48 channels (12 sEMG + 36 ACC), 87,614 sliding windows `(48, 400)` |
| **Model / Backbone & SSL Method** | **Backbone**: `DNNBackbone` (`336 → 512 → 256 → 256 → 128`, **404,864** trainable params) on 6 hand-crafted time-domain features per channel (`RMS`, `MAV`, `MAVSLP`, `ZC`, `SSC`, `WL`) <br>**SSL Method**: **SimCLRv2** (NT-Xent contrastive loss, $\tau = 0.07$, symmetric `strong`/`strong` augmentations, 3-layer projection head `128 → 256 → 256 → 128`, `ft_proj_selector = 1` yielding **256-dim** downstream features; note `distill_fine_tune` is defined in Cell 19 but not invoked) |
| **Evaluation Split / Protocol** | Stratified random window-level **90:10** dev/test split further split by `VAL_FRAC = 0.1111` into **80% / 10% / 10%** (`70,091` train / `8,761` val / `8,762` test windows); 250 SSL pre-training epochs (effective batch 1,024); evaluated via Linear Probe, Shallow Heads (MLP, SVM, DTree, RF), k-NN ($k \in \{1, 5, 20\}$), Label Efficiency (`1%–50%` LP & FT), Embedding Analysis (PCA, t-SNE, UMAP, Silhouette), and Full Fine-Tuning (up to 100 epochs) |
| **Total Cells** | **80 cells** (`Cell 0` to `Cell 79`: 37 Markdown cells + 43 executed Code cells, displaying 8 output PNG plots in `Cell 79`) |
| **Execution Environment** | Kaggle Notebook, NVIDIA Tesla T4 GPU (`cuda`), Python `3.12.12`, Papermill `2.6.0` (total wall duration `18,746.49 s` ≈ `5.21 hours` on `2026-04-07`) |

---

## 1. Purpose of the Notebook

This notebook pre-trains and comprehensively evaluates a **SimCLRv2 (Chen et al., NeurIPS 2020)** self-supervised learning (SSL) pipeline using a **feature-engineered Deep Neural Network (`DNNBackbone`)** on **NinaPro Database 7 (DB7), Exercise B (17 hand/wrist gestures `G13`–`G29`)**.

### Why It Exists & How It Fits into `Project_Code/SSL_Task4/` and `CSE475_ML`
- **From Supervised Learning (`Task_2`) to Self-Supervised Learning (`SSL_Task4`)**: Earlier in `Project_Code/Task_2/DNN/`, a supervised feed-forward DNN trained directly on hand-crafted time-domain features achieved strong fully-labeled accuracy (`92.83%` on `90:10`), but required full gesture annotations during training. In real-world surface electromyography (sEMG) and prosthetics, collecting labeled data across many gestures and subjects is expensive, while unlabeled sensor streams are abundant.
- **Systematic 4-Method × 3-Backbone SSL Benchmark**: Within [`Project_Code/SSL_Task4/`](../report.md), the capstone team built a unified 80-cell SSL benchmarking framework and ran four SSL algorithms (**SimCLRv1**, **SimCLRv2**, **BYOL**, and **TNC**) across three encoder backbones (**`ResNet1D`**, **`CustomCNN`**, and **`DNN`**), alongside **PatchTST** experiments in [`SSL_with_patchTST/`](../SSL_with_patchTST/ssl-patchtst-90-10-pt1.ipynb). Because pre-training each SSL model takes ~3.7–6.7 hours on a Kaggle T4 GPU, each notebook sets one boolean flag (`RUN_SIMCLRV2 = True` here) while keeping the other three model definitions dormant in the same codebase.
- **Why SimCLRv2 on a DNN Backbone?**: SimCLRv2 improves upon SimCLRv1 by replacing the 2-layer projection head with a **3-layer non-linear projection MLP** (`128 → 256 → 256 → 128`) and keeping the **first intermediate projection layer (`ft_proj_selector = 1`, 256-dim)** for downstream tasks rather than throwing away the entire head. Pairing SimCLRv2 with `DNNBackbone` tests whether contrastive pre-training over classic Hudgins/time-domain sEMG+ACC descriptors can learn transferable representations without raw-waveform 1D convolutions.

### Main Outcome / Takeaway
- **SSL Pre-training**: Over **250 epochs** (`13,390.6 s` ≈ `223.2 min`), SimCLRv2 drives NT-Xent contrastive training loss down to `0.4536` (`87.72%` top-1 contrastive accuracy) and best validation loss to `0.2229` (`94.77%` val contrastive accuracy at epoch 230).
- **Frozen Representation Quality vs. Fine-Tuning**:
  - Frozen linear probes struggle (**`50.27%`** Logistic Regression accuracy, **`48.17%`** LinearSVC accuracy, and negative Silhouette score **`-0.1232`**), showing that the 17 gestures are **not linearly separable** in the frozen 256-dim SimCLRv2 DNN space.
  - Non-linear and local evaluators recover substantial structure on those same frozen features: **Random Forest achieves `73.85%`**, **2-layer MLP achieves `73.77%`**, and **1-NN (cosine) achieves `73.54%`**.
  - **Full end-to-end fine-tuning** lifts test accuracy by `+36.29` percentage points to **`86.57%`** (`0.8657` weighted F1, **`0.9951` OvR ROC-AUC**).
- **Cross-Architecture Context**: Per [`../report.md`](../report.md), SimCLRv2-DNN (`50.27%` LP / `86.57%` FT) outperforms SimCLRv1-DNN (`43.12%` LP) and BYOL-DNN (`33.75%` LP) on frozen linear probing, though all `DNN` SSL variants trail raw-waveform `ResNet1D` (`72.67%` LP / `98.21%` FT) and `CustomCNN` (`68.75%` LP / `98.36%` FT) by ~12–22 points because hand-crafted summary statistics discard fine temporal/spectral phase structure before learning begins.

---

## 2. Required Resources & Prerequisites (To Understand Every Cell & Output)

### Python Libraries & Frameworks
- **PyTorch (`torch`, `torch.nn`, `torch.nn.functional`, `torch.utils.data`, `torch.fft`)**: Neural network layers (`Linear`, `BatchNorm1d`, `ReLU`, `Dropout`), FFT-based frequency masking (`rfft`/`irfft`), custom `Dataset` subclasses over memory-mapped arrays, `Adam` optimizer, `LambdaLR` warmup, and `CosineAnnealingLR` decay.
- **SciPy (`scipy.io.loadmat`, `scipy.signal.resample_poly`)**: Reads MATLAB `.mat` files from NinaPro DB7 and resamples 148 Hz accelerometer channels up to 2000 Hz using rational polyphase filtering.
- **scikit-learn (`StratifiedShuffleSplit`, `StandardScaler`, `LogisticRegression`, `LinearSVC`, `DecisionTreeClassifier`, `RandomForestClassifier`, `MLPClassifier`, `KNeighborsClassifier`, `PCA`, `TSNE`, `sklearn.metrics`)**: Stratified window splitting, leakage-free Z-score feature scaling, downstream classifiers/probes, dimensionality reduction, and classification/clustering metrics.
- **UMAP (`umap-learn`)**: Optional manifold visualization (`HAS_UMAP = True` in this execution environment).
- **NumPy & Pandas**: Two-pass `numpy.lib.format.open_memmap` out-of-core array creation (`X_raw.npy`, `X_tr_n.npy`, etc.), sliding-window slicing, majority-vote labeling, and DataFrame summary formatting.
- **Matplotlib (`Agg` backend), Seaborn, `tqdm.auto`, `IPython.display`**: Non-interactive PNG plot generation during training/evaluation and inline display of saved PNG plots in the final cell.

### Dataset & Domain Concepts
- **NinaPro DB7 (Exercise B, Gestures `G13`–`G29`)**:
  - Recorded from **22 subjects** (20 intact-limbed + 2 transradial amputees) using 12 Delsys Trigno IM wireless sensors.
  - **48 total channels**: **12 sEMG channels** sampled at **2,000 Hz** + **36 accelerometer (ACC) channels** (3 axes × 12 sensors) originally sampled at **148 Hz** and upsampled to **2,000 Hz** (`EMG_CH = 12`, `ACC_CH = 36`).
  - **Exercise B** comprises 17 functional wrist and hand gestures (`restimulus` IDs `13` to `29`, remapped internally to `0`–`16` as `G13`–`G29`). Rest periods (`0`) and other exercises are discarded before windowing.
- **Sliding Window Segmentation**:
  - Continuous concatenated gesture samples per subject are segmented into **400-sample windows** (`200 ms` @ `2,000 Hz`) with a **200-sample stride** (`100 ms`), producing **50% overlap** between consecutive windows and **87,614 windows** of shape `(48, 400)`.
  - Each window's integer label is the majority class (`np.bincount(...).argmax()`) over its 400 time steps.
- **Hand-Crafted Time-Domain Feature Vector (Inside `DNNBackbone`)**:
  Unlike raw-waveform CNNs, `DNNBackbone` converts every `(B, 48, 400)` tensor into **7 deterministic scalars per channel** ($48 \times 7 = \mathbf{336}$ input features) on the fly inside `forward()`:
  1. **RMS** (Root Mean Square, 1 value): $\sqrt{\frac{1}{L}\sum_{t=0}^{L-1} x_t^2}$ — signal amplitude/power.
  2. **MAV** (Mean Absolute Value, 1 value): $\frac{1}{L}\sum_{t=0}^{L-1} |x_t|$ — average contraction intensity.
  3. **MAVSLP** (MAV Slope, 2 values): Divides the 400-sample window into `MAVSLP_SEGMENTS = 3` sub-segments of length `400 // 3 = 133`, computes MAV in each, and takes adjacent differences (`seg1 - seg0`, `seg2 - seg1`) to capture temporal trend.
  4. **ZC** (Zero Crossings, 1 value): Count of sign flips $x_t \cdot x_{t+1} < 0$ with amplitude jump $|x_t - x_{t+1}| \ge 10^{-8}$ — rough frequency proxy.
  5. **SSC** (Slope Sign Changes, 1 value): Count of local peaks/troughs where $(x_t - x_{t-1})(x_t - x_{t+1}) > 0$ and either neighbor difference $\ge 10^{-8}$.
  6. **WL** (Waveform Length, 1 value): $\sum_{t=0}^{L-2} |x_{t+1} - x_t|$ — cumulative signal complexity.
- **Data Augmentations (Weak vs. Strong Views)**:
  - **Weak**: Gaussian jitter ($\sigma=0.03$) + per-channel random amplitude scaling ($\pm 8\%$).
  - **Strong**: Gaussian jitter ($\sigma=0.05$) + per-channel scaling ($\pm 15\%$) + zero-padded time shift ($\pm 10\%$ of window) + contiguous time masking ($10\%$ zeroed) + channel dropout ($p=0.10$) + FFT frequency bin masking ($5\%$ bins zeroed).
  - Note: While Cell 8 describes the MoCo-v3/SimCLRv2 asymmetric weak/strong table (used by `mk_paired` / BYOL), Cell 65 explicitly passes **`aug1=Aug.strong, aug2=Aug.strong`** (symmetric strong augmentations, matching SimCLR Algorithm 1).
- **SSL Objectives Included in the Unified Notebook Template**:
  - **SimCLRv1**: Contrastive NT-Xent loss over two strong views through a 2-layer projector; downstream `encode(x)` discards the entire projector.
  - **SimCLRv2 (Active here)**: Contrastive NT-Xent loss (`T = 0.07`) over two strong views through a **3-layer projector** (`128 → 256 → 256 → 128`). During downstream evaluation, `ft_proj_selector = 1` keeps the first projection block (`Linear(128,256) → BN → ReLU`), yielding **256-dim embeddings**. Also implements a 2-phase `distill_fine_tune` helper (self-distillation with temperature $T_{\text{distill}} = 4.0$, unused in Cell 73).
  - **BYOL** *(dormant)*: Asymmetric online (encoder + projector + predictor) vs. stop-gradient EMA target network ($\tau: 0.996 \to 1.0$) using cosine regression without negative pairs.
  - **TNC** *(dormant)*: Temporal Neighbourhood Coding using a binary discriminator between temporally nearby positive windows ($\pm 5$ windows = $\pm 500\text{ ms}$) and non-neighboring negatives (`mc_sample = 5`).
  - **PatchTST** *(separate folder)*: Transformer-based masked patch modeling on time series (`SSL_with_patchTST/`).
- **Downstream Evaluation Suite (Probes & Fine-Tuning)**:
  - **Linear Probe (`LogisticRegression`)**: Sweeps $C \in \{10^{-3}, 10^{-2}, 0.1, 1.0, 10.0\}$ on `val` over standardized frozen embeddings, then retrains on `train+val` and evaluates on `test`.
  - **Shallow Heads**: Non-linear `MLPClassifier(256, 128)`, `LinearSVC`, `DecisionTreeClassifier(max_depth=20)`, and `RandomForestClassifier(n_estimators=100)` fit on frozen `train` embeddings.
  - **k-NN ($k = 1, 5, 20$)**: Cosine-similarity nearest-neighbor voting on L2-normalized frozen embeddings — measures local neighborhood purity without any trained classifier weights.
  - **Label Efficiency (`1%, 5%, 10%, 25%, 50%`)**: Measures downstream accuracy under limited labeled budgets for both frozen linear probes and unfrozen fine-tuning.
  - **Full Fine-Tuning**: Attaches `nn.Linear(256, 17)` and trains the entire encoder (`lr = 1e-4`) and head (`lr = 1e-3`) end-to-end with CosineAnnealingLR and early stopping.

### Evaluation Metrics & Output Reading Concepts
- **SSL Contrastive Loss (NT-Xent) & Top-1 Contrastive Accuracy**: With physical batch size `256`, there are `2N = 512` augmented views per batch (`1` positive partner + `510` negatives per anchor after masking self-similarity). Random chance loss is $\ln(511) \approx 6.236$ and random top-1 accuracy is $1/511 \approx 0.0020$. Falling loss and rising contrastive accuracy show the encoder+projector reliably matches augmented pairs of the same window against 510 distractors.
- **Accuracy / Weighted Precision, Recall, F1 / Macro Avg**: Weighted metrics account for class imbalance across the 17 gestures (`415` test samples in `G15` up to `647` in `G26`). In single-label multiclass classification, weighted Recall equals overall Accuracy.
- **OvR Weighted ROC-AUC**: Evaluates probability ranking across all 17 One-vs-Rest binary problems. Note that `LinearSVC` has no `predict_proba`, so its `roc_auc` is `NaN`.
- **Silhouette Score ($[-1, +1]$)**: Measures $\frac{b - a}{\max(a, b)}$ across Euclidean distances in frozen embedding space (where $a$ is mean intra-class distance and $b$ is mean nearest-other-class distance). Negative values (`-0.1232`) indicate that class clusters overlap globally (e.g., due to multi-subject sub-clusters), even when local 1-NN neighborhoods are fairly pure (`73.54%`).
- **Confusion Matrix & Per-Class ROC**: Reveals which specific gestures confuse with each other (e.g., `G19` vs. neighboring wrist/grasp gestures) and per-gesture AUC.

### Helpful External Reference Links
- [SimCLRv2 Paper — *Big Self-Supervised Models are Strong Semi-Supervised Learners* (Chen et al., NeurIPS 2020, arXiv:2006.10029)](https://arxiv.org/abs/2006.10029)
- [SimCLR v1 Paper — *A Simple Framework for Contrastive Learning of Visual Representations* (Chen et al., ICML 2020, arXiv:2002.05709)](https://arxiv.org/abs/2002.05709)
- [BYOL Paper — *Bootstrap Your Own Latent* (Grill et al., NeurIPS 2020, arXiv:2006.07733)](https://arxiv.org/abs/2006.07733)
- [TNC Paper — *Unsupervised Representation Learning for Time Series with Temporal Neighborhood Coding* (Tonekaboni et al., ICLR 2021, arXiv:2106.00750)](https://arxiv.org/abs/2106.00750)
- [NinaPro Official Portal (DB7 Documentation & Downloads)](https://ninapro.hevs.ch/)
- [PyTorch `torch.nn` Documentation](https://pytorch.org/docs/stable/nn.html) & [`torch.fft` Documentation](https://pytorch.org/docs/stable/fft.html)
- [scikit-learn User Guide (Linear Models, Trees, Ensembles, Manifold Learning, Metrics)](https://scikit-learn.org/stable/user_guide.html)
- [SciPy Signal Processing (`resample_poly`) Documentation](https://docs.scipy.org/doc/scipy/reference/signal.html)
- [NumPy `memmap` Documentation](https://numpy.org/doc/stable/reference/generated/numpy.memmap.html)

---

## 3. Complete Cell-by-Cell Explanation & Output Reading Guide

> Every cell from `Cell 0` to `Cell 79` is documented below in exact notebook order.

### Cell 0 (Markdown) — Section Header: Imports
- **What this cell does**: Renders the top-level Markdown heading `## Imports` introducing the environment setup cell.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Marks the beginning of the shared SSL pipeline template before Cell 1 imports libraries.

---

### Cell 1 (Code) — Library Imports, Backend Configuration & Environment Setup
- **What this cell does**:
  - Imports Python standard utilities (`os`, `gc`, `time`, `json`, `random`, `warnings`, `Path`, `deepcopy`, `gcd`), numerical/signal packages (`numpy`, `pandas`, `scipy.io`, `scipy.signal.resample_poly`), plotting tools (`matplotlib`, `seaborn`, `tqdm.auto`), PyTorch modules (`torch`, `nn`, `F`, `Dataset`, `DataLoader`, `Adam`, `CosineAnnealingLR`), and scikit-learn splitters, classifiers, projections (`PCA`, `TSNE`), and metrics.
  - Critically sets `matplotlib.use('Agg')` **before** importing `pyplot` so Matplotlib renders off-screen PNGs without needing a display server during long training runs.
  - Checks if `umap.UMAP` is installed (`HAS_UMAP`), suppresses Python warnings (`warnings.filterwarnings('ignore')`), sets `TF_CPP_MIN_LOG_LEVEL='3'` and `CUDA_MODULE_LOADING='LAZY'`, and applies `seaborn-v0_8-darkgrid` (fallback `ggplot`) with the `husl` palette.
- **Observed Output**:
  - C++/XLA stderr messages from Kaggle's preinstalled CUDA/TensorFlow environment (`Unable to register cuFFT factory`, `cuDNN factory`, `cuBLAS factory`, `computation placer already registered`).
  - `UMAP available.`
  - `Imports OK`
- **How to read & relate this output**: The XLA/CUDA factory warnings are harmless Kaggle container startup messages emitted when shared CUDA libraries initialize (because `os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')` runs *after* those environment hooks or only suppresses TF logs, not XLA C++ plugin registration). `UMAP available.` confirms Cell 51 will generate UMAP scatter plots in addition to PCA and t-SNE.

---

### Cell 2 (Markdown) — Section Header: Model Selection
- **What this cell does**: Renders `## Model Selection` to introduce the boolean experiment switches in Cell 3.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Separates boilerplate imports from the single-model run configuration.

---

### Cell 3 (Code) — SSL Method Toggle Flags
- **What this cell does**:
  - Defines four boolean flags controlling which SSL pre-training block (Cells 63, 65, 67, 69) executes:
    - `RUN_SIMCLR = False`
    - `RUN_SIMCLRV2 = True`
    - `RUN_BYOL = False`
    - `RUN_TNC = False`
  - Collects active flags into `selected` and raises a `ValueError` if none are `True`.
- **Observed Output**:
  - `Selected models: ['SimCLRv2']`
- **How to read & relate this output**: Confirms that only **SimCLRv2** will train and enter `ssl_models` in this notebook run, while SimCLR v1, BYOL, and TNC remain defined in memory (Cells 17, 21, 23, 25) and are skipped during training.

---

### Cell 4 (Markdown) — Section Header: Configuration
- **What this cell does**: Renders `## Configuration` before defining paths and hyperparameters.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Signals the global hyperparameter definition block.

---

### Cell 5 (Code) — Dataset Auto-Discovery, Global `Config`, Seeds & Directories
- **What this cell does**:
  - Defines `_find_kaggle_input()`, which recursively searches `/kaggle/input` up to depth 5 for any directory containing `subject_*` subfolders; if `/kaggle/input` does not exist or no match is found, falls back to `/kaggle/input/ninapro-db7/Dataset`.
  - Defines `Config` holding all paths (`/kaggle/working/ckpts_ssl`, `cache_exB`, `splits`, `plots_ssl`, `results_ssl`), dataset settings (`SUBJECTS = 1..22`, `EMG_FS = 2000`, `ACC_FS = 148`, `LBL_KEY = 'restimulus'`, `GESTURE_MIN = 13`, `GESTURE_MAX = 29`, `N_CLASSES = 17`, `EMG_CH = 12`), windowing (`WIN_MS = 200` → `WIN_SAMPLES = 400`, `STEP_MS = 100` → `STEP_SAMPLES = 200`), encoder/SSL dims (`BASE_FILTERS = 64` [unused by DNN], `FEAT_DIM = 128`, `PROJ_DIM = 128`, `PRED_DIM = 256`, `TEMPERATURE = 0.07`), DNN settings (`ZC_SSC_THRESHOLD = 1e-8`, `MAVSLP_SEGMENTS = 3`, `DNN_HIDDEN = [512, 256, 256]`, `DNN_DROPOUT = 0.20`), SSL training (`SSL_EPOCHS = 250`, `SSL_BATCH = 256`, `SSL_ACCUM = 4` → effective batch `1024`, `SSL_LR = 3e-4`, `SSL_WARMUP = 10`, `SSL_WD = 1e-4`), fine-tuning (`FT_EPOCHS = 100`, `FT_BATCH = 256`, `FT_LR = 1e-3`, `FT_WD = 1e-4`, `FT_PATIENCE = 15`), and split proportions (`TEST_FRAC = 0.10`, `VAL_FRAC = round(0.10 / 0.90, 4) = 0.1111`).
  - Seeds Python `random`, `numpy`, and `torch` (`SEED = 42`), selects `cuda` if available, and creates the 5 working directories.
- **Observed Output**:
  - `Device      : cuda`
  - `Window      : 400 samples  (200 ms @ 2000 Hz)`
  - `Classes     : 17  (G13-G29)`
  - `SSL epochs  : 250`
- **How to read & relate this output**: Confirms GPU acceleration is active (`cuda`), each input window contains 400 time samples (`200 ms`), 17 gesture classes will be predicted, and pre-training runs for 250 epochs. Notice `VAL_FRAC = 0.1111` of the remaining 90% equals `10%` of the total dataset, producing an `80% / 10% / 10%` train/val/test split under the `"90:10"` label.

---

### Cell 6 (Markdown) — Section Header: Data Loading & Windowing
- **What this cell does**: Renders `## Data Loading & Windowing`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces the preprocessing and out-of-core memmap windowing classes in Cell 7.

---

### Cell 7 (Code) — `EMGPreprocessor` and `DataManager` Classes
- **What this cell does**:
  - **`EMGPreprocessor`**:
    - `_key(data, names)`: Case-insensitive key matcher for `.mat` dictionaries (`emg`, `acc`/`glove`, `restimulus`/`stimulus`/`label`/`labels`).
    - `load(mat_path)`: Loads `emg` (`float32`) and `labels` (`int32`). If `acc` exists and differs in length from `emg`, upsamples `acc` from `148 Hz` via `scipy.signal.resample_poly(acc, up // g, dn // g, axis=0)` where `up = round(len(emg) / len(acc) * 148)` and `dn = 148`, then crops or zero-pads to match `len(emg)`. Truncates all arrays to `min(len(emg), len(labels))` and filters strictly to `(labels >= 13) & (labels <= 29)`.
  - **`DataManager`**:
    - `load_all()`: Loops over `S01`–`S22`, checks `/kaggle/working/cache_exB/subj_{sid:02d}_exB.npz`, or loads and stacks `.mat` files from each subject folder and writes a compressed `.npz` cache, returning `(available, n_acc_ch)`.
    - `build_windows_to_disk(subjects, n_acc_ch)`: Checks for existing `X_raw.npy`, `y_raw.npy`, `X_meta.npy` in `splits/`. If absent, runs **Pass 1/2** to sum `max(0, (len(emg) - 400) // 200 + 1)` across subjects, opens writeable `open_memmap` files of shape `(total_wins, n_ch, 400)` (`float32`), `(total_wins,)` (`int64`), and `(total_wins, 2)` (`int64`, storing `[subject_id, sample_offset]`), then runs **Pass 2/2** concatenating `[emg, acc]`, transposing each window `seg.T` to `(C, 400)`, and assigning majority-vote label `np.bincount(lbls - 13, minlength=17).argmax()`. Trims if `actual < total_wins`.
- **Observed Output**:
  - `Data classes defined.`
- **How to read & relate this output**: Defines the lazy-RAM data pipeline executed later in Cells 53 and 55. Note that filtering out `restimulus == 0` before sliding windows concatenates separate gesture repetitions continuously per subject.

---

### Cell 8 (Markdown) — Augmentation Recipe Table
- **What this cell does**: Documents the six time-series augmentations in a Markdown table comparing **Weak view** vs. **Strong view** parameters and physiological rationales (noise, gain drift, onset shift, dropout, electrode lift-off, frequency interference), noting the MoCo-v3/SimCLR-v2 convention and export to `results_ssl/aug_recipe.json`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Provides the conceptual specification implemented in Cell 9. (Remember that Cell 65 overrides both views to `strong` for SimCLRv2, whereas the weak/strong split is used by `mk_paired` / BYOL.)

---

### Cell 9 (Code) — `Aug` Augmentation Pipeline & Recipe Export
- **What this cell does**:
  - Implements `Aug` with `RECIPE` dict and 6 static PyTorch tensor transforms operating on single windows `(C, T)` (or batches `(..., C, T)`):
    - `jitter(x, s)`: Adds Gaussian noise `s * torch.randn_like(x)`.
    - `scale(x, s)`: Multiplies each channel independently by `1.0 + s * randn(C, 1)`.
    - `time_shift(x, frac=0.10)`: Shifts signal left or right by `k ∈ [-40, +40]` samples, filling vacated edges with `0.0`.
    - `time_mask(x, frac=0.10)`: Zeroes a contiguous slice of `40` samples across all channels.
    - `freq_mask(x, frac=0.05)`: Computes real FFT (`torch.fft.rfft`, `F = 201` frequency bins), zeroes `max(1, int(0.05 * 201)) = 10` contiguous frequency bins, and transforms back via `irfft(..., n=400)`.
    - `chan_drop(x, p=0.10)`: Independently zeroes entire channels with probability `0.10`.
  - Composes `"weak"` (`jitter`, `scale`) and `"strong"` (`jitter`, `scale`, `time_shift`, `time_mask`, `chan_drop`, `freq_mask`) via `Aug.weak` / `Aug.strong`.
  - Writes `Aug.RECIPE` to `/kaggle/working/results_ssl/aug_recipe.json`.
- **Observed Output**:
  - `Augmentation recipe saved -> /kaggle/working/results_ssl/aug_recipe.json`
  - `WEAK  view : ['jitter', 'scale']`
  - `STRONG view: ['jitter', 'scale', 'time_shift', 'time_mask', 'chan_drop', 'freq_mask']`
  - `Augmentations defined.`
- **How to read & relate this output**: Confirms `aug_recipe.json` was successfully written to disk (checked later in `main()` Section 14) and lists the exact transforms applied during SimCLRv2 view generation.

---

### Cell 10 (Markdown) — Memory-Efficient Datasets Overview
- **What this cell does**: Explains that `MemmapDS` classes read directly from `numpy.memmap` arrays so only requested batches page into RAM instead of loading the ~6.7 GB dataset at once.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Prepares the reader for Cell 11's PyTorch `Dataset` wrappers.

---

### Cell 11 (Code) — `MemmapDS`, `LabeledMemmapDS`, `PairedViewMemmapDS` & Worker Init
- **What this cell does**:
  - `MemmapDS`: Opens `x_path` and `y_path` in read-only memory-mapped mode (`mmap_mode='r'`). Provides `_worker_init()` and `_worker_init_fn(worker_id)` so spawned DataLoader workers reopen independent file mappings cleanly. `_get_xy(i)` slices a single `(48, 400)` float32 tensor and integer label `y`.
  - `LabeledMemmapDS`: Returns `(x, torch.tensor(y, dtype=torch.long))` for linear probing, feature extraction, and supervised fine-tuning.
  - `PairedViewMemmapDS`: Discards `y` and returns `(self.aug1(x), self.aug2(x))` (defaulting to `Aug.weak`, `Aug.strong`, overridable via arguments).
- **Observed Output**:
  - `Memory-efficient dataset classes defined.`
- **How to read & relate this output**: Guarantees low host RAM footprint throughout SSL pre-training and downstream evaluation.

---

### Cell 12 (Markdown) — Section Header: Backbone: DNN
- **What this cell does**: Renders `## Backbone: DNN` noting that this backbone is shared across all four SSL methods.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cells 13–14, which distinguish the `SSL_With_DNN` folder from `SSL_With_ResNet1D` and `SSL_With_CustomCNN`.

---

### Cell 13 (Code) — Vectorized GPU Feature Extraction (`_extract_features_torch`)
- **What this cell does**:
  - Defines `_extract_features_torch(x, n_segments=3, T=1e-8)` taking a PyTorch tensor `(B, C, L)` (here `(B, 48, 400)`):
    1. `rms`: $\sqrt{\text{mean}(x^2)}$ over time → `(B, C)`.
    2. `mav`: $\text{mean}(|x|)$ over time → `(B, C)`.
    3. `mavslp`: Splits `L=400` into `n_segments=3` chunks of `seg = 400 // 3 = 133` samples (samples `0..398`, dropping the final 1 sample `399`), computes segment MAVs `(B, C, 3)`, and calls `torch.diff(..., dim=-1)` → `(B, C, 2)`.
    4. `zc`: Counts adjacent sign changes `(x[..., :-1] * x[..., 1:]) < 0` whose step magnitude `|x[t] - x[t+1]| >= 1e-8` → `(B, C)`.
    5. `ssc`: Counts local extrema `(x[k] - x[k-1]) * (x[k] - x[k+1]) > 0` where at least one adjacent difference has magnitude `>= 1e-8` → `(B, C)`.
    6. `wl`: $\sum |x[t+1] - x[t]|$ → `(B, C)`.
  - Concatenates the 7 descriptors channel-by-channel (`[rms, mav, mavslp[0], mavslp[1], zc, ssc, wl]` for `c = 0..47`) to produce `(B, 336)`.
- **Observed Output**: None (function definition cell).
- **How to read & relate this output**: Running feature extraction **inside** PyTorch rather than pre-computing features on disk allows `Aug.weak`/`Aug.strong` time-domain augmentations to perturb raw `(48, 400)` signals dynamically during SSL pre-training before features are computed.

---

### Cell 14 (Code) — `DNNBackbone` and Shared `mlp` Helper
- **What this cell does**:
  - Defines `DNNBackbone(n_channels, feat_dim=128, hidden=[512, 256, 256], dropout=0.20, n_segments=3, T=1e-8)`:
    - Computes `n_feat = n_channels * (2 + (3 - 1) + 3) = 48 * 7 = 336`.
    - Builds 3 hidden blocks: `336 → 512`, `512 → 256`, `256 → 256`, each `Linear → BatchNorm1d → ReLU(inplace=True) → Dropout(0.20)`.
    - Appends output projection `Linear(256, 128) → BatchNorm1d(128)` (no ReLU or Dropout).
    - Initializes all `Linear` weights with `kaiming_uniform_(..., mode='fan_in', nonlinearity='relu')` and biases to `0`.
    - `forward(x)` calls `_extract_features_torch(x, ...)` then `self.net(feats)`.
    - `count_params()` returns `sum(p.numel() for p in self.parameters() if p.requires_grad)` = `404,864` (`173,568 + 131,840 + 66,304 + 33,152`).
  - Defines `mlp(in_d, hid_d, out_d)`: `Linear → BatchNorm1d → ReLU → Linear` (used by `SimCLR`).
- **Observed Output**:
  - `DNNBackbone defined.`
- **How to read & relate this output**: Establishes the exact 404,864-parameter encoder backbone printed in Cells 65 and 78. Notice `self.T = T or Config.ZC_SSC_THRESHOLD` and `dropout = dropout or Config.DNN_DROPOUT` use Python `or`, so passing `0.0` would revert to defaults (harmless here since defaults are used).

---

### Cell 15 (Markdown) — Section Header: SSL Model Definitions
- **What this cell does**: Renders `## SSL Model Definitions`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Groups all four SSL model classes (Cells 16–25).

---

### Cell 16 (Markdown) — Subsection Header: SimCLR
- **What this cell does**: Renders `### SimCLR`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces the SimCLR v1 model class in Cell 17.

---

### Cell 17 (Code) — `SimCLR` (v1) Model Definition (Inactive Here)
- **What this cell does**:
  - Defines `SimCLR(n_ch, feat_dim=128, proj_dim=128, temp=0.07)` using `DNNBackbone(n_ch, 128)` and 2-layer `mlp(128, 256, 128)`.
  - `_nt_xent(z1, z2)` L2-normalizes `cat([z1, z2])` (`[2N, 128]`), computes cosine similarity divided by `0.07` (`[2N, 2N]`), masks the diagonal with `-1e9`, computes `CrossEntropyLoss` targeting the positive view index (`i ↔ i+N`), and tracks top-1 contrastive accuracy.
  - `encode(x)` returns `self.encoder(x)` (128-d), discarding the projector.
- **Observed Output**:
  - `SimCLR v1 defined.`
- **How to read & relate this output**: Included as part of the shared template, though skipped in Cell 63 because `RUN_SIMCLR = False`.

---

### Cell 18 (Markdown) — Subsection Header: SimCLRv2
- **What this cell does**: Renders `### SimCLRv2`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces the active SSL model class in Cell 19.

---

### Cell 19 (Code) — `SimCLRv2` Model Definition & `distill_fine_tune` Helper (Active Model)
- **What this cell does**:
  - Defines `SimCLRv2(n_ch, feat_dim=128, proj_dim=128, temp=0.07, ft_proj_selector=1)`:
    - `self.encoder = DNNBackbone(n_ch, 128)` (`404,864` params).
    - **3-layer Projection Head (`self.proj_layers` as `nn.ModuleList`)** with `hid = 256`:
      - Block 0: `Linear(128, 256) → BatchNorm1d(256) → ReLU(inplace=True)`
      - Block 1: `Linear(256, 256) → BatchNorm1d(256) → ReLU(inplace=True)`
      - Block 2: `Linear(256, 128) → BatchNorm1d(128)` (no final ReLU, per Chen et al. 2020b).
    - `forward(x1, x2)`: Encodes both views, runs all 3 projection blocks, and returns `_nt_xent(z1, z2)` `(loss, acc)` with temperature `0.07`.
    - **`encode(x)`**: Because `self.ft_proj_selector == 1` (paper Section 3 default), runs `h = self.encoder(x)` and returns the output **after `proj_layers[0]`** — a **256-dimensional** vector (`Linear(128, 256) → BN → ReLU`), rather than the 128-dim encoder output (`ft_proj_selector == 0`).
    - **`distill_loss(student_logits, teacher_logits, T_distill=4.0)`**: Computes temperature-scaled KL divergence `F.kl_div(log_softmax(student/T), softmax(teacher/T).detach(), reduction='batchmean') * T^2`.
  - Also defines **`distill_fine_tune(...)`**, a 2-phase knowledge-distillation fine-tuner (Phase 1: 10-epoch linear head warmup on frozen teacher; Phase 2: joint student fine-tuning with `(1 - λ_d)*CE + λ_d*KD`, `λ_d=0.5`, `T=4.0`). Note: this function is **not called** in Cell 73; standard `fine_tune(...)` is used instead.
- **Observed Output**:
  - `SimCLRv2 defined.`
- **How to read & relate this output**: Paying attention to `ft_proj_selector=1` explains why `SimCLRv2` produces **256-dim** embeddings (`fd = 256` in Cell 73) and **`0.000871` GFLOPs** (`0.0009` rounded in Section 2 of Cell 78), slightly higher than `DNNBackbone`'s `0.000805` GFLOPs alone.

---

### Cell 20 (Markdown) — Subsection Header: BYOL
- **What this cell does**: Renders `### BYOL`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces the dormant BYOL model definition in Cell 21.

---

### Cell 21 (Code) — `BYOL` Model Definition (Inactive Here)
- **What this cell does**:
  - Defines `_byol_proj_mlp` (`Linear→BN→ReLU→Linear→BN`), `_byol_pred_mlp` (`Linear→BN→ReLU→Linear`), and `BYOL(n_ch, feat_dim=128, proj_dim=128, pred_dim=64, ema_base=0.996)`.
  - Maintains an online encoder+projector+predictor and a frozen EMA target encoder+projector updated via cosine schedule `_cosine_tau()` from `0.996` to `1.0`. Uses symmetric loss `2 - 2*cos(p, z.detach())` without negative pairs.
- **Observed Output**:
  - `BYOL defined.`
- **How to read & relate this output**: Template definition skipped in Cell 67 (`RUN_BYOL = False`).

---

### Cell 22 (Markdown) — Subsection Header: TNCTemporalDS
- **What this cell does**: Renders `### TNCTemporalDS`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces the temporal neighborhood dataset in Cell 23.

---

### Cell 23 (Code) — `TNCTemporalDS` Dataset Definition (Inactive Here)
- **What this cell does**:
  - Defines `TNCTemporalDS(Dataset)` for Temporal Neighbourhood Coding. Maps split indices via `X_meta.npy` to `(subject_id, sample_offset)`, builds per-subject sorted offset indices, locates positive temporal neighbors within `±delta_steps * STEP_SAMPLES` using `np.searchsorted`, draws `mc_sample` non-neighbor negatives from the same subject (or rest of split if needed), and returns augmented `(x_anchor, x_pos, x_negs)`.
- **Observed Output**:
  - `TNCTemporalDS defined.`
- **How to read & relate this output**: Template dataset unused in this notebook because `RUN_TNC = False` in Cell 3/69.

---

### Cell 24 (Markdown) — Subsection Header: TNC — Temporal Neighbourhood Coding
- **What this cell does**: Renders `### TNC — Temporal Neighbourhood Coding`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces the `TNC` class in Cell 25.

---

### Cell 25 (Code) — `TNC` Model Definition (Inactive Here)
- **What this cell does**:
  - Defines `TNC(n_ch, feat_dim=128, mc_sample=5, debiased=False, tau_plus=0.05)` combining `DNNBackbone(n_ch, 128)` with a discriminator MLP (`256 → 512 → ReLU → Dropout(0.5) → 1`) distinguishing positive temporal neighbors from `mc_sample` negatives via binary log-loss (and optional debiased negative weighting).
- **Observed Output**:
  - `TNC defined.`
- **How to read & relate this output**: Template class skipped in Cell 69 (`RUN_TNC = False`).

---

### Cell 26 (Markdown) — Section Header: SSL Trainer
- **What this cell does**: Renders `## SSL Trainer`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces the unified SSL training loop in Cell 27.

---

### Cell 27 (Code) — `SSLTrainer` Unified Pre-training Engine
- **What this cell does**:
  - Defines `SSLTrainer(model, name)`:
    - `_step(loader, opt=None, accum_steps=1)`: Unpacks arbitrary-length tuples `inputs = [b.to(DEVICE) for b in batch]` and calls `self.model(*inputs)` returning `(loss, acc)`. During training, scales gradients by `1 / accum_steps` and steps Adam (plus `_ema_update()` if defined) every `4` micro-batches or at epoch end (`effective batch = 256 × 4 = 1024`).
    - `fit(tr_dl, val_dl=None)`: Uses `Adam(lr=3e-4, weight_decay=1e-4)` with a 10-epoch linear warmup `LambdaLR` (`0.1 → 1.0`) followed by `CosineAnnealingLR` over `240` epochs down to `1e-6`. Logs metrics every 10 epochs, saves best checkpoint to `/kaggle/working/ckpts_ssl/<name>.pt` whenever `val_loss` improves (runs all 250 epochs without early-stop breaking), reloads the best checkpoint at completion, and exports the encoder weights (`self.model.encoder.state_dict()`) to `<name>_encoder_frozen.pt`.
- **Observed Output**:
  - `SSLTrainer defined.`
- **How to read & relate this output**: Drives Cell 65 (`SimCLRv2` pre-training). Notice `simclrv2_encoder_frozen.pt` saves `self.model.encoder.state_dict()`, while `ssl_models['SimCLRv2']` retains the full `SimCLRv2` object (including `proj_layers[0]`) in memory for downstream evaluation.

---

### Cell 28 (Markdown) — Section Header: Downstream Evaluation Functions
- **What this cell does**: Renders `## Downstream Evaluation Functions`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Groups Cells 29–44 implementing all downstream evaluation protocols `(A)–(F)`.

---

### Cell 29 (Markdown) — Subsection Header: Extract Features
- **What this cell does**: Renders `### Extract Features`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces `extract_features` in Cell 30.

---

### Cell 30 (Code) — `extract_features` Frozen Representation Extractor
- **What this cell does**:
  - Runs `model.eval()` over `LabeledMemmapDS` (`batch_size=512`, `shuffle=False`, `torch.no_grad()`), calls `model.encode(xb)` for each batch, stacks outputs into `(N, D)` NumPy array (here `(N, 256)` for SimCLRv2), and optionally L2-normalizes each row (`l2_norm=True` for cosine k-NN).
- **Observed Output**: None (function definition cell).
- **How to read & relate this output**: Shared helper invoked by Linear Probe, Shallow Heads, k-NN, Linear Label Efficiency, and Embedding Visualizations.

---

### Cell 31 (Markdown) — Subsection Header: Estimate Gflops
- **What this cell does**: Renders `### Estimate Gflops`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces `estimate_gflops` in Cell 32.

---

### Cell 32 (Code) — `estimate_gflops` Forward FLOP Counter
- **What this cell does**:
  - Registers PyTorch forward hooks on `nn.Conv1d`, `nn.Linear` (`2 * in_features * out_features`), and `nn.BatchNorm1d` (`2 * out.numel()`), passes a dummy tensor `(1, 48, 400)` through `model.encode(x_dummy)` in `eval` mode, removes hooks, and returns `total_ops / 1e9`.
- **Observed Output**: None (function definition cell).
- **How to read & relate this output**: Produces `0.000871` GFLOPs (`0.001` rounded) for SimCLRv2 in Cells 73 and 78. Note that operations inside `_extract_features_torch` (RMS, MAV, ZC, SSC, WL, MAVSLP) are plain tensor math rather than `nn.Module` subclasses, so hooks do not count them.

---

### Cell 33 (Markdown) — Subsection Header: Linear Probe
- **What this cell does**: Renders `### Linear Probe`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces `linear_probe` in Cell 34.

---

### Cell 34 (Code) — `linear_probe` Multinomial Logistic Regression Evaluator
- **What this cell does**:
  - Extracts frozen train (`70,091`), val (`8,761`), and test (`8,762`) embeddings (`256`-d for SimCLRv2).
  - Fits `StandardScaler` on `Ztr` **only** (preventing val/test leakage) and transforms `Ztr`, `Zvl`, `Zte`.
  - Sweeps regularization strength `C ∈ (0.001, 0.01, 0.1, 1.0, 10.0)` with `LogisticRegression(max_iter=2000, solver='lbfgs', multi_class='multinomial')`, tracking `ConvergenceWarning` and choosing `best_C` by validation accuracy.
  - Retrains `clf_best` at `best_C` on combined `train+val` (`78,852` windows) and reports test Accuracy, Weighted Precision, Weighted Recall, Weighted F1, OvR Weighted ROC-AUC, and wall time.
- **Observed Output**: None (function definition cell).
- **How to read & relate this output**: Measures how linearly separable the 17 gesture classes are in the frozen SimCLRv2 embedding space.

---

### Cell 35 (Markdown) — Subsection Header: Shallow Heads
- **What this cell does**: Renders `### Shallow Heads`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces `shallow_heads` in Cell 36.

---

### Cell 36 (Code) — `shallow_heads` (MLP, LinearSVC, Decision Tree, Random Forest)
- **What this cell does**:
  - Extracts frozen `Ztr` (`70,091 × 256`) and `Zte` (`8,762 × 256`), standardizes via `StandardScaler` fit on `Ztr`, and trains four scikit-learn classifiers:
    - `MLP`: `MLPClassifier(hidden_layer_sizes=(256, 128), max_iter=300, early_stopping=True, n_iter_no_change=10)`
    - `SVM`: `LinearSVC(max_iter=3000, C=1.0)` (no `predict_proba` → `roc_auc = NaN`)
    - `DTree`: `DecisionTreeClassifier(max_depth=20)`
    - `RF`: `RandomForestClassifier(n_estimators=100, n_jobs=-1)`
  - Evaluates each head on `Zte_s` and returns 4 result dictionaries.
- **Observed Output**: None (function definition cell).
- **How to read & relate this output**: Contrasts linear (`SVM`) vs. non-linear (`MLP`, `DTree`, `RF`) probes on the exact same frozen features, revealing whether gesture information is encoded non-linearly.

---

### Cell 37 (Markdown) — Subsection Header: KNN
- **What this cell does**: Renders `### KNN`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces `knn_accuracy` in Cell 38.

---

### Cell 38 (Code) — `knn_accuracy` Cosine Nearest-Neighbor Evaluator
- **What this cell does**:
  - Extracts L2-normalized frozen embeddings (`l2_norm=True`) for `train` and `test`, fits `KNeighborsClassifier(n_neighbors=k, metric='cosine')` for `k ∈ (1, 5, 20)`, and computes test accuracy (storing `NaN` for precision/recall/f1/roc_auc).
- **Observed Output**: None (function definition cell).
- **How to read & relate this output**: Tests local geometric clustering in cosine space without any learned classifier head.

---

### Cell 39 (Markdown) — Subsection Header: Label Efficiency (Linear)
- **What this cell does**: Renders `### Label Efficiency (Linear)`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces `label_efficiency` in Cell 40.

---

### Cell 40 (Code) — `label_efficiency` Frozen Linear Probe Curve (`1%–50%`)
- **What this cell does**:
  - Extracts frozen `Ztr_full` and `Zte`. For each fraction `frac ∈ (0.01, 0.05, 0.10, 0.25, 0.50)`, selects a stratified subset of `n_sub = max(34, int(frac * 70091))` training points (`700; 3,504; 7,009; 17,522; 35,045`), fits `StandardScaler` on the subset, trains `LogisticRegression(C=1.0, solver='saga', max_iter=2000 if frac<=0.05 else 1000)` inside a `warnings.catch_warnings()` block with `simplefilter('always', ConvergenceWarning)`, and evaluates test accuracy.
- **Observed Output**: None (function definition cell).
- **How to read & relate this output**: Measures how frozen SimCLRv2 representations perform under scarce labels. Note that `simplefilter('always', ...)` intentionally re-enables `ConvergenceWarning` output in Cell 73 even though Cell 1 globally ignored warnings.

---

### Cell 41 (Markdown) — Subsection Header: Label Efficiency (Fine-tuned)
- **What this cell does**: Renders `### Label Efficiency (Fine-tuned)`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces `label_efficiency_finetune` in Cell 42.

---

### Cell 42 (Code) — `label_efficiency_finetune` End-to-End Curve (`1%–50%`)
- **What this cell does**:
  - For each `frac ∈ (0.01, 0.05, 0.10, 0.25, 0.50)`, creates the same stratified training subset (`700` to `35,045` windows) and calls `fine_tune(deepcopy(model), ...)` using the full validation (`8,761`) and test (`8,762`) sets, returning test accuracies across label fractions.
- **Observed Output**: None (function definition cell).
- **How to read & relate this output**: Quantifies the benefit of unfreezing the SimCLRv2 encoder weights when only 1%–50% of training labels are available.

---

### Cell 43 (Markdown) — Subsection Header: Fine-Tuning
- **What this cell does**: Renders `### Fine-Tuning`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces `fine_tune` in Cell 44.

---

### Cell 44 (Code) — `fine_tune` Unfrozen End-to-End Supervised Fine-Tuning
- **What this cell does**:
  - Attaches a randomly initialized linear classification head `nn.Linear(feat_dim, 17)` (for SimCLRv2, `feat_dim = 256` because `encode()` includes `proj_layers[0]`).
  - Optimizes with differential learning rates: `ENC_LR = 1e-4` (`FT_LR / 10`) for `model.parameters()` and `HEAD_LR = 1e-3` for `head.parameters()`, `weight_decay = 1e-4`, `CosineAnnealingLR(T_max=100, eta_min=1e-6)`, `CrossEntropyLoss`, `batch_size = 256`.
  - Runs up to `100` epochs, saving the lowest validation-loss checkpoint to `<name>_ft_<tag>.pt`. Resets patience at `WARMUP_EP = 20` and early-stops if validation loss does not improve for `FT_PATIENCE = 15` consecutive epochs after epoch 20.
  - Reloads the best checkpoint, evaluates on `test` (`8,762` windows), and returns `(metrics_dict, trues, preds, probas)`.
- **Observed Output**:
  - `Evaluation functions defined.`
- **How to read & relate this output**: Marks completion of all evaluation helper definitions. Because `SimCLRv2.encode(x)` outputs 256-dim features via `proj_layers[0]`, `fine_tune` updates `DNNBackbone` + `proj_layers[0]` + the new `256 → 17` linear head (while `proj_layers[1]` and `proj_layers[2]` remain unused in `model.parameters()`).

---

### Cell 45 (Markdown) — Section Header: Visualisation Functions
- **What this cell does**: Renders `## Visualisation Functions`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces the 6 matplotlib/seaborn plotting utilities in Cells 46–51.

---

### Cell 46 (Code) — `plot_loss_curves` Pre-training Loss Plotter
- **What this cell does**: Plots `train` (solid) and `val` (dashed) SSL loss curves for each model in `histories` and saves `ssl_loss_curves.png` (`dpi=150`) to `/kaggle/working/plots_ssl/`.
- **Observed Output**: None (function definition cell).
- **How to read & relate this output**: Called in Cell 71 and regenerated in Cell 78 (`main()` Section 12).

---

### Cell 47 (Code) — `plot_bar_comparison` Linear Probe vs. Fine-Tune Bar Plotter
- **What this cell does**: Filters `df` to `linear_probe` and `fine_tune` rows and creates a 3-panel bar chart comparing `accuracy`, `f1_w`, and `roc_auc`, saving `ssl_comparison.png`.
- **Observed Output**: None (function definition cell).
- **How to read & relate this output**: Called in Cell 78 (`main()` Section 12).

---

### Cell 48 (Code) — `plot_cm` Confusion Matrix Plotter
- **What this cell does**: Computes the `17 × 17` confusion matrix and its row-normalized percentage matrix, renders side-by-side annotated `Blues` heatmaps, and saves `cm_<tag>.png`.
- **Observed Output**: None (function definition cell).
- **How to read & relate this output**: Called at the end of Cell 73 (`cm_simclrv2_90_10.png`).

---

### Cell 49 (Code) — `plot_roc` Multi-Class OvR ROC Curve Plotter
- **What this cell does**: Binarizes labels across the 17 gesture classes and plots 17 One-vs-Rest ROC curves with per-class AUC in the legend, saving `roc_<tag>.png`.
- **Observed Output**: None (function definition cell).
- **How to read & relate this output**: Called at the end of Cell 73 (`roc_simclrv2_90_10.png`).

---

### Cell 50 (Code) — `plot_label_efficiency` Label-Efficiency Curve Plotter
- **What this cell does**: Plots test accuracy vs. `% Labelled Training Data` (`1%–50%`), using solid lines (`-`, circle markers) for frozen Linear Probe results and dashed lines (`--`, square markers) for unfrozen Fine-Tune results, saving `label_efficiency.png`.
- **Observed Output**: None (function definition cell).
- **How to read & relate this output**: Called in Cell 75 and regenerated in Cell 78.

---

### Cell 51 (Code) — `plot_embeddings` PCA, t-SNE, UMAP & Silhouette Analysis
- **What this cell does**: Subsamples up to `3,000` test embeddings (`SEED = 42`), fits 2D `PCA`, `TSNE(perplexity=40)`, and `UMAP`, saves `pca_<name>.png`, `tsne_<name>.png`, and `umap_<name>.png`, and computes `silhouette_score(Z, y)` on the 3,000-point sample.
- **Observed Output**:
  - `Visualisation functions defined.`
- **How to read & relate this output**: Note that `silhouette_score` is computed on the **3,000-sample subset** in the full 256-dim frozen embedding space (before 2D PCA/t-SNE/UMAP projection).

---

### Cell 52 (Markdown) — Section Header: Load NinaPro DB7
- **What this cell does**: Renders `## Load NinaPro DB7`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Marks the start of active data ingestion and execution.

---

### Cell 53 (Code) — Load & Cache All 22 NinaPro DB7 Subjects (Exercise B)
- **What this cell does**: Instantiates `dm = DataManager()` and executes `sids, n_acc_ch = dm.load_all()` across Subjects 1–22.
- **Observed Output**:
  - Two `tqdm` progress bar stream outputs (`Subjects: 0/22` at start) followed by all 22 subjects loading cleanly:
    - `S01: 836,278 rows` | `S02: 981,857` | `S03: 793,505` | `S04: 1,030,056` | `S05: 727,456` | `S06: 791,365`
    - `S07: 633,593` | `S08: 740,815` | `S09: 802,119` | `S10: 723,376` | `S11: 1,043,164` | `S12: 750,726`
    - `S13: 830,746` | `S14: 803,185` | `S15: 818,191` | `S16: 801,268` | `S17: 734,520` | `S18: 792,861`
    - `S19: 724,143` | `S20: 714,657` | `S21: 854,172` | `S22: 601,704`
  - Every subject reports `EMG=12ch ACC=36ch`.
  - `Subjects loaded : [1, 2, ..., 22]`
  - `ACC channels    : 36`
- **How to read & relate this output**: All 22 subjects (`17,529,757` filtered Exercise B time steps total, ranging from `601,704` in `S22` to `1,043,164` in `S11`) loaded with zero failures and were cached to `/kaggle/working/cache_exB/`.

---

### Cell 54 (Markdown) — Section Header: Build Sliding Windows → Disk
- **What this cell does**: Explains that windows are streamed directly to disk via `numpy.memmap`, holding only one subject in RAM at a time (~1 GB peak).
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 55.

---

### Cell 55 (Code) — Generate Memory-Mapped Sliding Windows (`87,614 × 48 × 400`)
- **What this cell does**: Calls `dm.build_windows_to_disk(sids, n_acc_ch)`, inspects `X_raw.npy` and `y_raw.npy` shapes, sets `N_total = 87,614`, and creates `class_names = ['G13', ..., 'G29']`.
- **Observed Output**:
  - `Pass 1/2: counting windows...` → `Total windows: 87,614  n_ch=48`
  - `Pass 2/2: writing windows to disk...`
  - `Windowed: X=(87614, 48, 400)  y=(87614,)  meta=(87614, 2)`
  - `Windows  : 87,614`
  - `Shape    : (87614, 48, 400)  (N x channels x time)`
  - `Channels : 48  (EMG=12, ACC=36)`
  - `File     : /kaggle/working/splits/X_raw.npy`
  - `Classes  : ['G13', 'G14', 'G15', 'G16', 'G17', 'G18', 'G19', 'G20', 'G21', 'G22', 'G23', 'G24', 'G25', 'G26', 'G27', 'G28', 'G29']`
- **How to read & relate this output**: Confirms the full raw tensor on disk is `87,614 × 48 × 400 × 4 bytes ≈ 6.73 GB`, verified as exact `48` channels and `17` classes.

---

### Cell 56 (Markdown) — Section Header: Index-Based Split + Online Normalisation Stats
- **What this cell does**: Explains index-only splitting and batch-wise online normalization statistics computation (<0.5 GB peak RAM).
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 57.

---

### Cell 57 (Code) — Stratified 90:10 / 80:10:10 Splitting & Channel-Wise Z-Score Stats
- **What this cell does**:
  - Runs `StratifiedShuffleSplit` with `TEST_FRAC = 0.10` (`SEED = 42`) to carve out `te_idx` (`8,762` windows), then runs a second `StratifiedShuffleSplit` with `VAL_FRAC = 0.1111` on `trv_idx` (`78,852`) to separate `tr_idx` (`70,091`) and `vl_idx` (`8,761`).
  - Saves `tr_idx.npy`, `vl_idx.npy`, `te_idx.npy`, `y_tr.npy`, `y_vl.npy`, `y_te.npy` to `/kaggle/working/splits/`.
  - Scans `X_raw.npy[tr_idx]` in `2,000`-window chunks (`36` chunks) in `float64` to compute per-channel `norm_mean` (`(48, 1)`) and `norm_std` (`(48, 1)`, clamped with variance floor `1e-8`) strictly from training data.
- **Observed Output**:
  - `train=70,091  val=8,761  test=8,762`
  - `norm_mean range : [-0.9288, 0.9082]`
  - `norm_std range  : [0.0001,  0.4111]`
  - `Split + normalisation stats saved.`
- **How to read & relate this output**: Note the very small minimum `norm_std = 0.0001` — certain EMG channels have tiny millivolt/raw scales compared to ACC channels (`[-0.9288, 0.9082]` mean), making channel-wise Z-score standardization critical before computing `ZC`, `SSC`, `MAV`, `RMS`, and `WL`.

---

### Cell 58 (Markdown) — Section Header: Write Normalised Splits to Disk
- **What this cell does**: Renders `## Write Normalised Splits to Disk`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 59.

---

### Cell 59 (Code) — Materialize Normalized `X_tr_n.npy`, `X_vl_n.npy`, `X_te_n.npy`
- **What this cell does**: Defines `write_normed_split(...)` and normalizes raw windows `(chunk_data - mean) / std` in chunks of `2,000` into three contiguous memory-mapped files (`X_tr_n.npy`, `X_vl_n.npy`, `X_te_n.npy`). Defines sequential local index arrays `tr_seq`, `vl_seq`, `te_seq`.
- **Observed Output**:
  - `Written: X_tr_n.npy (70,091 windows)`
  - `Written: X_vl_n.npy (8,761 windows)`
  - `Written: X_te_n.npy (8,762 windows)`
  - `train=70,091  val=8,761  test=8,762`
  - `All normalised splits ready.`
- **How to read & relate this output**: Reordering into sequential split files makes `DataLoader` disk reads fast and contiguous (`tr_seq = 0..70090`) while keeping exact correspondence with `y_tr`, `y_vl`, `y_te` and `tr_idx`, `vl_idx`, `te_idx`.

---

### Cell 60 (Markdown) — Section Header: DataLoader Factory & Global Accumulators
- **What this cell does**: Renders `## DataLoader Factory & Global Accumulators`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 61.

---

### Cell 61 (Code) — `mk_paired` Factory & Result Tracking Containers
- **What this cell does**: Defines `mk_paired(...)` (`PairedViewMemmapDS` with default weak/strong views, `batch_size=256`, `drop_last=True`), initializes global accumulators (`ssl_models`, `ssl_hist`, `ssl_times`, `all_results`, `le_results`, `ft_le_results`, `ft_cache`, `silhouette_scores`), and binds `_yp_tr`, `_yp_vl`, `_yp_te`.
- **Observed Output**:
  - `DataLoader factory ready.`
  - `SSL train        : 70,091 windows`
  - `SSL val          : 8,761 windows`
  - `Downstream test  : 8,762 windows`
- **How to read & relate this output**: Confirms all global containers are cleanly initialized before SSL pre-training begins.

---

### Cell 62 (Markdown) — Section Header: SimCLR
- **What this cell does**: Renders `## SimCLR`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 63.

---

### Cell 63 (Code) — Conditional SimCLR v1 Execution (Skipped)
- **What this cell does**: Checks `if RUN_SIMCLR:`; since `RUN_SIMCLR = False`, skips SimCLR v1 pre-training.
- **Observed Output**:
  - `[SimCLR] Skipped (RUN_SIMCLR = False)`
- **How to read & relate this output**: Confirms SimCLR v1 was not run in this notebook.

---

### Cell 64 (Markdown) — Section Header: SimCLRv2
- **What this cell does**: Renders `## SimCLRv2`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 65, the active SSL training block.

---

### Cell 65 (Code) — SimCLRv2 Self-Supervised Pre-Training (250 Epochs)
- **What this cell does**:
  - Because `RUN_SIMCLRV2 = True`, instantiates `m = SimCLRv2(n_ch=48, feat_dim=128, proj_dim=128, temp=0.07)` (default `ft_proj_selector = 1`).
  - Builds `PairedViewMemmapDS` training and validation DataLoaders using **symmetric `Aug.strong` / `Aug.strong`** views (`batch_size = 256`, `drop_last = True`, `num_workers = 2`, `pin_memory = True`).
  - Calls `SSLTrainer(m, 'simclrv2').fit(tr_dl, vl_dl)` for `250` epochs (`effective batch = 256 × 4 = 1024`), then stores the best-validation model, history, and wall time in `ssl_models['SimCLRv2']`, `ssl_hist['SimCLRv2']`, and `ssl_times['SimCLRv2']`.
- **Observed Output**:
  - `Encoder params   : 404,864`
  - `Augmentation     : strong / strong  (symmetric — same as SimCLRv1)`
  - `Effective batch  : 1024  (256 × 4 accum steps)`
  - Selected epoch checkpoints logged every 10 epochs:
    - `Ep  10`: `train_loss=4.5280  train_acc=0.0779  lr=3.00e-04  val_loss=3.4959  val_acc=0.2436`
    - `Ep  20`: `train_loss=2.1788  train_acc=0.4322  lr=2.99e-04  val_loss=1.3141  val_acc=0.7037`
    - `Ep  50`: `train_loss=0.8841  train_acc=0.7602  lr=2.80e-04  val_loss=0.4817  val_acc=0.8855`
    - `Ep 100`: `train_loss=0.5938  train_acc=0.8390  lr=2.08e-04  val_loss=0.3078  val_acc=0.9265`
    - `Ep 150`: `train_loss=0.4948  train_acc=0.8661  lr=1.12e-04  val_loss=0.2586  val_acc=0.9392`
    - `Ep 200`: `train_loss=0.4664  train_acc=0.8738  lr=3.19e-05  val_loss=0.2446  val_acc=0.9440`
    - `Ep 230`: `train_loss=0.4491  train_acc=0.8796  lr=6.09e-06  val_loss=0.2311  val_acc=0.9477`
    - `Ep 250`: `train_loss=0.4536  train_acc=0.8772  lr=1.00e-06  val_loss=0.2421  val_acc=0.9412`
  - `Done in 13390.6s  |  best=0.2229`
  - `Frozen encoder saved -> /kaggle/working/ckpts_ssl/simclrv2_encoder_frozen.pt`
- **How to read & relate this output**:
  - Training runs smoothly for ~`3.72 hours` (`13,390.6 s`) with steady, monotonic convergence and zero collapse.
  - Notice `val_loss` (`0.2229` best) is substantially lower than `train_loss` (`~0.45`) and `val_acc` (`94.77%` at Ep 230) is higher than `train_acc` (`87.96%`): this occurs because `model.train()` enables `Dropout(0.20)` during training and updates weights mid-epoch, whereas `model.eval()` disables dropout during validation.
  - High contrastive accuracy (`~94.8%` val) confirms SimCLRv2 excels at the instance-discrimination pretext task over augmented hand-crafted features, though as Cell 73 reveals, instance discrimination alone does not force global linear separability across the 17 gesture labels.

---

### Cell 66 (Markdown) — Section Header: BYOL
- **What this cell does**: Renders `## BYOL`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 67.

---

### Cell 67 (Code) — Conditional BYOL Execution (Skipped)
- **What this cell does**: Checks `if RUN_BYOL:`; since `RUN_BYOL = False`, skips BYOL pre-training.
- **Observed Output**:
  - `[BYOL] Skipped (RUN_BYOL = False)`
- **How to read & relate this output**: Confirms BYOL was not executed in this notebook.

---

### Cell 68 (Markdown) — Section Header: TNC
- **What this cell does**: Renders `## TNC`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 69.

---

### Cell 69 (Code) — Conditional TNC Execution (Skipped)
- **What this cell does**: Checks `if RUN_TNC:`; since `RUN_TNC = False`, skips TNC pre-training.
- **Observed Output**:
  - `[TNC] Skipped (RUN_TNC = False)`
- **How to read & relate this output**: Confirms TNC was not executed in this notebook.

---

### Cell 70 (Markdown) — Section Header: Plot SSL Pre-training Loss Curves
- **What this cell does**: Renders `## Plot SSL Pre-training Loss Curves`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 71.

---

### Cell 71 (Code) — Generate SSL Loss Curves Plot
- **What this cell does**: Calls `plot_loss_curves(ssl_hist)` to render train vs. validation NT-Xent loss over all 250 epochs for SimCLRv2.
- **Observed Output**:
  - `Saved -> /kaggle/working/plots_ssl/ssl_loss_curves.png`
- **How to read & relate this output**: Confirms the loss-curve figure was created on disk (displayed inline in Cell 79).

---

### Cell 72 (Markdown) — Section Header: Downstream Evaluation
- **What this cell does**: Summarizes the 6 downstream evaluation steps `(A)` Linear Probe, `(B)` Shallow Heads, `(C)` k-NN, `(D)` Label-Efficiency Curve (`1% → 50%`), `(E)` Embedding Analysis (PCA/t-SNE/UMAP + Silhouette), and `(F)` Full Fine-Tune.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Outlines the entire evaluation pipeline executed in Cell 73.

---

### Cell 73 (Code) — Complete Downstream Evaluation Suite (`90:10`)
- **What this cell does**:
  - Iterates over `ssl_models` (`{'SimCLRv2': m}`), creates `enc = deepcopy(model)`, inspects dynamic output feature dimension `fd = enc.encode(zeros(1, 48, 400)).shape[-1]` (**`256`** because `ft_proj_selector=1`), computes GFLOPs via `estimate_gflops`, and sequentially runs:
    - `(A)` `linear_probe` (`C` sweep + `train+val` fit)
    - `(B)` `shallow_heads` (`MLP`, `SVM`, `DTree`, `RF`)
    - `(C)` `knn_accuracy` (`k = 1, 5, 20`)
    - `(D1)` `label_efficiency` (frozen Linear Probe at `1%, 5%, 10%, 25%, 50%`)
    - `(D2)` `label_efficiency_finetune` (unfrozen Fine-Tune at `1%, 5%, 10%, 25%, 50%`)
    - `(E)` `plot_embeddings` + `silhouette_score`
    - `(F)` `fine_tune` (full `70,091` train windows) + `plot_cm` + `plot_roc` + `classification_report`.
- **Observed Output**:
  - **GFLOPs**: `0.001` (printed to 3 decimals; exact value `0.000871` in Cell 78).
  - **(A) Linear Probe (`t=434.1s`)**:
    - `C` sweep on `val`: `0.001 → 0.3811`, `0.01 → 0.4390`, `0.1 → 0.4807`, `1 → 0.4972`, `10 → 0.5001` (`best_C = 10.0`).
    - Test: **`Acc=0.5027  F1=0.5021  AUC=0.9158`**.
  - **(B) Shallow Heads**:
    - `MLP`: **`Acc=0.7377  F1=0.7374  AUC=0.9764`** (`t=100.0s`)
    - `SVM`: **`Acc=0.4817  F1=0.4782  AUC=nan`** (`t=780.2s`)
    - `DTree`: **`Acc=0.5242  F1=0.5242  AUC=0.8023`** (`t=32.1s`)
    - `RF`: **`Acc=0.7385  F1=0.7385  AUC=0.9708`** (`t=49.0s`)
  - **(C) k-NN**:
    - `k=1`: **`0.7354`** (`12.8s`) | `k=5`: **`0.7141`** (`9.8s`) | `k=20`: **`0.6697`** (`9.7s`)
  - **(D1) Label Efficiency (Frozen Linear Probe)**:
    - Emits `ConvergenceWarning: The max_iter was reached which means the coef_ did not converge` (`saga` solver) at **every** fraction:
      - `1% (n=700)`: `0.2898` | `5% (n=3,504)`: `0.3939` | `10% (n=7,009)`: `0.4278` | `25% (n=17,522)`: `0.4507` | `50% (n=35,045)`: `0.4549`
  - **(D2) Label Efficiency (Unfrozen Fine-Tune)** (all 5 fractions ran full `100` epochs without early stopping):
    - `1% (n=700)`: `Acc=0.3079  F1=0.3026  AUC=0.8175  t=105.5s`
    - `5% (n=3,504)`: `Acc=0.4684  F1=0.4675  AUC=0.9058  t=129.9s`
    - `10% (n=7,009)`: `Acc=0.5645  F1=0.5651  AUC=0.9402  t=158.7s`
    - `25% (n=17,522)`: `Acc=0.6915  F1=0.6920  AUC=0.9709  t=245.9s`
    - `50% (n=35,045)`: `Acc=0.7884  F1=0.7886  AUC=0.9859  t=389.7s`
  - **(E) Embedding Analysis**:
    - Saved `pca_simclrv2.png`, `tsne_simclrv2.png`, `umap_simclrv2.png`.
    - **`Silhouette score [SimCLRv2] = -0.1232`**.
  - **(F) Full Fine-Tune (`t=684.9s`)**:
    - Validation accuracy climbs steadily: `Ep 10: 0.6722` → `Ep 20: 0.7570` → `Ep 50: 0.8443` → `Ep 80: 0.8658` → `Ep 90: 0.8670` → `Ep 100: 0.8682 (pat=8/15)`.
    - Test: **`Acc=0.8657  F1=0.8657  AUC=0.9951`**.
    - Saved `cm_simclrv2_90_10.png` and `roc_simclrv2_90_10.png`.
    - Per-class F1 spans from **`0.77` (`G19`, precision 0.76, recall 0.79, support 507)** up to **`0.97` (`G15`, precision 0.97, recall 0.96, support 415)**, with overall `accuracy=0.87`, `macro avg F1=0.87`, `weighted avg F1=0.87` over `8,762` test windows.
- **How to read & relate this output**:
  - There is a sharp dichotomy between **linear separability** (`50.27%` Logistic Regression, `48.17%` LinearSVC, `-0.1232` Silhouette) and **non-linear/local separability** (`73.85%` RF, `73.77%` MLP, `73.54%` 1-NN). Why? SimCLRv2 groups locally similar muscle/postural windows (same subject + gesture) tightly together (hence 1-NN works well), while different subjects' manifestations of the same gesture sit in separated sub-clusters that no single linear hyperplane can partition.
  - Unfreezing the encoder dramatically improves accuracy even with tiny label budgets (`+1.81%` at `1%`, `+7.45%` at `5%`, `+13.67%` at `10%`, `+24.08%` at `25%`, `+33.35%` at `50%`, and `+36.30%` at `100%` dev split), proving fine-tuning is essential for `DNNBackbone`.

---

### Cell 74 (Markdown) — Section Header: Label-Efficiency Plot
- **What this cell does**: Renders `## Label-Efficiency Plot`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 75.

---

### Cell 75 (Code) — Generate Label-Efficiency Curve Plot
- **What this cell does**: Calls `plot_label_efficiency(le_results, ft_le_results)` comparing frozen Linear Probe vs. unfrozen Fine-Tune accuracy from `1%` to `50%` labeled data.
- **Observed Output**:
  - `Label-efficiency saved -> /kaggle/working/plots_ssl/label_efficiency.png`
- **How to read & relate this output**: Produces the comparative label-efficiency figure later displayed in Cell 79.

---

### Cell 76 (Markdown) — Section Header: Final Summary & Full Report
- **What this cell does**: Renders `## Final Summary & Full Report`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces `main()` in Cell 77.

---

### Cell 77 (Code) — `main()` Complete Reporting & Plot Regeneration Function
- **What this cell does**:
  - Defines `main()` organized into **16 sections (`SECTION 0` to `SECTION 15`)**:
    - `0–1`: Guards global variables and loads `all_results` / `le_results` from memory (or falls back to CSV/JSON files on disk).
    - `2–7`: Prints GFLOPs, SSL wall times, Linear Probe, Shallow Heads, k-NN, and Full Fine-Tune summary tables.
    - `8`: Computes Fine-Tune minus Linear Probe accuracy and F1 gains.
    - `9–11`: Prints Label-Efficiency table, Silhouette ASCII bar, and cached classification report status.
    - `12`: Regenerates Plots 1–4 (`ssl_loss_curves.png`, `ssl_comparison.png`, `label_efficiency.png`, and `pca/tsne/umap_simclrv2.png`) and verifies `cm/roc` existence.
    - `13–15`: Prints complete results table, checks 13 expected output files on disk, and prints the Final Summary.
- **Observed Output**: None (function definition cell).
- **How to read & relate this output**: Executed immediately in Cell 78. Notice two template mismatches inside `main()`: Section 14 looks for `ssl_results.csv`, `label_efficiency.csv`, `full_report.json` (which are never written to disk by any cell) and checks `cm_simclrv2_main.png`/`roc_simclrv2_main.png` instead of `cm_simclrv2_90_10.png`/`roc_simclrv2_90_10.png`.

---

### Cell 78 (Code) — Execute `main()` Summary & Diagnostics
- **What this cell does**: Calls `main()`.
- **Observed Output**:
  - **Sections 1–8**:
    - `Results rows: 9`, `Methods found: ['SimCLRv2']`
    - `GFLOPs: 0.0009` (Section 13 prints full precision **`0.000871`**)
    - `Wall Time: 13390.6 s (223.2 min)`
    - `LP vs FT`: `LP Acc = 0.5027`, `FT Acc = 0.8657` (`Acc Gain = +0.3629`), `LP F1 = 0.5021`, `FT F1 = 0.8657` (`F1 Gain = +0.3636`)
  - **Section 9**: Linear Probe Label Efficiency (`1%: 0.2898`, `5%: 0.3939`, `10%: 0.4278`, `25%: 0.4507`, `50%: 0.4549`)
  - **Section 10**: `Silhouette [SimCLRv2] = -0.1232 (negative — overlapping clusters)`
  - **Section 12**: Regenerates `ssl_loss_curves.png`, `ssl_comparison.png`, `label_efficiency.png`, `pca_simclrv2.png`, `tsne_simclrv2.png`, `umap_simclrv2.png`, and confirms `cm_simclrv2_90_10.png` and `roc_simclrv2_90_10.png` `[EXISTS]`.
  - **Section 13**: Prints full 9-row table with 6-decimal precision (e.g., `fine_tune` `accuracy=0.865670`, `precision=0.866601`, `f1_w=0.865736`, `roc_auc=0.995110`, `gflops=0.000871`).
  - **Section 14**: Marks `[✓ EXISTS]` for `aug_recipe.json`, the 6 regenerated plots, and `simclrv2_encoder_frozen.pt`; marks `[✗ MISSING]` for `ssl_results.csv`, `label_efficiency.csv`, `full_report.json`, `cm_simclrv2_main.png`, and `roc_simclrv2_main.png`.
  - **Section 15**: Prints Final Summary (`Backbone: DNN 512→256→256 (404,864 params)`, `Feature dim: 128`, `SSL epochs: 250`, `Classes: 17 (G13–G29)`, `Train/Val/Test: 70,091 / 8,761 / 8,762`, Best FT `0.8657` / AUC `0.9951`, Best LP `0.5027` / AUC `0.9158`, `[✓] SimCLRv2`).
- **How to read & relate this output**: Consolidates every metric from the notebook into one auditable report and regenerates `ssl_comparison.png`, which was not generated in Cell 73/75.

---

### Cell 79 (Code) — Display All Generated PNG Plots Inline
- **What this cell does**: Uses `IPython.display.Image` and `display` to render every sorted `.png` file found in `/kaggle/working/plots_ssl`.
- **Observed Output**:
  - `Found 8 plots` and displays **8 embedded PNG images** (`imgs=8`):
    1. `CM SIMCLRV2 90 10` (`cm_simclrv2_90_10.png`)
    2. `LABEL EFFICIENCY` (`label_efficiency.png`)
    3. `PCA SIMCLRV2` (`pca_simclrv2.png`)
    4. `ROC SIMCLRV2 90 10` (`roc_simclrv2_90_10.png`)
    5. `SSL COMPARISON` (`ssl_comparison.png`)
    6. `SSL LOSS CURVES` (`ssl_loss_curves.png`)
    7. `TSNE SIMCLRV2` (`tsne_simclrv2.png`)
    8. `UMAP SIMCLRV2` (`umap_simclrv2.png`)
- **How to read & relate this output**: Visualizes all training, evaluation, and embedding diagnostics saved throughout Cells 71, 73, 75, and 78. Note that because Cell 1 set `matplotlib.use('Agg')`, all plots were written to PNGs first and displayed via `IPython.display.Image` here.

---

## 4. Important Notes, Caveats & Gotchas

1. **Hardcoded Kaggle Paths & Missing Export Files**:
   - All input/output directories assume Kaggle's filesystem (`/kaggle/input` and `/kaggle/working`), with a fallback `/kaggle/input/ninapro-db7/Dataset`. To run locally, update `_find_kaggle_input()` and `Config.KAGGLE_WORKING` in Cell 5.
   - In `main()` (Cell 77–78, Section 14), `ssl_results.csv`, `label_efficiency.csv`, and `full_report.json` report `[✗ MISSING]` because no cell writes those summary CSV/JSON files to disk. Likewise, `cm_simclrv2_main.png` and `roc_simclrv2_main.png` report `[✗ MISSING]` because Cell 73 names them `cm_simclrv2_90_10.png` and `roc_simclrv2_90_10.png` using `TAG = "90:10"`.

2. **Window-Level Split & 50% Sliding-Window Overlap Leakage Risk**:
   - Windows are 400 samples (`200 ms`) stepped by 200 samples (`100 ms`), so consecutive windows share **50% identical raw signal**.
   - `StratifiedShuffleSplit` (Cell 57) splits **individual windows** randomly across `train` / `val` / `test`, not by subject or repetition trial. Consequently, a test window frequently has a 50%-overlapping neighbor in the training set, inflating both k-NN / RF / Fine-Tune accuracies and making validation loss optimistic relative to unseen subjects or held-out repetitions.
   - In addition, `linear_probe` (Cell 34) sweeps `C` on `val` and retrains the final logistic regression on **`train + val` (`78,852` windows)**, whereas `shallow_heads` (Cell 36) trains only on **`train` (`70,091` windows)**.

3. **`SimCLRv2.encode(x)` Uses 256-Dim `proj_layers[0]`, Not 128-Dim Encoder**:
   - Because `ft_proj_selector = 1` (Cell 19), `SimCLRv2.encode(x)` passes `DNNBackbone` output (`128`-d) through `proj_layers[0]` (`Linear(128, 256) → BatchNorm1d(256) → ReLU`), returning **256-dim non-negative features**.
   - Cell 73 correctly detects `fd = 256` dynamically, which explains why `estimate_gflops` reports **`0.000871` GFLOPs** instead of `DNNBackbone`'s `0.000805` GFLOPs. However, `main()` Section 15 (Cell 78) still prints the static config field `Feature dim : 128`.
   - Meanwhile, `simclrv2_encoder_frozen.pt` saved by `SSLTrainer` (Cell 27) only saves `self.model.encoder.state_dict()` (the 128-dim `DNNBackbone`), omitting `proj_layers[0]`.

4. **`distill_fine_tune` Is Implemented But Unused**:
   - Cell 19 implements `SimCLRv2.distill_loss` and `distill_fine_tune(...)` (the 2-phase self-distillation stage characteristic of SimCLRv2), **but Cell 73 never calls it** — it evaluates only standard `fine_tune(...)`. Thus, the results represent SimCLRv2 pre-training (3-layer projection head + `ft_proj_selector=1`) without the distillation step.

5. **`DNNBackbone` Feature Extraction & FLOP Accounting Caveats**:
   - Filtering `restimulus` before windowing (Cell 7) concatenates separate gesture repetitions back-to-back per subject, so occasional sliding windows can span gesture boundaries.
   - `_extract_features_torch` (Cell 13) computes `MAVSLP` over `3` segments of `133` samples (`399` total, dropping the 400th sample) and uses `ZC`/`SSC` threshold `T = 1e-8` on **Z-score normalized** signals (where `std ≈ 1.0`, so nearly every tiny fluctuation passes the threshold).
   - `estimate_gflops` (Cell 32) hooks only `Conv1d`, `Linear`, and `BatchNorm1d`, omitting the elementwise arithmetic/diff ops inside `_extract_features_torch`.

6. **Convergence Warnings, Missing `LinearSVC` AUC & No SSL Early Stopping**:
   - All 5 fractions (`1%–50%`) of `label_efficiency` (Cell 40/73) emit `ConvergenceWarning` from `LogisticRegression(solver='saga', C=1.0)` because `max_iter` (`1000`–`2000`) was reached before convergence.
   - `LinearSVC` (Cell 36) does not expose `predict_proba`, resulting in `roc_auc = NaN`.
   - `SSLTrainer.fit` (Cell 27) checks `monitor < best` to save the best checkpoint (`best=0.2229`) and increments `pat`, **but never breaks early** — it always executes all 250 epochs before reloading the best validation checkpoint.

7. **Compute & Storage Requirements**:
   - Creating `X_raw.npy` + `X_tr_n.npy` + `X_vl_n.npy` + `X_te_n.npy` requires ~`13.5 GB` of temporary disk space (`87,614 × 48 × 400 × 4 bytes` twice) alongside compressed per-subject `.npz` caches. Total Kaggle T4 GPU session runtime was `18,746.49 s` (`~5.21 hours`, of which `13,390.6 s` / `3.72 hours` was SSL pre-training).

---

## 5. Summary of Results & Related Files

### Downstream Evaluation Results (`SimCLRv2` + `DNNBackbone`, `90:10` Split)

| Evaluation Method | Split / Setting | Accuracy | Precision (W) | Recall (W) | F1 (W) | ROC-AUC (OvR W) | Train/Eval Time (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Linear Probe** (`LogisticRegression`, `best_C=10.0`) | `90:10` (frozen, `train+val`) | `0.5027` | `0.5050` | `0.5027` | `0.5021` | `0.9158` | `434.1` |
| **Shallow MLP** (`256, 128`) | `90:10` (frozen, `train`) | `0.7377` | `0.7400` | `0.7377` | `0.7374` | `0.9764` | `100.0` |
| **Shallow SVM** (`LinearSVC`, `C=1.0`) | `90:10` (frozen, `train`) | `0.4817` | `0.4838` | `0.4817` | `0.4782` | `NaN` | `780.2` |
| **Shallow Decision Tree** (`max_depth=20`) | `90:10` (frozen, `train`) | `0.5242` | `0.5258` | `0.5242` | `0.5242` | `0.8023` | `32.1` |
| **Shallow Random Forest** (`100` trees) | `90:10` (frozen, `train`) | **`0.7385`** | **`0.7419`** | **`0.7385`** | **`0.7385`** | `0.9708` | `49.0` |
| **k-NN** ($k = 1$, cosine) | `90:10` (frozen, `train`) | `0.7354` | `—` | `—` | `—` | `—` | `12.8` |
| **k-NN** ($k = 5$, cosine) | `90:10` (frozen, `train`) | `0.7141` | `—` | `—` | `—` | `—` | `9.8` |
| **k-NN** ($k = 20$, cosine) | `90:10` (frozen, `train`) | `0.6697` | `—` | `—` | `—` | `—` | `9.7` |
| **Full Fine-Tune** (100 epochs, `enc + head`) | `90:10` (unfrozen) | **`0.8657`** | **`0.8666`** | **`0.8657`** | **`0.8657`** | **`0.9951`** | `684.9` |

### Label-Efficiency Comparison (`SimCLRv2` + `DNNBackbone`)

| Labeled Fraction (`n` windows) | Linear Probe Accuracy (Frozen, `saga`) | Fine-Tune Accuracy (Unfrozen, 100 ep) | Fine-Tune Weighted F1 | Fine-Tune ROC-AUC |
| :--- | :---: | :---: | :---: | :---: |
| **1%** (`700`) | `0.2898` | `0.3079` | `0.3026` | `0.8175` |
| **5%** (`3,504`) | `0.3939` | `0.4684` | `0.4675` | `0.9058` |
| **10%** (`7,009`) | `0.4278` | `0.5645` | `0.5651` | `0.9402` |
| **25%** (`17,522`) | `0.4507` | `0.6915` | `0.6920` | `0.9709` |
| **50%** (`35,045`) | `0.4549` | `0.7884` | `0.7886` | `0.9859` |
| **Full Dev Split** (`70,091` / `78,852`) | `0.5027` (`lbfgs`, `C=10`) | `0.8657` | `0.8657` | `0.9951` |

- **Additional Pre-training & Geometry Metrics**:
  - **SSL Pre-training**: `250` epochs, `13,390.6 s` (`223.2 min`), best val NT-Xent loss = `0.2229`, val contrastive accuracy up to `0.9477` (Ep 230).
  - **Silhouette Score** (3,000 test samples, frozen 256-d): `-0.1232`.
  - **Encoder Complexity**: `404,864` backbone parameters; `0.000871` GFLOPs per single forward `encode(x)` pass.
  - **Best/Worst Per-Class Fine-Tune F1**: Best **`G15` (`0.97`)**, **`G21` (`0.90`)**; Hardest **`G19` (`0.77`)**, **`G20` (`0.83`)**.

### Related Files
- **Task 4 Master Comparison Report**: [`../report.md`](../report.md)
- **Sibling DNN SSL Notebooks (`Project_Code/SSL_Task4/SSL_With_DNN/`)**:
  - [`SimCLRv1_DNN_(90_10).ipynb`](./SimCLRv1_DNN_(90_10).ipynb)
  - [`BYOL_DNN_(90_10).ipynb`](./BYOL_DNN_(90_10).ipynb)
  - [`TNC_DNN_(90_10).ipynb`](./TNC_DNN_(90_10).ipynb) (and [`TNC_DNN_(90_10).md`](./TNC_DNN_(90_10).md))
- **SimCLRv2 with Alternative Backbones**:
  - [`../SSL_With_ResNet1D/SimCLRv2(90_10).ipynb`](../SSL_With_ResNet1D/SimCLRv2(90_10).ipynb) (`72.67%` LP / `98.21%` FT)
  - [`../SSL_With_CustomCNN/SimCLRv2_CustomCNN_(90_10).ipynb`](../SSL_With_CustomCNN/SimCLRv2_CustomCNN_(90_10).ipynb) (`68.75%` LP / `98.36%` FT)
  - [`../SSL_with_patchTST/ssl-patchtst-90-10-pt1.ipynb`](../SSL_with_patchTST/ssl-patchtst-90-10-pt1.ipynb) & [`../SSL_with_patchTST/ssl-patchtst-90-10-pt2.ipynb`](../SSL_with_patchTST/ssl-patchtst-90-10-pt2.ipynb)
- **Supervised DNN Baseline (`Project_Code/Task_2/DNN/`)**:
  - [`../../Task_2/DNN/readme.md`](../../Task_2/DNN/readme.md)
  - [`../../Task_2/DNN/DNN_Paper_90-80_80-20.ipynb`](../../Task_2/DNN/DNN_Paper_90-80_80-20.ipynb) ([`DNN_Paper_90-80_80-20.md`](../../Task_2/DNN/DNN_Paper_90-80_80-20.md))
