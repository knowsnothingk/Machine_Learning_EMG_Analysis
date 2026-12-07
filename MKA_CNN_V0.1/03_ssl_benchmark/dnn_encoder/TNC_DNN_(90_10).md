# Study Notes: `TNC_DNN_(90_10).ipynb`

| Field | Details |
| :--- | :--- |
| **Notebook** | [`TNC_DNN_(90_10).ipynb`](./TNC_DNN_(90_10).ipynb) |
| **Folder** | `Project_Code/SSL_Task4/SSL_With_DNN/` |
| **Dataset / Task** | NinaPro DB7 (22 subjects), Exercise B — 17 hand/wrist gestures (`G13`–`G29`, `restimulus` 13–29), 48 channels (12 sEMG + 36 ACC), 87,614 sliding windows `(48, 400)` |
| **Model / Backbone & SSL Method** | **Backbone**: `DNNBackbone` (`336 → 512 → 256 → 256 → 128`, **404,864** trainable params) on 6 hand-crafted time-domain features per channel (`RMS`, `MAV`, `MAVSLP`, `ZC`, `SSC`, `WL`) <br>**SSL Method**: **TNC (Temporal Neighbourhood Coding)** — **128-dim** encoder embeddings + binary discriminator (`256 → 512 → 1`), fixed temporal neighborhood radius `δ = ±5` windows (`±500 ms`), `mc_sample = 5` non-neighbor negatives per anchor, `Aug.weak` perturbations, `debiased = False` |
| **Evaluation Split / Protocol** | Stratified random window-level **90:10** dev/test split further split by `VAL_FRAC = 0.1111` into **80% / 10% / 10%** (`70,091` train / `8,761` val / `8,762` test windows); 250 SSL pre-training epochs (effective batch 1,024); evaluated via Linear Probe, Shallow Heads (MLP, SVM, DTree, RF), k-NN ($k \in \{1, 5, 20\}$), Label Efficiency (`1%–50%` LP & FT), Embedding Analysis (PCA, t-SNE, UMAP, Silhouette), and Full Fine-Tuning (100 epochs) |
| **Total Cells** | **80 cells** (`Cell 0` to `Cell 79`: 37 Markdown cells + 43 executed Code cells, displaying 8 output PNG plots in `Cell 79`) |
| **Execution Environment** | Kaggle Notebook, NVIDIA Tesla T4 GPU (`cuda`), Python `3.12.12`, Papermill `2.6.0` (total wall duration `28,039.84 s` ≈ `7.79 hours`, `2026-04-07` to `2026-04-08`) |

---

## 1. Purpose of the Notebook

This notebook pre-trains and comprehensively evaluates **Temporal Neighbourhood Coding (TNC; Tonekaboni et al., ICLR 2021)** combined with a **feature-engineered Deep Neural Network (`DNNBackbone`)** on **NinaPro Database 7 (DB7), Exercise B (17 hand/wrist gestures `G13`–`G29`)**.

### Why It Exists & How It Fits into `Project_Code/SSL_Task4/` and `CSE475_ML`
- **Moving Beyond Fully Supervised Baselines (`Task_2` → `SSL_Task4`)**: In `Project_Code/Task_2/DNN/`, a supervised DNN trained on 6 classic time-domain sEMG/ACC descriptors achieved `92.83%` accuracy when given full labels (`90:10`). In clinical and prosthetic sEMG settings, obtaining large labeled gesture datasets is costly, motivating self-supervised learning (SSL) to exploit unlabeled multi-channel recordings.
- **Role in the 4-Method × 3-Backbone SSL Benchmark**: Within [`Project_Code/SSL_Task4/`](../report.md), the capstone team created a unified 80-cell SSL evaluation pipeline to compare four SSL algorithms (**SimCLRv1**, **SimCLRv2**, **BYOL**, and **TNC**) across three architectures (**`ResNet1D`**, **`CustomCNN`**, and **`DNN`**), alongside Transformer-based **PatchTST** runs in [`SSL_with_patchTST/`](../SSL_with_patchTST/ssl-patchtst-90-10-pt1.ipynb). Because each 250-epoch run takes several hours on a Kaggle Tesla T4 GPU, each notebook activates a single flag (`RUN_TNC = True` here) while preserving all four model definitions in the shared codebase.
- **Why TNC for Multimodal EMG + ACC Signals?**: Unlike augmentation-contrastive methods (SimCLR/BYOL), which generate positive pairs purely by perturbing a single window, **TNC exploits temporal continuity** in physiological recordings: windows recorded within a short neighborhood (`±500 ms`) usually reflect the same sustained gesture state, whereas distant windows (`> ±500 ms` away) usually reflect different gestures. Training `DNNBackbone` + a binary discriminator to tell temporal neighbors apart from non-neighbors aims to encode smooth, gesture-consistent dynamics directly into the 128-dim embedding.

### Main Outcome / Takeaway
- **SSL Pre-training**: Pre-training TNC for **250 epochs** took **`23,992.9 s`** (`399.9 min` ≈ `6.66 hours` — nearly double SimCLRv2's runtime because each sample runs `1` anchor + `1` positive + `5` negatives = `7` encoder passes). Validation loss reached its best point (`0.3056`, ~`93.9%` balanced discriminator accuracy around epoch 130–140) before the discriminator started overfitting training pairs (`val_loss = 0.3748` at Ep 250), and `SSLTrainer` cleanly restored the best-validation checkpoint.
- **Frozen Probing vs. End-to-End Fine-Tuning**:
  - On frozen 128-dim embeddings, linear probes struggle (**`45.81%`** Logistic Regression, **`44.53%`** LinearSVC, Silhouette score **`-0.1468`**), while non-linear and local classifiers recover strong performance (**Shallow MLP `74.96%`**, **1-NN cosine `72.41%`**, **Random Forest `70.62%`**).
  - **Unfrozen Full Fine-Tuning achieves `90.69%` accuracy, `0.9069` weighted F1, and `0.9975` OvR ROC-AUC** (`+44.88` percentage points over linear probing) — making **TNC-DNN the strongest fine-tuned model among all four SSL methods on the `DNNBackbone`** (`90.69%` vs. SimCLRv1 `86.69%`, SimCLRv2 `86.57%`, BYOL `85.53%`, per [`../report.md`](../report.md)), and reaching within ~2.1 points of the fully supervised `Task_2/DNN` baseline (`92.83%`).
- **Cross-Architecture Context**: While TNC-DNN wins fine-tuning among DNN SSL runs, it still trails raw-signal `TNC-ResNet1D` (`74.02%` LP / `98.40%` FT) and `TNC-CustomCNN` (`74.24%` LP / `98.68%` FT) because `DNNBackbone` compresses each 400-sample window into 7 scalar statistics per channel before learning begins.

---

## 2. Required Resources & Prerequisites (To Understand Every Cell & Output)

### Python Libraries & Frameworks
- **PyTorch (`torch`, `torch.nn`, `torch.nn.functional`, `torch.utils.data`, `torch.fft`)**: Defines `DNNBackbone`, `TNC`, discriminator MLP, `Adam`, `LambdaLR` warmup, `CosineAnnealingLR`, and custom `TNCTemporalDS` / `MemmapDS` datasets.
- **SciPy (`scipy.io.loadmat`, `scipy.signal.resample_poly`)**: Reads NinaPro DB7 `.mat` recordings and upsamples 148 Hz accelerometer channels to match 2,000 Hz sEMG via rational polyphase resampling.
- **scikit-learn (`StratifiedShuffleSplit`, `StandardScaler`, `LogisticRegression`, `LinearSVC`, `DecisionTreeClassifier`, `RandomForestClassifier`, `MLPClassifier`, `KNeighborsClassifier`, `PCA`, `TSNE`, `sklearn.metrics`)**: Handles data splitting, Z-score standardization, downstream probes/classifiers, dimensionality reduction, and evaluation metrics.
- **UMAP (`umap-learn`)**: Optional non-linear embedding visualization (`HAS_UMAP = True` in this Kaggle runtime).
- **NumPy, Pandas, `collections.defaultdict`, `tqdm.auto`, Matplotlib (`Agg` backend), Seaborn, `IPython.display`**: Memory-mapped I/O (`open_memmap`), binary search (`np.searchsorted`) over per-subject sample offsets, summary tables, and PNG plotting.

### Dataset & Domain Concepts
- **NinaPro DB7 (Exercise B, Gestures `G13`–`G29`)**:
  - Contains **22 subjects** (20 able-bodied + 2 transradial amputees) recorded with 12 Delsys Trigno IM wireless sensors.
  - **48 sensor channels**: **12 sEMG channels** (`2,000 Hz`) + **36 accelerometer (ACC) channels** (3 axes × 12 sensors, upsampled from `148 Hz` to `2,000 Hz`).
  - **Exercise B** comprises 17 functional wrist/hand movements (`restimulus` `13`–`29`, shifted internally to `0`–`16` as `G13`–`G29`). Rest periods (`0`) and other exercises are removed.
- **Sliding Window Segmentation**:
  - Continuous Exercise-B streams per subject are cut into **400-sample windows** (`200 ms`) with **200-sample stride** (`100 ms`, **50% overlap**), generating **87,614 windows** `(87614, 48, 400)` plus metadata `X_meta.npy` `(87614, 2)` storing `[subject_id, sample_offset]`.
  - Window labels use majority vote (`np.bincount(lbls - 13).argmax()`).
- **Hand-Crafted Time-Domain Features (`_extract_features_torch` inside `DNNBackbone`)**:
  Every `(B, 48, 400)` tensor is transformed on GPU into **7 scalars per channel** ($48 \times 7 = \mathbf{336}$ inputs):
  1. **RMS** ($\sqrt{\text{mean}(x^2)}$): signal power/energy (1 scalar).
  2. **MAV** ($\text{mean}(|x|)$): average contraction magnitude (1 scalar).
  3. **MAVSLP** (MAV Slope across `3` segments of `133` samples → `2` adjacent differences): amplitude trend across the 200 ms window (2 scalars).
  4. **ZC** (Zero Crossings with `T = 1e-8`): count of sign reversals with step $\ge T$ (1 scalar).
  5. **SSC** (Slope Sign Changes with `T = 1e-8`): count of local peaks/troughs with adjacent delta $\ge T$ (1 scalar).
  6. **WL** (Waveform Length, $\sum |x_{t+1} - x_t|$): cumulative waveform complexity (1 scalar).
- **TNC Pretext Objective (`TNCTemporalDS` + `TNC`)**:
  - **Temporal Neighborhood Sampling**: For an anchor window at `(sid, offset)` in `tr_idx` (or `vl_idx`), `TNCTemporalDS` uses binary search (`np.searchsorted`) over sorted offsets of the **same subject** within the split to find candidate neighbors within `±delta_samples = ±(5 × 200) = ±1,000` samples (`±500 ms`, i.e., up to `±5` sliding-window steps). It draws **1 positive neighbor** (`pos_i != i`, falling back to `i` if isolated) and **`mc_sample = 5` negative windows** strictly outside `[offset - 1000, offset + 1000]` (preferring same-subject non-neighbors, supplementing from other subjects only if needed).
  - **Weak Augmentations (`Aug.weak`)**: All `7` windows (`anchor`, `pos`, `5 × negs`) pass through `jitter(σ=0.03)` + `scale(±8% per channel)`.
  - **Binary Discriminator Objective**: Encoder maps inputs to `128`-d embeddings (`z_anchor`, `z_pos`, `z_negs`), and discriminator `D([z_a, z_b])` (`256 → 512 → ReLU → Dropout(0.5) → 1`) predicts $p = \sigma(D([z_a, z_b])) \in (0, 1)$, trained to output $p \approx 1$ for `(anchor, pos)` and $p \approx 0$ for `(anchor, neg_k)` via:
    $$\mathcal{L}_{\text{TNC}} = -\ln(p_{\text{pos}} + \epsilon) - \frac{1}{M}\sum_{k=1}^{M} \ln(1 - p_{\text{neg},k} + \epsilon)$$
    *(Note: unlike the original Tonekaboni et al. ICLR 2021 paper, this notebook uses a fixed `±500 ms` radius without ADF stationarity testing and sets `debiased = False`.)*
- **Other SSL Methods Present (Dormant) in the Template**:
  - **SimCLRv1 / SimCLRv2**: Contrastive NT-Xent over two augmented views with 2-layer vs. 3-layer projection heads (`RUN_SIMCLR = False`, `RUN_SIMCLRV2 = False`).
  - **BYOL**: Online predictor vs. EMA target network without negative samples (`RUN_BYOL = False`).
  - **PatchTST** *(separate folder)*: Masked patch Transformer SSL (`SSL_with_patchTST/`).
- **Downstream Evaluation Suite**:
  - **Linear Probe (`LogisticRegression`)**: Sweeps $C \in \{10^{-3}, 10^{-2}, 0.1, 1.0, 10.0\}$ on `val` over standardized frozen embeddings, retrains at `best_C` on `train+val`, tests on `test`.
  - **Shallow Heads**: Non-linear `MLPClassifier(256, 128)`, `LinearSVC`, `DecisionTreeClassifier(max_depth=20)`, and `RandomForestClassifier(100)` fit on standardized frozen `train` embeddings.
  - **k-NN ($k = 1, 5, 20$)**: Cosine nearest-neighbor classification on L2-normalized frozen embeddings.
  - **Label Efficiency (`1%, 5%, 10%, 25%, 50%`)**: Stratified subsets evaluated with both frozen linear probes and unfrozen fine-tuning.
  - **Full Fine-Tuning**: Unfreezes `TNC.encoder` (`lr = 1e-4`) + linear head (`128 → 17`, `lr = 1e-3`) for up to 100 epochs.

### Evaluation Metrics & Output Reading Concepts
- **TNC Discriminator Loss & Balanced Discriminator Accuracy**: For 1 positive + 5 negatives, a random discriminator (`p = 0.5`) yields $\mathcal{L} = -\ln(0.5) - \ln(0.5) = 2\ln(2) \approx 1.3863$ and balanced accuracy `0.50` (`0.5 * (acc_pos + acc_neg)`). Decreasing loss toward `0.30` and rising accuracy toward `93%–94%` indicate the encoder + discriminator reliably separate temporal neighbors from distant segments.
- **Accuracy / Weighted Precision, Recall, F1 / OvR Weighted ROC-AUC**: Weighted metrics weight each gesture by test support (`415` to `647` windows). Weighted Recall equals overall Accuracy. `LinearSVC` lacks `predict_proba`, yielding `roc_auc = NaN`.
- **Silhouette Score ($[-1, +1]$)**: Evaluates global Euclidean cluster compactness vs. separation on `3,000` frozen test embeddings. Negative values (`-0.1468`) mean same-gesture points do not collapse into a single globally separated convex ball (e.g., cross-subject shifts split gestures into multiple modes), even though local 1-NN (`72.41%`) and non-linear MLP (`74.96%`) remain strong.
- **Confusion Matrix & Per-Class ROC**: Inspect per-gesture errors across `G13`–`G29` after fine-tuning (`cm_tnc_90_10.png`, `roc_tnc_90_10.png`).

### Helpful External Reference Links
- [TNC Paper — *Unsupervised Representation Learning for Time Series with Temporal Neighborhood Coding* (Tonekaboni et al., ICLR 2021, arXiv:2106.00750)](https://arxiv.org/abs/2106.00750)
- [SimCLR v1 Paper — *A Simple Framework for Contrastive Learning of Visual Representations* (Chen et al., ICML 2020, arXiv:2002.05709)](https://arxiv.org/abs/2002.05709)
- [SimCLRv2 Paper — *Big Self-Supervised Models are Strong Semi-Supervised Learners* (Chen et al., NeurIPS 2020, arXiv:2006.10029)](https://arxiv.org/abs/2006.10029)
- [BYOL Paper — *Bootstrap Your Own Latent* (Grill et al., NeurIPS 2020, arXiv:2006.07733)](https://arxiv.org/abs/2006.07733)
- [NinaPro Official Portal (DB7 Documentation & Downloads)](https://ninapro.hevs.ch/)
- [PyTorch `torch.nn` Documentation](https://pytorch.org/docs/stable/nn.html) & [`torch.fft` Documentation](https://pytorch.org/docs/stable/fft.html)
- [scikit-learn User Guide (Linear Models, Trees, Ensembles, Manifold Learning, Metrics)](https://scikit-learn.org/stable/user_guide.html)
- [SciPy Signal Processing (`resample_poly`) Documentation](https://docs.scipy.org/doc/scipy/reference/signal.html)
- [NumPy `memmap` Documentation](https://numpy.org/doc/stable/reference/generated/numpy.memmap.html)

---

## 3. Complete Cell-by-Cell Explanation & Output Reading Guide

> Every cell from `Cell 0` to `Cell 79` is documented below in exact notebook order.

### Cell 0 (Markdown) — Section Header: Imports
- **What this cell does**: Renders the heading `## Imports` introducing the environment setup block.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Starts the unified SSL pipeline notebook prior to Cell 1's library imports.

---

### Cell 1 (Code) — Library Imports, Backend Configuration & Environment Setup
- **What this cell does**:
  - Imports standard library utilities (`os`, `gc`, `time`, `json`, `random`, `warnings`, `Path`, `deepcopy`, `gcd`), numerical/signal modules (`numpy`, `pandas`, `scipy.io`, `scipy.signal.resample_poly`), plotting packages (`matplotlib` with `'Agg'` backend set before importing `pyplot`, `seaborn`, `tqdm.auto`), PyTorch (`torch`, `nn`, `F`, `Dataset`, `DataLoader`, `Adam`, `CosineAnnealingLR`), and scikit-learn splitters, classifiers, manifold methods (`PCA`, `TSNE`), and metrics.
  - Checks for optional `umap.UMAP` (`HAS_UMAP`), suppresses Python warnings (`warnings.filterwarnings('ignore')`), sets `TF_CPP_MIN_LOG_LEVEL='3'` and `CUDA_MODULE_LOADING='LAZY'`, and configures the plotting palette (`seaborn-v0_8-darkgrid` / `ggplot`, `husl`).
- **Observed Output**:
  - C++/XLA CUDA plugin registration messages (`Unable to register cuFFT factory`, `cuDNN factory`, `cuBLAS factory`, `computation placer already registered`).
  - `UMAP available.`
  - `Imports OK`
- **How to read & relate this output**: The XLA/CUDA messages are harmless Kaggle container startup logs (outside Python's `warnings` filter). `UMAP available.` confirms Cell 51 will generate UMAP embeddings alongside PCA and t-SNE.

---

### Cell 2 (Markdown) — Section Header: Model Selection
- **What this cell does**: Renders `## Model Selection` before the SSL run switches.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 3, which specifies which SSL method runs in this notebook.

---

### Cell 3 (Code) — SSL Method Toggle Flags
- **What this cell does**:
  - Defines boolean flags controlling which SSL pre-training cell (Cells 63, 65, 67, 69) runs:
    - `RUN_SIMCLR = False`
    - `RUN_SIMCLRV2 = False`
    - `RUN_BYOL = False`
    - `RUN_TNC = True`
  - Builds `selected` and raises `ValueError` if all flags are `False`.
- **Observed Output**:
  - `Selected models: ['TNC']`
- **How to read & relate this output**: Confirms only **TNC** will pre-train and populate `ssl_models`, while SimCLR, SimCLRv2, and BYOL are defined in memory (Cells 17, 19, 21) and skipped in Cells 63–67.

---

### Cell 4 (Markdown) — Section Header: Configuration
- **What this cell does**: Renders `## Configuration`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces the global `Config` class in Cell 5.

---

### Cell 5 (Code) — Dataset Auto-Discovery, Global `Config`, Seeds & Directories
- **What this cell does**:
  - Defines `_find_kaggle_input()`, scanning `/kaggle/input` up to depth 5 for folders containing `subject_*` directories; if `/kaggle/input` does not exist or no match is found, falls back to `/kaggle/input/datasets/rayaanraza1/ninapro-db7`.
  - Defines `Config` containing working paths (`/kaggle/working/ckpts_ssl`, `cache_exB`, `splits`, `plots_ssl`, `results_ssl`), dataset parameters (`SUBJECTS = 1..22`, `EMG_FS = 2000`, `ACC_FS = 148`, `LBL_KEY = 'restimulus'`, `GESTURE_MIN = 13`, `GESTURE_MAX = 29`, `N_CLASSES = 17`, `EMG_CH = 12`), windowing (`WIN_MS = 200` → `WIN_SAMPLES = 400`, `STEP_MS = 100` → `STEP_SAMPLES = 200`), shared SSL dimensions (`BASE_FILTERS = 64` [unused by DNN], `FEAT_DIM = 128`, `PROJ_DIM = 128`, `PRED_DIM = 256`, `TEMPERATURE = 0.07`), DNN settings (`ZC_SSC_THRESHOLD = 1e-8`, `MAVSLP_SEGMENTS = 3`, `DNN_HIDDEN = [512, 256, 256]`, `DNN_DROPOUT = 0.20`), SSL training (`SSL_EPOCHS = 250`, `SSL_BATCH = 256`, `SSL_ACCUM = 4` → effective batch `1024`, `SSL_LR = 3e-4`, `SSL_WARMUP = 10`, `SSL_WD = 1e-4`), fine-tuning (`FT_EPOCHS = 100`, `FT_BATCH = 256`, `FT_LR = 1e-3`, `FT_WD = 1e-4`, `FT_PATIENCE = 15`), and split proportions (`TEST_FRAC = 0.10`, `VAL_FRAC = round(0.10 / 0.90, 4) = 0.1111`).
  - Sets `SEED = 42` for `random`, `numpy`, and `torch`/`cuda`, selects GPU (`cuda`), and creates the 5 output directories.
- **Observed Output**:
  - `Device      : cuda`
  - `Window      : 400 samples  (200 ms @ 2000 Hz)`
  - `Classes     : 17  (G13-G29)`
  - `SSL epochs  : 250`
- **How to read & relate this output**: Confirms GPU execution (`cuda`), 200 ms windows (`400` samples), 17 gesture classes, and 250 pre-training epochs. Notice `VAL_FRAC = 0.1111` of the remaining 90% equals `10%` of the whole dataset, yielding an `80% / 10% / 10%` train/val/test partition under the `"90:10"` label.

---

### Cell 6 (Markdown) — Section Header: Data Loading & Windowing
- **What this cell does**: Renders `## Data Loading & Windowing`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces `EMGPreprocessor` and `DataManager` in Cell 7.

---

### Cell 7 (Code) — `EMGPreprocessor` and `DataManager` Classes
- **What this cell does**:
  - **`EMGPreprocessor`**:
    - `_key(data, names)`: Case-insensitive key lookup inside `.mat` files (`emg`, `acc`/`glove`, `restimulus`/`stimulus`/`label`/`labels`).
    - `load(mat_path)`: Loads `emg` (`float32`) and `labels` (`int32`). If `acc` exists and length differs from `emg`, upsamples `acc` from `148 Hz` via `resample_poly(acc, up // g, dn // g, axis=0)` where `up = round(len(emg) / len(acc) * 148)` and `dn = 148`, trimming or zero-padding to `len(emg)`. Clips to `min(len(emg), len(labels))` and keeps only samples with `13 <= labels <= 29`.
  - **`DataManager`**:
    - `load_all()`: Iterates `S01`–`S22`, reads/writes per-subject compressed cache `/kaggle/working/cache_exB/subj_{sid:02d}_exB.npz`.
    - `build_windows_to_disk(subjects, n_acc_ch)`: Loads or builds `X_raw.npy`, `y_raw.npy`, and `X_meta.npy` in `/kaggle/working/splits/`. Pass 1 counts windows (`max(0, (len(emg) - 400) // 200 + 1)`); Pass 2 allocates memory-mapped `.npy` files via `open_memmap`, concatenates `[emg, acc]`, stores transposed windows `(48, 400)`, majority-vote labels (`0..16`), and **`X_meta.npy[cursor] = [sid, s]`** (`subject_id`, `sample_offset`).
- **Observed Output**:
  - `Data classes defined.`
- **How to read & relate this output**: `X_meta.npy` written in this cell is **specifically required by `TNCTemporalDS`** (Cells 23 and 69) to identify which windows belong to the same subject and lie within the `±delta_samples` temporal neighborhood. Note that filtering out rest (`0`) before slicing concatenates separate repetitions end-to-end, so `sample_offset` tracks offsets in the filtered Exercise-B stream rather than raw wall-clock recording time.

---

### Cell 8 (Markdown) — Augmentation Recipe Table
- **What this cell does**: Displays the weak vs. strong augmentation specification table (`Gaussian Jitter`, `Amplitude Scale`, `Time Shift`, `Time Mask`, `Channel Drop`, `Frequency Mask`) and mentions saving to `results_ssl/aug_recipe.json`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Documents the augmentation hyperparameters implemented in Cell 9. Note that while SimCLR/SimCLRv2 use `strong`, **TNC (Cell 69) uses `Aug.weak`** (`jitter` + `scale`) so temporal neighborhood signals are not overly distorted.

---

### Cell 9 (Code) — `Aug` Augmentation Pipeline & Recipe Export
- **What this cell does**:
  - Implements `Aug` with `RECIPE` and static PyTorch tensor transforms:
    - `jitter(x, s)`: Additive Gaussian noise (`σ = 0.03` weak, `0.05` strong).
    - `scale(x, s)`: Independent per-channel multiplicative gain `1.0 + s * randn(C, 1)` (`±8%` weak, `±15%` strong).
    - `time_shift(x, frac=0.10)`: Zero-padded temporal shift by `±40` samples.
    - `time_mask(x, frac=0.10)`: Zeroes a random `40`-sample slice.
    - `freq_mask(x, frac=0.05)`: Zeroes `max(1, int(0.05 * 201)) = 10` contiguous `rfft` frequency bins and reconstructs via `irfft`.
    - `chan_drop(x, p=0.10)`: Zeroes channels with probability `0.10`.
  - Exposes `Aug.weak(x)` (`jitter` + `scale`) and `Aug.strong(x)` (all 6 operations) and writes `Aug.RECIPE` to `/kaggle/working/results_ssl/aug_recipe.json`.
- **Observed Output**:
  - `Augmentation recipe saved -> /kaggle/working/results_ssl/aug_recipe.json`
  - `WEAK  view : ['jitter', 'scale']`
  - `STRONG view: ['jitter', 'scale', 'time_shift', 'time_mask', 'chan_drop', 'freq_mask']`
  - `Augmentations defined.`
- **How to read & relate this output**: Confirms `aug_recipe.json` is saved on disk and `Aug.weak` (used by `TNCTemporalDS` in Cell 69) applies light jitter and amplitude scaling.

---

### Cell 10 (Markdown) — Memory-Efficient Datasets Overview
- **What this cell does**: Notes that all dataset classes open `numpy.memmap` arrays so only active batches are paged into system RAM rather than loading the ~6.7 GB array at once.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces the shared base datasets in Cell 11.

---

### Cell 11 (Code) — `MemmapDS`, `LabeledMemmapDS`, `PairedViewMemmapDS` & Worker Init
- **What this cell does**:
  - `MemmapDS`: Opens `X` and `y` with `mmap_mode='r'`, provides `_worker_init()` / `_worker_init_fn()` for PyTorch multiprocessing worker safety, and defines `_get_xy(i)` returning a float32 tensor `(48, 400)` and integer label.
  - `LabeledMemmapDS`: Returns `(x, y_tensor)` for feature extraction, linear probes, shallow heads, k-NN, and fine-tuning.
  - `PairedViewMemmapDS`: Returns two augmented views `(aug1(x), aug2(x))` for contrastive/BYOL pre-training.
- **Observed Output**:
  - `Memory-efficient dataset classes defined.`
- **How to read & relate this output**: `LabeledMemmapDS` and `_worker_init_fn` are used throughout downstream evaluation of TNC (Cell 73), while `TNCTemporalDS` (Cell 23) implements the custom temporal neighborhood memmap dataset for TNC pre-training.

---

### Cell 12 (Markdown) — Section Header: Backbone: DNN
- **What this cell does**: Renders `## Backbone: DNN`, noting that `DNNBackbone` is shared across all SSL methods.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cells 13–14, distinguishing the `SSL_With_DNN` experiments from `SSL_With_ResNet1D` and `SSL_With_CustomCNN`.

---

### Cell 13 (Code) — Vectorized GPU Feature Extraction (`_extract_features_torch`)
- **What this cell does**:
  - Computes 6 classical time-domain feature sets in vectorized PyTorch from `(B, 48, 400)`:
    1. `rms`: Root Mean Square `(B, 48)`
    2. `mav`: Mean Absolute Value `(B, 48)`
    3. `mavslp`: Mean Absolute Value Slope across `3` segments of length `400 // 3 = 133` (`torch.diff` → `(B, 48, 2)`)
    4. `zc`: Thresholded Zero Crossings (`T = 1e-8`) `(B, 48)`
    5. `ssc`: Thresholded Slope Sign Changes (`T = 1e-8`) `(B, 48)`
    6. `wl`: Waveform Length (`sum(|diff(x)|)`) `(B, 48)`
  - Interleaves all 7 values per channel (`[rms, mav, mavslp0, mavslp1, zc, ssc, wl]`) into a flat tensor of shape `(B, 336)`.
- **Observed Output**: None (function definition cell).
- **How to read & relate this output**: Because feature computation runs dynamically inside PyTorch, `Aug.weak` perturbations applied to `(48, 400)` windows by `TNCTemporalDS` propagate directly into perturbed 336-dim feature vectors during TNC pre-training.

---

### Cell 14 (Code) — `DNNBackbone` and Shared `mlp` Helper
- **What this cell does**:
  - Defines `DNNBackbone(n_channels, feat_dim=128, hidden=[512, 256, 256], dropout=0.20, n_segments=3, T=1e-8)`:
    - Computes `n_feat = 48 * 7 = 336`.
    - Stacks 3 blocks (`336 → 512`, `512 → 256`, `256 → 256`) of `Linear → BatchNorm1d → ReLU(inplace=True) → Dropout(0.20)`.
    - Appends `Linear(256, 128) → BatchNorm1d(128)` (no ReLU or Dropout).
    - Initializes `Linear` layers using `kaiming_uniform_(..., nonlinearity='relu')` and zero biases.
    - `count_params()` returns **`404,864`** trainable parameters.
  - Also defines `mlp(in_d, hid_d, out_d)` (`Linear → BN → ReLU → Linear`) used by `SimCLR`.
- **Observed Output**:
  - `DNNBackbone defined.`
- **How to read & relate this output**: `DNNBackbone` serves directly as `TNC.encoder`, outputting 128-dim embeddings used by both the TNC discriminator (Cell 25) and every downstream evaluator (Cell 73).

---

### Cell 15 (Markdown) — Section Header: SSL Model Definitions
- **What this cell does**: Renders `## SSL Model Definitions`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Groups Cells 16–25 defining all four SSL algorithms.

---

### Cell 16 (Markdown) — Subsection Header: SimCLR
- **What this cell does**: Renders `### SimCLR`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 17.

---

### Cell 17 (Code) — `SimCLR` (v1) Model Definition (Inactive Here)
- **What this cell does**: Defines `SimCLR` (`DNNBackbone` + 2-layer `mlp(128, 256, 128)` + `_nt_xent` loss at `temp=0.07`).
- **Observed Output**:
  - `SimCLR v1 defined.`
- **How to read & relate this output**: Part of the shared template; skipped in Cell 63 (`RUN_SIMCLR = False`).

---

### Cell 18 (Markdown) — Subsection Header: SimCLRv2
- **What this cell does**: Renders `### SimCLRv2`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 19.

---

### Cell 19 (Code) — `SimCLRv2` Model Definition & `distill_fine_tune` (Inactive Here)
- **What this cell does**: Defines `SimCLRv2` (`DNNBackbone` + 3-layer `ModuleList` projector with `ft_proj_selector=1`, `_nt_xent`, and `distill_loss`) plus the 2-phase `distill_fine_tune(...)` helper.
- **Observed Output**:
  - `SimCLRv2 defined.`
- **How to read & relate this output**: Part of the shared template; skipped in Cell 65 (`RUN_SIMCLRV2 = False`).

---

### Cell 20 (Markdown) — Subsection Header: BYOL
- **What this cell does**: Renders `### BYOL`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 21.

---

### Cell 21 (Code) — `BYOL` Model Definition (Inactive Here)
- **What this cell does**: Defines `_byol_proj_mlp`, `_byol_pred_mlp`, and `BYOL` (online network + predictor + stop-grad EMA target network updated by cosine schedule `0.996 → 1.0`).
- **Observed Output**:
  - `BYOL defined.`
- **How to read & relate this output**: Part of the shared template; skipped in Cell 67 (`RUN_BYOL = False`).

---

### Cell 22 (Markdown) — Subsection Header: TNCTemporalDS
- **What this cell does**: Renders `### TNCTemporalDS`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces the custom temporal dataset required by the active TNC model in Cell 23.

---

### Cell 23 (Code) — `TNCTemporalDS` Temporal Neighborhood Sampling Dataset (Active)
- **What this cell does**:
  - Defines `TNCTemporalDS(x_normed_path, global_split_idx, meta_all_path, delta_steps=5, mc_sample=5, aug=None)`:
    - Memory-maps `x_normed_path` (`X_tr_n.npy` or `X_vl_n.npy`) and slices `self.meta = meta_all[global_split_idx].copy()` so row `local_i` maps accurately to `[sid, sample_offset]`.
    - Sets `self.delta_samples = int(5 * 200) = 1,000` samples (`±500 ms` @ `2,000 Hz`).
    - Groups `(sample_offset, local_i)` pairs by `subject_id` and sorts chronologically per subject into `self.subj_offsets[sid]` and `self.subj_locals[sid]`.
    - In `__getitem__(i)`:
      1. Finds neighborhood slice `[lo, hi)` in `offs` via `np.searchsorted(offs, off ± 1000)` ($O(\log N)$).
      2. **Positive sampling**: Collects `neigh_locs = locs[lo:hi]` excluding `i` itself (falling back to `[i]` only if isolated), and picks 1 random positive `pos_i`.
      3. **Negative sampling**: Collects `out_locs = np.concatenate([locs[:lo], locs[hi:]])` (same subject, outside `±500 ms`). If `len(out_locs) >= 5`, samples `5` negatives without replacement; otherwise supplements from any non-neighbor index in the split.
      4. Loads `x_anchor`, `x_pos`, and `5` `x_negs`, applying `self.aug` (`Aug.weak`) to each of the 7 windows, returning `(x_anchor, x_pos, x_negs)` with `x_negs` shaped `(5, 48, 400)`.
- **Observed Output**:
  - `TNCTemporalDS defined.`
- **How to read & relate this output**: This cell explains why TNC takes nearly twice as long per epoch as SimCLRv2: every single dataset item executes binary search, random sampling, **7 memmap reads**, and **7 weak augmentations** on CPU, producing a batch of `256 + 256 + 1,280 = 1,792` windows per GPU forward pass.

---

### Cell 24 (Markdown) — Subsection Header: TNC — Temporal Neighbourhood Coding
- **What this cell does**: Renders `### TNC — Temporal Neighbourhood Coding`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces the active `TNC` neural module in Cell 25.

---

### Cell 25 (Code) — `TNC` Model & Discriminator Loss Definition (Active Model)
- **What this cell does**:
  - Defines `TNC(n_ch, feat_dim=128, mc_sample=5, debiased=False, tau_plus=0.05)`:
    - `self.encoder = DNNBackbone(n_ch, 128)` (`404,864` params).
    - `self.disc`: Binary discriminator MLP operating directly on concatenated 128-d encoder embeddings:
      `Linear(256, 512) → ReLU(inplace=True) → Dropout(0.5) → Linear(512, 1)`.
    - `forward(x_anchor, x_pos, x_negs)`: Encodes `z_anchor` `(B, 128)`, `z_pos` `(B, 128)`, and flattens `x_negs` `(B, 5, 48, 400) → (5B, 48, 400)` to encode `z_negs` `(B, 5, 128)`.
    - `_tnc_loss(z_anchor, z_pos, z_negs)`:
      - Computes `p_pos = sigmoid(disc([z_anchor, z_pos]))` `(B,)` and `p_neg = sigmoid(disc([z_anchor, z_neg_k]))` `(B, 5)`.
      - Standard loss (`debiased=False`, active here):
        `l_pos = -log(p_pos + 1e-8)`, `l_neg = -log(1 - p_neg + 1e-8).mean(dim=1)`, `loss = (l_pos + l_neg).mean()`.
      - Balanced discriminator accuracy: `acc = 0.5 * ((p_pos > 0.5).float().mean() + (p_neg < 0.5).float().mean())`.
      - Also contains an optional `debiased` PU-learning branch (`tau_plus=0.05`) that is **inactive** when `debiased=False`.
    - `encode(x)`: Returns `self.encoder(x)` (**128-dim** embeddings).
- **Observed Output**:
  - `TNC defined.`
- **How to read & relate this output**: Unlike SimCLRv2 (which inserts a 3-layer projection head and keeps block 0 for downstream tasks), `TNC` applies the discriminator directly to `DNNBackbone` output, so `TNC.encode(x)` outputs **128-dim** embeddings (`fd = 128` in Cell 73, `0.000805` GFLOPs).

---

### Cell 26 (Markdown) — Section Header: SSL Trainer
- **What this cell does**: Renders `## SSL Trainer`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces `SSLTrainer` in Cell 27.

---

### Cell 27 (Code) — `SSLTrainer` Unified Pre-training Engine
- **What this cell does**:
  - Defines `SSLTrainer(model, name)`:
    - `_step(loader, opt=None, accum_steps=1)`: Unpacks `batch` dynamically via `self.model(*inputs)` — seamlessly supporting TNC's 3-tensor tuple `(x_anchor, x_pos, x_negs)`. Accumulates gradients across `4` micro-batches (`effective batch = 256 × 4 = 1024`).
    - `fit(tr_dl, val_dl=None)`: Trains all learnable parameters (`DNNBackbone` + `TNC.disc`) using `Adam(lr=3e-4, weight_decay=1e-4)` with 10-epoch linear warmup (`LambdaLR`) followed by 240-epoch `CosineAnnealingLR` down to `1e-6`. Saves `/kaggle/working/ckpts_ssl/tnc.pt` whenever `val_loss < best`. Runs all `250` epochs (does not break on `pat`), then reloads the best-val checkpoint and exports `self.model.encoder.state_dict()` to `/kaggle/working/ckpts_ssl/tnc_encoder_frozen.pt`.
- **Observed Output**:
  - `SSLTrainer defined.`
- **How to read & relate this output**: Notice how vital best-checkpoint reloading is for TNC: as seen in Cell 69, TNC validation loss reaches its minimum (`0.3056`) mid-run and increases later as the discriminator begins memorizing training pairs (`val_loss = 0.3748` at Ep 250). Reloading `tnc.pt` restores the `0.3056` checkpoint before downstream evaluation.

---

### Cell 28 (Markdown) — Section Header: Downstream Evaluation Functions
- **What this cell does**: Renders `## Downstream Evaluation Functions`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Groups Cells 29–44 defining all evaluation protocols `(A)–(F)`.

---

### Cell 29 (Markdown) — Subsection Header: Extract Features
- **What this cell does**: Renders `### Extract Features`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces `extract_features` in Cell 30.

---

### Cell 30 (Code) — `extract_features` Frozen Representation Extractor
- **What this cell does**: Batches `LabeledMemmapDS` (`batch_size=512`, `shuffle=False`) through `model.encode(xb)` inside `torch.no_grad()`, returning an `(N, 128)` NumPy array for TNC (with optional row-wise L2 normalization when `l2_norm=True`).
- **Observed Output**: None (function definition cell).
- **How to read & relate this output**: Used to extract frozen 128-dim TNC embeddings for Linear Probe, Shallow Heads, k-NN, Linear Label Efficiency, and PCA/t-SNE/UMAP.

---

### Cell 31 (Markdown) — Subsection Header: Estimate Gflops
- **What this cell does**: Renders `### Estimate Gflops`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces `estimate_gflops` in Cell 32.

---

### Cell 32 (Code) — `estimate_gflops` Forward FLOP Counter
- **What this cell does**: Hooks `nn.Conv1d`, `nn.Linear`, and `nn.BatchNorm1d`, passes `(1, 48, 400)` through `model.encode(x_dummy)`, and returns `total_ops / 1e9`.
- **Observed Output**: None (function definition cell).
- **How to read & relate this output**: Computes **`0.000805` GFLOPs** (`0.001` rounded to 3 decimals) for `TNC.encode(x)` in Cells 73 and 78. Note that hand-crafted arithmetic ops inside `_extract_features_torch` are not `nn.Module` layers and are excluded from this FLOP count.

---

### Cell 33 (Markdown) — Subsection Header: Linear Probe
- **What this cell does**: Renders `### Linear Probe`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces `linear_probe` in Cell 34.

---

### Cell 34 (Code) — `linear_probe` Multinomial Logistic Regression Evaluator
- **What this cell does**: Extracts frozen 128-dim embeddings for train/val/test, fits `StandardScaler` on `Ztr` only, sweeps `C ∈ (0.001, 0.01, 0.1, 1.0, 10.0)` using `LogisticRegression(max_iter=2000, solver='lbfgs', multi_class='multinomial')` on `val`, retrains at `best_C` on `train+val` (`78,852` windows), and reports test Accuracy, Weighted Precision/Recall/F1, and OvR Weighted ROC-AUC.
- **Observed Output**: None (function definition cell).
- **How to read & relate this output**: Evaluates whether the 17 gesture classes are linearly separable in frozen 128-dim TNC space.

---

### Cell 35 (Markdown) — Subsection Header: Shallow Heads
- **What this cell does**: Renders `### Shallow Heads`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces `shallow_heads` in Cell 36.

---

### Cell 36 (Code) — `shallow_heads` (MLP, LinearSVC, Decision Tree, Random Forest)
- **What this cell does**: Extracts frozen `Ztr` (`70,091 × 128`) and `Zte` (`8,762 × 128`), standardizes via `StandardScaler` fit on `Ztr`, and evaluates four scikit-learn classifiers: `MLPClassifier(256, 128)`, `LinearSVC(max_iter=3000, C=1.0)` (`roc_auc=NaN`), `DecisionTreeClassifier(max_depth=20)`, and `RandomForestClassifier(n_estimators=100)`.
- **Observed Output**: None (function definition cell).
- **How to read & relate this output**: Compares non-linear probes (`MLP`, `RF`, `DTree`) against linear `LinearSVC` on frozen TNC features.

---

### Cell 37 (Markdown) — Subsection Header: KNN
- **What this cell does**: Renders `### KNN`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces `knn_accuracy` in Cell 38.

---

### Cell 38 (Code) — `knn_accuracy` Cosine Nearest-Neighbor Evaluator
- **What this cell does**: Extracts L2-normalized 128-dim embeddings and evaluates `KNeighborsClassifier(n_neighbors=k, metric='cosine')` for `k ∈ (1, 5, 20)`.
- **Observed Output**: None (function definition cell).
- **How to read & relate this output**: Probes local geometric purity in cosine embedding space without training any downstream weights.

---

### Cell 39 (Markdown) — Subsection Header: Label Efficiency (Linear)
- **What this cell does**: Renders `### Label Efficiency (Linear)`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces `label_efficiency` in Cell 40.

---

### Cell 40 (Code) — `label_efficiency` Frozen Linear Probe Curve (`1%–50%`)
- **What this cell does**: Draws stratified subsets at `1%, 5%, 10%, 25%, 50%` (`700` to `35,045` training windows), standardizes frozen embeddings per subset, fits `LogisticRegression(C=1.0, solver='saga', max_iter=2000 if frac<=0.05 else 1000)` inside a `warnings.catch_warnings()` block that displays `ConvergenceWarning`, and logs test accuracy.
- **Observed Output**: None (function definition cell).
- **How to read & relate this output**: Measures frozen-encoder linear classification under reduced label budgets.

---

### Cell 41 (Markdown) — Subsection Header: Label Efficiency (Fine-tuned)
- **What this cell does**: Renders `### Label Efficiency (Fine-tuned)`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces `label_efficiency_finetune` in Cell 42.

---

### Cell 42 (Code) — `label_efficiency_finetune` End-to-End Curve (`1%–50%`)
- **What this cell does**: Draws the same stratified subsets (`1%, 5%, 10%, 25%, 50%`) and calls `fine_tune(deepcopy(model), ...)` for each fraction against the full validation (`8,761`) and test (`8,762`) sets.
- **Observed Output**: None (function definition cell).
- **How to read & relate this output**: Measures how much unfrozen end-to-end fine-tuning helps TNC-DNN across scarce-label regimes.

---

### Cell 43 (Markdown) — Subsection Header: Fine-Tuning
- **What this cell does**: Renders `### Fine-Tuning`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces `fine_tune` in Cell 44.

---

### Cell 44 (Code) — `fine_tune` Unfrozen End-to-End Supervised Fine-Tuning
- **What this cell does**:
  - Attaches `nn.Linear(128, 17)` on top of `TNC.encode(x)` (`DNNBackbone`).
  - Uses differential learning rates (`ENC_LR = 1e-4` for encoder/TNC, `HEAD_LR = 1e-3` for linear head), `Adam(wd=1e-4)`, `CosineAnnealingLR(T_max=100, eta_min=1e-6)`, `CrossEntropyLoss`, and `batch_size = 256`.
  - Runs up to `100` epochs, saving the lowest val-loss checkpoint (`tnc_ft_<tag>.pt`), resetting patience at `WARMUP_EP = 20`, and early-stopping if `pat >= 15` after epoch 20. Reloads the best checkpoint and evaluates on `test`.
- **Observed Output**:
  - `Evaluation functions defined.`
- **How to read & relate this output**: Marks all evaluation functions ready. Note that `model.parameters()` includes `self.disc` parameters (even though `model.encode(x)` never runs `self.disc`, so `disc` receives zero gradient and `Adam` weight decay only mildly decays unused weights, harmlessly leaving `self.encoder` unaffected).

---

### Cell 45 (Markdown) — Section Header: Visualisation Functions
- **What this cell does**: Renders `## Visualisation Functions`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cells 46–51.

---

### Cell 46 (Code) — `plot_loss_curves` Pre-training Loss Plotter
- **What this cell does**: Plots `train` (solid) and `val` (dashed) SSL loss curves over 250 epochs and saves `ssl_loss_curves.png` (`dpi=150`).
- **Observed Output**: None (function definition cell).
- **How to read & relate this output**: Called in Cell 71 and regenerated in Cell 78.

---

### Cell 47 (Code) — `plot_bar_comparison` Linear Probe vs. Fine-Tune Bar Plotter
- **What this cell does**: Plots grouped bars comparing `linear_probe` vs. `fine_tune` on `accuracy`, `f1_w`, and `roc_auc`, saving `ssl_comparison.png`.
- **Observed Output**: None (function definition cell).
- **How to read & relate this output**: Called in Cell 78 (`main()` Section 12).

---

### Cell 48 (Code) — `plot_cm` Confusion Matrix Plotter
- **What this cell does**: Renders side-by-side raw count and row-normalized `17 × 17` confusion matrix heatmaps and saves `cm_<tag>.png`.
- **Observed Output**: None (function definition cell).
- **How to read & relate this output**: Called in Cell 73 (`cm_tnc_90_10.png`).

---

### Cell 49 (Code) — `plot_roc` Multi-Class OvR ROC Curve Plotter
- **What this cell does**: Binarizes test labels into 17 One-vs-Rest curves with per-class AUC scores and saves `roc_<tag>.png`.
- **Observed Output**: None (function definition cell).
- **How to read & relate this output**: Called in Cell 73 (`roc_tnc_90_10.png`).

---

### Cell 50 (Code) — `plot_label_efficiency` Label-Efficiency Curve Plotter
- **What this cell does**: Plots solid curves (`-`, circles) for frozen Linear Probe and dashed curves (`--`, squares) for Fine-Tune across `1%–50%` labeled training data, saving `label_efficiency.png`.
- **Observed Output**: None (function definition cell).
- **How to read & relate this output**: Called in Cell 75 and regenerated in Cell 78.

---

### Cell 51 (Code) — `plot_embeddings` PCA, t-SNE, UMAP & Silhouette Analysis
- **What this cell does**: Subsamples up to `3,000` test embeddings (`SEED = 42`), fits 2D `PCA`, `TSNE(perplexity=40)`, and `UMAP` saving `pca_tnc.png`, `tsne_tnc.png`, and `umap_tnc.png`, and computes `silhouette_score(Z, y)` on the 3,000-point 128-dim subset.
- **Observed Output**:
  - `Visualisation functions defined.`
- **How to read & relate this output**: Marks completion of all plotting definitions before Cell 53 begins loading data.

---

### Cell 52 (Markdown) — Section Header: Load NinaPro DB7
- **What this cell does**: Renders `## Load NinaPro DB7`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Signals data ingestion in Cell 53.

---

### Cell 53 (Code) — Load & Cache All 22 NinaPro DB7 Subjects (Exercise B)
- **What this cell does**: Instantiates `dm = DataManager()` and executes `sids, n_acc_ch = dm.load_all()` across all 22 subjects.
- **Observed Output**:
  - Two `tqdm` progress bars followed by all 22 subjects loading cleanly (`EMG=12ch ACC=36ch` each):
    - `S01: 836,278` | `S02: 981,857` | `S03: 793,505` | `S04: 1,030,056` | `S05: 727,456` | `S06: 791,365`
    - `S07: 633,593` | `S08: 740,815` | `S09: 802,119` | `S10: 723,376` | `S11: 1,043,164` | `S12: 750,726`
    - `S13: 830,746` | `S14: 803,185` | `S15: 818,191` | `S16: 801,268` | `S17: 734,520` | `S18: 792,861`
    - `S19: 724,143` | `S20: 714,657` | `S21: 854,172` | `S22: 601,704`
  - `Subjects loaded : [1, 2, ..., 22]`
  - `ACC channels    : 36`
- **How to read & relate this output**: Confirms all 22 subjects (`17,529,757` filtered Exercise B samples total) loaded without error and cached to `/kaggle/working/cache_exB/`.

---

### Cell 54 (Markdown) — Section Header: Build Sliding Windows → Disk
- **What this cell does**: Notes that windows write directly to disk via `numpy.memmap`, capping RAM usage near ~1 GB.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 55.

---

### Cell 55 (Code) — Generate Memory-Mapped Sliding Windows (`87,614 × 48 × 400`) & Metadata
- **What this cell does**: Calls `xp, yp, mp, n_ch = dm.build_windows_to_disk(sids, n_acc_ch)`, inspects array shapes, sets `N_total = 87,614`, and builds `class_names = ['G13', ..., 'G29']`.
- **Observed Output**:
  - `Pass 1/2: counting windows...` → `Total windows: 87,614  n_ch=48`
  - `Pass 2/2: writing windows to disk...`
  - `Windowed: X=(87614, 48, 400)  y=(87614,)  meta=(87614, 2)`
  - `Windows  : 87,614`
  - `Shape    : (87614, 48, 400)  (N x channels x time)`
  - `Channels : 48  (EMG=12, ACC=36)`
  - `File     : /kaggle/working/splits/X_raw.npy`
  - `Classes  : ['G13', 'G14', ..., 'G29']`
- **How to read & relate this output**: Confirms creation of `X_raw.npy` (~`6.73 GB`), `y_raw.npy`, and critically `X_meta.npy` `(87614, 2)` holding `[subject_id, sample_offset]` for `TNCTemporalDS`.

---

### Cell 56 (Markdown) — Section Header: Index-Based Split + Online Normalisation Stats
- **What this cell does**: Explains index-only splitting and online batch-wise training statistics (<0.5 GB peak RAM).
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 57.

---

### Cell 57 (Code) — Stratified 90:10 / 80:10:10 Splitting & Channel-Wise Z-Score Stats
- **What this cell does**:
  - Splits `87,614` windows via `StratifiedShuffleSplit` (`SEED = 42`): `te_idx = 8,762` (10%), `vl_idx = 8,761` (10%), `tr_idx = 70,091` (80%). Saves split arrays and labels to `splits/`.
  - Computes per-channel `norm_mean` and `norm_std` (`var >= 1e-8`) strictly across `tr_idx` in 2,000-window chunks (`36` chunks).
- **Observed Output**:
  - `train=70,091  val=8,761  test=8,762`
  - `norm_mean range : [-0.9288, 0.9082]`
  - `norm_std range  : [0.0001,  0.4111]`
  - `Split + normalisation stats saved.`
- **How to read & relate this output**: Standardizing each of the 48 channels using training-only stats prevents data leakage and aligns disparate sEMG/ACC signal scales (`min std = 0.0001`, `max std = 0.4111`).

---

### Cell 58 (Markdown) — Section Header: Write Normalised Splits to Disk
- **What this cell does**: Renders `## Write Normalised Splits to Disk`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 59.

---

### Cell 59 (Code) — Materialize Normalized `X_tr_n.npy`, `X_vl_n.npy`, `X_te_n.npy`
- **What this cell does**: Normalizes raw windows `(chunk - norm_mean) / norm_std` into sequential memory-mapped split arrays `X_tr_n.npy`, `X_vl_n.npy`, `X_te_n.npy` and sets sequential index vectors `tr_seq`, `vl_seq`, `te_seq`.
- **Observed Output**:
  - `Written: X_tr_n.npy (70,091 windows)`
  - `Written: X_vl_n.npy (8,761 windows)`
  - `Written: X_te_n.npy (8,762 windows)`
  - `train=70,091  val=8,761  test=8,762`
  - `All normalised splits ready.`
- **How to read & relate this output**: Notice that `X_tr_n.npy` rows are ordered according to `tr_idx`, so in Cell 69 `TNCTemporalDS` passes `global_split_idx=tr_idx` to index `meta_all[tr_idx]` in exact alignment with `X_tr_n.npy`!

---

### Cell 60 (Markdown) — Section Header: DataLoader Factory & Global Accumulators
- **What this cell does**: Renders `## DataLoader Factory & Global Accumulators`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 61.

---

### Cell 61 (Code) — `mk_paired` Factory & Result Tracking Containers
- **What this cell does**: Defines `mk_paired` (used by BYOL, unused here) and initializes empty accumulators (`ssl_models`, `ssl_hist`, `ssl_times`, `all_results`, `le_results`, `ft_le_results`, `ft_cache`, `silhouette_scores`) plus label paths `_yp_tr`, `_yp_vl`, `_yp_te`.
- **Observed Output**:
  - `DataLoader factory ready.`
  - `SSL train        : 70,091 windows`
  - `SSL val          : 8,761 windows`
  - `Downstream test  : 8,762 windows`
- **How to read & relate this output**: Prepares result dictionaries for Cell 69 (TNC training) and Cell 73 (evaluation).

---

### Cell 62 (Markdown) — Section Header: SimCLR
- **What this cell does**: Renders `## SimCLR`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 63.

---

### Cell 63 (Code) — Conditional SimCLR v1 Execution (Skipped)
- **What this cell does**: Checks `if RUN_SIMCLR:`; skipped because `RUN_SIMCLR = False`.
- **Observed Output**:
  - `[SimCLR] Skipped (RUN_SIMCLR = False)`
- **How to read & relate this output**: Confirms SimCLR v1 did not run.

---

### Cell 64 (Markdown) — Section Header: SimCLRv2
- **What this cell does**: Renders `## SimCLRv2`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 65.

---

### Cell 65 (Code) — Conditional SimCLRv2 Execution (Skipped)
- **What this cell does**: Checks `if RUN_SIMCLRV2:`; skipped because `RUN_SIMCLRV2 = False`.
- **Observed Output**:
  - `[SimCLRv2] Skipped (RUN_SIMCLRV2 = False)`
- **How to read & relate this output**: Confirms SimCLRv2 did not run.

---

### Cell 66 (Markdown) — Section Header: BYOL
- **What this cell does**: Renders `## BYOL`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 67.

---

### Cell 67 (Code) — Conditional BYOL Execution (Skipped)
- **What this cell does**: Checks `if RUN_BYOL:`; skipped because `RUN_BYOL = False`.
- **Observed Output**:
  - `[BYOL] Skipped (RUN_BYOL = False)`
- **How to read & relate this output**: Confirms BYOL did not run.

---

### Cell 68 (Markdown) — Section Header: TNC
- **What this cell does**: Renders `## TNC`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 69, the active SSL training block.

---

### Cell 69 (Code) — TNC Self-Supervised Pre-Training (250 Epochs)
- **What this cell does**:
  - Because `RUN_TNC = True`, verifies `X_meta.npy` (`mp`), sets `DELTA_STEPS = 5` (`±500 ms` neighborhood) and `MC_SAMPLE = 5` negatives per anchor, and instantiates `m = TNC(n_ch=48, feat_dim=128, mc_sample=5)` (`debiased=False`).
  - Constructs `tr_ds` (`70,091` windows) and `vl_ds` (`8,761` windows) using `TNCTemporalDS(..., aug=Aug.weak)` and wraps both in DataLoaders (`batch_size=256`, `drop_last=True`, `num_workers=2`, `pin_memory=True`).
  - Calls `SSLTrainer(m, 'tnc').fit(tr_dl, vl_dl)` for 250 epochs (`effective batch = 1,024`) and stores the restored best-val model, training curves, and runtime in `ssl_models['TNC']`, `ssl_hist['TNC']`, and `ssl_times['TNC']`.
- **Observed Output**:
  - `Encoder params      : 404,864`
  - `Neighbourhood δ     : ±5 windows  (±500 ms)`
  - `MC negatives/anchor : 5`
  - `Effective batch     : 1024  (256 × 4 accum steps)`
  - `Train windows : 70,091  Val windows : 8,761`
  - Selected epoch logs (printed every 10 epochs):
    - `Ep  10`: `train_loss=0.7898  train_acc=0.8243  lr=3.00e-04  val_loss=0.6286  val_acc=0.8626`
    - `Ep  30`: `train_loss=0.5964  train_acc=0.8744  lr=2.95e-04  val_loss=0.4851  val_acc=0.8964`
    - `Ep  60`: `train_loss=0.4794  train_acc=0.9037  lr=2.69e-04  val_loss=0.3819  val_acc=0.9216`
    - `Ep 100`: `train_loss=0.4222  train_acc=0.9172  lr=2.08e-04  val_loss=0.3438  val_acc=0.9325`
    - `Ep 130`: `train_loss=0.3575  train_acc=0.9302  lr=1.51e-04  val_loss=0.3194  val_acc=0.9385`
    - `Ep 140`: `train_loss=0.3471  train_acc=0.9321  lr=1.31e-04  val_loss=0.3205  val_acc=0.9389`
    - `Ep 150`: `train_loss=0.3275  train_acc=0.9360  lr=1.12e-04  val_loss=0.3542  val_acc=0.9316`
    - `Ep 190`: `train_loss=0.2814  train_acc=0.9453  lr=4.48e-05  val_loss=0.4715  val_acc=0.9143`
    - `Ep 230`: `train_loss=0.2789  train_acc=0.9465  lr=6.09e-06  val_loss=0.3332  val_acc=0.9364`
    - `Ep 240`: `train_loss=0.2656  train_acc=0.9489  lr=2.28e-06  val_loss=0.3498  val_acc=0.9328`
    - `Ep 250`: `train_loss=0.2802  train_acc=0.9459  lr=1.00e-06  val_loss=0.3748  val_acc=0.9283`
  - `Done in 23992.9s  |  best=0.3056`
  - `Frozen encoder saved -> /kaggle/working/ckpts_ssl/tnc_encoder_frozen.pt`
- **How to read & relate this output**:
  - Total SSL training time is **`23,992.9 s`** (`399.9 min` ≈ `6.66 hours`), driven by encoding `7` windows per training example (`anchor`, `pos`, and `5` negatives) plus per-item neighborhood lookups.
  - Up to Ep ~130–140, `val_loss < train_loss` (because `DNNBackbone` has `Dropout(0.20)` and `TNC.disc` has `Dropout(0.50)` enabled during `train()` and disabled during `eval()`). After Ep 140, `train_loss` keeps falling to `0.2656` (Ep 240) while `val_loss` degrades and spikes (`0.4715` at Ep 190, `0.3748` at Ep 250) — showing discriminator overfitting on training window pairs. Because `SSLTrainer.fit` saves the best checkpoint (`best=0.3056`) and reloads it at Ep 250, downstream evaluation uses that optimal mid-run checkpoint rather than the overfit Ep 250 weights.

---

### Cell 70 (Markdown) — Section Header: Plot SSL Pre-training Loss Curves
- **What this cell does**: Renders `## Plot SSL Pre-training Loss Curves`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 71.

---

### Cell 71 (Code) — Generate SSL Loss Curves Plot
- **What this cell does**: Calls `plot_loss_curves(ssl_hist)` to plot train vs. validation TNC discriminator loss over 250 epochs.
- **Observed Output**:
  - `Saved -> /kaggle/working/plots_ssl/ssl_loss_curves.png`
- **How to read & relate this output**: Saves the loss curve figure (visualizing the Ep 130–140 minimum vs. late-epoch validation divergence) for display in Cell 79.

---

### Cell 72 (Markdown) — Section Header: Downstream Evaluation
- **What this cell does**: Lists the six downstream evaluation steps `(A)` Linear Probe, `(B)` Shallow Heads, `(C)` k-NN, `(D)` Label-Efficiency Curve (`1% → 50%`), `(E)` Embedding Analysis (PCA/t-SNE/UMAP + Silhouette), and `(F)` Full Fine-Tune.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces the full evaluation run in Cell 73.

---

### Cell 73 (Code) — Complete Downstream Evaluation Suite (`90:10`)
- **What this cell does**:
  - Iterates over `ssl_models` (`{'TNC': m}`), checks `fd = enc.encode(zeros(1, 48, 400)).shape[-1]` (**`128`** for TNC), runs `estimate_gflops`, and executes all 6 downstream evaluations `(A)–(F)` plus confusion matrix, ROC curves, and `classification_report`.
- **Observed Output**:
  - **GFLOPs**: `0.001` (exact value `0.000805` in Cell 78 Section 13).
  - **(A) Linear Probe (`t=215.4s`)**:
    - `C` sweep on `val`: `0.001 → 0.3134`, `0.01 → 0.3616`, `0.1 → 0.4142`, `1 → 0.4502`, `10 → 0.4597` (`best_C = 10.0`).
    - Test: **`Acc=0.4581  F1=0.4577  AUC=0.9002`**.
  - **(B) Shallow Heads**:
    - `MLP`: **`Acc=0.7496  F1=0.7492  AUC=0.9795`** (`t=161.7s`)
    - `SVM`: **`Acc=0.4453  F1=0.4420  AUC=nan`** (`t=236.0s`)
    - `DTree`: **`Acc=0.4957  F1=0.4959  AUC=0.7686`** (`t=27.9s`)
    - `RF`: **`Acc=0.7062  F1=0.7070  AUC=0.9667`** (`t=59.6s`)
  - **(C) k-NN**:
    - `k=1`: **`0.7241`** (`0.724150`, `11.4s`) | `k=5`: **`0.6922`** (`9.2s`) | `k=20`: **`0.6435`** (`8.9s`)
  - **(D1) Label Efficiency (Frozen Linear Probe)**:
    - Emits `ConvergenceWarning` (`saga` solver, `max_iter` reached) at **all 5 fractions**:
      - `1% (n=700)`: `0.2937` | `5% (n=3,504)`: `0.3420` | `10% (n=7,009)`: `0.3443` | `25% (n=17,522)`: `0.3487` | `50% (n=35,045)`: `0.3464`
  - **(D2) Label Efficiency (Unfrozen Fine-Tune)**:
    - `1% (n=700)`: **Early stop at Ep 90** (`patience 15 exhausted`), `Acc=0.3709  F1=0.3664  AUC=0.8683  t=90.9s`
    - `5% (n=3,504)`: **Early stop at Ep 99** (`patience 15 exhausted`), `Acc=0.5563  F1=0.5575  AUC=0.9371  t=122.6s`
    - `10% (n=7,009)`: 100 ep (`pat=1/15`), `Acc=0.6584  F1=0.6595  AUC=0.9626  t=153.3s`
    - `25% (n=17,522)`: 100 ep (`pat=13/15`), `Acc=0.7690  F1=0.7695  AUC=0.9834  t=240.5s`
    - `50% (n=35,045)`: 100 ep (`pat=8/15`), `Acc=0.8431  F1=0.8432  AUC=0.9925  t=384.4s`
  - **(E) Embedding Analysis**:
    - Saved `pca_tnc.png`, `tsne_tnc.png`, `umap_tnc.png`.
    - **`Silhouette score [TNC] = -0.1468`**.
  - **(F) Full Fine-Tune (`t=676.2s`)**:
    - Validation accuracy climbs cleanly: `Ep 10: 0.7614` → `Ep 20: 0.8340` → `Ep 50: 0.8950` → `Ep 70: 0.9113` → `Ep 100: 0.9128 (pat=5/15)`.
    - Test: **`Acc=0.9069  F1=0.9069  AUC=0.9975`**.
    - Saved `cm_tnc_90_10.png` and `roc_tnc_90_10.png`.
    - Per-class F1 ranges from **`0.85` (`G19`, prec 0.83, rec 0.87, support 507)** and **`0.87` (`G20`)** up to **`0.98` (`G15`, prec 0.98, rec 0.99, support 415)** and **`0.95` (`G21`)**, with overall `accuracy=0.91`, `macro avg F1=0.91`, `weighted avg F1=0.91` across `8,762` test windows.
- **How to read & relate this output**:
  - Frozen TNC embeddings exhibit **strong non-linear and local structure** (`MLP 74.96%`, `1-NN 72.41%`, `RF 70.62%`) but **poor global linear separability** (`LP 45.81%`, `SVM 44.53%`, `Silhouette -0.1468`). Because TNC uses a **non-linear 2-layer MLP discriminator** (`256 → 512 → 1`) during pre-training rather than dot-product cosine similarity, the encoder learns curved manifolds where temporal neighbors sit nearby locally, without forcing all subjects' instances of a gesture into linearly separable half-spaces.
  - Notice that in `(D1)`, frozen `saga` linear probes stagnate near `34.2%–34.9%` between `5%` and `50%` data due to unconverged optimization and fixed `C=1.0`, whereas in `(D2)` unfrozen fine-tuning climbs smoothly from `37.09%` (`1%`) to `84.31%` (`50%`) and `90.69%` (`100%` dev split) — outperforming all other DNN SSL baselines on fine-tuning and label efficiency.

---

### Cell 74 (Markdown) — Section Header: Label-Efficiency Plot
- **What this cell does**: Renders `## Label-Efficiency Plot`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 75.

---

### Cell 75 (Code) — Generate Label-Efficiency Curve Plot
- **What this cell does**: Calls `plot_label_efficiency(le_results, ft_le_results)` comparing frozen Linear Probe vs. unfrozen Fine-Tune from `1%` to `50%` labeled data.
- **Observed Output**:
  - `Label-efficiency saved -> /kaggle/working/plots_ssl/label_efficiency.png`
- **How to read & relate this output**: Saves the curve highlighting the large gap between flat frozen linear probing (`~29%–35%`) and rapidly scaling fine-tuning (`37.1% → 84.3%`).

---

### Cell 76 (Markdown) — Section Header: Final Summary & Full Report
- **What this cell does**: Renders `## Final Summary & Full Report`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces `main()` in Cell 77.

---

### Cell 77 (Code) — `main()` Complete Reporting & Plot Regeneration Function
- **What this cell does**:
  - Defines `main()` with **16 sections (`SECTION 0` to `SECTION 15`)**:
    - `0–1`: Global variable guards and loading results from memory (or CSV/JSON fallback).
    - `2–7`: Prints GFLOPs, SSL wall times, Linear Probe, Shallow Heads, k-NN, and Fine-Tune summary tables.
    - `8`: Computes Fine-Tune minus Linear Probe gains.
    - `9–11`: Prints Label-Efficiency table, Silhouette ASCII bar, and cached report status.
    - `12`: Regenerates Plots 1–4 (`ssl_loss_curves.png`, `ssl_comparison.png`, `label_efficiency.png`, `pca/tsne/umap_tnc.png`) and checks CM/ROC paths.
    - `13–15`: Prints full 6-decimal summary table, checks 13 output file paths, and prints Final Summary.
- **Observed Output**: None (function definition cell).
- **How to read & relate this output**: Executed in Cell 78. Note that Section 14 checks for `ssl_results.csv`, `label_efficiency.csv`, `full_report.json` (never written to disk by the notebook) and `cm_tnc_main.png`/`roc_tnc_main.png` instead of `cm_tnc_90_10.png`/`roc_tnc_90_10.png`.

---

### Cell 78 (Code) — Execute `main()` Summary & Diagnostics
- **What this cell does**: Calls `main()`.
- **Observed Output**:
  - **Sections 1–8**:
    - `Results rows: 9`, `Methods found: ['TNC']`
    - `GFLOPs: 0.0008` (Section 13 prints full **`0.000805`**)
    - `Wall Time: 23992.9 s (399.9 min)`
    - `LP vs FT`: `LP Acc = 0.4581`, `FT Acc = 0.9069` (`Acc Gain = +0.4488`), `LP F1 = 0.4577`, `FT F1 = 0.9069` (`F1 Gain = +0.4492`)
  - **Section 9**: Linear Probe Label Efficiency (`1%: 0.2937`, `5%: 0.3420`, `10%: 0.3443`, `25%: 0.3487`, `50%: 0.3464`)
  - **Section 10**: `Silhouette [TNC] = -0.1468 (negative — overlapping clusters)`
  - **Section 12**: Regenerates `ssl_loss_curves.png`, `ssl_comparison.png`, `label_efficiency.png`, `pca_tnc.png`, `tsne_tnc.png`, `umap_tnc.png`, and verifies `cm_tnc_90_10.png` and `roc_tnc_90_10.png` `[EXISTS]`.
  - **Section 13**: Prints full 9-row table (`fine_tune` `accuracy=0.906871`, `precision=0.907512`, `f1_w=0.906905`, `roc_auc=0.997487`, `gflops=0.000805`).
  - **Section 14**: Marks `[✓ EXISTS]` for `aug_recipe.json`, the 6 regenerated plots, and `tnc_encoder_frozen.pt`; marks `[✗ MISSING]` for `ssl_results.csv`, `label_efficiency.csv`, `full_report.json`, `cm_tnc_main.png`, and `roc_tnc_main.png`.
  - **Section 15**: Prints Final Summary (`Backbone: DNN 512→256→256 (404,864 params)`, `Feature dim: 128`, `SSL epochs: 250`, `Classes: 17 (G13–G29)`, `Train/Val/Test: 70,091 / 8,761 / 8,762`, Best FT `0.9069` / AUC `0.9975`, Best LP `0.4581` / AUC `0.9002`, `[✓] TNC`).
- **How to read & relate this output**: Aggregates all evaluation results and generates `ssl_comparison.png` prior to display in Cell 79.

---

### Cell 79 (Code) — Display All Generated PNG Plots Inline
- **What this cell does**: Displays all sorted `.png` files from `/kaggle/working/plots_ssl` inline using `IPython.display.Image`.
- **Observed Output**:
  - `Found 8 plots` and displays **8 embedded PNG images** (`imgs=8`):
    1. `CM TNC 90 10` (`cm_tnc_90_10.png`)
    2. `LABEL EFFICIENCY` (`label_efficiency.png`)
    3. `PCA TNC` (`pca_tnc.png`)
    4. `ROC TNC 90 10` (`roc_tnc_90_10.png`)
    5. `SSL COMPARISON` (`ssl_comparison.png`)
    6. `SSL LOSS CURVES` (`ssl_loss_curves.png`)
    7. `TSNE TNC` (`tsne_tnc.png`)
    8. `UMAP TNC` (`umap_tnc.png`)
- **How to read & relate this output**: Displays all plots produced by Cells 71, 73, 75, and 78. Because Cell 1 configured the off-screen `'Agg'` Matplotlib backend, this cell provides the visual inspection gallery in the notebook.

---

## 4. Important Notes, Caveats & Gotchas

1. **Hardcoded Kaggle Paths & Missing Disk Export Files**:
   - Paths target Kaggle's `/kaggle/input` and `/kaggle/working` hierarchy, with fallback `/kaggle/input/datasets/rayaanraza1/ninapro-db7`. For local execution, update `_find_kaggle_input()` and `Config.KAGGLE_WORKING` in Cell 5.
   - In `main()` Section 14 (Cell 77–78), `ssl_results.csv`, `label_efficiency.csv`, and `full_report.json` report `[✗ MISSING]` because no cell writes those summary CSV/JSON files to disk. Similarly, `cm_tnc_main.png` and `roc_tnc_main.png` report `[✗ MISSING]` because Cell 73 saved them as `cm_tnc_90_10.png` and `roc_tnc_90_10.png` using `TAG = "90:10"`.

2. **Window-Level Split & 50% Sliding-Window Overlap Leakage Risk**:
   - Windows are `400` samples (`200 ms`) with `200`-sample stride (`100 ms`), so consecutive windows share **50% identical raw signal**.
   - `StratifiedShuffleSplit` (Cell 57) splits **individual windows** randomly across `train` / `val` / `test`, rather than holding out whole subjects or separate gesture repetitions. As a result, test windows frequently overlap with adjacent training/validation windows, inflating downstream test accuracy compared to cross-subject or trial-wise splits.
   - Also note `linear_probe` (Cell 34) retrains at `best_C` on **`train + val` (`78,852` windows)**, whereas `shallow_heads` (Cell 36) trains only on **`train` (`70,091` windows)**.

3. **Simplified TNC vs. Original Tonekaboni et al. (ICLR 2021) Formulation**:
   - **No ADF Stationarity Test**: Original TNC applies an Augmented Dickey-Fuller statistical test to dynamically determine each signal's stationary neighborhood radius $\epsilon$. Here, `DELTA_STEPS = 5` fixes a constant `±500 ms` radius (`±1,000` samples) for every window.
   - **Debiased PU Weighting Disabled (`debiased = False`)**: While `TNC._tnc_loss` (Cell 25) implements a debiased negative correction term (`tau_plus = 0.05`), Cell 69 instantiates `TNC` with the default `debiased = False`, treating all non-neighboring windows (`> ±500 ms` away, including later repetitions of the *same* gesture!) as strict negatives.
   - **Stream Concatenation & Split Gaps in `sample_offset`**: Because Cell 7 removes `restimulus == 0` before sliding windows, `X_meta.npy[:, 1]` tracks offsets in the concatenated Exercise-B stream, meaning windows at the end of one gesture and start of the next can become "neighbors" within `±500 ms`, while `train`/`val`/`test` window splitting removes ~20% of consecutive neighbors from `tr_ds`.

4. **TNC Discriminator Overfitting & 6.66-Hour Pre-training Cost**:
   - TNC pre-training took **`23,992.9 s` (`399.9 min` ≈ `6.66 hours`)** on a T4 GPU (`~1.8×` slower than SimCLRv2's `13,390.6 s`) because each training example evaluates `7` windows (`anchor + pos + 5 negs`).
   - Validation loss peaked (`0.3056` minimum) around epochs 130–140 before rising (`0.4715` at Ep 190, `0.3748` at Ep 250) while `train_loss` dropped to `0.2656`–`0.2802`. Because `SSLTrainer.fit` (Cell 27) tracks `pat` without early-stopping, it ran all 250 epochs and then restored the `0.3056` best-val checkpoint.

5. **Frozen Representation vs. Fine-Tuning Gap & `DNNBackbone` Bottlenecks**:
   - Frozen TNC-DNN scores only `45.81%` on Linear Probe (`-0.1468` Silhouette), yet achieves **`74.96%`** with a shallow non-linear MLP and **`90.69%`** when fine-tuned end-to-end (`+44.88%` gain). This happens because TNC's non-linear MLP discriminator (`256 → 512 → 1`) does not enforce linear class geometry, and `DNNBackbone` discards fine waveform phase/frequency detail into `336` hand-crafted statistics (`MAVSLP` drops the 400th sample since `400 // 3 = 133`; `ZC`/`SSC` use `T = 1e-8` on Z-scored signals where `std = 1.0`).
   - `estimate_gflops` (`0.000805`) counts `Linear` and `BatchNorm1d` layers in `DNNBackbone` only, omitting `_extract_features_torch` arithmetic.

6. **Label-Efficiency Warnings, `k-NN` Rounding & `LinearSVC` Missing AUC**:
   - `label_efficiency` (Cell 40/73) emits `ConvergenceWarning` from `LogisticRegression(solver='saga', C=1.0)` at all 5 fractions (`1%–50%`), causing frozen linear accuracy to plateau near `34.2%–34.9%`.
   - `LinearSVC` (Cell 36) lacks `predict_proba`, yielding `roc_auc = NaN`.
   - For `knn_k1`, `0.724150` prints as `0.7241` in Cell 73/78 (IEEE 754 float rounding) and appears rounded as `0.7242` in [`../report.md`](../report.md).

7. **Storage & Session Runtime**:
   - `X_raw.npy` + `X_tr_n.npy` + `X_vl_n.npy` + `X_te_n.npy` occupy ~`13.5 GB` on disk (`87,614 × 48 × 400 × 4 bytes` twice) alongside compressed `.npz` subject caches. Total Kaggle session runtime was `28,039.84 s` (`~7.79 hours`).

---

## 5. Summary of Results & Related Files

### Downstream Evaluation Results (`TNC` + `DNNBackbone`, `90:10` Split)

| Evaluation Method | Split / Setting | Accuracy | Precision (W) | Recall (W) | F1 (W) | ROC-AUC (OvR W) | Train/Eval Time (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Linear Probe** (`LogisticRegression`, `best_C=10.0`) | `90:10` (frozen, `train+val`) | `0.4581` | `0.4629` | `0.4581` | `0.4577` | `0.9002` | `215.4` |
| **Shallow MLP** (`256, 128`) | `90:10` (frozen, `train`) | **`0.7496`** | **`0.7550`** | **`0.7496`** | **`0.7492`** | **`0.9795`** | `161.7` |
| **Shallow SVM** (`LinearSVC`, `C=1.0`) | `90:10` (frozen, `train`) | `0.4453` | `0.4513` | `0.4453` | `0.4420` | `NaN` | `236.0` |
| **Shallow Decision Tree** (`max_depth=20`) | `90:10` (frozen, `train`) | `0.4957` | `0.4976` | `0.4957` | `0.4959` | `0.7686` | `27.9` |
| **Shallow Random Forest** (`100` trees) | `90:10` (frozen, `train`) | `0.7062` | `0.7127` | `0.7062` | `0.7070` | `0.9667` | `59.6` |
| **k-NN** ($k = 1$, cosine) | `90:10` (frozen, `train`) | `0.7241` | `—` | `—` | `—` | `—` | `11.4` |
| **k-NN** ($k = 5$, cosine) | `90:10` (frozen, `train`) | `0.6922` | `—` | `—` | `—` | `—` | `9.2` |
| **k-NN** ($k = 20$, cosine) | `90:10` (frozen, `train`) | `0.6435` | `—` | `—` | `—` | `—` | `8.9` |
| **Full Fine-Tune** (100 epochs, `enc + head`) | `90:10` (unfrozen) | **`0.9069`** | **`0.9075`** | **`0.9069`** | **`0.9069`** | **`0.9975`** | `676.2` |

### Label-Efficiency Comparison (`TNC` + `DNNBackbone`)

| Labeled Fraction (`n` windows) | Linear Probe Accuracy (Frozen, `saga`) | Fine-Tune Accuracy (Unfrozen, ≤100 ep) | Fine-Tune Weighted F1 | Fine-Tune ROC-AUC |
| :--- | :---: | :---: | :---: | :---: |
| **1%** (`700`) | `0.2937` | `0.3709` *(early stop Ep 90)* | `0.3664` | `0.8683` |
| **5%** (`3,504`) | `0.3420` | `0.5563` *(early stop Ep 99)* | `0.5575` | `0.9371` |
| **10%** (`7,009`) | `0.3443` | `0.6584` *(100 ep)* | `0.6595` | `0.9626` |
| **25%** (`17,522`) | `0.3487` | `0.7690` *(100 ep)* | `0.7695` | `0.9834` |
| **50%** (`35,045`) | `0.3464` | `0.8431` *(100 ep)* | `0.8432` | `0.9925` |
| **Full Dev Split** (`70,091` / `78,852`) | `0.4581` (`lbfgs`, `C=10`) | `0.9069` *(100 ep)* | `0.9069` | `0.9975` |

- **Additional Pre-training & Geometry Metrics**:
  - **SSL Pre-training**: `250` epochs, `23,992.9 s` (`399.9 min`), best val TNC discriminator loss = `0.3056`, val discriminator accuracy up to `0.9389` (Ep 140).
  - **Silhouette Score** (3,000 test samples, frozen 128-d): `-0.1468`.
  - **Encoder Complexity**: `404,864` backbone parameters; `0.000805` GFLOPs per single forward `encode(x)` pass.
  - **Best/Worst Per-Class Fine-Tune F1**: Best **`G15` (`0.98`)**, **`G21` (`0.95`)**; Hardest **`G19` (`0.85`)**, **`G20` (`0.87`)**.

### Related Files
- **Task 4 Master Comparison Report**: [`../report.md`](../report.md)
- **Sibling DNN SSL Notebooks (`Project_Code/SSL_Task4/SSL_With_DNN/`)**:
  - [`SimCLRv1_DNN_(90_10).ipynb`](./SimCLRv1_DNN_(90_10).ipynb)
  - [`SimCLRv2_DNN_(90_10).ipynb`](./SimCLRv2_DNN_(90_10).ipynb) (and [`SimCLRv2_DNN_(90_10).md`](./SimCLRv2_DNN_(90_10).md))
  - [`BYOL_DNN_(90_10).ipynb`](./BYOL_DNN_(90_10).ipynb)
- **TNC with Alternative Backbones**:
  - [`../SSL_With_ResNet1D/TNC(90_10).ipynb`](../SSL_With_ResNet1D/TNC(90_10).ipynb) (`74.02%` LP / `96.74%` 1-NN / `98.40%` FT)
  - [`../SSL_With_CustomCNN/TNC_CustomCNN_(90_10).ipynb`](../SSL_With_CustomCNN/TNC_CustomCNN_(90_10).ipynb) (`74.24%` LP / `96.42%` 1-NN / `98.68%` FT)
  - [`../SSL_with_patchTST/ssl-patchtst-90-10-pt1.ipynb`](../SSL_with_patchTST/ssl-patchtst-90-10-pt1.ipynb) & [`../SSL_with_patchTST/ssl-patchtst-90-10-pt2.ipynb`](../SSL_with_patchTST/ssl-patchtst-90-10-pt2.ipynb)
- **Supervised DNN Baseline (`Project_Code/Task_2/DNN/`)**:
  - [`../../Task_2/DNN/readme.md`](../../Task_2/DNN/readme.md)
  - [`../../Task_2/DNN/DNN_Paper_90-80_80-20.ipynb`](../../Task_2/DNN/DNN_Paper_90-80_80-20.ipynb) ([`DNN_Paper_90-80_80-20.md`](../../Task_2/DNN/DNN_Paper_90-80_80-20.md))
