# Study Notes: `SimCLRv1_CustomCNN_(90_10).ipynb`

| Property | Value |
| :--- | :--- |
| **Notebook** | [`SimCLRv1_CustomCNN_(90_10).ipynb`](./SimCLRv1_CustomCNN_(90_10).ipynb) |
| **Folder** | `Project_Code/SSL_Task4/SSL_With_CustomCNN/` |
| **Dataset / Task** | NinaPro DB7 (22 subjects), Exercise B gestures `G13`–`G29` (17 classes), 48 channels (12 sEMG + 36 ACC), 200 ms sliding windows (`400` samples @ `2000` Hz, 50% overlap; `87,614` total windows) |
| **Backbone & SSL Method** | `CustomCNNEncoder` (aliased as `ResNet1D`, `513,392` trainable params, `128`-d features, `0.1487` GFLOPs/window) + **SimCLR v1** (NT-Xent contrastive loss, temperature $\tau = 0.07$, 2-layer MLP projector, symmetric `strong/strong` views, `250` pre-training epochs) |
| **Evaluation Split / Protocol** | Stratified random window-level `90:10` train/test split (`80%` train = `70,091`, `10%` val = `8,761`, `10%` test = `8,762`); evaluated via frozen linear probe, 4 shallow heads (MLP, LinearSVC, Decision Tree, Random Forest), cosine k-NN (`k = 1, 5, 20`), 1%–50% label-efficiency curves (linear & fine-tune), PCA/t-SNE/UMAP + Silhouette score, and full fine-tuning |
| **Total Cells** | `81` (`Cell 0` to `Cell 80`: `37` Markdown cells, `44` Code cells executed sequentially `exec=1` to `exec=44`) |
| **Execution Environment** | Kaggle Notebook (`nvidiaTeslaT4` GPU, CUDA enabled, Python `3.12.12`, Papermill run duration `18,443.53 s` ≈ 5 h 07 m on `2026-04-10`) |

---

## 1. Purpose of the Notebook

This notebook pre-trains a compact 1D convolutional neural network with channel attention (**`CustomCNNEncoder`**) using **SimCLR v1 (Simple Framework for Contrastive Learning of Visual Representations)** on unlabeled multimodal forearm recordings from **NinaPro DB7 (Exercise B, gestures `G13`–`G29`)**, and then evaluates the learned `128`-dimensional representations across a comprehensive suite of frozen-feature probes, label-efficiency experiments, embedding visualizations, and full supervised fine-tuning at the `90:10` split.

### Why It Exists & How It Fits into `CSE475_ML`
- Earlier capstone stages ([`Project_Code/Task_2/`](../../Task_2/README.md)) train supervised classifiers from scratch on labeled gesture windows. That requires substantial labeled data and evaluates models purely on supervised splits.
- [`Project_Code/SSL_Task4/`](../report.md) shifts to **self-supervised representation learning (SSL)**, comparing four SSL algorithms (`SimCLRv1`, `SimCLRv2`, `BYOL`, `TNC`) across multiple backbones (`ResNet1D`, `DNN`, `CustomCNN`, `PatchTST`).
- Inside [`Project_Code/SSL_Task4/SSL_With_CustomCNN/`](./), all four notebooks share an identical 81-cell pipeline structure and toggle a single SSL method per Kaggle GPU session to stay within runtime limits:
  - **`SimCLRv1_CustomCNN_(90_10).ipynb`** *(this notebook)* executes **SimCLR v1** (`RUN_SIMCLR = True`).
  - [`SimCLRv2_CustomCNN_(90_10).ipynb`](./SimCLRv2_CustomCNN_(90_10).ipynb), [`BYOL_CustomCNN_(90_10).ipynb`](./BYOL_CustomCNN_(90_10).ipynb), and [`TNC_CustomCNN_(90_10).ipynb`](./TNC_CustomCNN_(90_10).ipynb) run the remaining three SSL objectives on the same `CustomCNNEncoder` and `90:10` split.

### Main Outcome / Takeaway
- **SimCLR v1** converges cleanly across `250` pre-training epochs in **`13,471.8 s` (`224.5 min`)**, achieving a best validation NT-Xent contrastive loss of **`0.0788`** and **`98.77%` (`0.9877`)** top-1 view-matching accuracy across physical batches of `256` pairs.
- On **frozen** embeddings, SimCLR produces strong **local neighborhood structure**: **`k=1` cosine k-NN reaches `0.9162`** accuracy (outperforming `BYOL`'s `0.8325` and `SimCLRv2`'s `0.9114` on `CustomCNN`), and a shallow **MLP** reaches **`0.8875`** (`AUC = 0.9963`), even though a global **Linear Probe** only achieves **`0.5895`** accuracy (`0.9421` OvR ROC-AUC) and 2D Silhouette score is **`-0.0289`**.
- Under **full end-to-end fine-tuning** (`100` epochs, differential learning rates), the SimCLR-initialized `CustomCNNEncoder` reaches **`0.9812`** test accuracy, **`0.9812`** weighted F1, and **`0.9998`** weighted OvR ROC-AUC (`+0.3917` accuracy gain over the linear probe).

---

## 2. Required Resources & Prerequisites (To Understand Every Cell & Output)

### Python Libraries & Frameworks
- **PyTorch (`torch`, `torch.nn`, `torch.nn.functional`, `Dataset`, `DataLoader`, `Adam`, `CosineAnnealingLR`, `LambdaLR`)**: Implements the 1D CNN + Squeeze-and-Excitation encoder (`CustomCNNEncoder`), SimCLR projection head and NT-Xent contrastive loss, memory-mapped `Dataset` classes, gradient-accumulated pre-training, and differential-LR fine-tuning.
- **NumPy (`numpy`) & `numpy.lib.format.open_memmap`**: Streams `48 × 400` signal windows directly from disk-backed memory maps (`.npy`) so multi-gigabyte arrays do not exhaust Kaggle RAM.
- **SciPy (`scipy.io.loadmat`, `scipy.signal.resample_poly`)**: Parses NinaPro `.mat` files and polyphase-resamples accelerometer channels from `148 Hz` to `2000 Hz`.
- **scikit-learn (`StratifiedShuffleSplit`, `StandardScaler`, `LogisticRegression`, `LinearSVC`, `DecisionTreeClassifier`, `RandomForestClassifier`, `MLPClassifier`, `KNeighborsClassifier`, `PCA`, `TSNE`, `silhouette_score`, `classification_report`, `roc_auc_score`, `roc_curve`, `confusion_matrix`)**: Performs stratified dataset splits, frozen-feature probing, 2D embeddings, clustering evaluation, and multi-class performance scoring.
- **UMAP (`umap-learn`)**: Optional non-linear embedding algorithm (`HAS_UMAP = True` in this Kaggle run) paired with PCA and t-SNE.
- **Pandas (`pandas`), Matplotlib (`matplotlib` with `'Agg'` backend), Seaborn (`seaborn`), `tqdm.auto`, `json`, `copy.deepcopy`, `math.gcd`**: Handle summary tables, off-screen PNG export, progress bars, recipe serialization, and model cloning.

### Dataset & Domain Concepts
- **NinaPro DB7 (Exercise B: `G13`–`G29`)**: A public prosthetic hand/wrist gesture dataset containing recordings from `22` subjects (`Subject_1`–`Subject_22`). Exercise B spans `17` functional hand and wrist gestures (`restimulus` labels `13`–`29`, zero-indexed to `0`–`16`).
- **48 Multimodal Channels (`12` sEMG + `36` ACC)**:
  - **12 sEMG channels** (`2000 Hz`): Surface electromyography sensors capturing forearm muscle electrical potentials.
  - **36 ACC channels** (`148 Hz` native): Tri-axial accelerometers across the 12 sensor units, resampled via `resample_poly` to `2000 Hz` and concatenated along the channel axis to yield `(48, T)`.
- **Sliding Windows (`200 ms` / `400` samples, `100 ms` / `200`-sample hop)**:
  - Adjacent windows overlap by **50%** (`200` samples). Each window receives a single gesture label via majority vote across its `400` samples.
  - Across all 22 subjects, windowing generates **`87,614` windows** of shape `(87614, 48, 400)`.
- **Channel-Wise Online Z-Score Normalization**:
  - Per-channel mean and standard deviation (`48` scalars each) are computed in chunks of `2,000` across the `70,091` training windows only (preventing validation/test leakage) and used to pre-normalize `X_tr_n.npy`, `X_vl_n.npy`, and `X_te_n.npy` on disk.
- **Symmetric Strong/Strong Data Augmentation (`Aug.strong`)**:
  - Following SimCLR's symmetric recipe (Chen et al., ICML 2020 Algorithm 1), Cell 64 overrides the default `mk_paired` weak/strong factory and applies **`Aug.strong`** independently twice (`aug1=Aug.strong, aug2=Aug.strong`) to every window:
    - Gaussian jitter ($\sigma = 0.05$)
    - Per-channel amplitude scaling ($\pm 15\%$)
    - Random time shift ($\pm 10\%$ of `400` samples)
    - Contiguous time masking (`10%` / `40` samples zeroed)
    - Independent channel dropout (`p = 0.10`)
    - Frequency masking (`5%` of `rfft` bins zeroed, i.e., `10` of `201` frequency bins)
- **SimCLR v1 Pretext Objective (NT-Xent Contrastive Loss)**:
  - Passes two strongly augmented views `(x1, x2)` of each batch of `N = 256` windows through `encoder` (`CustomCNNEncoder`, `128`-d) and a 2-layer non-linear MLP `projector` (`128 → 256 → 128`).
  - $L_2$-normalizes all `2N = 512` projected vectors, computes pairwise cosine similarities divided by temperature $\tau = 0.07$, masks out self-similarity (`fill_diagonal_(-1e9)`), and minimizes **Normalized Temperature-scaled Cross-Entropy (NT-Xent)** loss so each view matches its paired twin (`1` positive) against the remaining `2N - 2 = 510` views in the physical batch (`negatives`).
  - After pre-training, the **projection head is discarded** and `encode(x)` outputs the `128`-d backbone representation `encoder(x)` directly.
- **Shared Template Classes (`SimCLRv2`, `BYOL`, `TNC`, `TNCTemporalDS`)**:
  - Included in Cells 20–26 as part of the shared `SSL_With_CustomCNN` notebook codebase, though bypassed at runtime because `RUN_SIMCLR = True` and the other three flags are `False`.
- **Downstream Evaluation Suite**:
  - **Linear Probe**: Standardized `128`-d frozen features + multinomial `LogisticRegression` (`C` tuned on validation, retrained on `train + val`).
  - **Shallow Heads**: Non-linear / tree / linear-margin probes (`MLPClassifier`, `LinearSVC`, `DecisionTreeClassifier`, `RandomForestClassifier`) on frozen standardized features.
  - **Cosine k-NN (`k = 1, 5, 20`)**: Non-parametric nearest-neighbor voting on $L_2$-normalized frozen embeddings.
  - **Label-Efficiency Curves (`1%, 5%, 10%, 25%, 50%`)**: Evaluates frozen linear probing (`saga`) and unfrozen fine-tuning across `700` to `35,045` labeled training windows.
  - **Full Fine-Tuning**: Attaches `nn.Linear(128, 17)` (`lr = 1e-3`) onto the unfrozen encoder (`lr = 1e-4`) and trains for up to `100` epochs with cosine decay and early stopping (`patience = 15` after `20` warmup epochs).

### Evaluation Metrics & Output Reading Concepts
- **NT-Xent Loss & Contrastive Top-1 Accuracy (`train_loss`, `train_acc`, `val_loss`, `val_acc`)**:
  - NT-Xent loss starts around $\ln(511) \approx 6.24$ for completely unaligned random features (here quickly dropping below `2.3` in Epoch 1) and approaches `0` as paired views align closely while separating from the `510` negatives.
  - Contrastive `train_acc` / `val_acc` measures **instance-level pair retrieval** (`sim.argmax(dim=1) == positive_partner_index`), NOT 17-class gesture accuracy. Reaching `0.9877` means the model correctly matches an augmented window to its twin nearly 99% of the time out of `511` candidates.
- **Accuracy, Weighted Precision / Recall / F1, Weighted OvR ROC-AUC**:
  - Downstream classification metrics on the `8,762` test windows weighted by class support (`415`–`647` windows per gesture). Weighted recall equals overall accuracy; `LinearSVC` yields `NaN` ROC-AUC because it does not expose `predict_proba`.
- **Silhouette Score (`[-1, +1]`) & 2D Projections (PCA / t-SNE / UMAP)**:
  - Silhouette measures gesture-label cluster separation in `128`-d space. A near-zero negative value (`-0.0289`) shows that while contrastive uniformity spreads embeddings broadly across the hypersphere/space, instances of the same gesture form multiple scattered sub-clusters (e.g., separated by subject or posture variations) rather than 17 single tight blobs.
- **GFLOPs (`0.1487`)**:
  - Analytical multiply-add FLOPs (`Conv1d`, `Linear`, `BatchNorm1d`) per `(1, 48, 400)` forward pass of `CustomCNNEncoder`.

### Helpful External Reference Links
- [SimCLR v1 Paper — *A Simple Framework for Contrastive Learning of Visual Representations* (Chen et al., ICML 2020)](https://arxiv.org/abs/2002.05709)
- [SimCLR v2 Paper — *Big Self-Supervised Models are Strong Semi-Supervised Learners* (Chen et al., NeurIPS 2020)](https://arxiv.org/abs/2006.10029)
- [BYOL Paper — *Bootstrap Your Own Latent: A New Approach to Self-Supervised Learning* (Grill et al., NeurIPS 2020)](https://arxiv.org/abs/2006.07733)
- [TNC Paper — *Unsupervised Representation Learning for Time Series with Temporal Neighborhood Coding* (Tonekaboni et al., ICLR 2021)](https://arxiv.org/abs/2106.00750)
- [PyTorch `torch.nn` & `CosineAnnealingLR` Documentation](https://pytorch.org/docs/stable/nn.html)
- [scikit-learn Model Evaluation & Metrics Documentation](https://scikit-learn.org/stable/modules/model_evaluation.html)
- [SciPy `scipy.signal.resample_poly` Documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.resample_poly.html)
- [UMAP (`umap-learn`) Documentation](https://umap-learn.readthedocs.io/en/latest/)
- [NinaPro Database Official Portal (DB7)](https://ninapro.hevs.ch/)

---

## 3. Complete Cell-by-Cell Explanation & Output Reading Guide

### Cell 0 (Markdown) — Section Header: Imports
- **What this cell does**: Displays the heading `## Imports`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 1, where all dependencies and backend configurations are loaded.

---

### Cell 1 (Code) — Library Imports, Headless Plot Backend & Optional UMAP (`exec=1`)
- **What this cell does**:
  - Imports system utilities (`os`, `gc`, `time`, `json`, `random`, `warnings`, `Path`, `deepcopy`, `gcd`), scientific arrays/DSP (`numpy`, `pandas`, `scipy.io`, `scipy.signal.resample_poly`), and sets `matplotlib.use('Agg')` prior to importing `pyplot` and `seaborn` for non-interactive PNG export.
  - Imports PyTorch (`torch`, `nn`, `F`, `Dataset`, `DataLoader`, `Adam`, `CosineAnnealingLR`) and scikit-learn utilities (`StratifiedShuffleSplit`, probes, metrics, `PCA`, `TSNE`, `label_binarize`).
  - Attempts `from umap import UMAP` and sets `HAS_UMAP = True`.
  - Silences Python warnings, sets `TF_CPP_MIN_LOG_LEVEL='3'` and `CUDA_MODULE_LOADING='LAZY'`, configures `'seaborn-v0_8-darkgrid'` + `'husl'` palette, and prints `"Imports OK"`.
- **Observed Output**:
  ```text
  2026-04-10 13:17:37.183075: E external/local_xla/xla/stream_executor/cuda/cuda_fft.cc:467] Unable to register cuFFT factory: ...
  WARNING: All log messages before absl::InitializeLog() is called are written to STDERR
  E0000 ... cuda_dnn.cc:8579] Unable to register cuDNN factory: ...
  E0000 ... cuda_blas.cc:1407] Unable to register cuBLAS factory: ...
  W0000 ... computation_placer.cc:177] computation placer already registered. ... (4 lines)
  UMAP available.
  Imports OK
  ```
- **How to read & relate this output**: The XLA/cuFFT/cuDNN/cuBLAS lines are benign Kaggle container plugin registration messages printed on stderr. `UMAP available.` confirms `HAS_UMAP = True` (so Cell 74 will render `umap_simclr.png`), and `Imports OK` confirms environment readiness.

---

### Cell 2 (Markdown) — Section Header: Model Selection
- **What this cell does**: Displays `## Model Selection`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 3, which chooses which SSL method(s) to execute.

---

### Cell 3 (Code) — SSL Method Selection Flags (`exec=2`)
- **What this cell does**:
  - Sets `RUN_SIMCLR = True`, `RUN_SIMCLRV2 = False`, `RUN_BYOL = False`, `RUN_TNC = False`.
  - Builds `selected`, raises `ValueError` if none are `True`, and prints active models.
- **Observed Output**:
  ```text
  Selected models: ['SimCLR']
  ```
- **How to read & relate this output**: Confirms only Cell 64 (`SimCLR`) will execute SSL pre-training, while Cells 66, 68, and 70 (`SimCLRv2`, `BYOL`, `TNC`) will skip cleanly.

---

### Cell 4 (Markdown) — Section Header: Configuration
- **What this cell does**: Displays `## Configuration`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 5 (`Config` and seed initialization).

---

### Cell 5 (Code) — Kaggle Dataset Discovery, `Config` Hyperparameters & Seeding (`exec=3`)
- **What this cell does**:
  - Defines `_find_kaggle_input()` searching `/kaggle/input` (up to depth `5`) for folders containing `subject_*` subdirectories, falling back to `/kaggle/input/ninapro-db7/Dataset`.
  - Defines `Config`:
    - Paths under `/kaggle/working`: `ckpts_ssl`, `cache_exB`, `splits`, `plots_ssl`, `results_ssl`.
    - Data specs: `SUBJECTS = 1..22`, `EMG_FS = 2000`, `ACC_FS = 148`, `TARGET_FS = 2000`, `LBL_KEY = 'restimulus'`, `GESTURE_MIN = 13`, `GESTURE_MAX = 29` (`N_CLASSES = 17`), `EMG_CH = 12`.
    - Windowing: `WIN_MS = 200`, `STEP_MS = 100` → `WIN_SAMPLES = 400`, `STEP_SAMPLES = 200` (50% overlap).
    - Model & contrastive hyperparameters: `BASE_FILTERS = 64`, `FEAT_DIM = 128`, `PROJ_DIM = 128`, `PRED_DIM = 256`, `TEMPERATURE = 0.07`.
    - SSL pre-training: `SSL_EPOCHS = 250`, `SSL_BATCH = 256`, `SSL_ACCUM = 4` (effective batch `1024`), `SSL_LR = 3e-4`, `SSL_WARMUP = 10`, `SSL_WD = 1e-4`.
    - Fine-tuning: `FT_EPOCHS = 100`, `FT_BATCH = 256`, `FT_LR = 1e-3`, `FT_WD = 1e-4`, `FT_PATIENCE = 15`.
    - Splits: `TEST_FRAC = 0.10`, `VAL_FRAC = round(0.10 / (1.0 - 0.10), 4)` (`0.1111`).
    - `SEED = 42`, `NUM_WORKERS = 2`, `DEVICE = cuda` if available.
  - Seeds Python `random`, `numpy`, `torch`, and `torch.cuda`, creates directories, and prints configuration info.
- **Observed Output**:
  ```text
  Device      : cuda
  Window      : 400 samples  (200 ms @ 2000 Hz)
  Classes     : 17  (G13-G29)
  SSL epochs  : 250
  ```
- **How to read & relate this output**: Verifies CUDA GPU execution, `400`-sample (`200 ms`) windows, `17` classes (`G13`–`G29`), and `250` pre-training epochs. Notice `TEMPERATURE = 0.07` and `PROJ_DIM = 128` directly govern SimCLR's NT-Xent loss in Cells 18 and 64.

---

### Cell 6 (Markdown) — Section Header: Data Loading & Windowing
- **What this cell does**: Displays `## Data Loading & Windowing`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 7.

---

### Cell 7 (Code) — `EMGPreprocessor` and `DataManager` Classes (`exec=4`)
- **What this cell does**:
  - **`EMGPreprocessor`**:
    - Case-insensitively detects `emg`, `acc` (or `glove`), and `restimulus` (or `stimulus`/`label`/`labels`) keys inside MATLAB `.mat` files.
    - Resamples `acc` from `148 Hz` to match `len(emg)` using polyphase resampling (`resample_poly` with `up // g`, `dn // g` reduced via `gcd`) and trims or zero-pads to align lengths.
    - Filters time points to Exercise B gestures via `mask = (labels >= 13) & (labels <= 29)`.
  - **`DataManager`**:
    - `load_all()`: Loads and concatenates `.mat` recordings for subjects `1..22`, writing per-subject `.npz` caches to `CACHE_DIR`.
    - `build_windows_to_disk(subjects, n_acc_ch)`: Performs a two-pass memory-mapped disk export to `SPLIT_DIR`:
      - Pass 1 computes total window count `max(0, (len(emg) - 400) // 200 + 1)` and pre-allocates `X_raw.npy` `(N, n_ch, 400)` float32, `y_raw.npy` `(N,)` int64, and `X_meta.npy` `(N, 2)` int64 (`[subject_id, sample_offset]`).
      - Pass 2 concatenates `[emg, acc]`, slices `(400, n_ch)` windows with `200`-sample stride, transposes to `(n_ch, 400)`, and labels each window by majority vote (`np.bincount(lbls - 13, minlength=17).argmax()`).
- **Observed Output**:
  ```text
  Data classes defined.
  ```
- **How to read & relate this output**: Confirms preprocessing classes compiled cleanly; data ingestion and disk windowing run later in Cells 54 and 56.

---

### Cell 8 (Markdown) — Augmentation Recipe Reference Table
- **What this cell does**: Displays a summary table detailing the `Weak view` (Gaussian jitter $\sigma = 0.03$, amplitude scale $\pm 8\%$) and `Strong view` (jitter $\sigma = 0.05$, scale $\pm 15\%$, time shift $\pm 10\%$, time mask `10%`, channel drop `p = 0.10`, frequency mask `5%` FFT bins), explaining the rationale for each transform and noting export to `results_ssl/aug_recipe.json`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces `class Aug` in Cell 9. *(Note: although the table mentions an asymmetric weak/strong recipe, SimCLR in Cell 64 explicitly passes `aug1=Aug.strong, aug2=Aug.strong` symmetrically to both views per Chen et al. Algorithm 1.)*

---

### Cell 9 (Code) — `Aug` Signal Augmentation Class & Recipe Export (`exec=5`)
- **What this cell does**:
  - Defines `class Aug` with `RECIPE` (`"weak"` and `"strong"`) and six PyTorch tensor transformations for `(C, T)` windows:
    - `jitter`: additive Gaussian noise `s * torch.randn_like(x)`.
    - `scale`: independent per-channel gain multiplier `1.0 + s * N(0, 1)`.
    - `time_shift`: zero-padded temporal shift by random integer `k` in `[-0.10*T, +0.10*T]` (`±40` samples).
    - `time_mask`: zeros a contiguous `40`-sample temporal block (`int(0.10 * 400)`) across all channels.
    - `freq_mask`: applies `torch.fft.rfft`, zeros `max(1, int(0.05 * 201)) = 10` contiguous frequency bins across all channels, and returns `torch.fft.irfft(..., n=400)`.
    - `chan_drop`: drops each channel independently with probability `p = 0.10`.
  - Serializes `Aug.RECIPE` to `/kaggle/working/results_ssl/aug_recipe.json`.
- **Observed Output**:
  ```text
  Augmentation recipe saved -> /kaggle/working/results_ssl/aug_recipe.json

  WEAK  view : ['jitter', 'scale']
  STRONG view: ['jitter', 'scale', 'time_shift', 'time_mask', 'chan_drop', 'freq_mask']
  Augmentations defined.
  ```
- **How to read & relate this output**: Verifies `aug_recipe.json` was saved (checked in Cell 79 Section 14) and defines `Aug.strong`, which Cell 64 applies twice per window to construct SimCLR's positive pairs.

---

### Cell 10 (Markdown) — Memory-Efficient Datasets Note
- **What this cell does**: Displays `## Memory-Efficient Datasets`, explaining that `numpy.memmap` pages only the requested batch rows into RAM rather than loading the full ~6.7 GB dataset array.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Motivates Cell 11.

---

### Cell 11 (Code) — `MemmapDS`, `LabeledMemmapDS`, `PairedViewMemmapDS` (`exec=6`)
- **What this cell does**:
  - `MemmapDS`: Opens `X` and `y` in read-only memory-mapped mode (`mmap_mode='r'`), reading single rows lazily as `float32` tensors. Includes `_worker_init()` and `_worker_init_fn(worker_id)` so multi-process PyTorch `DataLoader` workers safely reopen file descriptors.
  - `LabeledMemmapDS`: Returns `(x, torch.tensor(y, dtype=torch.long))` for downstream evaluation and fine-tuning.
  - `PairedViewMemmapDS`: Ignores labels and returns `(aug1(x), aug2(x))` (defaulting to `Aug.weak`, `Aug.strong`, though Cell 64 explicitly overrides both to `Aug.strong` for SimCLR).
- **Observed Output**:
  ```text
  Memory-efficient dataset classes defined.
  ```
- **How to read & relate this output**: Confirms lazy disk-backed dataset wrappers are ready for Cell 64 and Cell 74.

---

### Cell 12 (Markdown) — Section Header: Backbone: Custom 1D CNN
- **What this cell does**: Displays `## Backbone: Custom 1D CNN`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces the neural network building blocks in Cells 13–15.

---

### Cell 13 (Code) — `_ConvBlock` Convolutional Block (`exec=7`)
- **What this cell does**:
  - Defines `_ConvBlock(in_ch, out_ch, kernel=3, pool=True)`: stacks two `Conv1d(padding=kernel // 2, bias=False) → BatchNorm1d → ReLU(inplace=True)` layers, followed optionally by `MaxPool1d(2)` to downsample time steps by half.
- **Observed Output**: None (silent module definition; `exec=7`).
- **How to read & relate this output**: Used three times inside `CustomCNNEncoder` (Cell 15).

---

### Cell 14 (Code) — `_AttentionBlock` Channel Attention Module (`exec=8`)
- **What this cell does**:
  - Defines `_AttentionBlock(in_ch)`: implements Squeeze-and-Excitation channel attention via `AdaptiveAvgPool1d(1) → Conv1d(in_ch, in_ch // 4, 1) → ReLU → Conv1d(in_ch // 4, in_ch, 1) → Sigmoid`, multiplying the resulting per-channel gates element-wise with `x`.
- **Observed Output**: None (silent module definition; `exec=8`).
- **How to read & relate this output**: Reweights the `64`-channel and `128`-channel feature maps inside `CustomCNNEncoder` (Cell 15) to emphasize informative sEMG/ACC channels.

---

### Cell 15 (Code) — `CustomCNNEncoder` (aliased `ResNet1D`) and `mlp` Helper (`exec=9`)
- **What this cell does**:
  - Defines `CustomCNNEncoder(n_channels, feat_dim=128, dropout=0.3)`:
    - Stage 1: `_ConvBlock(48, 64, kernel=7, pool=True)` → `(B, 64, 200)` + `_AttentionBlock(64)`.
    - Stage 2: `_ConvBlock(64, 128, kernel=5, pool=True)` → `(B, 128, 100)` + `_AttentionBlock(128)`.
    - Stage 3: `_ConvBlock(128, 256, kernel=3, pool=False)` → `(B, 256, 100)`.
    - Global Aggregation & Output Head: `AdaptiveAvgPool1d(1)` → `Flatten()` → `Linear(256, 128)` → `BatchNorm1d(128)` producing `[B, 128]` embeddings.
    - *(Note: `dropout=0.3` is kept in the constructor signature for compatibility, though no dropout layer is used inside `CustomCNNEncoder`.)*
  - Aliases `ResNet1D = CustomCNNEncoder` so all SSL wrappers share a uniform backbone reference.
  - Defines `mlp(in_d, hid_d, out_d)` (`Linear → BatchNorm1d → ReLU → Linear`), used directly as SimCLR's projection head in Cell 18.
- **Observed Output**:
  ```text
  Backbone (Custom CNN) defined.
  ```
- **How to read & relate this output**: Confirms the `513,392`-parameter `CustomCNNEncoder` backbone and `mlp` projector builder are ready for SimCLR in Cell 18.

---

### Cell 16 (Markdown) — Section Header: SSL Model Definitions
- **What this cell does**: Displays `## SSL Model Definitions`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Groups the four SSL algorithm implementations (Cells 17–26).

---

### Cell 17 (Markdown) — Subheader: SimCLR
- **What this cell does**: Displays `### SimCLR`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 18—the active SSL model in this notebook.

---

### Cell 18 (Code) — `SimCLR` Model & NT-Xent Contrastive Loss (`exec=10`)
- **What this cell does**:
  - Defines `class SimCLR(nn.Module)`:
    - `self.encoder = ResNet1D(n_ch, feat_dim)` (`CustomCNNEncoder`, `48 → 128`).
    - `self.projector = mlp(128, 256, 128)` (`Linear(128, 256) → BatchNorm1d(256) → ReLU → Linear(256, 128)`).
    - `self.T = temp` (`0.07`).
    - `_nt_xent(z1, z2)`:
      - Concatenates and $L_2$-normalizes `[z1; z2]` into shape `[2N, 128]`.
      - Computes temperature-scaled cosine similarity matrix `sim = (z @ z.T) / 0.07` of shape `[2N, 2N]`.
      - Masks self-similarity on the diagonal with `-1e9`.
      - Sets target indices `lbl = [N..2N-1, 0..N-1]` so row `i` matches its twin `i + N` (and vice versa) via `F.cross_entropy(sim, lbl)`.
      - Computes top-1 contrastive accuracy `(sim.argmax(dim=1) == lbl).float().mean().item()`.
    - `forward(x1, x2)`: Projects both views through encoder + projector and returns `(loss, acc)`.
    - `encode(x)`: Returns `self.encoder(x)` (`128`-d), discarding the projector for all downstream probes and fine-tuning (following SimCLR v1).
- **Observed Output**:
  ```text
  SimCLR v1 defined.
  ```
- **How to read & relate this output**: Confirms the active `SimCLR` model class is ready for Cell 64. Notice that because `forward` operates on each physical batch (`N = 256`), NT-Xent uses `2N - 2 = 510` negatives per anchor even when `SSL_ACCUM = 4`.

---

### Cell 19 (Markdown) — Subheader: SimCLRv2
- **What this cell does**: Displays `### SimCLRv2`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 20.

---

### Cell 20 (Code) — `SimCLRv2` and `distill_fine_tune` Definitions (Unused in This Run) (`exec=11`)
- **What this cell does**:
  - Defines `class SimCLRv2(nn.Module)` in the shared template (3-layer `ModuleList` projector, `ft_proj_selector=1`, `_nt_xent` loss, and `distill_loss`) alongside `distill_fine_tune(...)` (two-phase teacher warmup + KL-divergence student distillation).
- **Observed Output**:
  ```text
  SimCLRv2 defined.
  ```
- **How to read & relate this output**: Compiles the shared class definition; unused in this run because `RUN_SIMCLRV2 = False`.

---

### Cell 21 (Markdown) — Subheader: BYOL
- **What this cell does**: Displays `### BYOL`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 22.

---

### Cell 22 (Code) — `BYOL` Model Definition (Unused in This Run) (`exec=12`)
- **What this cell does**:
  - Defines `_byol_proj_mlp`, `_byol_pred_mlp`, and `class BYOL(nn.Module)` (online encoder/projector/predictor + cosine-scheduled EMA target encoder/projector without negatives).
- **Observed Output**:
  ```text
  BYOL defined.
  ```
- **How to read & relate this output**: Included in the shared template; unused at runtime because `RUN_BYOL = False`.

---

### Cell 23 (Markdown) — Subheader: TNCTemporalDS
- **What this cell does**: Displays `### TNCTemporalDS`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 24.

---

### Cell 24 (Code) — `TNCTemporalDS` Dataset Class (Unused in This Run) (`exec=13`)
- **What this cell does**:
  - Defines `class TNCTemporalDS(Dataset)` for Temporal Neighborhood Coding, indexing `[subject_id, sample_offset]` metadata to sample positive temporal neighbors within `±delta_steps * STEP_SAMPLES` and `mc_sample=5` distant negatives outside the neighborhood.
- **Observed Output**:
  ```text
  TNCTemporalDS defined.
  ```
- **How to read & relate this output**: Included in the shared template; unused at runtime because `RUN_TNC = False`.

---

### Cell 25 (Markdown) — Subheader: TNC — Temporal Neighbourhood Coding
- **What this cell does**: Displays `### TNC — Temporal Neighbourhood Coding`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 26.

---

### Cell 26 (Code) — `TNC` Model Class (Unused in This Run) (`exec=14`)
- **What this cell does**:
  - Defines `class TNC(nn.Module)` with a 2-layer binary discriminator (`2d → 4d → 1` with `Dropout(0.5)`) trained with binary cross-entropy (optionally debiased via `tau_plus`).
- **Observed Output**:
  ```text
  TNC defined.
  ```
- **How to read & relate this output**: Included in the shared template; unused at runtime because `RUN_TNC = False`.

---

### Cell 27 (Markdown) — Section Header: SSL Trainer
- **What this cell does**: Displays `## SSL Trainer`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 28.

---

### Cell 28 (Code) — `SSLTrainer` Optimization, Warmup+Cosine LR & Checkpointing (`exec=15`)
- **What this cell does**:
  - Defines `class SSLTrainer`:
    - `_step(loader, opt=None, accum_steps=1)`: Unpacks each `(x1, x2)` batch into `self.model(*inputs)`, scales backward loss by `1 / accum_steps`, and steps `Adam` every `accum_steps = 4` micro-batches (or at epoch end), calling `_ema_update()` if defined (no-op for `SimCLR`). Tracks sample-weighted mean loss and contrastive accuracy.
    - `fit(tr_dl, val_dl=None)`:
      - Optimizes all trainable parameters with `Adam(lr=3e-4, weight_decay=1e-4)`.
      - Uses `LambdaLR` for a 10-epoch linear warmup (`3e-5` in epoch 1 up to `3e-4` at epoch 10) followed by `CosineAnnealingLR(T_max=240, eta_min=1e-6)` across epochs `11..250`.
      - Runs all `250` epochs without early stopping, checkpointing full `SimCLR` weights to `ckpts_ssl/simclr.pt` whenever `val_loss` improves.
      - After epoch `250`, reloads the best `val_loss` checkpoint and saves `self.model.encoder.state_dict()` separately to `ckpts_ssl/simclr_encoder_frozen.pt`.
- **Observed Output**:
  ```text
  SSLTrainer defined.
  ```
- **How to read & relate this output**: Sets up the pre-training loop invoked by Cell 64. Note that SimCLR uses `self.model.encoder` (excluding the 2-layer MLP projector) when saving `simclr_encoder_frozen.pt`.

---

### Cell 29 (Markdown) — Section Header: Downstream Evaluation Functions
- **What this cell does**: Displays `## Downstream Evaluation Functions`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Groups helper definitions in Cells 30–45.

---

### Cell 30 (Markdown) — Subheader: Extract Features
- **What this cell does**: Displays `### Extract Features`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 31.

---

### Cell 31 (Code) — `extract_features` Helper (`exec=16`)
- **What this cell does**:
  - Runs `model.encode(xb)` across `LabeledMemmapDS` in batches of `512` (`eval()` mode, `torch.no_grad()`), returning `[N, 128]` float32 NumPy embeddings (with optional row-wise $L_2$ normalization for cosine k-NN).
- **Observed Output**: None (silent definition; `exec=16`).
- **How to read & relate this output**: Extracts frozen encoder representations (`h`, before SimCLR's discarded projection head) for all frozen-probe evaluations.

---

### Cell 32 (Markdown) — Subheader: Estimate Gflops
- **What this cell does**: Displays `### Estimate Gflops`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 33.

---

### Cell 33 (Code) — `estimate_gflops` Forward-Hook FLOP Counter (`exec=17`)
- **What this cell does**:
  - Attaches forward hooks to `nn.Conv1d`, `nn.Linear`, and `nn.BatchNorm1d` modules, runs a single `(1, n_ch, 400)` forward pass through `model.encode()`, sums FLOPs (`2 * Cin * kH * Lout * Cout`, `2 * in * out`, `2 * numel`), removes hooks, and returns `total_ops / 1e9`.
- **Observed Output**: None (silent definition; `exec=17`).
- **How to read & relate this output**: Quantifies inference compute cost of `CustomCNNEncoder` (`0.1487` GFLOPs) independent of the discarded SimCLR projector.

---

### Cell 34 (Markdown) — Subheader: Linear Probe
- **What this cell does**: Displays `### Linear Probe`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 35.

---

### Cell 35 (Code) — `linear_probe` Frozen Linear Classifier (`exec=18`)
- **What this cell does**:
  - Extracts `128`-d frozen embeddings for `train`, `val`, and `test`.
  - Fits `StandardScaler` on `train` only, transforms all three splits, and sweeps `C ∈ (1e-3, 1e-2, 0.1, 1.0, 10.0)` with multinomial `LogisticRegression(max_iter=2000, solver='lbfgs')` on `train` → `val`.
  - Refits `LogisticRegression` at `best_C` on **combined `train + val`** (`78,852` windows) and reports test accuracy, weighted precision/recall/F1, and weighted OvR ROC-AUC.
- **Observed Output**: None (silent definition; `exec=18`).
- **How to read & relate this output**: Measures linear separability of SimCLR's frozen `128`-d encoder outputs.

---

### Cell 36 (Markdown) — Subheader: Shallow Heads
- **What this cell does**: Displays `### Shallow Heads`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 37.

---

### Cell 37 (Code) — `shallow_heads` Multi-Probe Evaluator (`exec=19`)
- **What this cell does**:
  - Standardizes frozen `train`/`test` features via train-fitted `StandardScaler` and trains four classifiers:
    1. `MLPClassifier(hidden_layer_sizes=(256, 128), max_iter=300, early_stopping=True, n_iter_no_change=10)`
    2. `LinearSVC(max_iter=3000, C=1.0)` (`roc_auc = NaN` because `LinearSVC` has no `predict_proba`)
    3. `DecisionTreeClassifier(max_depth=20)`
    4. `RandomForestClassifier(n_estimators=100, n_jobs=-1)`
  - Evaluates test accuracy, weighted precision/recall/F1, and weighted OvR ROC-AUC for each head.
- **Observed Output**: None (silent definition; `exec=19`).
- **How to read & relate this output**: Reveals whether frozen SimCLR embeddings contain non-linear gesture structure (`MLP`, `RF`) beyond what linear hyperplanes (`Linear Probe`, `LinearSVC`) can separate.

---

### Cell 38 (Markdown) — Subheader: KNN
- **What this cell does**: Displays `### KNN`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 39.

---

### Cell 39 (Code) — `knn_accuracy` Cosine Nearest-Neighbor Probe (`exec=20`)
- **What this cell does**:
  - Extracts $L_2$-normalized frozen embeddings (`l2_norm=True`) and evaluates `KNeighborsClassifier(n_neighbors=k, metric='cosine')` for `k ∈ (1, 5, 20)` on the `8,762` test windows (`precision`, `recall`, `f1_w`, `roc_auc` recorded as `NaN`).
- **Observed Output**: None (silent definition; `exec=20`).
- **How to read & relate this output**: Particularly informative for SimCLR, since contrastive NT-Xent directly optimizes **cosine geometry**, making `k=1` cosine k-NN a strong probe of local cluster purity.

---

### Cell 40 (Markdown) — Subheader: Label Efficiency (Linear)
- **What this cell does**: Displays `### Label Efficiency (Linear)`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 41.

---

### Cell 41 (Code) — `label_efficiency` Frozen Linear-Probe Subset Evaluator (`exec=21`)
- **What this cell does**:
  - Extracts frozen `train` and `test` features once, then for `frac ∈ (0.01, 0.05, 0.10, 0.25, 0.50)` selects a stratified subset of `max(34, int(frac * 70091))` training features, fits `StandardScaler` on the subset, trains `LogisticRegression(C=1.0, solver='saga', max_iter=2000 if frac<=0.05 else 1000)` with `ConvergenceWarning` visible, and evaluates test accuracy on all `8,762` test windows.
- **Observed Output**: None (silent definition; `exec=21`).
- **How to read & relate this output**: Quantifies frozen linear probe generalization when labeled training data drops from `50%` down to `1%` (`700` windows).

---

### Cell 42 (Markdown) — Subheader: Label Efficiency (Fine-tuned)
- **What this cell does**: Displays `### Label Efficiency (Fine-tuned)`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 43.

---

### Cell 43 (Code) — `label_efficiency_finetune` Unfrozen Subset Evaluator (`exec=22`)
- **What this cell does**:
  - For each `frac ∈ (0.01, 0.05, 0.10, 0.25, 0.50)`, draws a stratified subset of training indices (`sub_tr`, `sub_y`), clones the pre-trained SimCLR model via `deepcopy(model)`, and calls `fine_tune(...)` (Cell 45) using full `val` (`8,761`) and `test` (`8,762`).
- **Observed Output**: None (silent definition; `exec=22`).
- **How to read & relate this output**: Tests how quickly end-to-end fine-tuning recovers high accuracy from SimCLR initialization when only `1%`–`50%` of labels are provided.

---

### Cell 44 (Markdown) — Subheader: Fine-Tuning
- **What this cell does**: Displays `### Fine-Tuning`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 45.

---

### Cell 45 (Code) — `fine_tune` Differential-LR End-to-End Adaptation (`exec=23`)
- **What this cell does**:
  - Adds a freshly initialized `nn.Linear(128, 17)` classification head onto `model.encode(xb)` and optimizes both with `CrossEntropyLoss` using differential learning rates: `ENC_LR = 1e-4` on the pre-trained encoder (`FT_LR / 10`) and `HEAD_LR = 1e-3` on the classifier head (`weight_decay = 1e-4`, `CosineAnnealingLR` for `100` epochs down to `1e-6`).
  - Saves best `val_loss` weights to `ckpts_ssl/<name>_ft_<tag>.pt`, resets early-stopping patience `pat = 0` at `WARMUP_EP = 20`, stops early if `ep > 20` and `pat >= 15`, restores the best checkpoint, and evaluates test predictions and softmax probabilities.
- **Observed Output**:
  ```text
  Evaluation functions defined.
  ```
- **How to read & relate this output**: Confirms all downstream evaluation helpers (Cells 31–45) are ready for Step 4 in Cell 74.

---

### Cell 46 (Markdown) — Section Header: Visualisation Functions
- **What this cell does**: Displays `## Visualisation Functions`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces the 6 plotting utilities in Cells 47–52.

---

### Cell 47 (Code) — `plot_loss_curves` (`exec=24`)
- **What this cell does**: Plots SSL pre-training `train` and `val` loss across epochs and saves `/kaggle/working/plots_ssl/ssl_loss_curves.png` (`dpi=150`).
- **Observed Output**: None (silent definition; `exec=24`).
- **How to read & relate this output**: Called in Cell 72 and Cell 79 (`main()` Section 12).

---

### Cell 48 (Code) — `plot_bar_comparison` (`exec=25`)
- **What this cell does**: Plots grouped bars comparing `linear_probe` and `fine_tune` across `accuracy`, `f1_w`, and `roc_auc`, saving `/kaggle/working/plots_ssl/ssl_comparison.png`.
- **Observed Output**: None (silent definition; `exec=25`).
- **How to read & relate this output**: Called in Cell 79 (`main()` Section 12).

---

### Cell 49 (Code) — `plot_cm` (`exec=26`)
- **What this cell does**: Plots side-by-side raw count and row-normalized 17×17 confusion matrices, saving `/kaggle/working/plots_ssl/cm_<tag>.png`.
- **Observed Output**: None (silent definition; `exec=26`).
- **How to read & relate this output**: Called in Cell 74 after full fine-tuning (`cm_simclr_90_10.png`).

---

### Cell 50 (Code) — `plot_roc` (`exec=27`)
- **What this cell does**: Binarizes test ground truth for the 17 gestures, draws 17 One-vs-Rest ROC curves with per-class AUC, and saves `/kaggle/working/plots_ssl/roc_<tag>.png`.
- **Observed Output**: None (silent definition; `exec=27`).
- **How to read & relate this output**: Called in Cell 74 after full fine-tuning (`roc_simclr_90_10.png`).

---

### Cell 51 (Code) — `plot_label_efficiency` (`exec=28`)
- **What this cell does**: Plots test accuracy vs. `% Labelled Training Data` (`1%`–`50%`) comparing Linear Probe (solid line) and Fine-Tune (dashed line), saving `/kaggle/working/plots_ssl/label_efficiency.png`.
- **Observed Output**: None (silent definition; `exec=28`).
- **How to read & relate this output**: Called in Cell 76 and Cell 79 (`main()` Section 12).

---

### Cell 52 (Code) — `plot_embeddings` (`exec=29`)
- **What this cell does**:
  - Subsamples up to `3,000` test embeddings (`SEED=42`), renders 2D scatter plots colored by gesture (`G13`–`G29`) for `PCA` (reporting 2-component explained variance), `TSNE(perplexity=40)`, and `UMAP` (when `HAS_UMAP` is `True`), saving `pca_simclr.png`, `tsne_simclr.png`, and `umap_simclr.png`.
  - Computes and returns `silhouette_score(Z, y, random_state=42)` on the `3,000` sampled embeddings.
- **Observed Output**:
  ```text
  Visualisation functions defined.
  ```
- **How to read & relate this output**: Completes all function definitions before data loading starts in Cell 54.

---

### Cell 53 (Markdown) — Section Header: Load NinaPro DB7
- **What this cell does**: Displays `## Load NinaPro DB7`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Step 1 (Cell 54).

---

### Cell 54 (Code) — Step 1: Load All 22 Subjects from NinaPro DB7 (`exec=30`)
- **What this cell does**: Runs `DataManager().load_all()` across subjects `1..22`, resampling 36 ACC channels from `148 Hz` to `2000 Hz`, keeping only Exercise B gestures (`13..29`), and saving compressed `.npz` files in `CACHE_DIR`.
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
- **How to read & relate this output**: Confirms all 22 subjects loaded with `EMG=12ch` and `ACC=36ch` (`48` total channels), spanning `601,704` (`S22`) to `1,043,164` (`S11`) active Exercise B samples per subject.

---

### Cell 55 (Markdown) — Memory-Safe Disk Windowing Note
- **What this cell does**: Displays `## Build Sliding Windows → Disk (Memory-Safe)`, explaining that streaming one subject at a time keeps peak RAM near `~1 GB`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Step 2 (Cell 56).

---

### Cell 56 (Code) — Step 2: Build Raw Sliding Windows to Memmap (`exec=31`)
- **What this cell does**: Invokes `dm.build_windows_to_disk(sids, n_acc_ch)`, reads array metadata in `mmap_mode='r'`, defines `N_total` and `class_names = ['G13', ..., 'G29']`, and collects garbage.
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
- **How to read & relate this output**: Confirms `87,614` windows of `(48, 400)` written to `/kaggle/working/splits/X_raw.npy`, matching the exact benchmark dataset used across `SSL_Task4` and `Task_2`.

---

### Cell 57 (Markdown) — Splitting & Online Normalization Note
- **What this cell does**: Displays `## Index-Based Split + Online Normalisation Stats`, explaining index-only splitting and batch-wise mean/std calculation (`< 0.5 GB` RAM).
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Step 3 (Cell 58).

---

### Cell 58 (Code) — Step 3: Stratified Window Split & Online Normalization Stats (`exec=32`)
- **What this cell does**:
  - Performs two `StratifiedShuffleSplit` calls (`SEED=42`): `90:10` trainval/test split, followed by `VAL_FRAC = 0.1111` split of `trainval` into `train` (`80%`) and `val` (`10%`).
  - Saves split index arrays and label vectors (`tr_idx.npy`, `vl_idx.npy`, `te_idx.npy`, `y_tr.npy`, `y_vl.npy`, `y_te.npy`).
  - Scans `X_raw.npy[tr_idx]` in `2,000`-window batches to compute per-channel training mean (`norm_mean.npy`) and std (`norm_std.npy`, floored at variance `1e-8`).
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
- **How to read & relate this output**: Confirms `70,091 / 8,761 / 8,762` window splits. Because raw sEMG amplitudes can have standard deviations as small as `0.0001` compared to larger ACC channels, standardizing channels to zero mean and unit variance before Cell 64 ensures that additive Gaussian jitter ($\sigma = 0.05$) perturbs all 48 channels proportionally.

---

### Cell 59 (Markdown) — Section Header: Write Normalised Splits to Disk
- **What this cell does**: Displays `## Write Normalised Splits to Disk`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 60.

---

### Cell 60 (Code) — Write Normalized Memmaps (`X_tr_n.npy`, `X_vl_n.npy`, `X_te_n.npy`) (`exec=33`)
- **What this cell does**:
  - Defines `write_normed_split(...)` and materializes z-score normalized memmaps `X_tr_n.npy`, `X_vl_n.npy`, and `X_te_n.npy` in `2,000`-row chunks using `norm_mean` and `norm_std`.
  - Sets sequential indexing arrays `tr_seq`, `vl_seq`, `te_seq` and loads `y_tr`, `y_vl`, `y_te`.
- **Observed Output**:
  ```text
    Written: X_tr_n.npy (70,091 windows)
    Written: X_vl_n.npy (8,761 windows)
    Written: X_te_n.npy (8,762 windows)

    train=70,091  val=8,761  test=8,762
    All normalised splits ready.
  ```
- **How to read & relate this output**: Normalized splits are now ready on disk for memory-mapped streaming into SimCLR pre-training (Cell 64) and downstream evaluation (Cell 74).

---

### Cell 61 (Markdown) — Section Header: DataLoader Factory & Global Accumulators
- **What this cell does**: Displays `## DataLoader Factory & Global Accumulators`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 62.

---

### Cell 62 (Code) — `mk_paired` Helper & Global Metric Containers (`exec=34`)
- **What this cell does**:
  - Defines `mk_paired(x_path, y_path, indices, shuffle=True)` using `PairedViewMemmapDS` (defaulting to `Aug.weak`, `Aug.strong`, `batch_size=256`, `drop_last=True`).
  - Initializes `ssl_models`, `ssl_hist`, `ssl_times`, `all_results`, `le_results`, `ft_le_results`, `ft_cache`, `silhouette_scores`, plus label path variables `_yp_tr`, `_yp_vl`, `_yp_te`.
- **Observed Output**:
  ```text
  DataLoader factory ready.
    SSL train        : 70,091 windows
    SSL val          : 8,761 windows
    Downstream test  : 8,762 windows
  ```
- **How to read & relate this output**: Sets up shared accumulators; note that Cell 64 constructs custom symmetric `strong/strong` DataLoaders directly rather than calling `mk_paired`.

---

### Cell 63 (Markdown) — Section Header: SimCLR
- **What this cell does**: Displays `## SimCLR`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 64—the core SSL pre-training cell of this notebook.

---

### Cell 64 (Code) — SimCLR v1 Pre-training Execution (250 Epochs) (`exec=35`)
- **What this cell does**:
  - Enters `if RUN_SIMCLR:` (`True`).
  - Instantiates `m = SimCLR(n_ch=48, feat_dim=128, proj_dim=128, temp=0.07)`.
  - Builds symmetric `PairedViewMemmapDS(..., aug1=Aug.strong, aug2=Aug.strong)` training (`70,091` windows, `273` physical batches of `256` with `drop_last=True`) and validation (`8,761` windows, `34` batches of `256` with `drop_last=True`) DataLoaders.
  - Trains via `SSLTrainer(m, 'simclr').fit(tr_dl, vl_dl)` for `250` epochs with `4`-step gradient accumulation (effective batch `1,024`) and stores `ssl_models['SimCLR']`, `ssl_hist['SimCLR']`, and `ssl_times['SimCLR']`.
- **Observed Output**:
  ```text
  ======================================================================
    SimCLR v1 — SSL Pre-training
  ======================================================================
    Encoder params   : 513,392
    Augmentation     : strong / strong  (symmetric — Chen et al. Alg.1)
    Effective batch  : 1024  (256 × 4 accum steps)
    [simclr] Ep  10  train_loss=0.4576  train_acc=0.8678  lr=3.00e-04  val_loss=0.4436  val_acc=0.8746
    [simclr] Ep  20  train_loss=0.3196  train_acc=0.9103  lr=2.99e-04  val_loss=0.3235  val_acc=0.9096
    [simclr] Ep  30  train_loss=0.2687  train_acc=0.9270  lr=2.95e-04  val_loss=0.2815  val_acc=0.9238
    [simclr] Ep  50  train_loss=0.2123  train_acc=0.9439  lr=2.80e-04  val_loss=0.2232  val_acc=0.9426
    [simclr] Ep 100  train_loss=0.1352  train_acc=0.9698  lr=2.08e-04  val_loss=0.1401  val_acc=0.9707
    [simclr] Ep 150  train_loss=0.1033  train_acc=0.9793  lr=1.12e-04  val_loss=0.1056  val_acc=0.9793
    [simclr] Ep 200  train_loss=0.0845  train_acc=0.9851  lr=3.19e-05  val_loss=0.0887  val_acc=0.9846
    [simclr] Ep 220  train_loss=0.0822  train_acc=0.9855  lr=1.24e-05  val_loss=0.0815  val_acc=0.9874
    [simclr] Ep 250  train_loss=0.0789  train_acc=0.9859  lr=1.00e-06  val_loss=0.0788  val_acc=0.9877
    Done in 13471.8s  |  best=0.0788
    Frozen encoder saved -> /kaggle/working/ckpts_ssl/simclr_encoder_frozen.pt
  ```
- **How to read & relate this output**:
  - Pre-training completes all `250` epochs in **`13,471.8 s`** (`224.5 min` ≈ `3 h 44.5 m`).
  - Train and validation NT-Xent losses decrease tightly together (`0.4576 → 0.0789` train; `0.4436 → 0.0788` val), indicating zero overfitting on the contrastive pretext task.
  - Contrastive top-1 accuracy climbs from `0.8678` (Ep 10) to **`0.9877`** on validation at Ep 250 (matching a window's strongly augmented twin out of `511` candidates `98.77%` of the time), and the best checkpoint's encoder (`513,392` params) is saved to `simclr_encoder_frozen.pt`.

---

### Cell 65 (Markdown) — Section Header: SimCLRv2
- **What this cell does**: Displays `## SimCLRv2`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 66.

---

### Cell 66 (Code) — Conditional SimCLRv2 Pre-training (Skipped) (`exec=36`)
- **What this cell does**: Checks `if RUN_SIMCLRV2:`, which is `False`, so it skips SimCLRv2 training.
- **Observed Output**:
  ```text
  [SimCLRv2] Skipped (RUN_SIMCLRV2 = False)
  ```
- **How to read & relate this output**: Confirms SimCLRv2 was intentionally bypassed in this SimCLR v1 notebook.

---

### Cell 67 (Markdown) — Section Header: BYOL
- **What this cell does**: Displays `## BYOL`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 68.

---

### Cell 68 (Code) — Conditional BYOL Pre-training (Skipped) (`exec=37`)
- **What this cell does**: Checks `if RUN_BYOL:`, which is `False`, so it skips BYOL training.
- **Observed Output**:
  ```text
  [BYOL] Skipped (RUN_BYOL = False)
  ```
- **How to read & relate this output**: Confirms BYOL was bypassed in this run.

---

### Cell 69 (Markdown) — Section Header: TNC
- **What this cell does**: Displays `## TNC`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 70.

---

### Cell 70 (Code) — Conditional TNC Pre-training (Skipped) (`exec=38`)
- **What this cell does**: Checks `if RUN_TNC:`, which is `False`, so it skips TNC training.
- **Observed Output**:
  ```text
  [TNC] Skipped (RUN_TNC = False)
  ```
- **How to read & relate this output**: Confirms TNC was bypassed; only `ssl_models['SimCLR']` proceeds to downstream evaluation.

---

### Cell 71 (Markdown) — Section Header: Plot SSL Pre-training Loss Curves
- **What this cell does**: Displays `## Plot SSL Pre-training Loss Curves`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 72.

---

### Cell 72 (Code) — Render & Save SSL Loss Curve (`exec=39`)
- **What this cell does**: Calls `plot_loss_curves(ssl_hist)` to plot SimCLR's 250-epoch train/val NT-Xent loss curves.
- **Observed Output**:
  ```text
    Saved -> /kaggle/working/plots_ssl/ssl_loss_curves.png
  ```
- **How to read & relate this output**: Persists the pre-training loss plot on disk (rendered inline later in Cell 80).

---

### Cell 73 (Markdown) — Section Header: Downstream Evaluation
- **What this cell does**: Outlines the six downstream evaluation steps `(A)` through `(F)`: Linear Probe, Shallow Heads, k-NN (`k ∈ {1, 5, 20}`), Label-efficiency (`1% → 50%`), Embedding analysis (`PCA / t-SNE / UMAP + Silhouette`), and Full fine-tune.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Previews Cell 74.

---

### Cell 74 (Code) — Step 4: Full Downstream Evaluation Suite for SimCLR (`exec=40`)
- **What this cell does**:
  - Iterates over `ssl_models` (`{'SimCLR': m}`), clones the pre-trained model via `deepcopy(model)`, confirms `encode()` output width (`128`), and measures encoder GFLOPs (`estimate_gflops`).
  - Runs all 6 downstream stages:
    - `[A] linear_probe`: `C` sweep on `val`, refit on `train + val`, test evaluation.
    - `[B] shallow_heads`: `MLP`, `SVM`, `DTree`, `RF` on frozen standardized features.
    - `[C] knn_accuracy`: cosine k-NN (`k = 1, 5, 20`) on $L_2$-normalized frozen embeddings.
    - `[D1] label_efficiency`: frozen linear probe (`saga`) across `1%–50%` subsets.
    - `[D2] label_efficiency_finetune`: unfrozen fine-tuning across `1%–50%` subsets.
    - `[E] plot_embeddings`: PCA, t-SNE, UMAP, and Silhouette score on `3,000` sampled test embeddings.
    - `[F] fine_tune`: full `90:10` unfrozen fine-tuning (`100` epochs max), plus `plot_cm`, `plot_roc`, and `classification_report`.
- **Observed Output**:
  - **GFLOPs**: `0.149` (`0.148669` exact).
  - **[A] Linear Probe**: `C` sweep `val_acc`: `0.4576` (`0.001`), `0.5330` (`0.01`), `0.5709` (`0.1`), `0.5843` (`1`), `0.5840` (`10`) → `Best C=1.0`; Test **`Acc=0.5895  F1=0.5885  AUC=0.9421`** (`t=81.1s`).
  - **[B] Shallow Heads**:
    - `MLP`: **`Acc=0.8875  F1=0.8875  AUC=0.9963`** (`t=72.2s`)
    - `SVM`: `Acc=0.5608  F1=0.5568  AUC=nan` (`t=118.2s`)
    - `DTree`: `Acc=0.6275  F1=0.6287  AUC=0.8394` (`t=26.9s`)
    - `RF`: `Acc=0.8729  F1=0.8727  AUC=0.9932` (`t=54.4s`)
  - **[C] k-NN**: `k=1` **`0.9162`** (`10.6s`), `k=5` `0.8840` (`8.8s`), `k=20` `0.8360` (`8.8s`).
  - **[D1] Label Efficiency (Linear Probe)**:
    - `1%` (`n=700`): `0.3674` | `5%` (`n=3,504`): `0.5019` | `10%` (`n=7,009`): `0.5421` | `25%` (`n=17,522`): `0.5754` | `50%` (`n=35,045`): `0.5822` *(ConvergenceWarning on `saga` at `50%`)*.
  - **[D2] Label Efficiency (Fine-Tune)**:
    - `1%` (`n=700`): early stop ep `53`, `Acc=0.4984  F1=0.5006  AUC=0.8894  t=61.9s`
    - `5%` (`n=3,504`): early stop ep `44`, `Acc=0.7438  F1=0.7434  AUC=0.9759  t=76.5s`
    - `10%` (`n=7,009`): early stop ep `49`, `Acc=0.8296  F1=0.8294  AUC=0.9900  t=121.2s`
    - `25%` (`n=17,522`): early stop ep `93`, `Acc=0.9128  F1=0.9128  AUC=0.9969  t=431.8s`
    - `50%` (`n=35,045`): `100` eps (`pat=1/15`), `Acc=0.9537  F1=0.9536  AUC=0.9990  t=823.8s`
  - **[E] Embeddings**: Saved `pca_simclr.png`, `tsne_simclr.png`, `umap_simclr.png`; **`Silhouette score [SimCLR] = -0.0289`**.
  - **[F] Full Fine-Tune (`90:10`)**: Ran all `100` epochs (`Ep 80 val_acc=0.9816`, `Ep 90 val_acc=0.9831`, `Ep 100 val_acc=0.9839`, `pat=7/15`); Test **`Acc=0.9812  F1=0.9812  AUC=0.9998  t=1551.5s`**. Saved `cm_simclr_90_10.png` and `roc_simclr_90_10.png`.
  - **Per-class Report (`8,762` test windows)**: Precision `0.97`–`1.00`, recall `0.96`–`1.00`, F1 `0.97`–`0.99` across `G13`–`G29` (`G15` reaches `1.00` recall / `0.99` F1; `G17` and `G19` have lowest recall at `0.96`; `macro avg` and `weighted avg` = `0.98`).
- **How to read & relate this output**:
  - SimCLR exhibits a classic contrastive representation profile: linear probes (`0.5895` LR, `0.5608` LinearSVC) struggle because SimCLR pushes instance-level sub-clusters across multiple regions of the `128`-d space (`Silhouette = -0.0289`), yet **local/non-linear evaluators thrive**—`k=1` cosine k-NN reaches **`0.9162`** and `MLP` reaches **`0.8875`**.
  - Unfreezing the encoder during fine-tuning bridges the remaining gap up to **`0.9812`** test accuracy (`0.9998` ROC-AUC).

---

### Cell 75 (Markdown) — Section Header: Label-Efficiency Plot
- **What this cell does**: Displays `## Label-Efficiency Plot`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 76.

---

### Cell 76 (Code) — Render & Save Combined Label-Efficiency Curve (`exec=41`)
- **What this cell does**: Calls `plot_label_efficiency(le_results, ft_le_results)` to plot frozen linear-probe vs. unfrozen fine-tune label efficiency from `1%` to `50%`.
- **Observed Output**:
  ```text
    Label-efficiency saved -> /kaggle/working/plots_ssl/label_efficiency.png
  ```
- **How to read & relate this output**: Saves the combined `label_efficiency.png` chart (displayed inline in Cell 80).

---

### Cell 77 (Markdown) — Section Header: Final Summary & Full Report
- **What this cell does**: Displays `## Final Summary & Full Report`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces `main()` in Cell 78 and its execution in Cell 79.

---

### Cell 78 (Code) — `main()` Report Compiler & Plot Regeneration Definition (`exec=42`)
- **What this cell does**:
  - Defines `main()` with 15 sequential sections (`SECTION 0` to `SECTION 15`):
    - **Sections 0–1**: Safely reads global in-memory results (`all_results`, `le_results`, `ft_le_results`, `silhouette_scores`, `ssl_times`, `ssl_hist`, `ft_cache`) with CSV/JSON disk fallbacks.
    - **Sections 2–8**: Prints GFLOPs, SSL wall time, Linear Probe, Shallow Heads, k-NN, Full Fine-Tune, and Linear Probe vs. Fine-Tune gains.
    - **Sections 9–11**: Prints Linear Probe label-efficiency pivot table, Silhouette bar indicator, and `ft_cache` status.
    - **Section 12**: Regenerates `ssl_loss_curves.png`, `ssl_comparison.png`, `label_efficiency.png`, and `pca/tsne/umap_simclr.png`, and checks `cm_simclr_90_10.png` / `roc_simclr_90_10.png` on disk.
    - **Sections 13–15**: Prints the 9-row full metrics table, checks disk existence of expected output files, and prints the final summary block.
- **Observed Output**: None (silent function definition; `exec=42`).
- **How to read & relate this output**: Executed immediately in Cell 79.

---

### Cell 79 (Code) — Execute `main()` Summary & File Checklist (`exec=43`)
- **What this cell does**: Runs `main()` defined in Cell 78.
- **Observed Output**:
  - **Loaded**: `Results loaded from memory.` (`9` rows, `Methods found: ['SimCLR']`).
  - **Sections 2–8**: `GFLOPs = 0.1487`, `Wall Time = 13471.8 s (224.5 min)`, `Best linear probe = 0.5895`, `Best shallow head = 0.8875 (shallow_MLP)`, `Best k-NN = 0.9162 (knn_k1)`, `Best fine-tune = 0.9812` (`F1 = 0.9812`, `AUC = 0.9998`), `Acc Gain = +0.3917` (`+0.3927` F1 gain).
  - **Sections 9–10**: Linear Probe label-efficiency `1%→50%` (`0.3674`, `0.5019`, `0.5421`, `0.5754`, `0.5822`) and `Silhouette = -0.0289 | (negative — overlapping clusters)`.
  - **Section 12**: Regenerates `ssl_loss_curves.png`, `ssl_comparison.png`, `label_efficiency.png`, `pca_simclr.png`, `tsne_simclr.png`, `umap_simclr.png`, and reports `cm_simclr_90_10.png` / `roc_simclr_90_10.png` `[EXISTS]`.
  - **Section 13**: Full 9-row table (reproduced in Section 5 below).
  - **Section 14 (`Output Files Checklist`)**:
    - `[✓ EXISTS]`: `aug_recipe.json`, `ssl_loss_curves.png`, `ssl_comparison.png`, `label_efficiency.png`, `pca_simclr.png`, `tsne_simclr.png`, `umap_simclr.png`, `simclr_encoder_frozen.pt`.
    - `[✗ MISSING]`: `ssl_results.csv`, `label_efficiency.csv`, `full_report.json`, `cm_simclr_main.png`, `roc_simclr_main.png`.
  - **Section 15**: Prints final summary (`Custom CNN (513,392 params)`, `Feature dim: 128`, `SSL epochs: 250`, `Classes: 17 (G13–G29)`, `70,091 / 8,761 / 8,762`, `[✓] SimCLR`, `[—] SimCLRv2 / BYOL / TNC`).
- **How to read & relate this output**:
  - The `[✗ MISSING]` items in Section 14 reflect two template quirks rather than failures: (1) results stay in memory (`all_results`, `le_results`) without being saved to `ssl_results.csv` / `label_efficiency.csv` / `full_report.json`; and (2) `cm_simclr_main.png` / `roc_simclr_main.png` check for `_main.png`, whereas Cell 74 saved `cm_simclr_90_10.png` and `roc_simclr_90_10.png` (`[EXISTS]` in Section 12).

---

### Cell 80 (Code) — Inline Display of All Generated PNG Plots (`exec=44`)
- **What this cell does**: Lists all sorted `*.png` files in `/kaggle/working/plots_ssl` and renders each inline via `IPython.display.Image`.
- **Observed Output**: `Found 8 plots` (`imgs=8` rendered inline):
  1. **`CM SIMCLR 90 10`** (`cm_simclr_90_10.png`): Count and row-normalized confusion matrices; diagonal accuracies span `0.96`–`1.00`, with the largest confusions being `G17 → G16` (`17` windows, `0.04`), `G19 → G18` (`9`, `0.02`), `G19 → G20` (`8`, `0.02`), `G14 → G13` (`8`, `0.02`), `G29 → G28` (`7`, `0.01`), and `G16 → G17` (`7`, `0.01`).
  2. **`LABEL EFFICIENCY`** (`label_efficiency.png`): Solid Linear Probe curve climbs from `0.3674` (`1%`) to `0.5822` (`50%`), while dashed Fine-Tune rises steeply from `0.4984` (`1%`) to `0.7438` (`5%`), `0.8296` (`10%`), `0.9128` (`25%`), and `0.9537` (`50%`).
  3. **`PCA SIMCLR`** (`pca_simclr.png`): `var=17.7%`; embeddings spread smoothly as a broad, near-isotropic cloud across `[-8, +8]` in both axes rather than collapsing onto thin rays, reflecting NT-Xent's uniformity pressure.
  4. **`ROC SIMCLR 90 10`** (`roc_simclr_90_10.png`): All 17 One-vs-Rest ROC curves trace the top-left boundary (`AUC=1.00` per class rounded to two decimals).
  5. **`SSL COMPARISON`** (`ssl_comparison.png`): 3-panel bar comparison (`ACCURACY`, `F1_W`, `ROC_AUC`) highlighting `SimCLR` `fine_tune` (`0.9812`) vs. `linear_probe` (`0.5895`) and `ROC_AUC` (`0.9998` vs. `0.9421`).
  6. **`SSL LOSS CURVES`** (`ssl_loss_curves.png`): SimCLR NT-Xent train loss starts around `~2.25` (val `~1.63`), drops steeply below `0.45` by epoch `10`, and decays smoothly alongside validation down to `0.0789` (train) / `0.0788` (val) at epoch `250`.
  7. **`TSNE SIMCLR`** (`tsne_simclr.png`): Scatters embeddings across many small local micro-clusters throughout `[-55, +45] × [-50, +58]` where nearby points frequently share colors (`k=1` k-NN = `0.9162`), while each gesture appears in multiple disjoint pockets (`Silhouette = -0.0289`).
  8. **`UMAP SIMCLR`** (`umap_simclr.png`): Shows fragmented, multi-island clusters spanning `[-4, +13] × [-3, +11]` with tight local neighborhoods inside scattered sub-regions.
- **How to read & relate this output**: Confirms clean contrastive convergence, illustrates why SimCLR excels at `1`-NN (`0.9162`) and `MLP` (`0.8875`) while needing non-linear boundaries or fine-tuning (`0.9812`) to unify scattered gesture sub-clusters, and verifies per-class fine-tuned behavior.

---

## 4. Important Notes, Caveats & Gotchas

1. **Window-Level Split & 50%-Overlap Leakage Risk (Critical)**:
   - Cell 58 splits all `87,614` windows from all 22 subjects randomly using `StratifiedShuffleSplit`. Because sliding windows overlap by **50%** (`400`-sample window, `200`-sample step) and all 22 subjects are pooled prior to splitting, temporally overlapping windows from the same gesture repetition and subject exist across `train`, `val`, and `test`. Reported metrics (`0.9812` fine-tune, `0.9162` 1-NN) therefore measure **within-subject / seen-session window recognition**, not cross-subject or cross-session generalization.
2. **Contrastive Negatives Are Bounded by Physical Batch (`256`), Not Effective Batch (`1,024`)**:
   - Although `SSL_ACCUM = 4` creates an effective optimizer batch of `1,024` windows (`256 × 4`), `SimCLR._nt_xent()` executes inside `forward()` on each physical batch of `N = 256` windows. Consequently, every anchor contrasts against **`2N - 2 = 510` negatives** per forward pass rather than `2,046` negatives.
3. **Pre-Windowing Gesture Filtering**:
   - Cell 7 filters raw time series to `(labels >= 13) & (labels <= 29)` *before* extracting sliding windows. Adjacent active gesture segments are concatenated directly without rest samples (`0`), and boundary windows crossing two gestures receive a single majority-vote label (`bincount.argmax()`).
4. **Hardcoded Kaggle Paths**:
   - Cell 5 relies on `/kaggle/input` and `/kaggle/working/...`, and Cell 80 explicitly globs `/kaggle/working/plots_ssl`. Update `Config.KAGGLE_INPUT` and `Config.KAGGLE_WORKING` before running locally or in Google Colab.
5. **Contrastive Accuracy vs. Downstream Classification Accuracy**:
   - In Cell 64, `train_acc=0.9859` and `val_acc=0.9877` measure **instance-level pair discrimination** (identifying the matching augmented view among `511` candidates), *not* 17-class gesture classification accuracy.
6. **Why Frozen Linear Probe (`0.5895`) Lags `k=1` k-NN (`0.9162`) & `MLP` (`0.8875`)**:
   - SimCLR's NT-Xent objective learns view-invariance and uniform dispersion across instances rather than linear gesture classes, and its 2-layer `projector` is discarded at evaluation (`encode(x) = encoder(x)`). As shown by t-SNE/UMAP and `Silhouette = -0.0289`, gestures break into multiple local pockets (e.g., per-subject sub-clusters), making local nearest neighbors (`k=1`: `0.9162`) and 2-layer MLPs (`0.8875`) far stronger than a single linear hyperplane (`0.5895`).
7. **`Label-Efficiency` `ConvergenceWarning` & `main()` Section 9 Scope**:
   - In Cell 74 `[D1]`, `LogisticRegression(..., solver='saga', max_iter=1000)` emitted a `ConvergenceWarning` at the `50%` fraction (`n=35,045`), indicating `1,000` iterations were insufficient for full convergence. Also, `main()` Section 9 prints only the Linear Probe label-efficiency results (`le_results`), omitting `ft_le_results` from the console table (both curves still appear in `label_efficiency.png`).
8. **`Section 14` Checklist False `[✗ MISSING]` Entries**:
   - `ssl_results.csv`, `label_efficiency.csv`, and `full_report.json` report `[✗ MISSING]` because the notebook keeps tables in RAM without calling `.to_csv()` or `json.dump()`. Likewise, `cm_simclr_main.png` / `roc_simclr_main.png` look for `_main.png`, whereas Cell 74 actually saved `cm_simclr_90_10.png` and `roc_simclr_90_10.png` (`[EXISTS]` in Section 12).
9. **Unused `dropout=0.3` & Reproducibility Caveats**:
   - `CustomCNNEncoder` (Cell 15) accepts `dropout=0.3` without using any `nn.Dropout` layer. While `SEED = 42` is set in Cell 5, `cudnn.deterministic` and worker RNG seeding are not enabled, so minor run-to-run variations remain possible.
10. **Compute & Runtime Budget**:
    - Complete notebook execution took **`18,443.53 s` (~5 h 07 min)** on an NVIDIA Tesla T4 GPU (`13,471.8 s` for 250-epoch SimCLR pre-training + `1,551.5 s` for full fine-tuning + `1,515.2 s` across the 5 label-efficiency fine-tunes + CPU scikit-learn evaluations).

---

## 5. Summary of Results & Related Files

### Complete Results Table (`SimCLR v1` + `CustomCNNEncoder`, `90:10` Split, `8,762` Test Windows)

| Evaluation Method | Split | Accuracy | Weighted Precision | Weighted Recall | Weighted F1 | Weighted OvR ROC-AUC | GFLOPs | Eval / Train Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Linear Probe** (`LogisticRegression`, `best_C=1.0`) | `90:10` | `0.5895` (`0.589477`) | `0.5889` | `0.5895` | `0.5885` | `0.9421` | `0.1487` | `81.06` |
| **Shallow MLP** (`(256, 128)`) | `90:10` | `0.8875` (`0.887469`) | `0.8884` | `0.8875` | `0.8875` | `0.9963` | `0.1487` | `72.22` |
| **Shallow SVM** (`LinearSVC`, `C=1.0`) | `90:10` | `0.5608` (`0.560831`) | `0.5588` | `0.5608` | `0.5568` | `NaN` | `0.1487` | `118.20` |
| **Shallow Decision Tree** (`max_depth=20`) | `90:10` | `0.6275` (`0.627482`) | `0.6314` | `0.6275` | `0.6287` | `0.8394` | `0.1487` | `26.87` |
| **Shallow Random Forest** (`100` trees) | `90:10` | `0.8729` (`0.872860`) | `0.8745` | `0.8729` | `0.8727` | `0.9932` | `0.1487` | `54.41` |
| **Cosine k-NN** (`k = 1`) | `90:10` | `0.9162` (`0.916229`) | `—` | `—` | `—` | `—` | `0.1487` | `10.59` |
| **Cosine k-NN** (`k = 5`) | `90:10` | `0.8840` (`0.884045`) | `—` | `—` | `—` | `—` | `0.1487` | `8.84` |
| **Cosine k-NN** (`k = 20`) | `90:10` | `0.8360` (`0.835996`) | `—` | `—` | `—` | `—` | `0.1487` | `8.84` |
| **Full Fine-Tune** (`100` epochs, unfrozen) | `90:10` | **`0.9812`** (`0.981169`) | **`0.9813`** (`0.981253`) | **`0.9812`** | **`0.9812`** (`0.981154`) | **`0.9998`** (`0.999833`) | `0.1487` | `1,551.51` |

- **SSL Pre-training Summary**: `250` epochs in `13,471.8 s` (`224.5 min`); best `val_loss = 0.0788` (contrastive top-1 `val_acc = 0.9877`); **Silhouette Score = `-0.0289`** (computed on `3,000` subsampled test windows).
- **Fine-Tune vs. Linear Probe Gain**: `+0.3917` accuracy (`+0.3927` weighted F1).

### Label-Efficiency Summary (`1%` to `50%` Labeled Training Data)

| Labeled Fraction | `N` Train Windows | Linear Probe Acc (Frozen) | Fine-Tune Acc (Unfrozen) | Fine-Tune F1 | Fine-Tune AUC | Fine-Tune Epochs / Time |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1%` | `700` | `0.3674` (`0.367382`) | `0.4984` | `0.5006` | `0.8894` | Early stop ep `53` (`61.9 s`) |
| `5%` | `3,504` | `0.5019` (`0.501940`) | `0.7438` | `0.7434` | `0.9759` | Early stop ep `44` (`76.5 s`) |
| `10%` | `7,009` | `0.5421` (`0.542114`) | `0.8296` | `0.8294` | `0.9900` | Early stop ep `49` (`121.2 s`) |
| `25%` | `17,522` | `0.5754` (`0.575439`) | `0.9128` | `0.9128` | `0.9969` | Early stop ep `93` (`431.8 s`) |
| `50%` | `35,045` | `0.5822` (`0.582173`) | `0.9537` | `0.9536` | `0.9990` | `100` eps (`823.8 s`) |

### Related Files & Sibling Notebooks
- **Parent Folder & Reports**:
  - [`Project_Code/SSL_Task4/report.md`](../report.md) — Cross-method and cross-backbone SSL benchmark report (`SimCLRv1`, `SimCLRv2`, `BYOL`, `TNC` across `ResNet1D`, `DNN`, and `CustomCNN`).
  - [`Project_Code/Task_2/README.md`](../../Task_2/README.md) — Supervised multi-split baseline results on the same 87,614-window dataset.
  - [`Project_Code/Task_5/report.md`](../../Task_5/report.md) — Follow-up epoch and split ablation study on `BYOL + CustomCNN`.
- **Sibling Notebooks in `SSL_With_CustomCNN/`**:
  - [`BYOL_CustomCNN_(90_10).ipynb`](./BYOL_CustomCNN_(90_10).ipynb) ([study notes](./BYOL_CustomCNN_(90_10).md))
  - [`SimCLRv2_CustomCNN_(90_10).ipynb`](./SimCLRv2_CustomCNN_(90_10).ipynb)
  - [`TNC_CustomCNN_(90_10).ipynb`](./TNC_CustomCNN_(90_10).ipynb)
- **Same Method (`SimCLRv1`) on Other Backbones**:
  - [`../SSL_With_ResNet1D/SimCLRv1(90_10).ipynb`](../SSL_With_ResNet1D/SimCLRv1(90_10).ipynb)
  - [`../SSL_With_DNN/SimCLRv1_DNN_(90_10).ipynb`](../SSL_With_DNN/SimCLRv1_DNN_(90_10).ipynb)
