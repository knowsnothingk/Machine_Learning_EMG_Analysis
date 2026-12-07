# Study Notes: `BYOL_CustomCNN_(90_10).ipynb`

| Property | Value |
| :--- | :--- |
| **Notebook** | [`BYOL_CustomCNN_(90_10).ipynb`](./BYOL_CustomCNN_(90_10).ipynb) |
| **Folder** | `Project_Code/SSL_Task4/SSL_With_CustomCNN/` |
| **Dataset / Task** | NinaPro DB7 (22 subjects), Exercise B gestures `G13`–`G29` (17 classes), 48 channels (12 sEMG + 36 ACC), 200 ms sliding windows (`400` samples @ `2000` Hz, 50% overlap; `87,614` total windows) |
| **Backbone & SSL Method** | `CustomCNNEncoder` (aliased as `ResNet1D`, `513,392` trainable params, `128`-d features, `0.1487` GFLOPs/window) + **BYOL** (Bootstrap Your Own Latent; EMA target network, no negative pairs, `250` pre-training epochs) |
| **Evaluation Split / Protocol** | Stratified random window-level `90:10` train/test split (`80%` train = `70,091`, `10%` val = `8,761`, `10%` test = `8,762`); evaluated via frozen linear probe, 4 shallow heads (MLP, LinearSVC, Decision Tree, Random Forest), cosine k-NN (`k = 1, 5, 20`), 1%–50% label-efficiency curves (linear & fine-tune), PCA/t-SNE/UMAP + Silhouette score, and full fine-tuning |
| **Total Cells** | `81` (`Cell 0` to `Cell 80`: `37` Markdown cells, `44` Code cells executed sequentially `exec=1` to `exec=44`) |
| **Execution Environment** | Kaggle Notebook (`nvidiaTeslaT4` GPU, CUDA enabled, Python `3.12.12`, Papermill run duration `16,625.85 s` ≈ 4 h 37 m on `2026-04-09`) |

---

## 1. Purpose of the Notebook

This notebook pre-trains a compact 1D convolutional neural network with channel attention (**`CustomCNNEncoder`**) using **BYOL (Bootstrap Your Own Latent)**—a non-contrastive self-supervised learning (SSL) algorithm—on unlabeled multimodal forearm recordings from **NinaPro DB7 (Exercise B, gestures `G13`–`G29`)**, and then comprehensively evaluates the learned representations on downstream 17-class gesture recognition at the `90:10` split.

### Why It Exists & How It Fits into `CSE475_ML`
- In earlier supervised benchmarks ([`Project_Code/Task_2/`](../../Task_2/README.md)), models are trained directly from scratch on labeled windows, which requires large amounts of labeled gesture data.
- Within [`Project_Code/SSL_Task4/`](../report.md), the capstone investigates **four SSL paradigms** (`SimCLRv1`, `SimCLRv2`, `BYOL`, and `TNC`) across multiple encoder backbones (`ResNet1D`, `DNN`, `CustomCNN`, and `PatchTST`).
- Inside [`Project_Code/SSL_Task4/SSL_With_CustomCNN/`](./), all four notebooks share the same unified 81-cell pipeline template and isolate one SSL algorithm per run via boolean toggle flags in Cell 3 to fit within Kaggle GPU session limits:
  - **`BYOL_CustomCNN_(90_10).ipynb`** *(this notebook)* runs **BYOL** (`RUN_BYOL = True`).
  - [`SimCLRv1_CustomCNN_(90_10).ipynb`](./SimCLRv1_CustomCNN_(90_10).ipynb), [`SimCLRv2_CustomCNN_(90_10).ipynb`](./SimCLRv2_CustomCNN_(90_10).ipynb), and [`TNC_CustomCNN_(90_10).ipynb`](./TNC_CustomCNN_(90_10).ipynb) run the other three SSL methods on the exact same `CustomCNNEncoder` and `90:10` data split.
- Later, [`Project_Code/Task_5/`](../../Task_5/report.md) builds directly on this `BYOL + CustomCNNEncoder` setup to study pre-training epoch ablations (`150`, `200`, `250`) and all 9 split ratios (`90:10` down to `10:90`).

### Main Outcome / Takeaway
- **BYOL** pre-trains stably for `250` epochs in **`11,466.5 s` (`191.1 min`)**, lowering its symmetric cosine-prediction validation loss to **`0.0083`**.
- On **frozen** embeddings, a **Random Forest** shallow head achieves **`0.8659`** accuracy (and `k=1` cosine k-NN reaches **`0.8325`**), whereas a **Linear Probe** reaches **`0.6645`** accuracy (`0.9649` OvR ROC-AUC) and a 2D Silhouette score of **`-0.0393`** indicates that raw frozen embeddings are not linearly separated by gesture across all 22 subjects.
- When **fine-tuned** end-to-end (`100` epochs, differential learning rates), the BYOL-initialized `CustomCNNEncoder` achieves **`0.9892`** test accuracy, **`0.9892`** weighted F1, and **`0.9999`** weighted OvR ROC-AUC—the highest fine-tune score among all SSL methods and backbones in [`Project_Code/SSL_Task4/report.md`](../report.md).

---

## 2. Required Resources & Prerequisites (To Understand Every Cell & Output)

### Python Libraries & Frameworks
- **PyTorch (`torch`, `torch.nn`, `torch.nn.functional`, `Dataset`, `DataLoader`, `Adam`, `CosineAnnealingLR`, `LambdaLR`)**: Defines the 1D CNN + Squeeze-and-Excitation attention backbone (`CustomCNNEncoder`), BYOL online/target networks and EMA updates, memory-mapped PyTorch datasets, gradient-accumulated SSL pre-training, and differential-LR fine-tuning.
- **NumPy (`numpy`) & `numpy.lib.format.open_memmap`**: Streams `48 × 400` floating-point windows directly to/from disk (`.npy` memory maps) so multi-gigabyte arrays never need to fit simultaneously in host RAM.
- **SciPy (`scipy.io.loadmat`, `scipy.signal.resample_poly`)**: Reads NinaPro MATLAB `.mat` files and polyphase-resamples accelerometer channels from `148 Hz` up to `2000 Hz`.
- **scikit-learn (`StratifiedShuffleSplit`, `StandardScaler`, `LogisticRegression`, `LinearSVC`, `DecisionTreeClassifier`, `RandomForestClassifier`, `MLPClassifier`, `KNeighborsClassifier`, `PCA`, `TSNE`, `silhouette_score`, `classification_report`, `roc_auc_score`, `roc_curve`, `confusion_matrix`)**: Handles stratified dataset splitting, frozen-feature probing, 2D dimensionality reduction, clustering quality metrics, and multi-class evaluation.
- **UMAP (`umap-learn`)**: Optional non-linear manifold projection (`HAS_UMAP = True` in this Kaggle run) used alongside PCA and t-SNE.
- **Pandas (`pandas`), Matplotlib (`matplotlib` with `'Agg'` backend), Seaborn (`seaborn`), `tqdm.auto`, `json`, `copy.deepcopy`, `math.gcd`**: Handle result aggregation, headless PNG generation, progress bars, recipe serialization, and model copying.

### Dataset & Domain Concepts
- **NinaPro DB7 (Exercise B: `G13`–`G29`)**: A multimodal prosthetic hand/wrist gesture dataset recorded across `22` subjects (`Subject_1` through `Subject_22`). Exercise B covers `17` functional wrist/hand movements (`restimulus` labels `13` to `29`, zero-indexed to `0`–`16`).
- **48 Multimodal Channels (`12` sEMG + `36` ACC)**:
  - **12 sEMG channels** (`2000 Hz`): Surface electromyography electrodes measuring electrical muscle activation on the forearm.
  - **36 ACC channels** (`148 Hz` native): Tri-axial (`x, y, z`) accelerometers integrated into the 12 EMG sensors, resampled to `2000 Hz` via polyphase filtering so every channel shares a unified time axis.
- **Sliding Windows (`200 ms` / `400` samples, `100 ms` / `200`-sample hop)**:
  - Consecutive windows overlap by **50%** (`200` samples). Window labels are assigned by majority vote across the `400` samples in the window.
  - Across all 22 subjects, this yields **`87,614` windows** of shape `(87614, 48, 400)` (`N × C × T`).
- **Channel-Wise Online Z-Score Normalization**:
  - Training mean and standard deviation are computed per channel (`48` values) across the `70,091` training windows in chunks of `2,000` (preventing validation/test statistics from leaking into normalization) and then applied to write normalized memmaps (`X_tr_n.npy`, `X_vl_n.npy`, `X_te_n.npy`).
- **Data Augmentations (`Aug.weak` vs. `Aug.strong`)**:
  - **Weak view**: Gaussian jitter ($\sigma = 0.03$) + per-channel random amplitude scaling ($\pm 8\%$).
  - **Strong view**: Gaussian jitter ($\sigma = 0.05$) + amplitude scaling ($\pm 15\%$) + random time shift ($\pm 10\%$ of window) + random contiguous time mask (`10%` zeroed) + independent channel dropout (`p = 0.10`) + random FFT frequency mask (`5%` of frequency bins zeroed).
- **BYOL (Bootstrap Your Own Latent) Pretext Objective**:
  - Unlike contrastive methods (`SimCLR`) that require negative pairs to prevent representational collapse, BYOL trains an **online network** (`online_enc → online_proj → predictor`) to predict the output of a slower **target network** (`target_enc → target_proj`) on a differently augmented view of the same signal window.
  - A **stop-gradient** (`z.detach()`) blocks backpropagation through the target branch, and the target weights $\xi$ are updated after each optimizer step as an **exponential moving average (EMA)** of online weights $\theta$: $\xi \leftarrow \tau \xi + (1 - \tau)\theta$, where $\tau$ follows a cosine ramp from `0.996` to `1.0`.
  - The asymmetric predictor + slow EMA target + BatchNorm inside the MLPs prevents trivial constant collapse.
- **Shared Template Classes (`SimCLR`, `SimCLRv2`, `TNC`, `TNCTemporalDS`)**:
  - Defined in Cells 18–26 because all notebooks in `SSL_With_CustomCNN/` share one unified codebase, though skipped at runtime when `RUN_BYOL = True` and the other flags are `False`.
- **Downstream Evaluation Suite**:
  - **Linear Probe**: Logistic regression with $L_2$ regularization (`C` tuned on validation) on standardized **frozen** `128`-d features. Tests linear separability.
  - **Shallow Heads**: Non-linear / tree / margin classifiers (`MLPClassifier`, `LinearSVC`, `DecisionTreeClassifier`, `RandomForestClassifier`) on standardized **frozen** features.
  - **Cosine k-NN (`k = 1, 5, 20`)**: Non-parametric nearest-neighbor voting on $L_2$-normalized **frozen** embeddings. Tests local neighborhood purity.
  - **Label-Efficiency Curves (`1%, 5%, 10%, 25%, 50%`)**: Evaluates both frozen linear probing (`saga`) and unfrozen fine-tuning under scarce labeled data (`700` to `35,045` training windows).
  - **Full Fine-Tuning**: Unfreezes `online_enc` (`lr = 1e-4`) alongside a new `nn.Linear(128, 17)` head (`lr = 1e-3`) for up to `100` epochs with cosine decay and early stopping (`patience = 15` after `20` warmup epochs).

### Evaluation Metrics & Output Reading Concepts
- **BYOL SSL Loss & Proxy Accuracy (`train_loss`, `train_acc`, `val_loss`, `val_acc`)**:
  - Loss is the symmetrized normalized squared error $2 - 2\cos(p, \text{sg}(z)) \in [0, 4]$ (lower means closer online prediction to target projection).
  - *Crucial reading tip*: In this notebook, BYOL's `train_acc` / `val_acc` is **not classification accuracy**—it is the rescaled average cosine similarity $(\cos + 1)/2 \in [0, 1]$ between online predictions and target projections. Values near `0.997` simply mean the online predictor closely matches the EMA target.
- **Accuracy, Weighted Precision / Recall / F1**:
  - Multi-class metrics weighted by per-gesture support (`8,762` test windows across 17 classes, ~`415`–`647` windows each). In single-label classification, weighted recall equals overall accuracy.
- **Weighted One-vs-Rest (OvR) ROC-AUC**:
  - Computes each gesture's binary ROC-AUC against the remaining 16 gestures from softmax probabilities and averages by support. (`LinearSVC` lacks `predict_proba`, so its AUC is `NaN`.)
- **Silhouette Score (`[-1, +1]`) & 2D Projections (PCA / t-SNE / UMAP)**:
  - Silhouette measures how close points of the same gesture are compared to the nearest other gesture cluster in `128`-d space. Negative values near `0` (here `-0.0393`) indicate strong overlap or multi-modal sub-clustering (e.g., subject-specific clusters) with respect to gesture labels.
- **GFLOPs (`0.1487`)**:
  - Approximate giga-floating-point operations for one forward pass of `(1, 48, 400)` through `CustomCNNEncoder` (counting `Conv1d`, `Linear`, and `BatchNorm1d` multiply-add ops).

### Helpful External Reference Links
- [BYOL Paper — *Bootstrap Your Own Latent: A New Approach to Self-Supervised Learning* (Grill et al., NeurIPS 2020)](https://arxiv.org/abs/2006.07733)
- [SimCLR v1 Paper — *A Simple Framework for Contrastive Learning of Visual Representations* (Chen et al., ICML 2020)](https://arxiv.org/abs/2002.05709)
- [SimCLR v2 Paper — *Big Self-Supervised Models are Strong Semi-Supervised Learners* (Chen et al., NeurIPS 2020)](https://arxiv.org/abs/2006.10029)
- [TNC Paper — *Unsupervised Representation Learning for Time Series with Temporal Neighborhood Coding* (Tonekaboni et al., ICLR 2021)](https://arxiv.org/abs/2106.00750)
- [PyTorch `torch.nn` & `CosineAnnealingLR` Documentation](https://pytorch.org/docs/stable/nn.html)
- [scikit-learn Model Evaluation & Metrics Documentation](https://scikit-learn.org/stable/modules/model_evaluation.html)
- [SciPy `scipy.signal.resample_poly` Documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.resample_poly.html)
- [UMAP (`umap-learn`) Documentation](https://umap-learn.readthedocs.io/en/latest/)
- [NinaPro Database Official Portal (DB7)](https://ninapro.hevs.ch/)

---

## 3. Complete Cell-by-Cell Explanation & Output Reading Guide

### Cell 0 (Markdown) — Section Header: Imports
- **What this cell does**: Displays the top-level heading `## Imports`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 1, where all Python packages and plotting settings are loaded.

---

### Cell 1 (Code) — Library Imports, Backend Setup & Optional UMAP (`exec=1`)
- **What this cell does**:
  - Imports core utilities (`os`, `gc`, `time`, `json`, `random`, `warnings`, `Path`, `deepcopy`, `gcd`), data/signal libraries (`numpy`, `pandas`, `scipy.io`, `scipy.signal.resample_poly`), and sets `matplotlib.use('Agg')` before importing `pyplot` and `seaborn` so plots render off-screen cleanly to PNG files.
  - Imports PyTorch (`torch`, `nn`, `F`, `Dataset`, `DataLoader`, `Adam`, `CosineAnnealingLR`) and scikit-learn classifiers, splitters, dimensionality reducers (`PCA`, `TSNE`), and metrics.
  - Attempts `from umap import UMAP` and sets `HAS_UMAP = True` on success.
  - Suppresses Python warnings (`warnings.filterwarnings('ignore')`), configures environment variables (`TF_CPP_MIN_LOG_LEVEL='3'`, `CUDA_MODULE_LOADING='LAZY'`), applies `'seaborn-v0_8-darkgrid'` style + `'husl'` palette, and prints `"Imports OK"`.
- **Observed Output**:
  ```text
  2026-04-09 16:06:58.128083: E external/local_xla/xla/stream_executor/cuda/cuda_fft.cc:467] Unable to register cuFFT factory: ...
  WARNING: All log messages before absl::InitializeLog() is called are written to STDERR
  E0000 ... cuda_dnn.cc:8579] Unable to register cuDNN factory: ...
  E0000 ... cuda_blas.cc:1407] Unable to register cuBLAS factory: ...
  W0000 ... computation_placer.cc:177] computation placer already registered. ... (4 lines)
  UMAP available.
  Imports OK
  ```
- **How to read & relate this output**: The XLA/cuFFT/cuDNN/cuBLAS lines are harmless Kaggle container startup logs emitted on stderr when CUDA/XLA plugins initialize. The key confirmations are `UMAP available.` (`HAS_UMAP = True`, meaning Cell 74 will produce UMAP plots later) and `Imports OK`.

---

### Cell 2 (Markdown) — Section Header: Model Selection
- **What this cell does**: Displays `## Model Selection`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 3, which selects which SSL method(s) to run.

---

### Cell 3 (Code) — SSL Method Toggle Flags (`exec=2`)
- **What this cell does**:
  - Defines four boolean toggles: `RUN_SIMCLR = False`, `RUN_SIMCLRV2 = False`, `RUN_BYOL = True`, `RUN_TNC = False`.
  - Collects active names into `selected`, raises a `ValueError` if empty, and prints `Selected models`.
- **Observed Output**:
  ```text
  Selected models: ['BYOL']
  ```
- **How to read & relate this output**: Confirms that only the BYOL pipeline (Cell 68) will execute SSL pre-training, while Cells 64, 66, and 70 (`SimCLR`, `SimCLRv2`, `TNC`) will be skipped cleanly.

---

### Cell 4 (Markdown) — Section Header: Configuration
- **What this cell does**: Displays `## Configuration`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 5, where dataset paths, windowing constants, architecture dimensions, and optimizer schedules are set.

---

### Cell 5 (Code) — Path Discovery, `Config` Class, Seeds & Directory Setup (`exec=3`)
- **What this cell does**:
  - Defines `_find_kaggle_input()` to recursively search `/kaggle/input` (up to depth `5`) for a directory containing `subject_*` subfolders, defaulting to `/kaggle/input/ninapro-db7/Dataset`.
  - Defines `Config` with:
    - Working directories under `/kaggle/working`: `ckpts_ssl`, `cache_exB`, `splits`, `plots_ssl`, `results_ssl`.
    - Dataset settings: `SUBJECTS = 1..22`, `EMG_FS = 2000`, `ACC_FS = 148`, `TARGET_FS = 2000`, `LBL_KEY = 'restimulus'`, `GESTURE_MIN = 13`, `GESTURE_MAX = 29` (`N_CLASSES = 17`), `EMG_CH = 12`.
    - Windowing: `WIN_MS = 200`, `STEP_MS = 100` → `WIN_SAMPLES = 400`, `STEP_SAMPLES = 200`.
    - Architecture/SSL dims: `BASE_FILTERS = 64`, `FEAT_DIM = 128`, `PROJ_DIM = 128`, `PRED_DIM = 256`, `TEMPERATURE = 0.07`.
    - SSL training: `SSL_EPOCHS = 250`, `SSL_BATCH = 256`, `SSL_ACCUM = 4` (effective batch `1024`), `SSL_LR = 3e-4`, `SSL_WARMUP = 10`, `SSL_WD = 1e-4`.
    - Fine-tuning: `FT_EPOCHS = 100`, `FT_BATCH = 256`, `FT_LR = 1e-3`, `FT_WD = 1e-4`, `FT_PATIENCE = 15`.
    - Split fractions: `TEST_FRAC = 0.10`, `VAL_FRAC = round(0.10 / (1.0 - 0.10), 4)` (`0.1111` of the remaining 90% = 10% of total).
    - `SEED = 42`, `NUM_WORKERS = 2`, `DEVICE = cuda` if available else `cpu`.
  - Seeds Python `random`, `np.random`, `torch`, and `torch.cuda`, creates all output folders, and prints a summary.
- **Observed Output**:
  ```text
  Device      : cuda
  Window      : 400 samples  (200 ms @ 2000 Hz)
  Classes     : 17  (G13-G29)
  SSL epochs  : 250
  ```
- **How to read & relate this output**: Confirms GPU execution (`cuda`), 400-sample (`200 ms`) windows at `2000 Hz`, `17` target gesture classes (`G13`–`G29`), and a `250`-epoch SSL budget.

---

### Cell 6 (Markdown) — Section Header: Data Loading & Windowing
- **What this cell does**: Displays `## Data Loading & Windowing`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 7 (`EMGPreprocessor` and `DataManager`).

---

### Cell 7 (Code) — `EMGPreprocessor` and `DataManager` Classes (`exec=4`)
- **What this cell does**:
  - **`EMGPreprocessor`**:
    - Case-insensitively locates `emg`, `acc` (or `glove`), and `restimulus` (or `stimulus`/`label`/`labels`) inside each `.mat` file via `scipy.io.loadmat`.
    - If `len(acc) != len(emg)`, computes `up = round(len(emg) / len(acc) * 148)` and `dn = 148`, simplifies by `gcd(up, dn)`, and resamples `acc` with `resample_poly(..., axis=0)` before truncating or zero-padding to match `len(emg)`.
    - Filters time samples by `mask = (labels >= 13) & (labels <= 29)` to retain only Exercise B gestures (`G13`–`G29`).
  - **`DataManager`**:
    - `load_all()`: Iterates over subjects `1..22`, loads and concatenates each subject's `.mat` files, and caches compressed `.npz` files (`subj_XX_exB.npz`) in `CACHE_DIR`.
    - `build_windows_to_disk(subjects, n_acc_ch)`: Performs a memory-safe two-pass memmap write to `SPLIT_DIR`:
      - Pass 1 counts total windows `max(0, (len(emg) - 400) // 200 + 1)` across subjects and allocates `X_raw.npy` `(N, n_ch, 400)` float32, `y_raw.npy` `(N,)` int64, and `X_meta.npy` `(N, 2)` int64 (`[subject_id, sample_offset]`).
      - Pass 2 concatenates `[emg, acc]`, slices `(400, n_ch)` windows every `200` samples, transposes to `(n_ch, 400)`, and assigns each window's label via majority vote (`np.bincount(lbls - 13, minlength=17).argmax()`).
- **Observed Output**:
  ```text
  Data classes defined.
  ```
- **How to read & relate this output**: Confirms class definitions succeeded without running any I/O yet; execution happens later in Cells 54 and 56.

---

### Cell 8 (Markdown) — Augmentation Recipe Summary Table
- **What this cell does**: Presents a Markdown reference table summarizing the 6 signal augmentations across `Weak view` (Gaussian jitter $\sigma = 0.03$, amplitude scale $\pm 8\%$ per channel) and `Strong view` (jitter $\sigma = 0.05$, scale $\pm 15\%$, time shift $\pm 10\%$, time mask `10%`, channel drop `p = 0.10`, frequency mask `5%` FFT bins), noting that the asymmetric recipe follows MoCo-v3 / SimCLR-v2 conventions and is saved to `results_ssl/aug_recipe.json`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Directly documents the `Aug` implementation in Cell 9. For BYOL, this asymmetric `weak` + `strong` pairing is active during pre-training (Cell 68).

---

### Cell 9 (Code) — `Aug` Augmentation Pipeline & JSON Export (`exec=5`)
- **What this cell does**:
  - Defines `class Aug` with `RECIPE` (`"weak"` and `"strong"`) and six static PyTorch tensor transforms expecting shape `(..., C, T)`:
    - `jitter`: adds `s * torch.randn_like(x)`.
    - `scale`: multiplies each channel independently by `1.0 + s * N(0, 1)` of shape `(n_ch, 1)`.
    - `time_shift`: shifts signal left or right by random integer `k` in `[-frac*T, +frac*T]` with zero padding.
    - `time_mask`: zeros a random contiguous slice of width `int(frac * T)` (`40` samples) across all channels.
    - `freq_mask`: computes `torch.fft.rfft(x, dim=-1)`, zeros a contiguous slice of `max(1, int(frac * F))` frequency bins (`10` of `201` bins), and reconstructs via `irfft(..., n=T)`.
    - `chan_drop`: zeros each channel independently with probability `p = 0.10`.
  - Writes `Aug.RECIPE` to `/kaggle/working/results_ssl/aug_recipe.json` and prints the active view pipeline names.
- **Observed Output**:
  ```text
  Augmentation recipe saved -> /kaggle/working/results_ssl/aug_recipe.json

  WEAK  view : ['jitter', 'scale']
  STRONG view: ['jitter', 'scale', 'time_shift', 'time_mask', 'chan_drop', 'freq_mask']
  Augmentations defined.
  ```
- **How to read & relate this output**: Confirms the recipe file was serialized (checked later in Cell 79 Section 14) and verifies the two-view transform composition used by `PairedViewMemmapDS`.

---

### Cell 10 (Markdown) — Memory-Efficient Datasets Note
- **What this cell does**: Displays `## Memory-Efficient Datasets` and explains that `numpy.memmap` paging avoids loading the full ~6.7 GB window array into RAM all at once.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Explains the design motive for Cell 11.

---

### Cell 11 (Code) — `MemmapDS`, `LabeledMemmapDS`, `PairedViewMemmapDS` (`exec=6`)
- **What this cell does**:
  - `MemmapDS`: Opens `x_path` and `y_path` in read-only memory-map mode (`mmap_mode='r'`) and converts only requested index rows to `float32` PyTorch tensors in `_get_xy(i)`. Provides `_worker_init()` and `_worker_init_fn(worker_id)` so multi-worker `DataLoader` processes safely reopen their own memmap handles.
  - `LabeledMemmapDS`: Returns `(x, y_tensor)` (`torch.long`) for supervised fine-tuning and feature extraction.
  - `PairedViewMemmapDS`: Discards `y` and returns `(aug1(x), aug2(x))` defaulting to `(Aug.weak(x), Aug.strong(x))` for SSL pre-training.
- **Observed Output**:
  ```text
  Memory-efficient dataset classes defined.
  ```
- **How to read & relate this output**: Prepares memory-safe data feeding for BYOL pre-training (Cell 68) and downstream evaluation (Cell 74).

---

### Cell 12 (Markdown) — Section Header: Backbone: Custom 1D CNN
- **What this cell does**: Displays `## Backbone: Custom 1D CNN`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces the three architecture cells (Cells 13–15).

---

### Cell 13 (Code) — `_ConvBlock` Residual-Free Double-Conv Building Block (`exec=7`)
- **What this cell does**:
  - Defines `_ConvBlock(in_ch, out_ch, kernel=3, pool=True)`:
    - Two sequential `Conv1d` layers (`padding=kernel // 2`, `bias=False`) each followed by `BatchNorm1d(out_ch)` and `ReLU(inplace=True)`.
    - Optionally appends `nn.MaxPool1d(2)` to halve the temporal dimension.
- **Observed Output**: None (no print statement; `exec=7`).
- **How to read & relate this output**: Silent execution defines the convolutional stage module used by `CustomCNNEncoder` in Cell 15.

---

### Cell 14 (Code) — `_AttentionBlock` Channel Attention (Squeeze-and-Excitation) (`exec=8`)
- **What this cell does**:
  - Defines `_AttentionBlock(in_ch)`:
    - Applies `AdaptiveAvgPool1d(1)` across time → `1×1` `Conv1d(in_ch, in_ch // 4, 1)` → `ReLU` → `1×1` `Conv1d(in_ch // 4, in_ch, 1)` → `Sigmoid()`.
    - Scales input feature maps channel-wise via `x * self.attention(x)`.
- **Observed Output**: None (no print statement; `exec=8`).
- **How to read & relate this output**: Silent execution defines the Squeeze-and-Excitation channel attention module inserted after the first two `_ConvBlock` stages in Cell 15.

---

### Cell 15 (Code) — `CustomCNNEncoder` (aliased `ResNet1D`) and `mlp` Helper (`exec=9`)
- **What this cell does**:
  - Defines `CustomCNNEncoder(n_channels, feat_dim=128, dropout=0.3)`:
    - Stage 1: `_ConvBlock(48, 64, kernel=7, pool=True)` → `(B, 64, 200)` + `_AttentionBlock(64)`.
    - Stage 2: `_ConvBlock(64, 128, kernel=5, pool=True)` → `(B, 128, 100)` + `_AttentionBlock(128)`.
    - Stage 3: `_ConvBlock(128, 256, kernel=3, pool=False)` → `(B, 256, 100)`.
    - Pooling & Head: `AdaptiveAvgPool1d(1)` → `Flatten()` → `Linear(256, 128)` → `BatchNorm1d(128)` outputting `[B, 128]`.
    - *(Note: `dropout=0.3` is accepted in `__init__` for API compatibility but is not used in any layer.)*
  - Aliases `ResNet1D = CustomCNNEncoder` so downstream SSL model definitions work identically across backbone notebooks.
  - Defines helper `mlp(in_d, hid_d, out_d)` (`Linear → BatchNorm1d → ReLU → Linear`).
- **Observed Output**:
  ```text
  Backbone (Custom CNN) defined.
  ```
- **How to read & relate this output**: Confirms the `513,392`-parameter `CustomCNNEncoder` backbone is ready to be instantiated inside the SSL wrappers in Cells 18–26.

---

### Cell 16 (Markdown) — Section Header: SSL Model Definitions
- **What this cell does**: Displays `## SSL Model Definitions`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Groups all four SSL algorithm definitions (Cells 17–26) in the shared template.

---

### Cell 17 (Markdown) — Subheader: SimCLR
- **What this cell does**: Displays `### SimCLR`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 18.

---

### Cell 18 (Code) — `SimCLR` Model Definition (Unused in This Run) (`exec=10`)
- **What this cell does**:
  - Defines `class SimCLR(nn.Module)` in the shared template (`encoder = ResNet1D(n_ch, feat_dim)`, 2-layer `projector`, temperature `T=0.07`, `_nt_xent` contrastive loss returning `(loss, top1_acc)`, and `encode(x)` returning `self.encoder(x)`).
- **Observed Output**:
  ```text
  SimCLR v1 defined.
  ```
- **How to read & relate this output**: Defines the class in memory, though it is not instantiated during execution because `RUN_SIMCLR = False` (Cell 3, Cell 64).

---

### Cell 19 (Markdown) — Subheader: SimCLRv2
- **What this cell does**: Displays `### SimCLRv2`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 20.

---

### Cell 20 (Code) — `SimCLRv2` and `distill_fine_tune` Definitions (Unused in This Run) (`exec=11`)
- **What this cell does**:
  - Defines `class SimCLRv2(nn.Module)` (3-layer `ModuleList` projector, `ft_proj_selector=1`, `_nt_xent` loss, and KL-divergence `distill_loss`) plus `distill_fine_tune(...)` (two-phase teacher-head warmup + student distillation).
- **Observed Output**:
  ```text
  SimCLRv2 defined.
  ```
- **How to read & relate this output**: Defines `SimCLRv2` in the shared template; skipped at runtime since `RUN_SIMCLRV2 = False`.

---

### Cell 21 (Markdown) — Subheader: BYOL
- **What this cell does**: Displays `### BYOL`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 22, the core SSL architecture used in this notebook.

---

### Cell 22 (Code) — `BYOL`, Projector/Predictor MLPs & EMA Target Schedule (`exec=12`)
- **What this cell does**:
  - Defines `_byol_proj_mlp(in_d, hid_d, out_d)`: `Linear → BatchNorm1d → ReLU → Linear → BatchNorm1d` (includes trailing BatchNorm on projector outputs).
  - Defines `_byol_pred_mlp(in_d, hid_d, out_d)`: `Linear → BatchNorm1d → ReLU → Linear` (no trailing BN).
  - Defines `class BYOL(nn.Module)`:
    - **Online branch** (updated by Adam): `online_enc = ResNet1D(n_ch, feat_dim)` → `online_proj(128, 256, 128)` → `predictor(128, pred_dim, 128)` (where Cell 68 passes `pred_dim = 256`).
    - **Target branch** (frozen to gradients via `requires_grad_(False)`): `target_enc` and `target_proj`, initialized as exact `deepcopy` of the online encoder/projector (no predictor).
    - **Cosine EMA schedule** (`set_total_steps`, `_cosine_tau`, `_ema_update`): After every optimizer step, increments `_step`, computes $\tau = 1 - (1 - 0.996)\frac{\cos(\pi k / K) + 1}{2}$, and blends target weights toward online weights: `t = tau * t + (1 - tau) * o`.
    - **Symmetrized loss (`_loss`, `forward`)**: Computes online predictions `p1, p2` and gradient-detached target projections `z1, z2` for both views `(x1, x2)`. Computes $\text{loss} = \frac{1}{2}[\mathcal{L}(p_1, z_2) + \mathcal{L}(p_2, z_1)]$ where $\mathcal{L}(p, z) = 2 - 2\cos(\hat{p}, \hat{z})$. Returns `(loss, acc)` where `acc = (cos.item() + 1.0) / 2.0` maps mean cosine similarity from `[-1, 1]` to `[0, 1]`.
    - **`encode(x)`**: Returns `self.online_enc(x)` (discarding projector and predictor for downstream evaluation).
- **Observed Output**:
  ```text
  BYOL defined.
  ```
- **How to read & relate this output**: Confirms the active `BYOL` module is compiled and ready for pre-training in Cell 68.

---

### Cell 23 (Markdown) — Subheader: TNCTemporalDS
- **What this cell does**: Displays `### TNCTemporalDS`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 24.

---

### Cell 24 (Code) — `TNCTemporalDS` Dataset Class (Unused in This Run) (`exec=13`)
- **What this cell does**:
  - Defines `class TNCTemporalDS(Dataset)` for Temporal Neighborhood Coding: maps each window's `[subject_id, sample_offset]` metadata so `__getitem__` draws one temporal neighbor within `±delta_steps * STEP_SAMPLES` (`±5` windows = `±500 ms`) as positive and `mc_sample=5` distant windows outside that radius as negatives.
- **Observed Output**:
  ```text
  TNCTemporalDS defined.
  ```
- **How to read & relate this output**: Included as part of the shared template; unused in this run because `RUN_TNC = False`.

---

### Cell 25 (Markdown) — Subheader: TNC — Temporal Neighbourhood Coding
- **What this cell does**: Displays `### TNC — Temporal Neighbourhood Coding`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 26.

---

### Cell 26 (Code) — `TNC` Model Class (Unused in This Run) (`exec=14`)
- **What this cell does**:
  - Defines `class TNC(nn.Module)` with a 2-layer binary discriminator (`2d → 4d → 1` with `Dropout(0.5)`) distinguishing neighbor pairs from non-neighbor pairs via binary cross-entropy (optionally debiased via `tau_plus`).
- **Observed Output**:
  ```text
  TNC defined.
  ```
- **How to read & relate this output**: Included in the shared template; unused in this run because `RUN_TNC = False`.

---

### Cell 27 (Markdown) — Section Header: SSL Trainer
- **What this cell does**: Displays `## SSL Trainer`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 28.

---

### Cell 28 (Code) — `SSLTrainer` Optimization, Gradient Accumulation, EMA Hook & Checkpointing (`exec=15`)
- **What this cell does**:
  - Defines `class SSLTrainer`:
    - `_step(loader, opt=None, accum_steps=1)`: Unpacks each batch via `self.model(*inputs)`, divides loss by `accum_steps` before `.backward()`, and whenever `(i + 1) % accum_steps == 0` or at the final batch, steps `opt`, zeros grads, and calls `self.model._ema_update()` (which updates BYOL's target network!). Accumulates sample-weighted epoch `loss` and `acc`.
    - `fit(tr_dl, val_dl=None)`:
      - Optimizes only `requires_grad` parameters (so BYOL's frozen `target_enc`/`target_proj` are excluded from Adam) using `Adam(lr=3e-4, weight_decay=1e-4)`.
      - Uses `LambdaLR` for linear warmup across epochs `1..10` (`(ep + 1)/10` on PyTorch's 0-indexed counter, ramping `3e-5 → 3e-4`) and `CosineAnnealingLR(T_max=240, eta_min=1e-6)` for epochs `11..250`.
      - Trains all `250` epochs without early stopping, checkpointing `self.model.state_dict()` to `ckpts_ssl/byol.pt` whenever `val_loss` improves.
      - After epoch 250, reloads the best `val_loss` checkpoint and also saves the frozen encoder state dict (`self.model.online_enc.state_dict()`) to `ckpts_ssl/byol_encoder_frozen.pt`.
- **Observed Output**:
  ```text
  SSLTrainer defined.
  ```
- **How to read & relate this output**: Notice how `SSLTrainer` automatically detects `online_enc` and `_ema_update` on `BYOL`, ensuring target updates occur once per effective batch (`1,024` windows) and the best-validation online encoder is preserved for Cell 74.

---

### Cell 29 (Markdown) — Section Header: Downstream Evaluation Functions
- **What this cell does**: Displays `## Downstream Evaluation Functions`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Marks the start of helper definitions for Cells 30–45.

---

### Cell 30 (Markdown) — Subheader: Extract Features
- **What this cell does**: Displays `### Extract Features`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 31.

---

### Cell 31 (Code) — `extract_features` Helper (`exec=16`)
- **What this cell does**:
  - Sets `model.eval()`, wraps indices in `LabeledMemmapDS` (`batch_size=512`, `shuffle=False`), calls `model.encode(xb.to(DEVICE))` under `torch.no_grad()`, stacks outputs into `[N, 128]` NumPy array, and optionally $L_2$-normalizes rows (`l2_norm=True` for cosine k-NN).
- **Observed Output**: None (silent function definition; `exec=16`).
- **How to read & relate this output**: Used by linear probe (Cell 35), shallow heads (Cell 37), cosine k-NN (Cell 39), linear label-efficiency (Cell 41), and embedding visualization (Cell 74 & Cell 78).

---

### Cell 32 (Markdown) — Subheader: Estimate Gflops
- **What this cell does**: Displays `### Estimate Gflops`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 33.

---

### Cell 33 (Code) — `estimate_gflops` Forward-Hook Profiler (`exec=17`)
- **What this cell does**:
  - Registers forward hooks on `nn.Conv1d`, `nn.Linear`, and `nn.BatchNorm1d` layers inside `model`, counting `2 * Cin * kH * Lout * Cout`, `2 * in_features * out_features`, and `2 * out.numel()` FLOPs respectively during one dummy `model.encode(zeros(1, n_ch, 400))` pass, then removes hooks and returns `total_ops / 1e9`.
- **Observed Output**: None (silent function definition; `exec=17`).
- **How to read & relate this output**: Provides an analytical GFLOPs counter without requiring external packages like `thop`.

---

### Cell 34 (Markdown) — Subheader: Linear Probe
- **What this cell does**: Displays `### Linear Probe`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 35.

---

### Cell 35 (Code) — `linear_probe` Frozen-Feature Evaluation (`exec=18`)
- **What this cell does**:
  - Extracts `128`-d frozen embeddings for `train`, `val`, and `test`.
  - Fits `StandardScaler` on `Ztr` only and transforms `Ztr`, `Zvl`, and `Zte`.
  - Sweeps `C ∈ (1e-3, 1e-2, 0.1, 1.0, 10.0)` with multinomial `LogisticRegression(max_iter=2000, solver='lbfgs')` trained on `train` and scored on `val`.
  - Retrains `LogisticRegression` at `best_C` on **combined `train + val`** (`78,852` samples) and evaluates test accuracy, weighted precision/recall/F1, and weighted OvR ROC-AUC.
- **Observed Output**: None (silent function definition; `exec=18`).
- **How to read & relate this output**: Standard linear separability test for frozen BYOL representations.

---

### Cell 36 (Markdown) — Subheader: Shallow Heads
- **What this cell does**: Displays `### Shallow Heads`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 37.

---

### Cell 37 (Code) — `shallow_heads` Multi-Classifier Probe (`exec=19`)
- **What this cell does**:
  - Extracts frozen `train`/`test` features, applies train-fitted `StandardScaler`, and fits four classifiers:
    1. `MLP`: `MLPClassifier(hidden_layer_sizes=(256, 128), max_iter=300, early_stopping=True, n_iter_no_change=10)`
    2. `SVM`: `LinearSVC(max_iter=3000, C=1.0)` (no `predict_proba`, so `roc_auc = NaN`)
    3. `DTree`: `DecisionTreeClassifier(max_depth=20)`
    4. `RF`: `RandomForestClassifier(n_estimators=100, n_jobs=-1)`
  - Returns one metric dictionary per head (`shallow_MLP`, `shallow_SVM`, `shallow_DTree`, `shallow_RF`).
- **Observed Output**: None (silent function definition; `exec=19`).
- **How to read & relate this output**: Separates linear separability (`SVM`) from non-linear/tree-based separability (`MLP`, `DTree`, `RF`) in the frozen BYOL feature space.

---

### Cell 38 (Markdown) — Subheader: KNN
- **What this cell does**: Displays `### KNN`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 39.

---

### Cell 39 (Code) — `knn_accuracy` Cosine Nearest-Neighbor Evaluator (`exec=20`)
- **What this cell does**:
  - Extracts $L_2$-normalized frozen embeddings (`l2_norm=True`) for `train` and `test`, fits `KNeighborsClassifier(n_neighbors=k, metric='cosine')` for `k ∈ (1, 5, 20)`, and records test accuracy and elapsed time (`precision`, `recall`, `f1_w`, `roc_auc` are `NaN`).
- **Observed Output**: None (silent function definition; `exec=20`).
- **How to read & relate this output**: Evaluates whether same-gesture test windows lie near same-gesture training windows in cosine angle space without any learned classification weights.

---

### Cell 40 (Markdown) — Subheader: Label Efficiency (Linear)
- **What this cell does**: Displays `### Label Efficiency (Linear)`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 41.

---

### Cell 41 (Code) — `label_efficiency` Frozen Linear-Probe Subset Evaluator (`exec=21`)
- **What this cell does**:
  - Extracts frozen `train` and `test` features once, then for each `frac ∈ (0.01, 0.05, 0.10, 0.25, 0.50)` takes a stratified subset of `max(34, int(frac * 70091))` training embeddings, scales using subset statistics, fits `LogisticRegression(C=1.0, solver='saga', max_iter=2000 if frac<=0.05 else 1000)` with `ConvergenceWarning` enabled, and evaluates on the full `8,762` test set.
- **Observed Output**: None (silent function definition; `exec=21`).
- **How to read & relate this output**: Measures how well frozen BYOL features perform with linear classification under severe label scarcity (`700` to `35,045` labeled windows).

---

### Cell 42 (Markdown) — Subheader: Label Efficiency (Fine-tuned)
- **What this cell does**: Displays `### Label Efficiency (Fine-tuned)`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 43.

---

### Cell 43 (Code) — `label_efficiency_finetune` Unfrozen Subset Evaluator (`exec=22`)
- **What this cell does**:
  - For each `frac ∈ (0.01, 0.05, 0.10, 0.25, 0.50)`, draws a stratified subset of training indices (`sub_tr`, `sub_y`), clones the pre-trained BYOL model with `deepcopy(model)`, and calls `fine_tune(...)` (Cell 45) using full `val` (`8,761`) for early stopping and full `test` (`8,762`) for evaluation.
- **Observed Output**: None (silent function definition; `exec=22`).
- **How to read & relate this output**: Tests whether end-to-end fine-tuning of BYOL's encoder unlocks high accuracy even with only `1%`–`10%` labeled training windows.

---

### Cell 44 (Markdown) — Subheader: Fine-Tuning
- **What this cell does**: Displays `### Fine-Tuning`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 45.

---

### Cell 45 (Code) — `fine_tune` End-to-End Supervised Adaptation (`exec=23`)
- **What this cell does**:
  - Attaches a randomly initialized `nn.Linear(128, 17)` classification head to `model.encode(xb)` and trains both with `CrossEntropyLoss` using differential learning rates: `ENC_LR = 1e-4` (`FT_LR / 10`) on the pre-trained encoder and `HEAD_LR = 1e-3` on the linear head (`weight_decay = 1e-4`, `CosineAnnealingLR` over `100` epochs down to `1e-6`).
  - Saves the best `val_loss` checkpoint to `ckpts_ssl/<name>_ft_<tag>.pt`, resets patience `pat = 0` at `WARMUP_EP = 20`, and triggers early stopping if `ep > 20` and `pat >= 15`.
  - Restores best checkpoint, evaluates on `test`, and returns `(metrics_dict, trues, preds, probas)`.
- **Observed Output**:
  ```text
  Evaluation functions defined.
  ```
- **How to read & relate this output**: Confirms all 7 downstream evaluation helpers (Cells 31–45) are loaded and ready for Step 4 (Cell 74).

---

### Cell 46 (Markdown) — Section Header: Visualisation Functions
- **What this cell does**: Displays `## Visualisation Functions`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces the 6 plotting helpers in Cells 47–52.

---

### Cell 47 (Code) — `plot_loss_curves` (`exec=24`)
- **What this cell does**: Plots SSL pre-training `train` (solid) and `val` (dashed) loss trajectories across epochs and saves `/kaggle/working/plots_ssl/ssl_loss_curves.png` (`dpi=150`).
- **Observed Output**: None (silent definition; `exec=24`).
- **How to read & relate this output**: Called in Cell 72 and Cell 79 (`main()`).

---

### Cell 48 (Code) — `plot_bar_comparison` (`exec=25`)
- **What this cell does**: Filters results to `linear_probe` and `fine_tune`, draws side-by-side grouped bar charts for `accuracy`, `f1_w`, and `roc_auc`, and saves `/kaggle/working/plots_ssl/ssl_comparison.png`.
- **Observed Output**: None (silent definition; `exec=25`).
- **How to read & relate this output**: Called in Cell 79 (`main()` Section 12).

---

### Cell 49 (Code) — `plot_cm` (`exec=26`)
- **What this cell does**: Plots a two-panel confusion matrix (raw counts on the left, row-normalized proportions on the right) for the 17 gesture classes and saves `/kaggle/working/plots_ssl/cm_<tag>.png`.
- **Observed Output**: None (silent definition; `exec=26`).
- **How to read & relate this output**: Called in Cell 74 after full fine-tuning (`cm_byol_90_10.png`).

---

### Cell 50 (Code) — `plot_roc` (`exec=27`)
- **What this cell does**: Binarizes test labels across the 17 classes, plots all 17 One-vs-Rest ROC curves with per-class AUC in the legend, and saves `/kaggle/working/plots_ssl/roc_<tag>.png`.
- **Observed Output**: None (silent definition; `exec=27`).
- **How to read & relate this output**: Called in Cell 74 after full fine-tuning (`roc_byol_90_10.png`).

---

### Cell 51 (Code) — `plot_label_efficiency` (`exec=28`)
- **What this cell does**: Plots test accuracy vs. `% Labelled Training Data` (`1%` to `50%`) overlaying frozen Linear Probe (solid circle line) and unfrozen Fine-Tune (dashed square line), saving `/kaggle/working/plots_ssl/label_efficiency.png`.
- **Observed Output**: None (silent definition; `exec=28`).
- **How to read & relate this output**: Called in Cell 76 and Cell 79 (`main()` Section 12).

---

### Cell 52 (Code) — `plot_embeddings` (`exec=29`)
- **What this cell does**:
  - Subsamples up to `3,000` test embeddings (`SEED=42`), generates 2D scatter plots colored by gesture (`G13`–`G29`) using `PCA(n_components=2)` (with % variance explained), `TSNE(perplexity=40)`, and `UMAP` (if `HAS_UMAP`), saving `pca_byol.png`, `tsne_byol.png`, and `umap_byol.png`.
  - Computes and returns `silhouette_score(Z, y, random_state=42)` on the subsampled `3,000` points.
- **Observed Output**:
  ```text
  Visualisation functions defined.
  ```
- **How to read & relate this output**: Completes all helper definitions; data execution begins in Cell 54.

---

### Cell 53 (Markdown) — Section Header: Load NinaPro DB7
- **What this cell does**: Displays `## Load NinaPro DB7`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Step 1 (Cell 54).

---

### Cell 54 (Code) — Step 1: Load All 22 Subjects from NinaPro DB7 (`exec=30`)
- **What this cell does**: Instantiates `DataManager()` and runs `dm.load_all()` across subjects `1..22`, resampling 36 ACC channels from `148 Hz` to `2000 Hz`, filtering Exercise B gestures `G13`–`G29`, and caching per-subject `.npz` files.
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
- **How to read & relate this output**: All 22 subjects loaded cleanly with `EMG=12ch` and `ACC=36ch` (`48` total channels), ranging from `601,704` (`S22`) to `1,043,164` (`S11`) active Exercise B samples per subject.

---

### Cell 55 (Markdown) — Memory-Safe Disk Windowing Note
- **What this cell does**: Displays `## Build Sliding Windows → Disk (Memory-Safe)`, noting peak RAM stays around `~1 GB` since only one subject is held in memory at a time.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Step 2 (Cell 56).

---

### Cell 56 (Code) — Step 2: Build Raw Sliding Windows to Memmap (`exec=31`)
- **What this cell does**: Calls `dm.build_windows_to_disk(sids, n_acc_ch)`, inspects `X_raw.npy` and `y_raw.npy` in `mmap_mode='r'`, sets `N_total` and `class_names = ['G13', ..., 'G29']`, and frees temporary references.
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
- **How to read & relate this output**: Confirms exact dataset dimensions `(87614, 48, 400)` matching the `87,614`-window NinaPro DB7 Exercise B benchmark used across `CSE475_ML`.

---

### Cell 57 (Markdown) — Splitting & Online Normalization Note
- **What this cell does**: Displays `## Index-Based Split + Online Normalisation Stats`, explaining that splitting uses index arrays without copying raw data and normalization computes batch stats online (`< 0.5 GB` peak RAM).
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Step 3 (Cell 58).

---

### Cell 58 (Code) — Step 3: Stratified Window Split & Online Train Normalization Stats (`exec=32`)
- **What this cell does**:
  - Uses `StratifiedShuffleSplit` (`SEED=42`) to split `all_idx` (`87,614`) into `te_idx` (`10%`) and `trv_idx` (`90%`), then splits `trv_idx` with `VAL_FRAC = 0.1111` into `tr_idx` and `vl_idx`.
  - Saves index and label arrays (`tr_idx.npy`, `vl_idx.npy`, `te_idx.npy`, `y_tr.npy`, `y_vl.npy`, `y_te.npy`).
  - Scans `X_raw.npy[tr_idx]` in `2,000`-row chunks to compute channel-wise mean (`norm_mean.npy`) and std (`norm_std.npy`, floored at variance `1e-8`).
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
- **How to read & relate this output**: Confirms `70,091` train / `8,761` val / `8,762` test windows (`80% / 10% / 10%`). Note the tiny `0.0001` minimum channel std—raw sEMG signals sit in small millivolt/microvolt ranges compared to ACC channels, making z-score standardization essential before feeding `CustomCNNEncoder` and additive Gaussian noise (`Aug`).

---

### Cell 59 (Markdown) — Section Header: Write Normalised Splits to Disk
- **What this cell does**: Displays `## Write Normalised Splits to Disk`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 60.

---

### Cell 60 (Code) — Materialize Normalized Memmaps (`X_tr_n.npy`, `X_vl_n.npy`, `X_te_n.npy`) (`exec=33`)
- **What this cell does**:
  - Defines `write_normed_split(...)` to stream `2,000`-window chunks through `(chunk_data - mean) / std` into pre-allocated normalized `.npy` memmaps (`X_tr_n.npy`, `X_vl_n.npy`, `X_te_n.npy`).
  - Sets sequential index arrays `tr_seq`, `vl_seq`, `te_seq` and reloads `y_tr`, `y_vl`, `y_te`.
- **Observed Output**:
  ```text
    Written: X_tr_n.npy (70,091 windows)
    Written: X_vl_n.npy (8,761 windows)
    Written: X_te_n.npy (8,762 windows)

    train=70,091  val=8,761  test=8,762
    All normalised splits ready.
  ```
- **How to read & relate this output**: All normalized datasets are now persisted on disk, allowing `DataLoader` workers in subsequent cells to sample normalized batches directly via OS memory mapping.

---

### Cell 61 (Markdown) — Section Header: DataLoader Factory & Global Accumulators
- **What this cell does**: Displays `## DataLoader Factory & Global Accumulators`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 62.

---

### Cell 62 (Code) — `mk_paired` Factory & Result Accumulator Initialization (`exec=34`)
- **What this cell does**:
  - Defines `mk_paired(x_path, y_path, indices, shuffle=True)` returning a `DataLoader` over `PairedViewMemmapDS` (defaulting to `aug1=Aug.weak`, `aug2=Aug.strong`) with `batch_size=256`, `num_workers=2`, `pin_memory=True`, `drop_last=True`.
  - Initializes global tracking containers (`ssl_models`, `ssl_hist`, `ssl_times`, `all_results`, `le_results`, `ft_le_results`, `ft_cache`, `silhouette_scores`) and label paths `_yp_tr`, `_yp_vl`, `_yp_te`.
- **Observed Output**:
  ```text
  DataLoader factory ready.
    SSL train        : 70,091 windows
    SSL val          : 8,761 windows
    Downstream test  : 8,762 windows
  ```
- **How to read & relate this output**: Notice `mk_paired` uses the asymmetric `weak` + `strong` view pairing specifically needed by BYOL in Cell 68.

---

### Cell 63 (Markdown) — Section Header: SimCLR
- **What this cell does**: Displays `## SimCLR`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 64.

---

### Cell 64 (Code) — Conditional SimCLR Pre-training (Skipped) (`exec=35`)
- **What this cell does**: Checks `if RUN_SIMCLR:`, which evaluates to `False` (set in Cell 3), so it enters the `else` branch and skips SimCLR pre-training.
- **Observed Output**:
  ```text
  [SimCLR] Skipped (RUN_SIMCLR = False)
  ```
- **How to read & relate this output**: Confirms SimCLR was intentionally bypassed in this BYOL-focused notebook.

---

### Cell 65 (Markdown) — Section Header: SimCLRv2
- **What this cell does**: Displays `## SimCLRv2`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 66.

---

### Cell 66 (Code) — Conditional SimCLRv2 Pre-training (Skipped) (`exec=36`)
- **What this cell does**: Checks `if RUN_SIMCLRV2:`, which evaluates to `False`, so it skips SimCLRv2 pre-training.
- **Observed Output**:
  ```text
  [SimCLRv2] Skipped (RUN_SIMCLRV2 = False)
  ```
- **How to read & relate this output**: Confirms SimCLRv2 was bypassed in this run.

---

### Cell 67 (Markdown) — Section Header: BYOL
- **What this cell does**: Displays `## BYOL`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 68—the main SSL pre-training execution cell of this notebook.

---

### Cell 68 (Code) — BYOL Pre-training Execution (250 Epochs) (`exec=37`)
- **What this cell does**:
  - Enters `if RUN_BYOL:` (`True`).
  - Instantiates `m = BYOL(n_ch=48, feat_dim=128, proj_dim=128, pred_dim=256)`.
  - Creates `tr_dl` and `vl_dl` via `mk_paired(...)` (`Aug.weak` + `Aug.strong`, `batch_size=256`, `drop_last=True` → `70,091 // 256 = 273` physical batches/epoch).
  - Computes `steps_per_epoch = ceil(273 / 4) = 69` optimizer steps/epoch and `total_steps = 69 × 250 = 17,250`, passing this to `m.set_total_steps(17250)` for the cosine EMA decay schedule $\tau: 0.9960 \to 1.0$.
  - Calls `SSLTrainer(m, 'byol').fit(tr_dl, vl_dl)` for `250` epochs and stores the trained model, history, and wall time in `ssl_models['BYOL']`, `ssl_hist['BYOL']`, and `ssl_times['BYOL']`.
- **Observed Output**:
  ```text
  ======================================================================
    BYOL — SSL Pre-training
  ======================================================================
    Online encoder params : 513,392
    Predictor hidden dim  : 256  (proj_dim=128)
    Augmentation          : weak + strong views — both seen by online and target networks
    Effective batch       : 1024  (256 × 4 accum steps)
    EMA τ schedule        : 0.9960 → 1.0  over 17,250 optimizer steps  (69 steps/epoch × 250 epochs)
    [byol] Ep  10  train_loss=0.0605  train_acc=0.9849  lr=3.00e-04  val_loss=0.0708  val_acc=0.9823
    [byol] Ep  20  train_loss=0.0301  train_acc=0.9925  lr=2.99e-04  val_loss=0.0352  val_acc=0.9912
    [byol] Ep  30  train_loss=0.0228  train_acc=0.9943  lr=2.95e-04  val_loss=0.0317  val_acc=0.9921
    [byol] Ep  40  train_loss=0.0179  train_acc=0.9955  lr=2.89e-04  val_loss=0.0211  val_acc=0.9947
    [byol] Ep  50  train_loss=0.0161  train_acc=0.9960  lr=2.80e-04  val_loss=0.0191  val_acc=0.9952
    ...
    [byol] Ep 100  train_loss=0.0136  train_acc=0.9966  lr=2.08e-04  val_loss=0.0155  val_acc=0.9961
    [byol] Ep 150  train_loss=0.0117  train_acc=0.9971  lr=1.12e-04  val_loss=0.0116  val_acc=0.9971
    [byol] Ep 200  train_loss=0.0099  train_acc=0.9975  lr=3.19e-05  val_loss=0.0093  val_acc=0.9977
    [byol] Ep 220  train_loss=0.0096  train_acc=0.9976  lr=1.24e-05  val_loss=0.0085  val_acc=0.9979
    [byol] Ep 250  train_loss=0.0094  train_acc=0.9977  lr=1.00e-06  val_loss=0.0088  val_acc=0.9978
    Done in 11466.5s  |  best=0.0083
    Frozen encoder saved -> /kaggle/working/ckpts_ssl/byol_encoder_frozen.pt
  ```
- **How to read & relate this output**:
  - Training runs smoothly across all 250 epochs (`11,466.5 s` ≈ `3 h 11 m`), with LR peaking at `3.00e-04` at Ep 10 and decaying via cosine annealing to `1.00e-06` at Ep 250.
  - Loss decreases monotonically from `0.0605` (Ep 10) down to `0.0094` (Ep 250) on train, with best validation loss **`0.0083`** restored at the end (`val_acc = 0.9978` indicates ~`0.9956` cosine similarity between online predictions and target projections).

---

### Cell 69 (Markdown) — Section Header: TNC
- **What this cell does**: Displays `## TNC`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 70.

---

### Cell 70 (Code) — Conditional TNC Pre-training (Skipped) (`exec=38`)
- **What this cell does**: Checks `if RUN_TNC:`, which evaluates to `False`, so it skips TNC pre-training.
- **Observed Output**:
  ```text
  [TNC] Skipped (RUN_TNC = False)
  ```
- **How to read & relate this output**: Confirms TNC was bypassed; only `ssl_models['BYOL']` is populated for downstream evaluation.

---

### Cell 71 (Markdown) — Section Header: Plot SSL Pre-training Loss Curves
- **What this cell does**: Displays `## Plot SSL Pre-training Loss Curves`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 72.

---

### Cell 72 (Code) — Render & Save SSL Loss Curve (`exec=39`)
- **What this cell does**: Calls `plot_loss_curves(ssl_hist)` since `ssl_hist` contains `'BYOL'`.
- **Observed Output**:
  ```text
    Saved -> /kaggle/working/plots_ssl/ssl_loss_curves.png
  ```
- **How to read & relate this output**: Saves the 250-epoch BYOL training/validation loss plot to disk (displayed visually in Cell 80).

---

### Cell 73 (Markdown) — Section Header: Downstream Evaluation
- **What this cell does**: Lists the six downstream evaluation stages `(A)` through `(F)`: Linear Probe, Shallow Heads, k-NN (`1, 5, 20`), Label-Efficiency (`1% → 50%`), Embedding analysis (`PCA / t-SNE / UMAP + Silhouette`), and Full fine-tune.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Serves as a roadmap for Cell 74.

---

### Cell 74 (Code) — Step 4: Full Downstream Evaluation Suite for BYOL (`exec=40`)
- **What this cell does**:
  - Loops over `ssl_models` (`{'BYOL': m}`), clones the best pre-trained BYOL model with `deepcopy(model)`, verifies `encode()` output dimension (`128`), and computes single-window GFLOPs (`estimate_gflops`).
  - Sequentially runs:
    - `[A] linear_probe`: `C` sweep on `val`, retrain on `train + val`, test evaluation.
    - `[B] shallow_heads`: `MLP`, `SVM`, `DTree`, `RF` on standardized frozen features.
    - `[C] knn_accuracy`: cosine k-NN (`k = 1, 5, 20`) on $L_2$-normalized frozen features.
    - `[D1] label_efficiency`: frozen linear probe (`saga`) at `1%, 5%, 10%, 25%, 50%`.
    - `[D2] label_efficiency_finetune`: unfrozen fine-tuning at `1%, 5%, 10%, 25%, 50%`.
    - `[E] plot_embeddings`: PCA, t-SNE, UMAP, and Silhouette score on `3,000` sampled test embeddings.
    - `[F] fine_tune`: full `90:10` unfrozen fine-tuning (`100` epochs max), plus `plot_cm`, `plot_roc`, and `classification_report`.
- **Observed Output**:
  - **GFLOPs**: `0.149` (`0.148669` exact).
  - **[A] Linear Probe**: `C` sweep `val_acc`: `0.3953` (`0.001`), `0.5255` (`0.01`), `0.6084` (`0.1`), `0.6502` (`1`), `0.6644` (`10`) → `Best C=10.0`; Test **`Acc=0.6645  F1=0.6641  AUC=0.9649`** (`t=209.0s`).
  - **[B] Shallow Heads**:
    - `MLP`: `Acc=0.8135  F1=0.8131  AUC=0.9905  t=104.6s`
    - `SVM`: `Acc=0.6172  F1=0.6145  AUC=nan     t=217.4s`
    - `DTree`: `Acc=0.7724  F1=0.7726  AUC=0.9230  t=26.3s`
    - `RF`: `Acc=0.8659  F1=0.8656  AUC=0.9935  t=58.6s`
  - **[C] k-NN**: `k=1` **`0.8325`** (`10.7s`), `k=5` `0.8137` (`8.2s`), `k=20` `0.7582` (`8.1s`).
  - **[D1] Label Efficiency (Linear Probe)**:
    - `1%` (`n=700`): `0.4092` | `5%` (`n=3,504`): `0.5371` | `10%` (`n=7,009`): `0.5816` *(ConvergenceWarning)* | `25%` (`n=17,522`): `0.6129` *(ConvergenceWarning)* | `50%` (`n=35,045`): `0.6367` *(ConvergenceWarning)*.
  - **[D2] Label Efficiency (Fine-Tune)**:
    - `1%` (`n=700`): early stop ep `65`, `Acc=0.5420  F1=0.5422  AUC=0.8964  t=74.7s`
    - `5%` (`n=3,504`): early stop ep `84`, `Acc=0.8199  F1=0.8204  AUC=0.9837  t=142.5s`
    - `10%` (`n=7,009`): early stop ep `99`, `Acc=0.8839  F1=0.8839  AUC=0.9941  t=234.7s`
    - `25%` (`n=17,522`): `100` eps (`pat=4/15`), `Acc=0.9392  F1=0.9391  AUC=0.9981  t=439.3s`
    - `50%` (`n=35,045`): `100` eps (`pat=11/15`), `Acc=0.9664  F1=0.9664  AUC=0.9995  t=772.7s`
  - **[E] Embeddings**: Saved `pca_byol.png`, `tsne_byol.png`, `umap_byol.png`; **`Silhouette score [BYOL] = -0.0393`**.
  - **[F] Full Fine-Tune (`90:10`)**: Trained full `100` epochs (`Ep 80 val_acc=0.9892`, `Ep 90 val_acc=0.9895`, `Ep 100 val_acc=0.9897`, `pat=3/15`); Test **`Acc=0.9892  F1=0.9892  AUC=0.9999  t=1446.2s`**. Saved `cm_byol_90_10.png` and `roc_byol_90_10.png`.
  - **Per-class Report (`8,762` test windows)**: All 17 classes (`G13`–`G29`) achieve `0.98`–`1.00` precision, `0.97`–`1.00` recall, and `0.98`–`1.00` F1 (`G15` and `G21` hit `1.00` F1; `G14` and `G17` have `0.97` recall; `macro avg` and `weighted avg` = `0.99`).
- **How to read & relate this output**:
  - Notice the stark gap between frozen linear probes (`0.6645`) and frozen non-linear probes (`RF = 0.8659`, `k=1 = 0.8325`, `MLP = 0.8135`), paired with a `-0.0393` Silhouette score: BYOL preserves rich non-linear gesture information inside localized manifolds (such as individual subject sub-clusters), so linear hyperplanes struggle while non-linear trees/MLPs or end-to-end fine-tuning (`0.9892`) decode nearly every gesture accurately.
  - Even with just `5%` (`3,504` labeled windows), fine-tuning BYOL reaches `0.8199`, and with `25%` (`17,522` windows) reaches `0.9392`.

---

### Cell 75 (Markdown) — Section Header: Label-Efficiency Plot
- **What this cell does**: Displays `## Label-Efficiency Plot`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces Cell 76.

---

### Cell 76 (Code) — Render & Save Combined Label-Efficiency Plot (`exec=41`)
- **What this cell does**: Calls `plot_label_efficiency(le_results, ft_le_results)` using the results collected in Cell 74 `[D1]` and `[D2]`.
- **Observed Output**:
  ```text
    Label-efficiency saved -> /kaggle/working/plots_ssl/label_efficiency.png
  ```
- **How to read & relate this output**: Saves the dual-curve comparison (`solid = Linear Probe`, `dashed = Fine-Tune`) for `1%–50%` labeled data.

---

### Cell 77 (Markdown) — Section Header: Final Summary & Full Report
- **What this cell does**: Displays `## Final Summary & Full Report`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces `main()` in Cell 78 and its invocation in Cell 79.

---

### Cell 78 (Code) — `main()` Report Compiler & Plot Regeneration Definition (`exec=42`)
- **What this cell does**:
  - Defines `main()` organized into 15 numbered sections (`SECTION 0` through `SECTION 15`):
    - **Sections 0–1**: Safely reads in-memory accumulators (`all_results`, `le_results`, `ft_le_results`, `silhouette_scores`, `ssl_times`, `ssl_hist`, `ft_cache`) with disk fallbacks (`ssl_results.csv`, `label_efficiency.csv`, `full_report.json`).
    - **Sections 2–8**: Prints formatted tables for GFLOPs, SSL wall times, Linear Probe, Shallow Heads, k-NN, Fine-Tune, and Linear Probe vs. Fine-Tune gains.
    - **Sections 9–11**: Prints Linear Probe label-efficiency pivot table, Silhouette bar chart, and `ft_cache` status.
    - **Section 12**: Re-runs `plot_loss_curves`, `plot_bar_comparison` (creating `ssl_comparison.png`), `plot_label_efficiency`, and `plot_embeddings`, and verifies `cm_byol_90_10.png` / `roc_byol_90_10.png` existence.
    - **Sections 13–15**: Prints the unified 9-row results table, verifies expected output file paths on disk, and prints the final architecture/best-model summary.
- **Observed Output**: None (silent function definition; `exec=42`).
- **How to read & relate this output**: Prepares the unified reporting pipeline executed immediately in Cell 79.

---

### Cell 79 (Code) — Execute `main()` Summary & Diagnostics (`exec=43`)
- **What this cell does**: Calls `main()` defined in Cell 78.
- **Observed Output**:
  - **Loaded**: `Results loaded from memory.` (`9` rows, `Methods found: ['BYOL']`).
  - **Sections 2–8**: `GFLOPs = 0.1487`, `Wall Time = 11466.5 s (191.1 min)`, `Best linear probe = 0.6645`, `Best shallow head = 0.8659 (shallow_RF)`, `Best k-NN = 0.8325 (knn_k1)`, `Best fine-tune = 0.9892` (`F1 = 0.9892`, `AUC = 0.9999`), `Acc Gain = +0.3247` (`+0.3251` F1 gain).
  - **Sections 9–10**: Linear Probe label-efficiency `1%→50%` (`0.4092`, `0.5371`, `0.5816`, `0.6129`, `0.6367`) and `Silhouette = -0.0393 | (negative — overlapping clusters)`.
  - **Section 12**: Regenerates `ssl_loss_curves.png`, `ssl_comparison.png`, `label_efficiency.png`, `pca_byol.png`, `tsne_byol.png`, `umap_byol.png`, and verifies `cm_byol_90_10.png` / `roc_byol_90_10.png` `[EXISTS]`.
  - **Section 13**: Full 9-row table (summarized in Section 5 below).
  - **Section 14 (`Output Files Checklist`)**:
    - `[✓ EXISTS]`: `aug_recipe.json`, `ssl_loss_curves.png`, `ssl_comparison.png`, `label_efficiency.png`, `pca_byol.png`, `tsne_byol.png`, `umap_byol.png`, `byol_encoder_frozen.pt`.
    - `[✗ MISSING]`: `ssl_results.csv`, `label_efficiency.csv`, `full_report.json`, `cm_byol_main.png`, `roc_byol_main.png`.
  - **Section 15**: Prints final summary (`Custom CNN (513,392 params)`, `Feature dim: 128`, `SSL epochs: 250`, `Classes: 17 (G13–G29)`, `70,091 / 8,761 / 8,762`, `[✓] BYOL`, `[—] SimCLR / SimCLRv2 / TNC`).
- **How to read & relate this output**:
  - Notice why Section 14 marks 5 items `[✗ MISSING]` even though the run succeeded cleanly: (1) the notebook keeps `all_results`/`le_results` in RAM without calling `.to_csv()` or `json.dump()` for `ssl_results.csv`, `label_efficiency.csv`, and `full_report.json`; and (2) `cm_byol_main.png`/`roc_byol_main.png` look for `_main.png`, whereas Cell 74 actually saved `cm_byol_90_10.png` and `roc_byol_90_10.png` (confirmed `[EXISTS]` in Section 12).

---

### Cell 80 (Code) — Inline Display of All Generated PNG Plots (`exec=44`)
- **What this cell does**: Globs all sorted `*.png` files inside `/kaggle/working/plots_ssl` and displays each with `IPython.display.Image`.
- **Observed Output**: `Found 8 plots` (`imgs=8` rendered inline):
  1. **`CM BYOL 90 10`** (`cm_byol_90_10.png`): Side-by-side raw count and row-normalized confusion matrices; diagonal dominance is `0.97`–`1.00`, with the largest single confusion being `11` windows (`0.03`) of true `G17` predicted as `G16`, followed by `G14 → G13` (`7`, `0.02`) and `G25 → G24` (`7`, `0.01`).
  2. **`LABEL EFFICIENCY`** (`label_efficiency.png`): Solid Linear Probe curve rises from `0.4092` (`1%`) to `0.6367` (`50%`), while dashed Fine-Tune curve starts at `0.5420` (`1%`), jumps to `0.8199` (`5%`) and `0.8839` (`10%`), and reaches `0.9664` (`50%`).
  3. **`PCA BYOL`** (`pca_byol.png`): `var=29.9%`; embeddings concentrate in a dense core near `(-1..+1, 0)` with thin elongated radial arms stretching down toward `(-1.5, -7.8)` and right toward `(+8.5, -1.5)`, mixing all 17 gesture colors.
  4. **`ROC BYOL 90 10`** (`roc_byol_90_10.png`): All 17 One-vs-Rest ROC curves hug the top-left corner (`TPR = 1.0`, `FPR ≈ 0.0`), each reporting `AUC=1.00` (rounded to 2 decimal places).
  5. **`SSL COMPARISON`** (`ssl_comparison.png`): 3-panel bar comparison (`ACCURACY`, `F1_W`, `ROC_AUC`) showing `BYOL` `fine_tune` (`~0.99`) substantially above `linear_probe` (`~0.66`) on Accuracy/F1, while `linear_probe` already achieves high `ROC_AUC` (`0.9649` vs `0.9999`).
  6. **`SSL LOSS CURVES`** (`ssl_loss_curves.png`): BYOL train loss starts around `~1.5` (val `~1.16`), plunges below `0.1` within the first `~15` epochs, and tracks validation smoothly down to `~0.009` at epoch `250` with no divergence.
  7. **`TSNE BYOL`** (`tsne_byol.png`): Displays roughly two dozen thin, separated thread/ribbon-shaped islands spread across `[-60, +60]` where multiple gesture colors co-exist along each island—visually explaining why `Silhouette = -0.0393` (by gesture) and why linear probing lags non-linear/k-NN probes.
  8. **`UMAP BYOL`** (`umap_byol.png`): Mirrors t-SNE with thin, separated ribbon-like manifolds across `[-18, +20] × [-17, +20]` containing mixed gesture trajectories per manifold.
- **How to read & relate this output**: Visually corroborates every quantitative table from Cell 79—showing clean SSL convergence, anisotropic/subject-manifold clustering in frozen BYOL embeddings, strong non-linear recoverability, and near-perfect fine-tuned class separation.

---

## 4. Important Notes, Caveats & Gotchas

1. **Window-Level Split & Overlapping Window Leakage Risk (Critical)**:
   - Cell 58 uses `StratifiedShuffleSplit` across **all `87,614` sliding windows pooled from all 22 subjects**. Because consecutive windows overlap by **50%** (`400`-sample window, `200`-sample stride), temporally adjacent windows from the same gesture repetition—and from all 22 subjects—can land in `train`, `val`, and `test`. Consequently, test metrics (`0.9892` fine-tune, `0.8659` RF, `0.8325` 1-NN) measure **within-subject / seen-session generalization** rather than unseen-subject or unseen-repetition generalization. (Note that `X_meta.npy` storing `[subject_id, sample_offset]` was created in Cell 7 for TNC neighbor lookup, not for subject-wise splitting.)
2. **Pre-Windowing Gesture Filtering**:
   - Cell 7 filters raw recordings to `(labels >= 13) & (labels <= 29)` *before* sliding windows across each concatenated subject array. Thus, boundary windows where one gesture finishes and the next begins are stitched directly without rest segments (`0`) and labeled by majority vote (`bincount.argmax()`).
3. **Hardcoded Kaggle Paths**:
   - Cell 5 hardcodes `/kaggle/input` and `/kaggle/working/...`, and Cell 80 hardcodes `Path('/kaggle/working/plots_ssl')`. To run locally or in Colab, update `Config.KAGGLE_INPUT` and `Config.KAGGLE_WORKING`.
4. **BYOL `train_acc` / `val_acc` Is Cosine Similarity, Not Classification Accuracy**:
   - In Cell 22 (`BYOL.forward`), `acc = (cos.item() + 1.0) / 2.0`. The printed `train_acc=0.9977` and `val_acc=0.9978` in Cell 68 mean the online predictor matches the EMA target projection with `cos ≈ 0.995`—it does *not* measure gesture classification accuracy.
5. **Frozen vs. Fine-Tuned Embeddings & Negative Silhouette Score (`-0.0393`)**:
   - The 2D t-SNE/UMAP plots and negative Silhouette score (`-0.0393` on `3,000` test samples) show that frozen BYOL embeddings organize into ~22 compact, thread-like manifolds (likely dominated by subject/session-level features) with gestures distributed along each manifold. A single global linear hyperplane (`linear_probe = 0.6645`, `SVM = 0.6172`) struggles to cut across all manifolds simultaneously, whereas tree/non-linear models (`RF = 0.8659`, `1-NN = 0.8325`, `MLP = 0.8135`) and end-to-end fine-tuning (`0.9892`) separate gestures cleanly.
6. **`Label-Efficiency` Solver `ConvergenceWarning` & `main()` Section 9 Scope**:
   - In Cell 74 `[D1]`, `LogisticRegression(..., solver='saga', max_iter=1000)` raised `ConvergenceWarning` at `10%`, `25%`, and `50%` training fractions, meaning `saga` did not fully converge within `1,000` iterations. Also, `main()` Section 9 prints only the Linear Probe label-efficiency table (`le_results`), omitting `ft_le_results` from the text table (though both appear in `label_efficiency.png`).
7. **`Section 14` Checklist False `[✗ MISSING]` Flags**:
   - `ssl_results.csv`, `label_efficiency.csv`, and `full_report.json` are flagged `[✗ MISSING]` because neither Cell 74 nor Cell 78 writes those summary files to disk (`all_results` lives only in RAM). Similarly, `cm_byol_main.png` / `roc_byol_main.png` are flagged missing because Cell 74 saved them using `TAG = "90:10"` as `cm_byol_90_10.png` and `roc_byol_90_10.png`.
8. **Unused `dropout=0.3` & Reproducibility Nuances**:
   - `CustomCNNEncoder` (Cell 15) accepts `dropout=0.3` as an argument but contains no `nn.Dropout` layers. Additionally, while `SEED = 42` is fixed in Cell 5, `cudnn.deterministic` and `DataLoader` worker RNG seeding are not configured, so minor floating-point/sampling variation may occur on re-runs.
9. **Compute & Runtime Budget**:
   - Full execution took **`16,625.85 s` (~4 h 37 min)** on an NVIDIA Tesla T4 GPU (`11,466.5 s` for 250-epoch BYOL pre-training + `1,446.2 s` for full fine-tuning + `1,664.0 s` across the 5 label-efficiency fine-tunes + CPU scikit-learn evaluations).

---

## 5. Summary of Results & Related Files

### Complete Results Table (`BYOL` + `CustomCNNEncoder`, `90:10` Split, `8,762` Test Windows)

| Evaluation Method | Split | Accuracy | Weighted Precision | Weighted Recall | Weighted F1 | Weighted OvR ROC-AUC | GFLOPs | Eval / Train Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Linear Probe** (`LogisticRegression`, `best_C=10.0`) | `90:10` | `0.6645` (`0.664460`) | `0.6694` | `0.6645` | `0.6641` | `0.9649` | `0.1487` | `209.01` |
| **Shallow MLP** (`(256, 128)`) | `90:10` | `0.8135` (`0.813513`) | `0.8157` | `0.8135` | `0.8131` | `0.9905` | `0.1487` | `104.58` |
| **Shallow SVM** (`LinearSVC`, `C=1.0`) | `90:10` | `0.6172` (`0.617211`) | `0.6251` | `0.6172` | `0.6145` | `NaN` | `0.1487` | `217.38` |
| **Shallow Decision Tree** (`max_depth=20`) | `90:10` | `0.7724` (`0.772426`) | `0.7763` | `0.7724` | `0.7726` | `0.9230` | `0.1487` | `26.33` |
| **Shallow Random Forest** (`100` trees) | `90:10` | `0.8659` (`0.865898`) | `0.8662` | `0.8659` | `0.8656` | `0.9935` | `0.1487` | `58.61` |
| **Cosine k-NN** (`k = 1`) | `90:10` | `0.8325` (`0.832458`) | `—` | `—` | `—` | `—` | `0.1487` | `10.75` |
| **Cosine k-NN** (`k = 5`) | `90:10` | `0.8137` (`0.813741`) | `—` | `—` | `—` | `—` | `0.1487` | `8.16` |
| **Cosine k-NN** (`k = 20`) | `90:10` | `0.7582` (`0.758160`) | `—` | `—` | `—` | `—` | `0.1487` | `8.12` |
| **Full Fine-Tune** (`100` epochs, unfrozen) | `90:10` | **`0.9892`** (`0.989158`) | **`0.9892`** (`0.989212`) | **`0.9892`** | **`0.9892`** (`0.989152`) | **`0.9999`** (`0.999923`) | `0.1487` | `1,446.17` |

- **SSL Pre-training Summary**: `250` epochs in `11,466.5 s` (`191.1 min`); best `val_loss = 0.0083`; **Silhouette Score = `-0.0393`** (computed on `3,000` subsampled test windows).
- **Fine-Tune vs. Linear Probe Gain**: `+0.3247` accuracy (`+0.3251` weighted F1).

### Label-Efficiency Summary (`1%` to `50%` Labeled Training Data)

| Labeled Fraction | `N` Train Windows | Linear Probe Acc (Frozen) | Fine-Tune Acc (Unfrozen) | Fine-Tune F1 | Fine-Tune AUC | Fine-Tune Epochs / Time |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1%` | `700` | `0.4092` (`0.409153`) | `0.5420` | `0.5422` | `0.8964` | Early stop ep `65` (`74.7 s`) |
| `5%` | `3,504` | `0.5371` (`0.537092`) | `0.8199` | `0.8204` | `0.9837` | Early stop ep `84` (`142.5 s`) |
| `10%` | `7,009` | `0.5816` (`0.581602`) | `0.8839` | `0.8839` | `0.9941` | Early stop ep `99` (`234.7 s`) |
| `25%` | `17,522` | `0.6129` (`0.612874`) | `0.9392` | `0.9391` | `0.9981` | `100` eps (`439.3 s`) |
| `50%` | `35,045` | `0.6367` (`0.636727`) | `0.9664` | `0.9664` | `0.9995` | `100` eps (`772.7 s`) |

### Related Files & Sibling Notebooks
- **Parent Folder & Reports**:
  - [`Project_Code/SSL_Task4/report.md`](../report.md) — Cross-method and cross-backbone SSL benchmark report (`SimCLRv1`, `SimCLRv2`, `BYOL`, `TNC` across `ResNet1D`, `DNN`, and `CustomCNN`).
  - [`Project_Code/Task_2/README.md`](../../Task_2/README.md) — Supervised multi-split baseline results on the same 87,614-window dataset.
  - [`Project_Code/Task_5/report.md`](../../Task_5/report.md) — Epoch (`150`/`200`/`250`) and 9-split (`90:10`–`10:90`) ablation study building on `BYOL + CustomCNN`.
- **Sibling Notebooks in `SSL_With_CustomCNN/`**:
  - [`SimCLRv1_CustomCNN_(90_10).ipynb`](./SimCLRv1_CustomCNN_(90_10).ipynb) ([study notes](./SimCLRv1_CustomCNN_(90_10).md))
  - [`SimCLRv2_CustomCNN_(90_10).ipynb`](./SimCLRv2_CustomCNN_(90_10).ipynb)
  - [`TNC_CustomCNN_(90_10).ipynb`](./TNC_CustomCNN_(90_10).ipynb)
- **Same Method (`BYOL`) on Other Backbones**:
  - [`../SSL_With_ResNet1D/BYOL(90_10).ipynb`](../SSL_With_ResNet1D/BYOL(90_10).ipynb)
  - [`../SSL_With_DNN/BYOL_DNN_(90_10).ipynb`](../SSL_With_DNN/BYOL_DNN_(90_10).ipynb)
