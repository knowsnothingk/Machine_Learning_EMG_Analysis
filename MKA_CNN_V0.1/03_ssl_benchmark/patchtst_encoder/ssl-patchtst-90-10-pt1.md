# Study Notes: `ssl-patchtst-90-10-pt1.ipynb`

| Property | Value |
| :--- | :--- |
| **Notebook** | [`ssl-patchtst-90-10-pt1.ipynb`](./ssl-patchtst-90-10-pt1.ipynb) |
| **Folder** | `Project_Code/SSL_Task4/SSL_with_patchTST/` |
| **Dataset / Task** | NinaPro DB7 — Exercise B (`G13`–`G29`, 17 hand/wrist gesture classes), 22 subjects (`Subject_1`–`Subject_22`), 48 channels (`12` sEMG @ `2000` Hz + `36` ACC upsampled from `148` Hz to `2000` Hz), `200 ms` (`400`-sample) windows |
| **Model / Backbone & SSL Method** | `PatchTST` (`PatchTSTEncoder`, `d_model=128`, `n_heads=8`, `n_layers=4`, `d_ff=256`, `patch_len=20`, `patch_stride=20` → `20` patches/channel, Channel-Independent mode `SHARED_EMBEDDING=False`, `BatchNorm`, `res_attention=True`, `664,084` SSL parameters / `661,508` encoder parameters) trained via **Masked Patch Reconstruction** (`MASK_RATIO=0.4`, `8/20` patches masked per channel, MSE on masked patches) |
| **Evaluation Split / Protocol** | Per-subject chronological 90/10 **split-before-windowing** (`sig[:cut]` for train+val, `sig[cut:]` for test, `STEP_SAMPLES=400` / 0% overlap) + inner `90/10` stratified train/val split (`35,486` train / `3,943` val / `4,371` test windows); `ChannelNormalizer` z-score fit on train windows only |
| **Total Cells** | `28` (`Cell 0` to `Cell 27`: `13` Markdown cells, `15` Code cells; `Cell 0`–`Cell 18` ran before crashing in `Cell 18`; `Cell 19`–`Cell 27` did not execute) |
| **Execution Environment** | Kaggle Notebook (`nvidiaTeslaT4` GPU, CUDA enabled, Internet enabled, Python `3.12.12`, Papermill `2.7.0`, run `2026-04-02T16:32:58Z` to `2026-04-03T02:41:43Z`, total duration `36,524.78 s` ≈ `10 h 09 m`, exited with `FileNotFoundError`) |

---

## 1. Purpose of the Notebook

`ssl-patchtst-90-10-pt1.ipynb` implements and runs an end-to-end **Self-Supervised Learning (SSL)** pipeline using a **Patch Time Series Transformer (`PatchTST`)** backbone on multimodal sEMG + accelerometer recordings from **NinaPro DB7 Exercise B** at a `90/10` train/test split.

Specifically, this notebook sits inside [`Project_Code/SSL_Task4/`](../report.md) of the `CSE475_ML` capstone repository. While the other subfolders in `SSL_Task4` (`SSL_With_ResNet1D`, `SSL_With_DNN`, and `SSL_With_CustomCNN`) evaluate contrastive and predictive SSL methods (`SimCLRv1`, `SimCLRv2`, `BYOL`, and `TNC`) on CNN/MLP backbones, `SSL_with_patchTST/` investigates a **Transformer-based masked patch reconstruction** paradigm (`PatchTST`) coupled with a **split-before-windowing** pipeline aimed at eliminating boundary overlap leakage.

### Main Outcome & Takeaway
This first execution (`pt1`) completed subject preprocessing (`22` subjects, `43,800` non-overlapping windows total) and ran SSL pretraining (`Cell 14`), frozen-feature probes (`Cell 16`), and fine-tuning (`Cell 18`), **but suffered from severe mixed-precision (`AMP` fp16) numerical instability**:
- During **SSL pretraining** (`Cell 14`), Epoch 1 converged finitely (`train=0.325770`, `val=0.262690`, saving `patchtst_ssl_best.pt`), after which training/validation losses turned into **`nan` from Epoch 2 through Epoch 100** (`6,721.2 s` ≈ `1 h 52 m`).
- **Frozen probes** (`Cell 16`) ran using the Epoch 1 `patchtst_ssl_best.pt` encoder (`6,144`-dim features), yielding low accuracies (`MLP`: `0.2601`, `RF`: `0.1789`, `Linear Probe`: `0.1524`, `SVM`: `0.1441` taking `18,476.5 s` ≈ `5.1 h`, `DT`: `0.1055`).
- **End-to-end fine-tuning** (`Cell 18`) diverged to `nan` immediately on Epoch 1 (`tr=nan/0.4240`, `vl=nan/0.0596`) and remained `nan` through Epoch 100 (`6,571.5 s`). Because `nan < inf` is `False`, `patchtst_ft_best.pt` was never written, causing `Cell 18` to crash with `FileNotFoundError` and preventing `Cells 19–27` from executing.
- These exact failures motivated the stabilized second run in [`ssl-patchtst-90-10-pt2.ipynb`](./ssl-patchtst-90-10-pt2.ipynb) (lower LR, LR warmup, fp32 augmentation clamping, tighter gradient clipping, NaN guards, and checkpoint fallback).

---

## 2. Required Resources & Prerequisites (To Understand Every Cell & Output)

### Python Libraries & Frameworks
- **PyTorch (`torch`, `torch.nn`, `torch.nn.functional`, `Dataset`, `DataLoader`, `AdamW`, `CosineAnnealingLR`)**: Implements the custom `PatchTST` transformer layers (`ScaledDotProductAttention`, `MultiheadAttention`, `TSTEncoderLayer`, `TSTEncoder`), masked reconstruction pretraining (`PatchTSTSSL`), downstream classification (`PatchTSTClassifier`), and GPU training loops.
- **PyTorch Automatic Mixed Precision (`torch.amp.GradScaler`, `torch.amp.autocast`)**: Runs forward passes in `float16` (`fp16`) on Tensor Cores while keeping master weights in `float32` and scaling loss gradients to mitigate underflow. *(In this notebook, combining `fp16` with `BatchNorm1d`, `lr=1e-3`, no warmup, and aggressive augmentation triggered `NaN` overflow.)*
- **SciPy (`scipy.io.loadmat`, `scipy.signal.resample_poly`) & `math.gcd`**: Loads MATLAB `.mat` files from NinaPro DB7 and polyphase-resamples `148 Hz` accelerometer signals up to `2000 Hz` so EMG and ACC align sample-for-sample.
- **NumPy (`numpy`) & Pandas (`pandas`)**: Handles `.npz` caching, sliding-window array construction (`float16`), per-channel z-score normalization, and tabular metric export.
- **scikit-learn (`StratifiedShuffleSplit`, `StandardScaler`, `LogisticRegression`, `MLPClassifier`, `SVC`, `DecisionTreeClassifier`, `RandomForestClassifier`, `KNeighborsClassifier`, `PCA`, `TSNE`, `silhouette_score`, classification metrics)**: Performs the inner `90/10` validation split, standardizes extracted features, fits linear/nonlinear/non-parametric probes on frozen embeddings, computes dimensionality reductions, and evaluates classification metrics.
- **Optional & Visualization Packages (`einops`, `timm`, `umap-learn`, `thop`, `matplotlib`, `seaborn`, `tqdm.auto`)**: Installed at startup via `pip` (`einops`, `timm`, `umap-learn`, `thop`); `umap-learn` provides 2D UMAP projections (`HAS_UMAP`), `thop` counts MACs (`HAS_THOP`), and `matplotlib`/`seaborn` plot curves, embeddings, and confusion matrices.

### Dataset & Domain Concepts
- **NinaPro DB7 — Exercise B (`G13`–`G29`)**: A multimodal prosthetic hand/wrist gesture dataset with `22` subjects (`Subject_1` through `Subject_22`). Exercise B comprises `17` isotonic/isometric hand and wrist movements labeled `13` to `29` in `restimulus`, remapped to `0`–`16` (`G13`–`G29`) for PyTorch `CrossEntropyLoss`. Rest samples (`0`) and other exercises are excluded.
- **48 Input Channels (`12` sEMG + `36` ACC)**:
  - **12 sEMG channels** (`2000 Hz`): Forearm surface electromyography signals capturing muscle activation.
  - **36 Accelerometer channels** (`148 Hz` native → upsampled to `2000 Hz`): 3-axis acceleration from 12 sensors tracking limb/hand kinematics.
- **Non-Overlapping Sliding Windows (`WIN_MS=200`, `STEP_MS=200`)**:
  - At `2000 Hz`, `200 ms` equals **`400` samples**. Because `STEP_SAMPLES = 400`, consecutive windows have **0% overlap** (unlike the `100 ms` / 50% overlap noted in the Cell 0 header table).
  - Each window has shape `(48, 400)` stored in `float16` and receives its label via majority vote (`np.bincount(...).argmax()`) over the `400` per-sample labels.
- **Split-Before-Windowing (`90/10`)**:
  - Instead of slicing windows across the entire recording and randomly splitting windows (which leaks overlapping boundary samples), each subject's raw time-ordered signal is cut at `cut = int(T * 0.90)` **before** windowing: the first 90% goes to `train+val` (`39,429` windows, stratified `90/10` into `35,486` train + `3,943` val) and the final 10% goes to `test` (`4,371` windows).
  - *Important domain caveat*: Because NinaPro subjects perform gestures `G13` through `G29` sequentially in time, cutting off the **final 10%** of each subject's time series puts only late gestures (`G28`, `G29`) into `test` and severely starves `train` of `G29`.
- **PatchTST Masked Patch SSL Pretext Task**:
  - Each `(48, 400)` window is segmented into `NUM_PATCH = 20` non-overlapping temporal patches of length `PATCH_LEN = 20` (yielding `[bs, 20, 48, 20]`).
  - **Channel Independence (`SHARED_EMBEDDING = False`)**: Each of the `48` channels has its own `Linear(20, 128)` projection `W_P[i]`, and the transformer encoder processes all `bs × 48` single-channel sequences (`20` tokens each) in parallel without mixing channels inside attention.
  - **Masked Autoencoding**: `40%` (`8` of `20`) patches per channel are zeroed out by `random_masking`. The transformer + `PretrainHead` (`Linear(128, 20)`) predicts the raw values of the masked patches, minimizing **Masked Mean Squared Error (MSE)** computed strictly over the masked positions.
- **Downstream Evaluation Protocol**:
  - **Frozen-Feature Extraction**: Passes unmasked windows through the pretrained encoder, averages across the `20` patches (`mean(dim=2)`), and flattens `(48, 128)` → **`6,144`-dim** vectors, standardized by `StandardScaler` fit on `F_train`.
  - **Frozen Probes**: `LogisticRegression` (Linear Probe), `MLPClassifier` `(256, 128)`, `SVC` (RBF kernel), `DecisionTreeClassifier`, `RandomForestClassifier`, and `KNeighborsClassifier` (`k=1, 5, 20`).
  - **Full Fine-Tuning**: Unfreezes the encoder, attaches `ClassificationHead` (`Linear(6144, 17)`), and trains end-to-end with `CrossEntropyLoss`.

### Evaluation Metrics & Output Reading Concepts
- **Masked MSE Loss (`train_loss` / `val_loss`)**: Reconstruction error on the `40%` masked patches during SSL pretraining. When `nan` appears, fp16 overflow occurred inside attention, normalization, or squared error computation.
- **Accuracy, Macro Precision / Recall / F1, and OvR ROC-AUC**: Downstream classification quality across classes. Macro averages weigh every class present equally (rather than by sample count). OvR ROC-AUC requires every class in `y_proba` to have positive and negative examples in `y_true`.
- **Silhouette Score & 2D Projections (PCA, t-SNE, UMAP)**: Measure geometric separation of gesture classes in the `6,144`-dim frozen feature space (`[-1, 1]`; values near `0` indicate heavy class overlap or clustering by subject rather than gesture).
- **Label-Efficiency Curve**: Tests frozen Linear Probe accuracy when trained on `1%`, `5%`, `10%`, `25%`, and `50%` subsets of labeled training+validation features.

### Helpful External Reference Links
- [PatchTST Official Paper — *A Time Series is Worth 64 Words* (Nie et al., ICLR 2023)](https://arxiv.org/abs/2211.14730)
- [PyTorch `torch.nn` Documentation](https://pytorch.org/docs/stable/nn.html)
- [PyTorch Automatic Mixed Precision (`torch.amp`) Documentation](https://pytorch.org/docs/stable/amp.html)
- [PyTorch `CosineAnnealingLR` Documentation](https://pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.CosineAnnealingLR.html)
- [SciPy Signal Processing (`resample_poly`) & File I/O (`loadmat`)](https://docs.scipy.org/doc/scipy/reference/signal.html)
- [scikit-learn Model Evaluation & Manifold Learning Guides](https://scikit-learn.org/stable/modules/model_evaluation.html)
- [NinaPro DB7 Official Documentation](https://ninapro.hevs.ch/instructions/DB7.html)

---

## 3. Complete Cell-by-Cell Explanation & Output Reading Guide

### Cell 0 (Markdown) — Title & Split-Before-Windowing Rationale
- **What this cell does**: Presents the notebook title (`PatchTST SSL — NinaPro DB7 Exercise B`), a summary table of pipeline changes (raw `.mat` loading, windowing, `.npz` caching, split-before-windowing, train-only scaler, epoch counts, and PatchTST v2 fixes), and a short explanation of why splitting raw per-subject signals before windowing avoids overlapping-window boundary leakage. *(Note: the table mentions "100 ms stride (50 % overlap)", whereas Cell 4 and Cell 7 actually configure a `200 ms` / `400`-sample non-overlapping stride.)*
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Sets the architectural motivation for Cell 8's split-before-windowing implementation.

---

### Cell 1 (Markdown) — Section Header: `§0 Installs & imports`
- **What this cell does**: Renders the heading `## §0 Installs & imports`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces dependency installation and library imports in Cell 2.

---

### Cell 2 (Code, `exec=1`) — Package Installation & Library Imports
- **What this cell does**:
  - Uses `subprocess.check_call([sys.executable, '-m', 'pip', 'install', pkg, '-q'])` to quietly install `einops`, `timm`, `umap-learn`, and `thop`.
  - Enables `%matplotlib inline` and imports standard library modules (`os`, `gc`, `time`, `json`, `warnings`, `math`, `random`, `Path`, `gcd`, `typing`), scientific/plotting libraries (`numpy`, `pandas`, `scipy.io`, `resample_poly`, `matplotlib.pyplot`, `seaborn`, `tqdm.auto`), PyTorch (`torch`, `nn`, `F`, `Tensor`, `Dataset`, `DataLoader`, `AdamW`, `CosineAnnealingLR`, `torch.amp.GradScaler`, `torch.amp.autocast`), and scikit-learn tools (`train_test_split`, `StratifiedShuffleSplit`, `StandardScaler`, `LogisticRegression`, `MLPClassifier`, `SVC`, `DecisionTreeClassifier`, `RandomForestClassifier`, `KNeighborsClassifier`, `TSNE`, `PCA`, `label_binarize`, and metrics).
  - Probes optional `umap` (`HAS_UMAP`) and `thop.profile` (`HAS_THOP`), suppresses warnings, sets Matplotlib style `seaborn-v0_8-darkgrid` with fallback to `seaborn-darkgrid` and Seaborn `'husl'` palette, and prints `'Imports OK'`.
- **Observed Output**:
  ```text
  2026-04-02 16:33:44.681429: E external/local_xla/xla/stream_executor/cuda/cuda_fft.cc:467] Unable to register cuFFT factory: ...
  WARNING: All log messages before absl::InitializeLog() is called are written to STDERR
  E0000 ... cuda_dnn.cc:8579] Unable to register cuDNN factory: ...
  E0000 ... cuda_blas.cc:1407] Unable to register cuBLAS factory: ...
  W0000 ... computation_placer.cc:177] computation placer already registered. ... (x4)
  Imports OK
  ```
- **How to read & relate this output**: The CUDA/XLA stderr warnings are harmless Kaggle container messages triggered when libraries initialize CUDA plugins alongside preloaded TensorFlow/XLA binaries. `Imports OK` confirms all packages installed and imported cleanly (took ~66 s).

---

### Cell 3 (Markdown) — Section Header: `§1 Configuration`
- **What this cell does**: Renders `## §1 Configuration` and notes paths, windowing parameters, and split ratio.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces the `CFG` configuration class in Cell 4.

---

### Cell 4 (Code, `exec=2`) — Kaggle Path Discovery, `CFG` Hyperparameters, Seeds & Directories
- **What this cell does**:
  - Defines `_find_kaggle_input()` to recursively search `/kaggle/input` up to depth `5` for any folder containing `subject_*` directories, defaulting to `/kaggle/input/datasets/rayaanraza1/ninapro-db7`.
  - Defines `CFG`:
    - **Paths**: `CKPT_DIR=/kaggle/working/ckpts_patchtst_ssl`, `DATA_CACHE_DIR=/kaggle/working/cache_patchtst`, `PLOT_DIR=/kaggle/working/plots_patchtst_ssl`, `RESULTS_DIR=/kaggle/working/results_patchtst_ssl`.
    - **Dataset**: `SUBJECTS=1..22`, `EMG_FS=2000`, `ACC_FS=148`, `TARGET_FS=2000`, `EMG_KEY='emg'`, `ACC_KEY='acc'`, `LBL_KEY='restimulus'`, `GESTURE_MIN=13`, `GESTURE_MAX=29` (`N_CLASSES=17`), `EMG_CHANNELS=12`, `ACC_CHANNELS=36` (`N_CHANNELS=48`).
    - **Windowing & Split**: `WIN_MS=200`, `STEP_MS=200` (`WIN_SAMPLES=400`, `STEP_SAMPLES=400`), `TEST_FRAC=0.10`, `VAL_FRAC_OF_TRAIN=0.10`.
    - **PatchTST Architecture**: `PATCH_LEN=20`, `PATCH_STRIDE=20` → `NUM_PATCH=20`, `D_MODEL=128`, `N_HEADS=8`, `N_LAYERS=4`, `D_FF=256`, `DROPOUT=0.1`, `ATTN_DROPOUT=0.0`, `HEAD_DROPOUT=0.0`, `NORM='BatchNorm'`, `RES_ATTENTION=True`, `PRE_NORM=False`, `SHARED_EMBEDDING=False` (Channel-Independent mode).
    - **SSL Pre-training**: `MASK_RATIO=0.4`, `AUG_NOISE_STD=0.05`, `AUG_SCALE_LO=0.8`, `AUG_SCALE_HI=1.2`, `AUG_SHIFT_MAX=10`, `AUG_JITTER_PROB=0.5`, `SSL_LR=1e-3`, `SSL_WD=1e-4`, `SSL_EPOCHS=150`, `SSL_MIN_EPOCHS=100`, `SSL_PATIENCE=15`, `SSL_BATCH=256`, `SSL_CKPT_EVERY_N=5`, `GRAD_ACCUM=1`.
    - **Downstream & Analysis**: `FT_LR=5e-4`, `FT_WD=1e-4`, `FT_EPOCHS=150`, `FT_MIN_EPOCHS=100`, `FT_PATIENCE=20`, `FT_BATCH=256`, `FT_CKPT_EVERY_N=5`, `VIZ_SAMPLES=3000`, `KNN_KS=(1, 5, 20)`, `LABEL_FRACS=(0.01, 0.05, 0.10, 0.25, 0.50)`.
    - **Runtime**: `SEED=42`, `DEVICE='cuda'` (when available), `NUM_WORKERS=2`, `USE_AMP=True`.
  - Sets Python/NumPy/PyTorch/CUDA seeds, enables `cudnn.benchmark=True`, creates output directories, builds `CLASS_NAMES=['G13', ..., 'G29']`, and prints key config values.
- **Observed Output**:
  ```text
  Device : cuda
  Data input : /kaggle/input/datasets/rayaanraza1/ninapro-db7/Dataset
  Window : 400 samples (200 ms)
  Stride : 400 samples (200 ms)
  Split : 90/10 train/test [90/10]
  Classes : 17 (13-29)
  Channels : 48 (EMG=12 + ACC=36)
  Patch len/stride: 20/20 -> 20 patches
  Shared embedding: False (False = CI mode)
  ```
- **How to read & relate this output**: Confirms CUDA GPU access, locates the NinaPro DB7 `Dataset` root automatically, and establishes two key settings that dictate later behavior: non-overlapping `400`-sample stride (`STEP_MS=200`), and aggressive AMP hyperparameters (`USE_AMP=True`, `SSL_LR=1e-3`, `FT_LR=5e-4`, `AUG_NOISE_STD=0.05`) without LR warmup—which will later cause fp16 `NaN` divergence in Cells 14 and 18.

---

### Cell 5 (Markdown) — Section Header: `§2 Data loading — pipeline`
- **What this cell does**: Introduces `EMGAccPreprocessor` and `SubjectLoader`. *(Note: its prose states "the train/test split is applied to the full window pool using stratified sampling", which is outdated template text—Cell 8 actually applies split-before-windowing on raw per-subject signals rather than splitting the pooled windows.)*
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Prepares for raw `.mat` loading and caching in Cell 6.

---

### Cell 6 (Code, `exec=3`) — `EMGAccPreprocessor`, `SubjectLoader`, and `.npz` Caching
- **What this cell does**:
  - Defines `EMGAccPreprocessor`:
    - Opens each `.mat` file via `scipy.io.loadmat`, finds case-insensitive keys for EMG (`'emg'`), ACC (`'acc'`/`'glove'`), and labels (`'restimulus'`/`'stimulus'`/`'label'`/`'labels'`).
    - When `len(acc) != len(emg)`, computes rational resampling ratio `up = round((len(emg)/len(acc)) * 148)` and `down = 148`, reduces via `gcd(up, down)`, and applies `scipy.signal.resample_poly(acc, up // g, down // g, axis=0)`. Trims or zero-pads ACC to match `len(emg)`.
    - Truncates to `min(len(emg), len(labels))` and filters strictly to samples where `13 <= labels <= 29`.
  - Defines `SubjectLoader`:
    - Searches for each subject folder (`Subject_1`..`Subject_22`), concatenates all `.mat` recordings per subject, and caches compressed `.npz` arrays (`subj_XX_exB.npz` containing `emg`, `acc`, `labels`, `n_acc_ch`, `n_rows`). Also defines a `build_windows()` method (though Cell 8 uses `split_and_window_subject` instead so splitting precedes windowing).
  - Instantiates `subject_loader = SubjectLoader()` and calls `process_all(CFG.SUBJECTS)`.
- **Observed Output**:
  - `widgets`: `tqdm` progress bar (`22/22`) plus per-subject counts:
  ```text
  Subject 01: saved 836,278 rows | EMG 12 ch | ACC 36 ch
  Subject 02: saved 981,857 rows | EMG 12 ch | ACC 36 ch
  ...
  Subject 11: saved 1,043,164 rows | EMG 12 ch | ACC 36 ch
  ...
  Subject 22: saved 601,704 rows | EMG 12 ch | ACC 36 ch
  Available subjects : [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22]
  ACC channels : 36
  ```
- **How to read & relate this output**: All 22 subjects loaded successfully (~17.5 million filtered gesture rows total, ranging from `601,704` rows for Subject 22 to `1,043,164` rows for Subject 11), each consistently yielding `12` EMG and `36` upsampled ACC channels (`48` total) in ~13.5 minutes.

---

### Cell 7 (Markdown) — Section Header: `§3 Split-before-windowing + leakage-free 90/10 split`
- **What this cell does**: Explains the `200 ms` (`400`-sample) window, `200 ms` (`0%` overlap) stride, and the 4-step leakage-free sequence: (1) cut raw arrays per subject at 90/10, (2) window each split independently, (3) inner 90/10 stratified split on train windows for validation, and (4) fit `ChannelNormalizer` exclusively on train windows.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Documents the exact algorithm implemented in Cell 8.

---

### Cell 8 (Code, `exec=4`) — Per-Subject Split-Before-Windowing & `ChannelNormalizer`
- **What this cell does**:
  - Defines `split_and_window_subject(sid, train_frac=0.90)`:
    - Loads `subj_XX_exB.npz`, aligns/concatenates `emg` (`12` ch) and `acc` (`36` ch) into `sig` of shape `(T, 48)`.
    - Computes `cut = int(T * 0.90)`, slicing `sig[:cut], labels[:cut]` for `train_all` and `sig[cut:], labels[cut:]` for `test`.
    - Calls `_make_windows()` independently on each chunk with `W=400`, `S=400` (`range(0, T_c - 400 + 1, 400)`), assigning each window's label via majority vote `np.bincount(np.clip(lbls - 13, 0, 16), minlength=17).argmax()` and transposing to `(48, 400)` in `float16`.
  - Loops over all `22` subjects, concatenates `X_train_raw`, `y_train_all`, `X_test_raw`, `y_test`, and applies `StratifiedShuffleSplit(test_size=0.10, random_state=42)` on `(X_train_raw, y_train_all)` to carve out `X_val_raw, y_val`.
  - Defines and applies `ChannelNormalizer`: computes per-channel mean and standard deviation across `(samples, time)` (`axis=(0, 2)`) on `X_tr_raw` in `float32`, then transforms `X_tr_raw`, `X_val_raw`, and `X_test_raw` back into `float16`.
- **Observed Output**:
  - `tqdm` progress bar (`22/22`) and per-subject window counts (e.g., `Subject 01: train=1,881 test=209`, `Subject 11: train=2,347 test=260`, `Subject 22: train=1,353 test=150`):
  ```text
  train=35,486 val=3,943 test=4,371
  X_train: (35486, 48, 400)  X_val: (3943, 48, 400)  X_test: (4371, 48, 400)
  Normalisation fitted on train only -- no data leakage.
  ```
- **How to read & relate this output**: Across all 22 subjects, `39,429` train+val windows (`35,486` train + `3,943` val) and `4,371` test windows (`43,800` total) are created. Notice the subtle structural issue hidden here: because NinaPro Exercise B gestures `13`→`29` are recorded in chronological order inside each `.mat` file, `sig[cut:]` (the last 10% of every subject) only captures the final gestures (`G28`–`G29`), rather than a representative sample of all 17 classes!

---

### Cell 9 (Markdown) — Section Header: `§4 PatchTST architecture (all fixes from v2 applied)`
- **What this cell does**: Renders `## §4 PatchTST architecture (all fixes from v2 applied)`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces the full PyTorch `PatchTST` implementation in Cell 10.

---

### Cell 10 (Code, `exec=5`) — `PatchTST` Modules, Masking, SSL & Classifier Models
- **What this cell does**:
  - **Positional Encoding & Helpers**: `_PositionalEncoding` and `positional_encoding(...)` (here initialized with `pe='zeros'`, `learn_pe=True`, yielding a learnable `(20, 128)` tensor `W_pos` uniform-initialized in `[-0.02, 0.02]`), plus `Transpose` and `get_activation_fn` (`'gelu'`/`'relu'`).
  - **Attention & Transformer Encoder**:
    - `ScaledDotProductAttention`: computes `(q @ k) * scale` (`head_dim ** -0.5`), adds residual pre-softmax scores `prev` when `res_attention=True`, applies softmax and dropout.
    - `MultiheadAttention`: `8` heads, `d_k = d_v = 128 // 8 = 16`, linear `W_Q`, `W_K`, `W_V`, and output projection `to_out`.
    - `TSTEncoderLayer` & `TSTEncoder`: `4` post-norm (`pre_norm=False`) layers combining attention + `BatchNorm1d(128)` (via `Transpose(1, 2)`) + 2-layer FFN (`128 -> 256 -> 128`, GELU) + `BatchNorm1d(128)`.
  - **`PatchTSTEncoder`**:
    - Takes patched input `[bs, 20, 48, 20]`. Because `shared_embedding=False`, uses `nn.ModuleList` of `48` independent `Linear(20, 128)` layers (`W_P[i]`), stacks to `[bs, 20, 48, 128]`, reshapes to `[bs*48, 20, 128]`, adds `W_pos` + dropout, runs `TSTEncoder`, and reshapes to `[bs, 48, 20, 128]`.
  - **Heads, Patching & Masking**:
    - `create_patch(xb, patch_len=20, stride=20)`: unfolds `[bs, 400, 48]` into `[bs, 20, 48, 20]`.
    - `random_masking(xb, mask_ratio)`: randomly selects `len_keep = int(L * (1 - mask_ratio))` (`12` of `20` patches at `mask_ratio=0.4`) per sample & channel, zeroes out the remaining `8` patches, and returns `(x_masked, x_kept, mask, ids_restore)`.
    - `PretrainHead`: `Dropout(0.0)` + `Linear(128, 20)` + permute back to `[bs, 20, 48, 20]`.
    - `ClassificationHead`: `mean(dim=2)` over patches (`[bs, 48, 128]`) → `Flatten(1)` (`[bs, 6144]`) → `Linear(6144, 17)`.
  - **`PatchTSTSSL` & `PatchTSTClassifier`**: Wraps encoder + `PretrainHead` (computing MSE strictly over masked patches `(loss * mask).sum() / mask.sum()`) and encoder + `ClassificationHead` for downstream evaluation.
  - Instantiates `ssl_model` on `CFG.DEVICE` and prints parameter counts.
- **Observed Output**:
  ```text
  PatchTST SSL parameters : 664,084
  Encoder parameters : 661,508
  ```
- **How to read & relate this output**: Confirms the lightweight transformer backbone (`661,508` encoder params + `2,576` `PretrainHead` params = `664,084` total trainable SSL parameters). Note that `BatchNorm1d` inside `TSTEncoderLayer` operates across `bs * 48` channel-instances in `fp16` during `autocast`, which makes it sensitive to large initial gradients/inputs.

---

### Cell 11 (Markdown) — Section Header: `§5 Augmentation`
- **What this cell does**: Renders `## §5 Augmentation`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces batch augmentation in Cell 12.

---

### Cell 12 (Code, `exec=6`) — `augment_batch` Function
- **What this cell does**:
  - Defines `augment_batch(x: Tensor) -> Tensor` applied to each training batch during SSL pretraining:
    1. Adds Gaussian noise (`std = 0.05`).
    2. Multiplies each sample by a random uniform global scale in `[0.8, 1.2]`.
    3. Rolls each sample along the time dimension by a random integer shift in `[-10, +10]` samples (`±5 ms`) created on `x.device`.
    4. With probability `0.5`, applies per-channel amplitude jitter `1.0 + (U(0, 1) - 0.5) * 0.2` (`[0.9, 1.1]`).
  - Prints active augmentation and masking settings.
- **Observed Output**:
  ```text
  Augmentation: noise=0.05, scale=[0.8,1.2], shift=+/-10, jitter p=0.5
  Mask ratio : 0.4 (8/20 patches masked per channel)
  ```
- **How to read & relate this output**: Unlike `pt2`, there is no amplitude clamping (`torch.clamp`) and the noise/scale/jitter magnitudes are substantially higher. Combined with `SSL_LR=1e-3` and no LR warmup under `fp16` AMP, this contributes to numeric overflow after Epoch 1 in Cell 14.

---

### Cell 13 (Markdown) — Section Header: `§6 SSL pretraining`
- **What this cell does**: Renders `## §6 SSL pretraining`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Precedes the SSL dataset, trainer, execution, and curve plot in Cell 14.

---

### Cell 14 (Code, `exec=7`) — `SSLDataset`, `LabeledDataset`, `SSLTrainer`, Training Execution & Loss Plot
- **What this cell does**:
  - Defines `SSLDataset` (converts `float16` windows to `float32` tensors per item), `LabeledDataset`, and `_worker_init_fn`.
  - Defines `SSLTrainer`:
    - Uses `AdamW(lr=1e-3, weight_decay=1e-4)`, `CosineAnnealingLR(T_max=150, eta_min=1e-6)`, `GradScaler` (`USE_AMP=True`), gradient clipping (`1.0`), and gradient accumulation (`GRAD_ACCUM=1`).
    - Supports resuming from `patchtst_ssl_latest.pt` (saved every `5` epochs), saves `patchtst_ssl_best.pt` (encoder weights only) whenever `vl < best_loss`, and saves `patchtst_ssl_emergency.pt` on `KeyboardInterrupt`/`RuntimeError`.
    - **Missing NaN protection**: Does not check `math.isfinite(loss.item())`, so any `NaN` batch updates or corrupts training metrics and overwrites subsequent checkpoints.
  - Fits `ssl_trainer` on `(X_train, X_val)` and plots train vs validation Masked MSE loss (`ssl_pretraining_curve.png`).
- **Observed Output**:
  - Console logs (`1` plot image emitted, `imgs=1`, `errs=[]`):
  ```text
  [FRESH] No checkpoint found — starting from epoch 1.
  SSL Pretraining mask=0.4 epochs=150 patience=15 AMP=True fp16_data=True
    Epoch   1 train=0.325770 val=0.262690 [best=0.262690 patience=0/15]
    [CKPT] Saved latest checkpoint at epoch 5
    [CKPT] Saved latest checkpoint at epoch 10
    Epoch  10 train=nan val=nan [best=0.262690 patience=9/15]
    ...
    Epoch 100 train=nan val=nan [best=0.262690 patience=99/15]
    Early stop at epoch 100
    Done. Wall=6721.2s Best val_loss=0.262690
  <Figure size 900x400 with 1 Axes>
  ```
  - **Plot inspection**: The rendered figure (`PatchTST SSL -- Pretraining Loss (90/10 split)`) shows a blank grid spanning x-axis `0.95` to `1.05` (`Epoch 1.00` only) because every epoch from `2` to `100` produced `nan`, leaving only a single finite point without line segments or point markers.
- **How to read & relate this output**: SSL training collapsed into `nan` immediately after Epoch 1 (between Epoch 2 and 10) due to `fp16` overflow under `lr=1e-3`, un-clamped augmentations, and `BatchNorm1d`. Because `SSL_MIN_EPOCHS=100` prevented early stopping until Epoch 100, the GPU spent `6,721.2 s` (~`1 h 52 m`) running `NaN` forward/backward passes. Crucially, `nan < 0.262690` evaluated to `False`, so `patchtst_ssl_best.pt` kept the **1-epoch** encoder (`val=0.262690`), allowing Cell 16 to extract finite (though severely undertrained) features!

---

### Cell 15 (Markdown) — Section Header: `## 7 Downstream evaluation`
- **What this cell does**: Renders `## 7 Downstream evaluation` (note missing `§` symbol compared to `pt2`).
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces frozen feature extraction and linear/shallow classifier probing in Cell 16.

---

### Cell 16 (Code, `exec=8`) — Frozen Feature Extraction, Linear Probe & Shallow Heads
- **What this cell does**:
  - Defines `load_frozen_encoder()` to load `patchtst_ssl_best.pt` (from Epoch 1) and freeze all parameters.
  - Defines `extract_features()` to run `encoder` in `eval()` + `autocast`, mean-pool across the `20` patches (`enc_out.mean(dim=2)`), and flatten `[bs, 48, 128]` into `6,144`-dimensional feature vectors.
  - Extracts `F_train`, `F_val`, `F_test`, standardizes them via `StandardScaler` fit on `F_train`, and applies `np.nan_to_num(..., nan=0.0, posinf=0.0, neginf=0.0)`.
  - Trains five downstream classifiers on `(F_train_sc, y_train)` and evaluates on `(F_test_sc, y_test)`:
    1. **Linear Probe**: `LogisticRegression(max_iter=2000, C=1.0, solver='lbfgs', multi_class='multinomial')`.
    2. **MLP (frozen)**: `MLPClassifier(hidden_layer_sizes=(256, 128), max_iter=200, early_stopping=True)`.
    3. **SVM (frozen)**: `SVC(C=1.0, kernel='rbf', probability=True, decision_function_shape='ovr')`.
    4. **DT (frozen)**: `DecisionTreeClassifier(max_depth=15)`.
    5. **RF (frozen)**: `RandomForestClassifier(n_estimators=200, max_depth=20)`.
- **Observed Output**:
  ```text
  Extracting frozen features (mean-pool, 90/10 split)...
  Feature dim : 6,144 | Time : 38.7s
  [NaN guard] No NaN/Inf detected — encoder output is clean.
  -- Linear Probe --
  ConvergenceWarning: lbfgs failed to converge (status=1): STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT.
    Linear Probe Accuracy: 0.1524 (train=1627.7s infer=126.4ms)
    MLP (frozen)         acc=0.2601 train=276.2s infer=82.1ms
    SVM (frozen)         acc=0.1441 train=18476.5s infer=916828.6ms
    DT (frozen)          acc=0.1055 train=551.9s infer=12.3ms
    RF (frozen)          acc=0.1789 train=361.6s infer=148.7ms
  ```
- **How to read & relate this output**:
  - Feature extraction succeeded in `38.7 s` with zero `NaN`s because `patchtst_ssl_best.pt` retained Epoch 1's finite weights.
  - The high feature dimensionality (`6,144` dims × `35,486` training samples) made `lbfgs` fail to converge within `2000` iterations (`1,627.7 s`) and caused `SVC(probability=True)` (which performs internal 5-fold cross-validation / Platt scaling) to take **`18,476.5 s` (5.13 hours)** to fit and **`916.8 s` (15.3 minutes)** to predict—motivating SVM removal and switching to `saga` in `pt2`.
  - Low test accuracies (`0.1055`–`0.2601`) reflect both the **1-epoch undertrained SSL encoder** and the **chronological 90/10 test-set gesture shift** (where `test` only contains late gestures `G28`–`G29`).

---

### Cell 17 (Markdown) — Section Header: `## 8 Full fine-tune`
- **What this cell does**: Renders `## 8 Full fine-tune`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces end-to-end supervised fine-tuning in Cell 18.

---

### Cell 18 (Code, `exec=9`) — `DownstreamTrainer`, End-to-End Fine-Tuning & Crash (`FileNotFoundError`)
- **What this cell does**:
  - Defines `DownstreamTrainer`: trains `PatchTSTClassifier` (`ft_enc` unfrozen + `Linear(6144, 17)` head) with `AdamW(lr=5e-4, weight_decay=1e-4)`, `CrossEntropyLoss`, `CosineAnnealingLR(T_max=150, eta_min=1e-6)`, `GradScaler(enabled=True)`, and `clip_grad_norm_(1.0)`.
  - Saves `patchtst_ft_best.pt` whenever `vl_l < best_vl`, and `patchtst_ft_latest.pt` every `5` epochs.
  - After `fit()`, calls `torch.load(CFG.CKPT_DIR / 'patchtst_ft_best.pt', ...)`, evaluates `predict_classifier` on `X_test`, compares against `lp_acc`, and plots loss/accuracy curves (`downstream_learning_curves.png`).
- **Observed Output**:
  ```text
  [FRESH] No FT checkpoint — starting fine-tune from epoch 1.
  Fine-tuning PatchTST end-to-end (AMP fp16)...
    Epoch   1 tr=nan/0.4240 vl=nan/0.0596 [best=inf pat=1/20]
    [CKPT] FT checkpoint saved at epoch 5
    [CKPT] FT checkpoint saved at epoch 10
    Epoch  10 tr=nan/0.0597 vl=nan/0.0596 [best=inf pat=10/20]
    ...
    Epoch 100 tr=nan/0.0597 vl=nan/0.0596 [best=inf pat=100/20]
    Early stop at epoch 100
    Done. Wall=6571.5s
  ---------------------------------------------------------------------------
  FileNotFoundError: [Errno 2] No such file or directory: '/kaggle/working/ckpts_patchtst_ssl/patchtst_ft_best.pt'
  ```
- **How to read & relate this output**:
  - Fine-tuning diverged inside **Epoch 1** (`tr=nan/0.4240`, meaning early batches produced finite predictions before weights overflowed to `NaN`, dropping Epoch 1 val accuracy to `0.0596` and Epoch 2+ train/val accuracy to `0.0597`/`0.0596`—the frequency of class `0`/`G13` because `argmax(NaN)` returns `0`).
  - Because `vl_l` was `nan` on every epoch, `vl_l < best_vl` (`nan < inf`) was never `True`, so **`patchtst_ft_best.pt` was never saved**.
  - After running `100` epochs (`6,571.5 s` ≈ `1 h 49 m`) until `FT_MIN_EPOCHS = 100`, `torch.load(... / 'patchtst_ft_best.pt')` threw `FileNotFoundError`, halting Papermill execution (`exception: true`) before `Cells 19–27`.

---

### Cell 19 (Markdown) — Section Header: `§9 Embedding analysis`
- **What this cell does**: Renders `## §9 Embedding analysis`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces 2D embedding visualization and silhouette scoring in Cell 20.

---

### Cell 20 (Code, `exec=None`) — Unexecuted Silhouette Score & PCA / t-SNE / UMAP Projections
- **What this cell does**: *(Did not execute due to Cell 18 crash.)* Subsamples up to `3,000` normalized test embeddings (`F_test_sc`), computes Euclidean `silhouette_score` (on up to `5,000` samples), runs `PCA(n_components=2)`, `TSNE(n_components=2, perplexity=40, n_iter=1000)`, and `UMAP(n_components=2, n_neighbors=30, min_dist=0.1)` if `HAS_UMAP` is `True`, and plots side-by-side scatter plots saved to `embedding_analysis.png`.
- **Observed Output**: None (`exec=None`, unexecuted).
- **How to read & relate this output**: Skipped when execution aborted in Cell 18; this cell completes cleanly in [`ssl-patchtst-90-10-pt2.ipynb`](./ssl-patchtst-90-10-pt2.ipynb).

---

### Cell 21 (Markdown) — Section Header: `§10 Metrics & results log`
- **What this cell does**: Renders `## §10 Metrics & results log`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces final metric aggregation, confusion matrices, k-NN, label-efficiency curves, and JSON/CSV logging in Cell 22.

---

### Cell 22 (Code, `exec=None`) — Unexecuted Final Metrics, Confusion Matrices, k-NN, Label Efficiency & JSON Export
- **What this cell does**: *(Did not execute due to Cell 18 crash.)*
  - Defines `compute_metrics()` (overall accuracy, per-class accuracy, macro precision/recall/F1, macro OvR ROC-AUC, train/test timing) across `Linear Probe`, all `shallow_results`, and `Full Fine-Tune`, printing and saving `method_comparison_90_10.csv`.
  - Plots confusion matrices for `Linear Probe`, `Full Fine-Tune`, and `RF (frozen)` (`confusion_matrices.png`).
  - Evaluates Euclidean `KNeighborsClassifier` for `k ∈ {1, 5, 20}` on `F_train_sc` → `F_test_sc`.
  - Runs a label-efficiency sweep (`1%`, `5%`, `10%`, `25%`, `50%` stratified subsets of `F_train_sc + F_val_sc`) with `LogisticRegression(max_iter=500, solver='lbfgs')`.
  - Writes `patchtst_results_90_10.json` and prints worst-3 / best-3 per-class accuracies.
- **Observed Output**: None (`exec=None`, unexecuted).
- **How to read & relate this output**: Never reached because `ft_pred` and `ft_proba` from Cell 18 were not produced.

---

### Cell 23 (Markdown) — Section Header: `Added: Global Leakage-Safe 90/10 Split (Non Subject-wise)`
- **What this cell does**: Renders `## 🔧 Added: Global Leakage-Safe 90/10 Split (Non Subject-wise)`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Marks four appended utility cells (Cells 24–27) proposing an alternative global (non subject-wise) time-split pipeline.

---

### Cell 24 (Code, `exec=None`) — Utility Function: `global_time_split`
- **What this cell does**: *(Not executed.)* Defines `global_time_split(X, y, test_frac=CFG.TEST_FRAC, gap=128)`, which cuts concatenated time-series arrays at `split = int(N * (1 - test_frac))` and drops a `±128`-sample guard buffer (`X[:split-gap]`, `X[split+gap:]`) to avoid boundary leakage.
- **Observed Output**: None (`exec=None`).
- **How to read & relate this output**: Standalone helper definition; not invoked anywhere in the active pipeline. Note that if `X` concatenates subjects sequentially, `X[split+gap:]` would isolate only the last ~2–3 subjects rather than sampling across all 22 subjects.

---

### Cell 25 (Code, `exec=None`) — Utility Function: `load_all_subjects`
- **What this cell does**: *(Not executed.)* Defines `load_all_subjects(subject_ids)` to read cached `subj_XX_exB.npz` files and concatenate `d['emg']` and `d['labels']` across subjects. *(Omits `d['acc']`.)*
- **Observed Output**: None (`exec=None`).
- **How to read & relate this output**: Companion helper for Cell 26; left unexecuted.

---

### Cell 26 (Code, `exec=None`) — Utility Function: `prepare_global_data`
- **What this cell does**: *(Not executed.)* Defines `prepare_global_data(subject_ids)` calling `load_all_subjects`, `global_time_split`, `build_windows(X_tr, y_tr)`, `build_windows(X_te, y_te)`, and `StandardScaler` fit on flattened training windows. *(Note: calls undefined global `build_windows(X, y)` instead of `subject_loader.build_windows(subjects, n_acc_ch)`, so calling it without adding a wrapper raises `NameError`.)*
- **Observed Output**: None (`exec=None`).
- **How to read & relate this output**: Draft helper function that was never wired into the main notebook execution.

---

### Cell 27 (Code, `exec=None`) — Commented Usage Example for `prepare_global_data`
- **What this cell does**: *(Not executed.)* Contains only commented-out example lines (`# subject_ids = list(range(1, CFG.N_SUBJECTS+1))` and `# X_train, X_test, y_train, y_test = prepare_global_data(subject_ids)`). *(Note: `CFG` defines `SUBJECTS`, not `N_SUBJECTS`.)*
- **Observed Output**: None (`exec=None`).
- **How to read & relate this output**: Placeholder example concluding the notebook.

---

## 4. Important Notes, Caveats & Gotchas

1. **AMP (`fp16`) `NaN` Divergence in SSL & Fine-Tuning**:
   - `USE_AMP=True` paired with `BatchNorm1d` inside `TSTEncoderLayer`, `SSL_LR=1e-3`, `FT_LR=5e-4`, zero LR warmup, and un-clamped augmentations (`AUG_NOISE_STD=0.05`) caused `float16` overflow immediately after SSL Epoch 1 (`Cell 14`) and during Fine-Tune Epoch 1 (`Cell 18`).
   - Because `SSL_MIN_EPOCHS=100` and `FT_MIN_EPOCHS=100` blocked early stopping until Epoch 100, the notebook wasted ~3.7 hours training on `NaN`s before crashing with `FileNotFoundError` in `Cell 18` (because `patchtst_ft_best.pt` was never written when `val_loss` was `NaN`).
2. **Chronological Tail Split Leakage vs. Class-Distribution Shift (`Cell 8`)**:
   - Splitting each subject at `cut = int(T * 0.90)` **before** windowing successfully prevents window-overlap leakage, **but** in NinaPro DB7 Exercise B gestures `13`–`29` are performed sequentially in time (repetitions 1–6 of `G13`, then `G14`, ..., ending with `G28` and `G29`).
   - Consequently, taking the **final 10% in time** (`sig[cut:]`) places **only late gestures (`G28`, `G29`)** into `X_test` while leaving `X_train` without (or with almost no) `G29` samples—while `X_val` (stratified from `sig[:cut]`) covers `G13`–`G28`. A truly leakage-free **and** class-balanced EMG evaluation should split **by trial/repetition index** (e.g., `rerepetition` 1–5 train, repetition 6 test) or per-gesture-block rather than cutting the tail 10% of the entire exercise.
3. **Header vs. Code Stride Mismatch**:
   - Cell 0 states `100 ms stride (50 % overlap)`, whereas Cell 4 (`STEP_MS=200`, `STEP_SAMPLES=400`) and Cell 7 implement `0%` overlap (`200 ms` stride). This yields `43,800` total windows (`35,486` train / `3,943` val / `4,371` test) instead of the `87,614` 50%-overlapped windows used in other `CSE475_ML` notebooks.
4. **High-Dimensional (`6,144`-dim) Frozen Features & SVM Bottleneck**:
   - Setting `SHARED_EMBEDDING=False` and flattening `(48, 128)` rather than global-averaging channels creates `6,144`-dimensional embeddings. Fitting `SVC(probability=True)` on `35,486 × 6,144` vectors consumed `18,476.5 s` (**5.13 hours**) and `lbfgs` Logistic Regression hit `max_iter=2000` in `1,627.7 s`.
5. **Hardcoded Kaggle Paths & Compute Requirements**:
   - Paths target `/kaggle/input` and `/kaggle/working`; running locally requires adjusting `CFG.KAGGLE_INPUT` and `CFG.KAGGLE_WORKING` and having a CUDA GPU (full run took `36,524.78 s` ≈ 10.15 hours on an NVIDIA Tesla T4).
6. **Buggy Unexecuted Helpers (Cells 24–27)**:
   - `prepare_global_data` calls a nonexistent `build_windows(X, y)` signature, `load_all_subjects` drops `acc`, and Cell 27 references nonexistent `CFG.N_SUBJECTS`.

---

## 5. Summary of Results & Related Files

### Observed Results Summary (`ssl-patchtst-90-10-pt1.ipynb`)

| Stage / Probe | Accuracy | Train Time (s) | Infer Time (ms) | Status / Notes |
| :--- | :---: | :---: | :---: | :--- |
| **SSL Pretraining (`Cell 14`)** | — | `6,721.2` | — | Best finite `val_loss = 0.262690` at **Epoch 1**; Epochs `2–100` all `nan` |
| **Linear Probe (`lbfgs`, frozen)** | `0.1524` | `1,627.7` | `126.4` | Epoch-1 encoder (`6,144`-dim); `ConvergenceWarning` at 2,000 iters |
| **MLP (frozen `(256, 128)`)** | `0.2601` | `276.2` | `82.1` | Highest accuracy among executed probes in `pt1` |
| **SVM (RBF, frozen)** | `0.1441` | `18,476.5` | `916,828.6` | ~5.13 h fit + 15.3 min infer (`probability=True`) |
| **Decision Tree (frozen)** | `0.1055` | `551.9` | `12.3` | `max_depth=15` |
| **Random Forest (frozen)** | `0.1789` | `361.6` | `148.7` | `200` trees, `max_depth=20` |
| **Full Fine-Tune (`Cell 18`)** | *Failed* | `6,571.5` | — | `tr`/`vl` loss `nan` from Epoch 1; crashed (`FileNotFoundError` on `patchtst_ft_best.pt`) |
| **Cells `19–27` (UMAP/k-NN/JSON)** | *Not run* | — | — | Skipped after Cell 18 exception |

### Related Files
- **Follow-up Stabilized Run**: [`ssl-patchtst-90-10-pt2.ipynb`](./ssl-patchtst-90-10-pt2.ipynb) | [`ssl-patchtst-90-10-pt2.md`](./ssl-patchtst-90-10-pt2.md)
- **Folder Note**: [`readme.mb`](./readme.mb)
- **Task 4 Comparative SSL Report**: [`../report.md`](../report.md)
- **Sibling SSL Backbone Notebooks (`90:10` split)**:
  - ResNet1D: [`SimCLRv1(90_10).ipynb`](../SSL_With_ResNet1D/SimCLRv1(90_10).ipynb), [`SimCLRv2(90_10).ipynb`](../SSL_With_ResNet1D/SimCLRv2(90_10).ipynb), [`BYOL(90_10).ipynb`](../SSL_With_ResNet1D/BYOL(90_10).ipynb), [`TNC(90_10).ipynb`](../SSL_With_ResNet1D/TNC(90_10).ipynb)
  - DNN: [`SimCLRv1_DNN_(90_10).ipynb`](../SSL_With_DNN/SimCLRv1_DNN_(90_10).ipynb), [`SimCLRv2_DNN_(90_10).ipynb`](../SSL_With_DNN/SimCLRv2_DNN_(90_10).ipynb), [`BYOL_DNN_(90_10).ipynb`](../SSL_With_DNN/BYOL_DNN_(90_10).ipynb), [`TNC_DNN_(90_10).ipynb`](../SSL_With_DNN/TNC_DNN_(90_10).ipynb)
  - Custom CNN: [`SimCLRv1_CustomCNN_(90_10).ipynb`](../SSL_With_CustomCNN/SimCLRv1_CustomCNN_(90_10).ipynb), [`SimCLRv2_CustomCNN_(90_10).ipynb`](../SSL_With_CustomCNN/SimCLRv2_CustomCNN_(90_10).ipynb), [`BYOL_CustomCNN_(90_10).ipynb`](../SSL_With_CustomCNN/BYOL_CustomCNN_(90_10).ipynb), [`TNC_CustomCNN_(90_10).ipynb`](../SSL_With_CustomCNN/TNC_CustomCNN_(90_10).ipynb)
