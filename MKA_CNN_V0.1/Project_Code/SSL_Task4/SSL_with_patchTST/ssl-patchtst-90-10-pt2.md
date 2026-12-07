# Study Notes: `ssl-patchtst-90-10-pt2.ipynb`

| Property | Value |
| :--- | :--- |
| **Notebook** | [`ssl-patchtst-90-10-pt2.ipynb`](./ssl-patchtst-90-10-pt2.ipynb) |
| **Folder** | `Project_Code/SSL_Task4/SSL_with_patchTST/` |
| **Dataset / Task** | NinaPro DB7 — Exercise B (`G13`–`G29`, 17 hand/wrist gesture classes), 22 subjects (`Subject_1`–`Subject_22`), 48 channels (`12` sEMG @ `2000` Hz + `36` ACC upsampled from `148` Hz to `2000` Hz), `200 ms` (`400`-sample) windows |
| **Model / Backbone & SSL Method** | `PatchTST` (`PatchTSTEncoder`, `d_model=128`, `n_heads=8`, `n_layers=4`, `d_ff=256`, `patch_len=20`, `patch_stride=20` → `20` patches/channel, Channel-Independent mode `SHARED_EMBEDDING=False`, `BatchNorm`, `res_attention=True`, `664,084` SSL parameters / `661,508` encoder parameters) trained via **Masked Patch Reconstruction** (`MASK_RATIO=0.4`, `8/20` patches masked per channel, MSE on masked patches) |
| **Evaluation Split / Protocol** | Per-subject chronological 90/10 **split-before-windowing** (`sig[:cut]` for train+val, `sig[cut:]` for test, `STEP_SAMPLES=400` / 0% overlap) + inner `90/10` stratified train/val split (`35,486` train / `3,943` val / `4,371` test windows); `ChannelNormalizer` z-score fit on train windows only |
| **Total Cells** | `28` (`Cell 0` to `Cell 27`: `13` Markdown cells, `15` Code cells; all code cells executed `exec=1`–`15`, `exception=null`) |
| **Execution Environment** | Kaggle Notebook (`nvidiaTeslaT4` GPU, CUDA enabled, Internet enabled, Python `3.12.12`, Papermill `2.7.0`, run `2026-04-03T16:45:35Z` to `2026-04-03T23:52:24Z`, total duration `25,609.03 s` ≈ `7 h 07 m`) |

---

## 1. Purpose of the Notebook

`ssl-patchtst-90-10-pt2.ipynb` is the stabilized, completed follow-up run of the **Patch Time Series Transformer (`PatchTST`) Self-Supervised Learning (SSL)** pipeline on **NinaPro DB7 Exercise B** (`90/10` split). It resides inside [`Project_Code/SSL_Task4/`](../report.md) of the `CSE475_ML` capstone project, where CNN/MLP contrastive and predictive SSL baselines (`SimCLRv1`, `SimCLRv2`, `BYOL`, `TNC` with `ResNet1D`, `DNN`, and `CustomCNN`) are benchmarked alongside this transformer-based masked autoencoding experiment.

This notebook was created specifically to fix the mixed-precision (`AMP` fp16) `NaN` divergence and runtime bottlenecks observed in [`ssl-patchtst-90-10-pt1.ipynb`](./ssl-patchtst-90-10-pt1.ipynb):
1. Lowering learning rates (`SSL_LR: 1e-3 → 3e-4`, `FT_LR: 5e-4 → 1e-4`) and adding linear warmup (`5` SSL epochs, `3` FT epochs).
2. Tightening gradient clipping (`1.0 → 0.5`), moving batch augmentations to `fp32` with reduced perturbation ranges and `[-10, 10]` clamping, and adding `math.isfinite()` batch/checkpoint guards.
3. Switching `LogisticRegression` from `lbfgs` (`max_iter=2000`) to `saga` (`max_iter=5000`, `tol=1e-3`), dropping `SVC` (which took >5 hours on `6,144`-dim features), and adding a fallback to `patchtst_ft_latest.pt` if `patchtst_ft_best.pt` is missing.

### Main Outcome & Takeaway
- **SSL Pretraining succeeded cleanly**: With zero `NaN` batches across all `80` epochs (`6,448.9 s`), training Masked MSE dropped from `0.427185` (Epoch 1) to `0.211409` (Epoch 80), reaching best `val_loss = 0.254321` around Epoch 7.
- **Downstream evaluation ran to completion** (all `28` cells executed without uncaught errors), producing embedding visualizations (`Silhouette = 0.0418`, `PCA` 2D variance = `61.6%`), frozen probe metrics (`MLP` `0.2523`, `k=1` k-NN `0.2141`, `RF` `0.1778`, `DT` `0.1034`, `Linear Probe` `0.0876`), label-efficiency curves (`0.0641` at 1% → `0.1450` at 50%), and JSON/CSV exports.
- **Crucial diagnostic discoveries**:
  1. **Chronological tail split class mismatch**: Because Exercise B gestures (`G13`→`G29`) are recorded in chronological order inside each subject's `.mat` files, cutting the last `10%` of raw samples (`sig[cut:]`) places **only `G28` and `G29`** into `X_test` while leaving `G29` unrepresented in training (`G29` test recall = `0.000` across every frozen model).
  2. **Silent validation-NaN bug during fine-tuning (`Cell 18`)**: Although fine-tuning climbed to `val_acc = 0.6911` at Epoch 10 (peaking near ~`0.72` around Epoch 14), at Epoch 15 validation collapsed to `vl_l = 0.0000 / vl_a = 0.0596`. Because `_run_epoch` skipped non-finite batch losses without skipping the denominator `total += len(yb)`, all-`NaN` validation batches averaged to `0.0 / 3943 = 0.0000`, tricking `_math.isfinite(vl_l) and vl_l < best_vl` into saving that broken Epoch 15 checkpoint as `patchtst_ft_best.pt` (`0.0000` test accuracy).

---

## 2. Required Resources & Prerequisites (To Understand Every Cell & Output)

### Python Libraries & Frameworks
- **PyTorch (`torch`, `torch.nn`, `torch.nn.functional`, `Dataset`, `DataLoader`, `AdamW`, `CosineAnnealingLR`)**: Implements the custom `PatchTST` transformer layers (`ScaledDotProductAttention`, `MultiheadAttention`, `TSTEncoderLayer`, `TSTEncoder`), masked reconstruction pretraining (`PatchTSTSSL`), downstream classification (`PatchTSTClassifier`), and GPU training loops.
- **PyTorch Automatic Mixed Precision (`torch.amp.GradScaler`, `torch.amp.autocast`)**: Executes forward passes in `fp16` on CUDA Tensor Cores while maintaining `fp32` master weights and dynamically scaling gradients via `GradScaler`.
- **SciPy (`scipy.io.loadmat`, `scipy.signal.resample_poly`) & `math.gcd`**: Parses NinaPro MATLAB `.mat` files and polyphase-resamples `148 Hz` accelerometer streams to `2000 Hz` so all `48` channels are time-aligned.
- **NumPy (`numpy`) & Pandas (`pandas`)**: Manages compressed `.npz` per-subject caching, sliding-window creation (`float16`), train-only channel z-score standardization, and summary CSV export.
- **scikit-learn (`StratifiedShuffleSplit`, `StandardScaler`, `LogisticRegression`, `MLPClassifier`, `DecisionTreeClassifier`, `RandomForestClassifier`, `KNeighborsClassifier`, `PCA`, `TSNE`, `silhouette_score`, classification metrics)**: Runs inner validation splitting, feature normalization, linear/shallow/k-NN probes, dimensionality reduction, and confusion-matrix/macro metrics.
- **Optional & Visualization Packages (`einops`, `timm`, `umap-learn`, `thop`, `matplotlib`, `seaborn`, `tqdm.auto`)**: Installed quietly in Cell 2 (`umap-learn` enables 2D UMAP projections via `HAS_UMAP=True`; `matplotlib` and `seaborn` render curves, scatter plots, and confusion matrices).

### Dataset & Domain Concepts
- **NinaPro DB7 — Exercise B (`G13`–`G29`)**: Public surface EMG + accelerometer hand/wrist gesture benchmark with `22` subjects (`Subject_1` through `Subject_22`). Exercise B contains `17` hand/wrist movements (`restimulus` `13`–`29`, zero-indexed to `0`–`16` as `G13`–`G29`); rest (`0`) and other exercises are filtered out.
- **48 Multimodal Channels (`12` sEMG + `36` ACC)**:
  - **12 sEMG channels** sampled at `2000 Hz` capturing forearm electrical muscle activity.
  - **36 Accelerometer channels** (tri-axial accelerometers across 12 sensors, native `148 Hz` → upsampled to `2000 Hz`) capturing hand/forearm orientation and motion.
- **Non-Overlapping Sliding Windows (`WIN_MS=200`, `STEP_MS=200`)**:
  - Each window contains `400` samples (`200 ms` at `2000 Hz`) with a stride of `400` samples (`0%` overlap). Each `(48, 400)` window is labeled by majority vote (`np.bincount(...).argmax()`) over its `400` sample labels.
- **Split-Before-Windowing (`90/10`)**:
  - Per subject, raw concatenated recordings `(T, 48)` are cut at `cut = int(T * 0.90)` **prior to windowing**: `sig[:cut]` creates `39,429` train+val windows (stratified `90/10` into `35,486` train + `3,943` val), and `sig[cut:]` creates `4,371` test windows.
  - Because subjects perform gestures sequentially (`G13` → `G29`), cutting the final 10% in time isolates `G28` and `G29` in `test` while starving training of `G29`.
- **PatchTST Architecture & Masked Patch SSL**:
  - Converts each `(48, 400)` window into `20` non-overlapping temporal patches of length `20` (`[bs, 20, 48, 20]`).
  - **Channel Independence (`SHARED_EMBEDDING=False`)**: Applies `48` separate `Linear(20, 128)` projections (`W_P[i]`), adds learnable positional embeddings `W_pos` (`[20, 128]`), and passes `[bs*48, 20, 128]` through `4` `TSTEncoderLayer` blocks (`8` heads, residual attention scores `res_attention=True`, `BatchNorm1d`, GELU FFN `d_ff=256`).
  - **Masked Pretext Task**: `random_masking` masks `40%` (`8/20`) of patches per channel with zeros. `PretrainHead` (`Linear(128, 20)`) reconstructs masked patches from encoder representations using Masked MSE loss.
- **Downstream Evaluators**:
  - **Frozen Embeddings (`6,144` dims)**: Mean-pooling encoder outputs across the `20` patches (`[bs, 48, 128]`) and flattening across all `48` channels (`48 × 128 = 6,144`), standardized on `F_train`.
  - **Linear Probe (`LogisticRegression`, `saga`)**, **MLP `(256, 128)`**, **Decision Tree (`max_depth=15`)**, **Random Forest (`200` trees, `max_depth=20`)**, **Euclidean k-NN (`k=1, 5, 20`)**, **Label Efficiency (`1%`–`50%`)**, and **Full End-to-End Fine-Tuning (`PatchTSTClassifier`)**.

### Evaluation Metrics & Output Reading Concepts
- **Masked MSE Loss**: Mean squared reconstruction error computed exclusively on the `40%` masked patches. Healthy convergence shows smooth decay on training and stabilization on validation.
- **Accuracy, Macro Precision / Recall / F1, and OvR ROC-AUC**: In Cell 22, Precision/Recall/F1 use `average='macro'` (equal weight per class present in `y_true ∪ y_pred`). Note that `roc_auc_score(..., multi_class='ovr')` returns `None` (`N/A`) whenever `y_true` omits classes present in the `17`-column probability matrix.
- **Confusion Matrix (`confusion_matrix(y_test, pred)`)**: Scikit-learn sizes the matrix to the union of labels appearing in `(y_test, pred)`. When `y_test` has only 2 classes (`G28`, `G29`) and `ft_pred` predicts only 1 class (`0`), the matrix is `3 × 3` rather than `17 × 17`—so passing 17 `CLASS_NAMES` tick labels shifts axis labels onto the first 3 ticks (`G13`, `G14`, `G15`) in the heatmap.
- **Silhouette Score & 2D Manifolds (`PCA`, `t-SNE`, `UMAP`)**: Silhouette score near `0` (`0.0418`) indicates poor separation between gesture classes in frozen feature space, while distinct sub-clusters in `t-SNE`/`UMAP` reveal whether representations group by **subject** rather than **gesture**.

### Helpful External Reference Links
- [PatchTST Paper — *A Time Series is Worth 64 Words* (Nie et al., ICLR 2023)](https://arxiv.org/abs/2211.14730)
- [PyTorch `torch.nn` & `BatchNorm1d` Documentation](https://pytorch.org/docs/stable/nn.html)
- [PyTorch Automatic Mixed Precision (`torch.amp`) Guide](https://pytorch.org/docs/stable/amp.html)
- [PyTorch `CosineAnnealingLR` Documentation](https://pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.CosineAnnealingLR.html)
- [SciPy `resample_poly` & MATLAB File I/O (`loadmat`)](https://docs.scipy.org/doc/scipy/reference/signal.html)
- [scikit-learn Metrics (`confusion_matrix`, `roc_auc_score`, `silhouette_score`) & Manifold Learning](https://scikit-learn.org/stable/modules/model_evaluation.html)
- [UMAP Documentation (`umap-learn`)](https://umap-learn.readthedocs.io/)
- [NinaPro DB7 Official Portal](https://ninapro.hevs.ch/instructions/DB7.html)

---

## 3. Complete Cell-by-Cell Explanation & Output Reading Guide

### Cell 0 (Markdown) — Title & AMP NaN-Fix Summary
- **What this cell does**: Titles the notebook `PatchTST SSL — NinaPro DB7 Exercise B *(RESUMED from checkpoint)*` and lists five changes relative to `pt1`: (1) AMP fp16 overflow fix (lower LR, LR warmup, `0.5` grad clip, and claims `cudnn.deterministic=True`), (2) fp32 `augment_batch` with lower noise std, (3) FT best-path fallback to `patchtst_ft_latest.pt`, (4) `math.isfinite(vl_l)` check before saving `best_vl`, and (5) automatic resume from `latest` checkpoints. *(Note: in actual execution on a clean Kaggle container, no prior checkpoints existed, so both trainers started fresh from Epoch 1; also Cell 4 keeps `cudnn.deterministic=False` for speed.)*
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Explains the design intent behind the updated hyperparameters in Cells 4, 12, 14, and 18.

---

### Cell 1 (Markdown) — Section Header: `§0 Installs & imports`
- **What this cell does**: Renders `## §0 Installs & imports`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Precedes dependency setup in Cell 2.

---

### Cell 2 (Code, `exec=1`) — Package Installation & Library Imports
- **What this cell does**:
  - Installs `einops`, `timm`, `umap-learn`, and `thop` silently via `pip`.
  - Configures `%matplotlib inline` and imports Python utilities (`os`, `gc`, `time`, `json`, `warnings`, `math`, `random`, `Path`, `gcd`, `typing`), scientific stack (`numpy`, `pandas`, `scipy.io`, `resample_poly`, `matplotlib.pyplot`, `seaborn`, `tqdm.auto`), PyTorch (`torch`, `nn`, `F`, `Tensor`, `Dataset`, `DataLoader`, `AdamW`, `CosineAnnealingLR`, `GradScaler`, `autocast`), and scikit-learn (`train_test_split`, `StratifiedShuffleSplit`, `StandardScaler`, `LogisticRegression`, `MLPClassifier`, `SVC`, `DecisionTreeClassifier`, `RandomForestClassifier`, `KNeighborsClassifier`, `TSNE`, `PCA`, `label_binarize`, and metrics).
  - Checks `umap` (`HAS_UMAP`) and `thop.profile` (`HAS_THOP`), suppresses warnings, applies `seaborn-v0_8-darkgrid` style with `'husl'` palette, and prints `'Imports OK'`.
- **Observed Output**:
  ```text
  2026-04-03 16:46:18.518780: E external/local_xla/xla/stream_executor/cuda/cuda_fft.cc:467] Unable to register cuFFT factory: ...
  WARNING: All log messages before absl::InitializeLog() is called are written to STDERR
  E0000 ... cuda_dnn.cc:8579] Unable to register cuDNN factory: ...
  E0000 ... cuda_blas.cc:1407] Unable to register cuBLAS factory: ...
  W0000 ... computation_placer.cc:177] computation placer already registered. ... (x4)
  Imports OK
  ```
- **How to read & relate this output**: The XLA/cuFFT/cuDNN/cuBLAS stderr warnings are benign Kaggle container startup messages. `Imports OK` confirms all packages (including `umap-learn`, verified by the 3-panel plot in Cell 20) loaded cleanly (~65 s).

---

### Cell 3 (Markdown) — Section Header: `§1 Configuration`
- **What this cell does**: Renders `## §1 Configuration` summarizing paths, windowing parameters, and split ratio.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces `CFG` in Cell 4.

---

### Cell 4 (Code, `exec=2`) — Path Discovery, Stabilized `CFG`, Seeds & Directories
- **What this cell does**:
  - Defines `_find_kaggle_input()` scanning `/kaggle/input` up to depth `5` for `subject_*` directories, with fallback `/kaggle/input/datasets/rayaanraza1/ninapro-db7`.
  - Defines `CFG`:
    - **Paths**: `CKPT_DIR=/kaggle/working/ckpts_patchtst_ssl`, `DATA_CACHE_DIR=/kaggle/working/cache_patchtst`, `PLOT_DIR=/kaggle/working/plots_patchtst_ssl`, `RESULTS_DIR=/kaggle/working/results_patchtst_ssl`.
    - **Dataset**: `SUBJECTS=1..22`, `EMG_FS=2000`, `ACC_FS=148`, `TARGET_FS=2000`, `EMG_KEY='emg'`, `ACC_KEY='acc'`, `LBL_KEY='restimulus'`, `GESTURE_MIN=13`, `GESTURE_MAX=29` (`N_CLASSES=17`), `EMG_CHANNELS=12`, `ACC_CHANNELS=36` (`N_CHANNELS=48`).
    - **Windowing & Split**: `WIN_MS=200`, `STEP_MS=200` (`WIN_SAMPLES=400`, `STEP_SAMPLES=400`), `TEST_FRAC=0.10`, `VAL_FRAC_OF_TRAIN=0.10`.
    - **PatchTST Architecture**: `PATCH_LEN=20`, `PATCH_STRIDE=20` → `NUM_PATCH=20`, `D_MODEL=128`, `N_HEADS=8`, `N_LAYERS=4`, `D_FF=256`, `DROPOUT=0.1`, `ATTN_DROPOUT=0.0`, `HEAD_DROPOUT=0.0`, `NORM='BatchNorm'`, `RES_ATTENTION=True`, `PRE_NORM=False`, `SHARED_EMBEDDING=False`.
    - **Stabilized Augmentation & SSL**: `MASK_RATIO=0.4`, `AUG_NOISE_STD=0.01`, `AUG_SCALE_LO=0.9`, `AUG_SCALE_HI=1.1`, `AUG_SHIFT_MAX=5`, `AUG_JITTER_PROB=0.3`, `SSL_LR=3e-4`, `SSL_WD=1e-4`, `SSL_WARMUP_EP=5`, `SSL_EPOCHS=150`, `SSL_MIN_EPOCHS=80`, `SSL_PATIENCE=15`, `SSL_BATCH=256`, `SSL_CKPT_EVERY_N=5`, `SSL_GRAD_CLIP=0.5`, `GRAD_ACCUM=1`.
    - **Stabilized Fine-Tuning & Analysis**: `FT_LR=1e-4`, `FT_WD=1e-4`, `FT_WARMUP_EP=3`, `FT_EPOCHS=150`, `FT_MIN_EPOCHS=80`, `FT_PATIENCE=20`, `FT_BATCH=256`, `FT_CKPT_EVERY_N=5`, `FT_GRAD_CLIP=0.5`, `VIZ_SAMPLES=3000`, `KNN_KS=(1, 5, 20)`, `LABEL_FRACS=(0.01, 0.05, 0.10, 0.25, 0.50)`.
    - **Runtime**: `SEED=42`, `DEVICE='cuda'` (when available), `NUM_WORKERS=2`, `USE_AMP=True`.
  - Seeds `random`, `numpy`, and `torch`/`cuda` (`cudnn.benchmark=True`, `cudnn.deterministic=False`), creates output directories, sets `CLASS_NAMES=['G13', ..., 'G29']`, and prints configuration values.
- **Observed Output**:
  ```text
  Device      : cuda
  Data input  : /kaggle/input/datasets/rayaanraza1/ninapro-db7/Dataset
  Split       : 90/10
  SSL LR      : 0.0003  (was 1e-3)
  Aug noise   : 0.01  (was 0.05)
  Grad clip   : 0.5  (was 1.0)
  Warmup ep   : 5
  ```
- **How to read & relate this output**: Confirms CUDA GPU availability and prints the exact numerical stability updates (`LR=3e-4`, `AUG_NOISE_STD=0.01`, `SSL_GRAD_CLIP=0.5`, `5`-epoch warmup) that cure SSL `NaN` divergence in Cell 14. Notice also that `cudnn.deterministic` is intentionally kept `False` for speed (despite Cell 0's note).

---

### Cell 5 (Markdown) — Section Header: `§2 Data loading — pipeline`
- **What this cell does**: Introduces `EMGAccPreprocessor` and `SubjectLoader`. *(Note: retains outdated text stating the split is applied to the full window pool via stratified sampling; Cell 8 actually splits raw per-subject signals chronologically before windowing.)*
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Signals the raw `.mat` preprocessing stage in Cell 6.

---

### Cell 6 (Code, `exec=3`) — `EMGAccPreprocessor`, `SubjectLoader` & Subject Caching
- **What this cell does**:
  - Defines `EMGAccPreprocessor`:
    - Loads `.mat` files with `scipy.io.loadmat` and performs case-insensitive key matching for `emg`, `acc`/`glove`, and `restimulus`/`stimulus`/`label`/`labels`.
    - Resamples `acc` from `148 Hz` to match `len(emg)` via `scipy.signal.resample_poly(acc, up // g, down // g, axis=0)` (`g = gcd(up, 148)`), trimming or zero-padding any 1-sample rounding mismatch.
    - Aligns lengths `n = min(len(emg), len(labels))` and keeps only samples with `13 <= labels <= 29`.
  - Defines `SubjectLoader`:
    - Locates `Subject_1`..`Subject_22`, stacks multiple `.mat` recordings per subject, and writes compressed per-subject `.npz` caches (`subj_XX_exB.npz` storing `emg`, `acc`, `labels`, `n_acc_ch`, `n_rows`). Also includes a `build_windows()` method not called in the main pipeline.
  - Runs `subject_loader.process_all(CFG.SUBJECTS)`.
- **Observed Output**:
  - `tqdm` widget (`22/22`) and per-subject logs:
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
- **How to read & relate this output**: All 22 subjects processed cleanly into `/kaggle/working/cache_patchtst` in ~10.8 minutes, confirming `12` EMG + `36` ACC = `48` aligned channels across ~17.5M total time samples.

---

### Cell 7 (Markdown) — Section Header: `§3 Split-before-windowing + leakage-free 90/10 split`
- **What this cell does**: Explains the `200 ms` (`400`-sample) window length, `200 ms` (`0%` overlap) non-overlapping stride, and the four-step preprocessing order: per-subject `90/10` raw split → independent windowing → inner `90/10` stratified validation split → train-only `ChannelNormalizer`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Sets up the exact windowing and normalization workflow in Cell 8.

---

### Cell 8 (Code, `exec=4`) — Per-Subject Split-Before-Windowing & `ChannelNormalizer`
- **What this cell does**:
  - Defines `split_and_window_subject(sid, train_frac=0.90)`:
    - Loads `subj_XX_exB.npz`, truncates/pads `acc` to `36` channels, concatenates `[emg, acc]` into `(T, 48)`.
    - Cuts raw arrays chronologically at `cut = int(T * 0.90)` into `sig[:cut]` (`train+val`) and `sig[cut:]` (`test`).
    - Windows each chunk independently with `W=400`, `S=400` (`0%` overlap), assigns window labels by majority vote `np.bincount(np.clip(lbls - 13, 0, 16), minlength=17).argmax()`, and transposes each window to `(48, 400)` in `float16`.
  - Aggregates all 22 subjects (`X_train_raw`, `y_train_all`, `X_test_raw`, `y_test`), then applies `StratifiedShuffleSplit(test_size=0.10, random_state=42)` on `train_all` to split `X_tr_raw`/`y_train` from `X_val_raw`/`y_val`.
  - Defines and runs `ChannelNormalizer`: fits per-channel `(1, 48, 1)` mean and std across `X_tr_raw` in `float32`, then normalizes `X_train`, `X_val`, and `X_test` back into `float16`.
- **Observed Output**:
  - `tqdm` progress bar (`22/22`) and per-subject window counts (`Subject 01: train=1,881 test=209`, ..., `Subject 22: train=1,353 test=150`):
  ```text
  train=35,486 val=3,943 test=4,371
  X_train: (35486, 48, 400)  X_val: (3943, 48, 400)  X_test: (4371, 48, 400)
  Normalisation fitted on train only -- no data leakage.
  ```
- **How to read & relate this output**: Produces `43,800` non-overlapping windows (`35,486` train / `3,943` val / `4,371` test) in `float16` with zero shared samples across splits. However, because NinaPro Exercise B progresses sequentially from `G13` to `G29`, slicing `sig[cut:]` (the final `10%` of each subject's timeline) causes `X_test` to contain **only `G28` and `G29`**—as later proven by the embedding scatter plots (Cell 20) and confusion matrices (Cell 22).

---

### Cell 9 (Markdown) — Section Header: `§4 PatchTST architecture (all fixes from v2 applied)`
- **What this cell does**: Renders `## §4 PatchTST architecture (all fixes from v2 applied)`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces the PyTorch `PatchTST` backbone and heads in Cell 10.

---

### Cell 10 (Code, `exec=5`) — `PatchTST` Modules, Masking, SSL & Classifier Models
- **What this cell does**:
  - **Positional Encoding & Helpers**: `_PositionalEncoding` and `positional_encoding` (used with `pe='zeros'`, `learn_pe=True`, creating a trainable `(20, 128)` `W_pos` parameter), `Transpose`, and `get_activation_fn`.
  - **Attention & Transformer Layers**:
    - `ScaledDotProductAttention`: dot-product attention scaled by `head_dim ** -0.5` with residual attention score accumulation (`prev`) when `res_attention=True`.
    - `MultiheadAttention`: `8` heads (`d_k = d_v = 16`), linear `W_Q`, `W_K`, `W_V`, and `to_out` projection.
    - `TSTEncoderLayer` & `TSTEncoder`: `4` post-norm (`pre_norm=False`) layers with self-attention, `BatchNorm1d(128)` (via `Transpose(1, 2)`), GELU FFN (`128 -> 256 -> 128`), and `BatchNorm1d(128)`.
  - **`PatchTSTEncoder`**:
    - Receives `[bs, 20, 48, 20]`. In Channel-Independent mode (`shared_embedding=False`), projects each channel `i` through its own `W_P[i] = Linear(20, 128)`, reshapes to `[bs*48, 20, 128]`, adds `W_pos` + `Dropout(0.1)`, runs `TSTEncoder`, and reshapes back to `[bs, 48, 20, 128]`.
  - **Patching, Masking & Heads**:
    - `create_patch(xb, 20, 20)` unfolds `[bs, 400, 48]` → `[bs, 20, 48, 20]`.
    - `random_masking(xb, mask_ratio=0.4)` masks `8` out of `20` patches per channel independently with zeros and returns `(x_masked, x_kept, mask, ids_restore)`.
    - `PretrainHead`: `Dropout(0.0)` + `Linear(128, 20)` → `[bs, 20, 48, 20]`.
    - `ClassificationHead`: averages over the `20` patches (`x.mean(dim=2)` → `[bs, 48, 128]`), flattens to `[bs, 6144]`, and classifies via `Linear(6144, 17)`.
  - **`PatchTSTSSL` & `PatchTSTClassifier`**: Wraps masked reconstruction MSE loss (computed only over masked patches) and downstream classification. Instantiates `ssl_model` on CUDA and prints parameter counts.
- **Observed Output**:
  ```text
  PatchTST SSL parameters : 664,084
  Encoder parameters : 661,508
  ```
- **How to read & relate this output**: Confirms the `PatchTSTSSL` architecture (`661,508` encoder params + `2,576` `PretrainHead` params = `664,084` trainable params). Notice `BatchNorm1d` inside `TSTEncoderLayer`: during training it uses mini-batch statistics across `bs * 48` sequences, whereas during validation (`eval()`) it relies on `running_mean` and `running_var`—an important detail for understanding Cell 18's validation collapse.

---

### Cell 11 (Markdown) — Section Header: `§5 Augmentation`
- **What this cell does**: Renders `## §5 Augmentation`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces the overflow-safe `fp32` batch augmentation function in Cell 12.

---

### Cell 12 (Code, `exec=6`) — Overflow-Safe `fp32` `augment_batch` Function
- **What this cell does**:
  - Defines `augment_batch(x)` executing explicitly in `float32` (`x = x.float()`) prior to `autocast`:
    1. Gaussian noise (`std = 0.01`, down from `0.05`).
    2. Random uniform sample scaling in `[0.9, 1.1]` (narrowed from `[0.8, 1.2]`).
    3. Random circular `torch.roll` shift within `[-5, +5]` samples (down from `±10`).
    4. Per-channel jitter `1.0 + (U(0,1) - 0.5) * 0.1` (`[0.95, 1.05]`) applied with probability `0.3` (down from `0.5` and `0.2` range).
    5. Clamps values with `torch.clamp(x, -10.0, 10.0)` to prevent extreme outliers from overflowing `fp16`.
  - Prints active augmentation and masking parameters.
- **Observed Output**:
  ```text
  Augmentation (fp32, overflow-safe):
    noise=0.01, scale=[0.9,1.1], shift=+/-5, jitter_p=0.3, clamp=[-10,10]
  Mask ratio : 0.4 (8/20 patches masked per channel)
  ```
- **How to read & relate this output**: Confirms milder, clamped `fp32` signal augmentations aimed directly at preventing the `fp16` overflow seen in `pt1`.

---

### Cell 13 (Markdown) — Section Header: `§6 SSL pretraining`
- **What this cell does**: Renders `## §6 SSL pretraining`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Precedes the stabilized `SSLTrainer` execution and loss curve plot in Cell 14.

---

### Cell 14 (Code, `exec=7`) — `SSLDataset`, `LabeledDataset`, Stabilized `SSLTrainer` & Loss Curve
- **What this cell does**:
  - Defines `SSLDataset`, `LabeledDataset`, and `_worker_init_fn`.
  - Defines `SSLTrainer` with stability guards:
    - `_warmup_lr()`: linearly scales LR from `lr / 5` at Epoch 1 up to `3e-4` at Epoch 5 (`SSL_WARMUP_EP = 5`), after which `CosineAnnealingLR(T_max=150, eta_min=1e-6)` steps.
    - Runs `augment_batch(x_batch)` in `fp32` **before** entering `autocast`, checks `if not _math.isfinite(loss.item()):` to skip overflowing batches without stepping `GradScaler`, and clips gradients at `SSL_GRAD_CLIP = 0.5`.
    - Saves `patchtst_ssl_best.pt` (encoder weights only) strictly when `_math.isfinite(vl) and vl < best_loss`; non-finite validation epochs do not increment `patience`.
    - Supports resuming from `patchtst_ssl_latest.pt` (saved every `5` epochs) and emergency checkpointing on interrupt/error.
  - Fits `ssl_trainer` on `(X_train, X_val)` and plots finite `train_loss` and `val_loss` curves (`ssl_pretraining_curve.png`).
- **Observed Output**:
  - Console training log (`1` plot image emitted, `imgs=1`, `errs=[]`):
  ```text
  [FRESH] No checkpoint — starting from epoch 1.
  SSL Pretraining | epochs=150 | LR=0.0003 | warmup=5ep | clip=0.5 | AMP=True
    Epoch   1 train=0.427185 val=0.279897 [best=0.279897 patience=0/15]
    [CKPT] epoch=5 | tr=0.2194 vl=0.2593 best=0.2593 pat=0
    [CKPT] epoch=10 | tr=0.2164 vl=0.2624 best=0.2543 pat=3
    Epoch  10 train=0.216442 val=0.262360 [best=0.254321 patience=3/15]
    ...
    Epoch  40 train=0.213258 val=0.263148 [best=0.254321 patience=33/15]
    ...
    Epoch  80 train=0.211409 val=0.259890 [best=0.254321 patience=73/15]
    Early stop at epoch 80
    Done. Wall=6448.9s  Best val_loss=0.254321
  <Figure size 900x400 with 1 Axes>
  ```
  - **Plot inspection (`PatchTST SSL — Pretraining Loss (90/10)`)**: `Train MSE` drops steeply from `0.4272` at Epoch 1 to `~0.233` at Epoch 2 and `0.2194` at Epoch 5, then decays gradually and smoothly to `0.2114` at Epoch 80. `Val MSE` drops from `0.2799` (Epoch 1) to its minimum `0.254321` around Epoch 7 (`pat=3` at Epoch 10), then oscillates steadily between `0.2557` and `0.2670` up to Epoch 80.
- **How to read & relate this output**:
  - Even though Cell 0 states "RESUMED from checkpoint", `/kaggle/working` started clean (`[FRESH] No checkpoint — starting from epoch 1`).
  - Zero `[NaN]` batch skips were printed—confirming that `LR=3e-4`, `5`-epoch warmup, `0.5` grad clip, and clamped `fp32` augmentations completely eliminated the SSL `NaN` divergence!
  - Training early-stopped right at `SSL_MIN_EPOCHS = 80` (`patience = 73 >= 15`, `6,448.9 s` ≈ `1 h 47 m`) because validation MSE plateaued after Epoch 7 (`0.254321`), while training MSE kept edging downward.

---

### Cell 15 (Markdown) — Section Header: `§7 Downstream evaluation`
- **What this cell does**: Renders `## §7 Downstream evaluation`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces frozen feature extraction and probing in Cell 16.

---

### Cell 16 (Code, `exec=8`) — Frozen Feature Extraction, Linear Probe (`saga`) & Shallow Classifiers
- **What this cell does**:
  - Loads `patchtst_ssl_best.pt` via `load_frozen_encoder()` (the Epoch 7 checkpoint with `val_loss=0.254321`) and freezes all encoder parameters.
  - Runs `extract_features()` over `X_train`, `X_val`, and `X_test` in `eval()` + `autocast`, mean-pooling across patches (`enc_out.mean(dim=2)`) and flattening `(48, 128)` → **`6,144`** features.
  - Fits `StandardScaler` on `F_train`, transforms `F_train`/`F_val`/`F_test`, and verifies cleanliness with `np.nan_to_num`.
  - Trains and evaluates four frozen-feature classifiers (dropping `SVC` from `pt1` due to its 5-hour runtime):
    1. **Linear Probe**: `LogisticRegression(max_iter=5000, C=1.0, solver='saga', multi_class='multinomial', n_jobs=-1, tol=1e-3)`.
    2. **MLP (frozen)**: `MLPClassifier(hidden_layer_sizes=(256, 128), activation='relu', max_iter=200, early_stopping=True)`.
    3. **DT (frozen)**: `DecisionTreeClassifier(max_depth=15)`.
    4. **RF (frozen)**: `RandomForestClassifier(n_estimators=200, max_depth=20, n_jobs=-1)`.
- **Observed Output**:
  ```text
  Extracting frozen features (mean-pool, 90/10 split)...
  Feature dim : 6,144 | Time : 40.5s
  [NaN guard] No NaN/Inf — encoder output is clean.
  -- Linear Probe --
    Linear Probe Accuracy: 0.0876 (train=10439.8s infer=29.7ms)
    MLP (frozen)         acc=0.2523 train=451.3s infer=80.7ms
    DT (frozen)          acc=0.1034 train=537.8s infer=11.1ms
    RF (frozen)          acc=0.1778 train=349.0s infer=142.2ms
  ```
- **How to read & relate this output**:
  - `saga` converged without warnings (`tol=1e-3`, `max_iter=5000`), though fitting on `35,486 × 6,144` vectors still required **`10,439.8 s`** (≈ `2 h 54 m`).
  - Despite clean `80`-epoch SSL convergence, frozen probe test accuracies (`MLP: 0.2523`, `RF: 0.1778`, `DT: 0.1034`, `Linear Probe: 0.0876`) remained comparable to or lower than `pt1` (`MLP: 0.2601`, `Linear Probe: 0.1524`). Two root causes explain this:
    1. **Chronological test-set class shift** (`Cell 8`): `y_test` contains only `G28` and `G29`, and `G29` barely/never appears in `y_train` (`G29` accuracy = `0.000` in Cell 22).
    2. **Channel-Independent masked patch reconstruction** trains each channel independently on local waveform reconstruction, which preserves subject-specific amplitude/kinematic signatures more strongly than cross-channel gesture identity without fine-tuning (confirmed by Cell 20's `Silhouette = 0.0418` and ~22 subject-like clusters).

---

### Cell 17 (Markdown) — Section Header: `§8 Full fine-tune`
- **What this cell does**: Renders `## §8 Full fine-tune`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Precedes end-to-end fine-tuning in Cell 18.

---

### Cell 18 (Code, `exec=9`) — Stabilized `DownstreamTrainer`, Silent Val-Collapse & Learning Curves
- **What this cell does**:
  - Defines `DownstreamTrainer` with `AdamW(lr=1e-4, weight_decay=1e-4)`, `3`-epoch linear warmup (`FT_WARMUP_EP=3`), `CosineAnnealingLR(T_max=150, eta_min=1e-6)`, `CrossEntropyLoss()`, `FT_GRAD_CLIP=0.5`, and `_math.isfinite(loss.item())` guards.
  - Saves `patchtst_ft_best.pt` only when `_math.isfinite(vl_l) and vl_l < best_vl`; otherwise increments `patience` only when `_math.isfinite(vl_l)`.
  - Loads `patchtst_ft_best.pt` (with fallback to `patchtst_ft_latest.pt` if `best.pt` doesn't exist), runs `predict_classifier` on `X_test`, prints accuracy vs `lp_acc`, and plots loss/accuracy curves (`downstream_learning_curves.png`).
- **Observed Output**:
  ```text
  [FRESH] No FT checkpoint — starting from epoch 1.
  Fine-tuning PatchTST | LR=0.0001 | warmup=3ep | clip=0.5 | AMP=True
    Epoch   1 tr=2.3962/0.2263 vl=2.1837/0.3079 [best=2.1837 pat=0/20]
    [CKPT] FT epoch=5 | tr=1.2351/0.602 vl=1.2054/0.598 best=1.2054 pat=0
    [CKPT] FT epoch=10 | tr=0.9192/0.704 vl=0.9405/0.691 best=0.9405 pat=0
    Epoch  10 tr=0.9192/0.7043 vl=0.9405/0.6911 [best=0.9405 pat=0/20]
    [CKPT] FT epoch=15 | tr=0.8037/0.738 vl=0.0000/0.060 best=0.0000 pat=0
    [CKPT] FT epoch=20 | tr=0.8359/0.732 vl=0.0000/0.0596 [best=0.0000 pat=5/20]
    ...
    Epoch  30 tr=1.1674/0.6221 vl=0.0000/0.0596 [best=0.0000 pat=15/20]
    ...
    Epoch  80 tr=1.2136/0.6175 vl=0.0000/0.0596 [best=0.0000 pat=65/20]
    Early stop at epoch 80
    Done. Wall=5914.2s
  [LOAD] Loaded patchtst_ft_best.pt
  Full Fine-Tune Accuracy : 0.0000
  Linear Probe Accuracy   : 0.0876
  Fine-tune gain over LP  : -0.0876
  <Figure size 1300x400 with 2 Axes>
  ```
  - **Plot inspection (`Fine-Tune: Loss` & `Fine-Tune: Accuracy`)**:
    - **Left (Loss)**: `Train` loss falls smoothly from `2.3962` (Ep 1) to `~0.80` (Ep 15–17), spikes temporarily to `1.3546` at Ep 25, then plateaus near `~1.21` (Ep 40–80). `Val` loss tracks `Train` closely from `2.1837` (Ep 1) down to `0.9405` (Ep 10) and ~`0.88` (Ep 14), then **drops vertically to `0.0000` at Ep 15** and stays flat at `0.0000`.
    - **Right (Accuracy)**: `Train` accuracy climbs from `0.2263` (Ep 1) to `~0.74` (Ep 15–18), dips to `0.572` (Ep 25), and plateaus around `~0.62`. `Val` accuracy climbs from `0.3079` (Ep 1) to `0.6911` (Ep 10) and ~`0.72` (Ep 14), then **plunges straight down to `0.0596` at Ep 15** (below the `Linear Probe (0.088)` red dashed line) and stays flat through Ep 80.
- **How to read & relate this output**:
  - This reveals a **subtle accounting bug in `_run_epoch`**: while `if criterion is not None and _math.isfinite(loss.item()): total_loss += loss.item() * len(yb)` skipped `NaN` losses, `total += len(yb)` still executed unconditionally for every batch!
  - At Epoch 15, validation logits in `eval()` mode (`BatchNorm1d` running stats under `fp16` `autocast`) became `NaN` across every validation batch, while training mode (using batch mean/var) remained finite. Consequently:
    - Validation `total_loss` stayed `0.0`, returning `0.0 / 3943 = 0.0000` for `vl_l`.
    - `logits.argmax(1)` on all-`NaN` tensors defaulted to index `0` (`G13`) for all `3,943` validation windows, giving constant accuracy `0.0596` (the proportion of `G13` in `y_val`).
    - Because `_math.isfinite(0.0)` is `True` and `0.0 < 0.9405`, **`patchtst_ft_best.pt` was overwritten with this corrupted Epoch 15 checkpoint** (`best=0.0000`).
  - Evaluating that saved checkpoint on `X_test` predicted class `0` (`G13`) for every single test window—scoring **`0.0000`** because `y_test` contains only `G28` and `G29`.

---

### Cell 19 (Markdown) — Section Header: `§9 Embedding analysis`
- **What this cell does**: Renders `## §9 Embedding analysis`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces geometric analysis of the frozen SSL embeddings in Cell 20.

---

### Cell 20 (Code, `exec=10`) — Silhouette Score & PCA / t-SNE / UMAP Visualizations
- **What this cell does**:
  - Subsamples `3,000` test embeddings (`F_test_sc`, `y_test`) using `rng = np.random.default_rng(42)`.
  - Computes Euclidean `silhouette_score` on `F_test_sc` (`sample_size=5000`, here using all `4,371` test windows).
  - Fits 2-component `PCA`, `TSNE(perplexity=40, n_iter=1000)`, and `UMAP(n_neighbors=30, min_dist=0.1)` (`HAS_UMAP=True`), and renders a 3-panel scatter plot colored by `CLASS_NAMES` (`G13`–`G29`) saved to `embedding_analysis.png`.
- **Observed Output**:
  ```text
  Silhouette Score (frozen, 90/10): 0.0418
  PCA explained variance: 61.6%
  <Figure size 2100x600 with 3 Axes>
  ```
  - **Plot inspection (`PatchTST SSL -- Frozen Embeddings (Test Set, 90/10)`)**:
    - Across all three panels (`PCA`, `t-SNE`, `UMAP`), every single plotted point displays only the **two magenta/pink hues** corresponding to `G28` and `G29`—none of `G13`–`G27` appear in the test set.
    - While `PCA` (`61.6%` variance explained) shows a single broad cloud with `G28`/`G29` overlapping, `t-SNE` and `UMAP` separate the embeddings into roughly **~22 compact elongated strips/islands** (matching the `22` subjects in the dataset rather than separating `G28` vs `G29`), consistent with the near-zero `Silhouette = 0.0418`.
- **How to read & relate this output**: Visually confirms two key facts: (1) `X_test` only contains `G28` and `G29` due to Cell 8's chronological 90/10 cut, and (2) the frozen `PatchTST` encoder clusters windows primarily by **subject identity** (time-series baseline/channel characteristics) rather than gesture class.

---

### Cell 21 (Markdown) — Section Header: `§10 Metrics & results log`
- **What this cell does**: Renders `## §10 Metrics & results log`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Precedes final metric tables, confusion matrices, k-NN, label-efficiency evaluation, and JSON export in Cell 22.

---

### Cell 22 (Code, `exec=11`) — Final Metrics Table, Confusion Matrices, k-NN, Label Efficiency & JSON Log
- **What this cell does**:
  - Defines `compute_metrics()` computing overall accuracy, per-class accuracy (only for classes where `(y_true == i).any()`), macro precision/recall/F1 (`zero_division=0`), macro OvR `roc_auc_score`, and train/test timings across `Linear Probe`, `MLP (frozen)`, `DT (frozen)`, `RF (frozen)`, and `Full Fine-Tune`. Exports `method_comparison_90_10.csv`.
  - Plots side-by-side confusion matrices (`confusion_matrices.png`) for `Linear Probe`, `Full Fine-Tune`, and `RF (frozen)` using `CLASS_NAMES` tick labels.
  - Runs Euclidean `KNeighborsClassifier` for `k ∈ {1, 5, 20}` from `F_train_sc` → `F_test_sc`.
  - Evaluates label efficiency by fitting `LogisticRegression(max_iter=500, solver='lbfgs')` on stratified `1%`, `5%`, `10%`, `25%`, and `50%` subsets of concatenated `F_train_sc` + `F_val_sc`.
  - Saves `patchtst_results_90_10.json` and prints worst-3 / best-3 per-class accuracies.
- **Observed Output**:
  - **Method Comparison Table**:
    ```text
            Method Accuracy Precision Recall F1-Macro ROC-AUC Train(s) Infer(ms)
      Linear Probe   0.0876    0.0256 0.0138   0.0179     N/A  10439.8      29.7
      MLP (frozen)   0.2523    0.0343 0.0449   0.0389     N/A    451.3      80.7
       DT (frozen)   0.1034    0.0343 0.0162   0.0220     N/A    537.8      11.1
       RF (frozen)   0.1778    0.0340 0.0279   0.0307     N/A    349.0     142.2
    Full Fine-Tune   0.0000    0.0000 0.0000   0.0000     N/A   5914.2    3838.2
    ```
  - **Confusion Matrices (`pt2` Figure `2100x600`)**:
    - `Linear Probe (Acc=0.088)` & `RF (frozen) (Acc=0.178)`: Rows `G13`–`G27` are completely blank (`0` true samples). Only rows `G28` and `G29` contain samples; predictions fall heavily on `G23` (>1,000 `G29` windows predicted as `G23`) and `G28`, while column `G29` has zero predictions.
    - `Full Fine-Tune (Acc=0.000)`: Displays a **`3 × 3`** sub-heatmap pinned at the top-left labels (`G13`, `G14`, `G15`, with remaining cells greyed out) because `confusion_matrix(y_test, ft_pred)` only encountered `3` unique class IDs (`0` predicted; `15`/`G28` and `16`/`G29` true). All `4,371` test samples sit in column `0` (predicted `G13`).
  - **k-NN & Label-Efficiency Outputs**:
    ```text
    -- k-NN in Embedding Space --
      k= 1 acc=0.2141
      k= 5 acc=0.1771
      k=20 acc=0.1098
    -- Label-Efficiency Curve --
         1% (394 samples) -> acc=0.0641
         5% (1971 samples) -> acc=0.0787  (ConvergenceWarning: lbfgs max_iter=500)
        10% (3942 samples) -> acc=0.1091  (ConvergenceWarning: lbfgs max_iter=500)
        25% (9857 samples) -> acc=0.1384  (ConvergenceWarning: lbfgs max_iter=500)
        50% (19714 samples) -> acc=0.1450 (ConvergenceWarning: lbfgs max_iter=500)
    Results saved -> /kaggle/working/results_patchtst_ssl/patchtst_results_90_10.json
    ```
  - **Per-Class Summary** (`worst 3` and `best 3` contain only `G28` and `G29` because only those 2 classes exist in `y_test`):
    - `Linear Probe`: `G28=0.234`, `G29=0.000`
    - `MLP (frozen)`: `G28=0.674`, `G29=0.000`
    - `DT (frozen)`: `G28=0.276`, `G29=0.000`
    - `RF (frozen)`: `G28=0.475`, `G29=0.000`
    - `Full Fine-Tune`: `G28=0.000`, `G29=0.000`
- **How to read & relate this output**:
  - `ROC-AUC` is `N/A` for every model because `roc_auc_score(..., multi_class='ovr')` fails when `y_test` has only `2` unique classes while `y_proba` has `17` columns.
  - Notice `MLP (frozen)` reaches **`0.674`** recall on `G28` (and `RF` reaches **`0.475`** on `G28`), proving the encoder + probes *do* learn `G28` when `G28` appears in training—while `G29` gets **`0.000`** everywhere because the chronological tail split placed `G29` into `test` without training coverage.
  - Notice also that `Label-Efficiency` at `50%` with `lbfgs` (`0.1450`) actually outperforms the full `100%` `Linear Probe` trained with `saga` (`0.0876`) due to `F_val` inclusion and optimizer/regularization convergence differences on `6,144`-dim embeddings.

---

### Cell 23 (Markdown) — Section Header: `Added: Global Leakage-Safe 90/10 Split (Non Subject-wise)`
- **What this cell does**: Renders `## 🔧 Added: Global Leakage-Safe 90/10 Split (Non Subject-wise)`.
- **Observed Output**: None (Markdown cell).
- **How to read & relate this output**: Introduces four appended utility cells (Cells 24–27) proposing an alternative global split helper.

---

### Cell 24 (Code, `exec=12`) — Utility Function: `global_time_split`
- **What this cell does**: Defines `global_time_split(X, y, test_frac=CFG.TEST_FRAC, gap=128)`, splitting concatenated sample arrays at `split = int(N * (1 - test_frac))` with a `±128`-sample exclusion gap around the cut point (`X[:split-128]`, `X[split+128:]`).
- **Observed Output**: Empty (`exec=12`, no stdout/errs).
- **How to read & relate this output**: Function definition only; never invoked in the executed pipeline. (If applied to subject-concatenated arrays, `X[test_start:]` would isolate only the last ~2 subjects.)

---

### Cell 25 (Code, `exec=13`) — Utility Function: `load_all_subjects`
- **What this cell does**: Defines `load_all_subjects(subject_ids)` to read `d['emg']` and `d['labels']` from cached `subj_XX_exB.npz` files and concatenate them across subjects. *(Note: ignores `d['acc']`, loading only 12 channels instead of 48.)*
- **Observed Output**: Empty (`exec=13`, no stdout/errs).
- **How to read & relate this output**: Function definition only; never called.

---

### Cell 26 (Code, `exec=14`) — Utility Function: `prepare_global_data`
- **What this cell does**: Defines `prepare_global_data(subject_ids)` calling `load_all_subjects`, `global_time_split`, `build_windows(X_tr, y_tr)`, `build_windows(X_te, y_te)`, and `StandardScaler` on flattened windows. *(Note: calls an undefined global `build_windows(X, y)` rather than `subject_loader.build_windows(subjects, n_acc_ch)`, so invoking it as-is would raise `NameError`.)*
- **Observed Output**: Empty (`exec=14`, no stdout/errs).
- **How to read & relate this output**: Draft helper function registered in memory, not executed on real data.

---

### Cell 27 (Code, `exec=15`) — Commented Usage Example for `prepare_global_data`
- **What this cell does**: Runs a comment-only cell (`# subject_ids = list(range(1, CFG.N_SUBJECTS+1))` and `# X_train, X_test, y_train, y_test = prepare_global_data(subject_ids)`). *(Note: `CFG` defines `SUBJECTS`, not `N_SUBJECTS`.)*
- **Observed Output**: Empty (`exec=15`, no stdout/errs).
- **How to read & relate this output**: Marks the clean completion of notebook execution (`duration=25,609.03 s`, `exception=null`).

---

## 4. Important Notes, Caveats & Gotchas

1. **Chronological Tail Split Causes Severe Class Shift (`G28`/`G29` Only in Test)**:
   - While Cell 8's `split_and_window_subject` eliminates overlapping-window boundary leakage, slicing `sig[cut:]` (the **last 10% in time** of each subject) violates class balance because NinaPro DB7 Exercise B executes gestures `13`→`29` sequentially over time.
   - As confirmed directly by Cell 20 (only two magenta colors in PCA/t-SNE/UMAP) and Cell 22 (only `G28` and `G29` present in `y_test`, `G29` recall = `0.000`, `ROC-AUC = N/A`), `X_test` misses `G13`–`G27` entirely and tests `G29` almost zero-shot. Fixing this requires splitting **by gesture repetition (`rerepetition`)** or **per-gesture time segment** rather than taking the final 10% of the full recording.
2. **Silent `0.0000` Validation Loss Bug During Fine-Tuning (`Cell 18`)**:
   - In `DownstreamTrainer._run_epoch`, non-finite batch losses were omitted from `total_loss`, yet `total += len(yb)` still ran. When `eval()` mode (`BatchNorm1d` running statistics under `fp16` `autocast`) produced `NaN` logits on validation starting at Epoch 15, `vl_l` evaluated to `0.0 / 3943 = 0.0000`, `vl_a` dropped from ~`0.72` (Ep 14) to `0.0596` (`argmax(NaN)=0`, class `G13`), and `_math.isfinite(0.0)` tricked the trainer into saving that corrupted model as `patchtst_ft_best.pt`.
   - Fix: count `finite_total += len(yb)` separately (returning `float('nan')` if `finite_total == 0`), and run `BatchNorm1d` or full fine-tuning in `fp32` (`USE_AMP=False`) or switch `NORM='LayerNorm'`.
3. **Header / Markdown vs. Active Code Discrepancies**:
   - Cell 0 states `cudnn.deterministic=True` and "RESUMED from checkpoint", whereas Cell 4 sets `cudnn.deterministic=False` and both trainers started `[FRESH]` from Epoch 1.
   - Cell 0 notes `100 ms stride (50 % overlap)` and Cell 5 describes stratified splitting of pooled windows, whereas Cell 4 (`STEP_MS=200`) and Cell 8 perform `0%`-overlap per-subject split-before-windowing (`43,800` total windows vs `87,614` in overlapping notebooks).
4. **Channel-Independent `6,144`-Dim Embedding Bottleneck & Subject Clustering**:
   - Flattening `[bs, 48, 128]` into `6,144` features makes classical linear probes slow (`saga` took `10,439.8 s` ≈ 2.9 h) and causes `lbfgs` (`max_iter=500`) in the label-efficiency sweep to emit `ConvergenceWarning`s. Moreover, t-SNE/UMAP (`Cell 20`) indicate frozen Channel-Independent PatchTST representations cluster strongly by the `22` subjects (`Silhouette = 0.0418`) rather than gesture class.
5. **Hardcoded Kaggle Paths & Compute Cost**:
   - Execution relies on `/kaggle/input` and `/kaggle/working`, running `7 h 07 m` on an NVIDIA Tesla T4 GPU (`107 min` SSL + `174 min` Linear Probe + `99 min` FT + `22 min` shallow heads/analysis).
6. **Broken Draft Helpers in Cells 24–27**:
   - `prepare_global_data` calls an undefined `build_windows(X, y)` function, `load_all_subjects` drops `acc`, and Cell 27 references nonexistent `CFG.N_SUBJECTS`.

---

## 5. Summary of Results & Related Files

### Final Metrics Summary (`ssl-patchtst-90-10-pt2.ipynb`, 90/10 Chronological Split)

| Method / Metric | Accuracy | Macro Precision | Macro Recall | Macro F1 | ROC-AUC | Train (s) | Infer (ms) | Notes (`y_test` has only `G28`, `G29`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **SSL Pretraining (`Cell 14`)** | — | — | — | — | — | `6,448.9` | — | `80` epochs, `0` NaN batches; best `val_loss = 0.254321` |
| **Linear Probe (`saga`, frozen)** | `0.0876` | `0.0256` | `0.0138` | `0.0179` | `N/A` | `10,439.8` | `29.7` | `G28=0.234`, `G29=0.000` |
| **MLP (frozen `(256, 128)`)** | **`0.2523`** | `0.0343` | `0.0449` | **`0.0389`** | `N/A` | `451.3` | `80.7` | Best downstream head; `G28=0.674`, `G29=0.000` |
| **DT (frozen `max_depth=15`)** | `0.1034` | `0.0343` | `0.0162` | `0.0220` | `N/A` | `537.8` | `11.1` | `G28=0.276`, `G29=0.000` |
| **RF (frozen `200` trees)** | `0.1778` | `0.0340` | `0.0279` | `0.0307` | `N/A` | `349.0` | `142.2` | `G28=0.475`, `G29=0.000` |
| **Full Fine-Tune (`Cell 18`)** | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `N/A` | `5,914.2` | `3,838.2` | Corrupted Ep 15 checkpoint (`vl_loss=0.0000` bug); peaked ~`0.72` val acc at Ep 14 |
| **k-NN (frozen, Euclidean)** | `k=1`: `0.2141` / `k=5`: `0.1771` / `k=20`: `0.1098` | — | — | — | — | — | — | Evaluated on `6,144`-dim `F_test_sc` |
| **Label Efficiency (LR `lbfgs`)** | `1%`: `0.0641` / `5%`: `0.0787` / `10%`: `0.1091` / `25%`: `0.1384` / `50%`: `0.1450` | — | — | — | — | — | — | Subsampled from `F_train_sc + F_val_sc` (`39,429` total) |
| **Embedding Geometry (`Cell 20`)** | `Silhouette = 0.0418` | — | — | — | — | — | — | `PCA` 2D variance = `61.6%` (`VIZ_SAMPLES = 3,000`) |

### Related Files
- **Initial Unstabilized Run**: [`ssl-patchtst-90-10-pt1.ipynb`](./ssl-patchtst-90-10-pt1.ipynb) | [`ssl-patchtst-90-10-pt1.md`](./ssl-patchtst-90-10-pt1.md)
- **Folder Note**: [`readme.mb`](./readme.mb)
- **Task 4 Comparative SSL Report**: [`../report.md`](../report.md)
- **Sibling SSL Backbone Notebooks (`90:10` split)**:
  - ResNet1D: [`SimCLRv1(90_10).ipynb`](../SSL_With_ResNet1D/SimCLRv1(90_10).ipynb), [`SimCLRv2(90_10).ipynb`](../SSL_With_ResNet1D/SimCLRv2(90_10).ipynb), [`BYOL(90_10).ipynb`](../SSL_With_ResNet1D/BYOL(90_10).ipynb), [`TNC(90_10).ipynb`](../SSL_With_ResNet1D/TNC(90_10).ipynb)
  - DNN: [`SimCLRv1_DNN_(90_10).ipynb`](../SSL_With_DNN/SimCLRv1_DNN_(90_10).ipynb), [`SimCLRv2_DNN_(90_10).ipynb`](../SSL_With_DNN/SimCLRv2_DNN_(90_10).ipynb), [`BYOL_DNN_(90_10).ipynb`](../SSL_With_DNN/BYOL_DNN_(90_10).ipynb), [`TNC_DNN_(90_10).ipynb`](../SSL_With_DNN/TNC_DNN_(90_10).ipynb)
  - Custom CNN: [`SimCLRv1_CustomCNN_(90_10).ipynb`](../SSL_With_CustomCNN/SimCLRv1_CustomCNN_(90_10).ipynb), [`SimCLRv2_CustomCNN_(90_10).ipynb`](../SSL_With_CustomCNN/SimCLRv2_CustomCNN_(90_10).ipynb), [`BYOL_CustomCNN_(90_10).ipynb`](../SSL_With_CustomCNN/BYOL_CustomCNN_(90_10).ipynb), [`TNC_CustomCNN_(90_10).ipynb`](../SSL_With_CustomCNN/TNC_CustomCNN_(90_10).ipynb)
