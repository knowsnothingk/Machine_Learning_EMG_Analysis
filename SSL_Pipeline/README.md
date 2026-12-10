<!-- nav -->
[🏠 Home](../README.md) › **SSL_Pipeline**

---

# ⚡ SSL Pipeline: from raw EMG to real-time gesture control

> One notebook that takes muscle signals all the way to a gesture command.

```mermaid
flowchart LR
    A["📥 Load DB7"] --> B["🧹 Filter"] --> C["✂️ Window"] --> D["🧠 VICReg<br/>pre-training"] --> E["🎯 Few-shot<br/>fine-tuning"] --> F["⏱️ Streaming<br/>demo"]
```

> [!WARNING]
> This notebook has **not yet been run end-to-end**. See *Notes and caveats* below.

## EMG_SSL_Pipeline.ipynb — Raw EMG → Self-Supervised Learning (VICReg) → Real-Time Gesture Control

A single, self-contained notebook that runs end-to-end in **Google Colab** (CPU or GPU).

### Open in Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shimulshoishob/Machine_Learning_EMG_Analysis/blob/main/SSL_Pipeline/EMG_SSL_Pipeline.ipynb)

1. Click the badge above, or upload `EMG_SSL_Pipeline.ipynb` via *File → Upload notebook*.
2. (Recommended) *Runtime → Change runtime type → T4 GPU*.
3. *Runtime → Run all*. At Step 1 allow the Google Drive prompt; the needed DB7 files are then fetched from the NinaPro server.

Colab already ships with every dependency (`numpy, scipy, scikit-learn, pandas, matplotlib, torch`). Locally: `pip install numpy scipy scikit-learn pandas matplotlib torch jupyter`.

### Providing your dataset (NinaPro DB7)

Set `DATA_SOURCE` in the configuration cell:

| `DATA_SOURCE` | Behaviour |
|---|---|
| `"ninapro"` (default) | Fetches only the needed `S<n>_E<e>_A1.mat` files from the remote subject zips (`remotezip`, installed on demand), keeps `emg`, `acc`, `restimulus`, `rerepetition`, and caches them in `DRIVE_DIR` (`CACHE_TO_DRIVE=True`) or `DATA_DIR` (`False`, required outside Colab) |
| `"upload"` | Colab file picker; accepts `.mat` files and/or a `.zip` (extracted to `DATA_DIR`). Browser uploads of large files are slow — prefer Drive for many subjects |
| `"drive"` | Mounts Google Drive and reads `DRIVE_DIR` (default `/content/drive/MyDrive/NinaPro_DB7`) |
| `"path"` | Reads `DATA_DIR` directly (local Jupyter, Kaggle `/kaggle/input/...`) |

Files must be named `S<subject>_E<exercise>_A<n>.mat` and contain `emg` (N×12), `acc` (N×36), `restimulus`, `rerepetition` (MATLAB v5 format, as read by `scipy.io.loadmat`).
Electrodes 1–8 (the forearm ring) form the EMG input; the accelerometer of unit `IMU_SENSOR` forms the 3-channel IMU input. Each file is cut into one trial per movement repetition with `PAD_S` seconds of rest on each side.

### What the notebook implements

| Step | Content |
|---|---|
| 1 | DB7 loading (upload / Drive / path), relational metadata (`subject_id, session_id, trial_id, gesture_label, fs, channel_order, imu_channels`); EMG and IMU stored separately |
| 2 | Resample (`resample_poly`) → DC removal → zero-phase Butterworth bandpass (20–450 Hz @1 kHz, 20–200 Hz @500 Hz, 15 Hz HPF @200 Hz) → 50/100/150 Hz notch (Q=30) → IMU 15 Hz low-pass → channel z-score from the training split only |
| 3 | 200 ms windows / 50 ms stride; SSL pool (≤ 20 % rest by RMS) and labelled pool (academic: trim 250 ms; real-time: trim 75 ms at onset) |
| 4 | Leak-free LOSO or cross-session splits made *before* SSL; optional, separately flagged transductive mode |
| 5 | Dual-view augmentation: continuous ring shift ±0.35, gain 0.7–1.3, noise σ 0.01–0.05, channel dropout p=0.2, ±20 ms shift, ±10 % time warp |
| 6 | Dilated 1D-ResNet (8→64→128→256) + StatsPooling (mean‖std) → 512-d `h`; projector 512→512→512 |
| 7 | VICReg (λ=μ=25, ν=1), AdamW 1e-3 / wd 1e-4, cosine schedule, batch 256, online 5-NN every N epochs |
| 8 | Linear probe, IMU late fusion (6 features, L2-norm, → 518-d), few-shot fine-tuning (lr 1e-4 enc / 1e-3 head, label smoothing 0.1) on 1/2/5 reps |
| 9 | Baselines at matched labelled budget: TD features (MAV, RMS, WL, ZC, SSC) + LDA / RBF-SVM, supervised ResNet from scratch; accuracy, macro-F1, confusion matrices, Wilcoxon signed-rank |
| 10 | Streaming loop: causal filters, circular buffer (200 ms window, 25 ms stride), EMA smoothing (0.6/0.4), confidence gate 0.75 → `rest`, latency report vs. 250 ms |

### Configuration (cell "0. Configuration")

| Flag | Default | Meaning |
|---|---|---|
| `FAST_DEMO` | `True` | 12 SSL epochs, 8k-window SSL pool (minutes on GPU). `False` → 200 epochs, full pool |
| `DATA_SOURCE` / `DATA_DIR` / `DRIVE_DIR` / `CACHE_TO_DRIVE` | `"ninapro"` | See above |
| `EXERCISES` | `[1]` | DB7 exercises (E1: 17 movements, E2: 23 grasps; E2 labels are offset by 17) |
| `MAX_SUBJECTS` / `SUBJECT_FILTER` | `8` / `None` | Which subjects are loaded. Each loaded subject is one LOSO fold |
| `EMG_CHANNELS`, `IMU_SENSOR` | `0..7`, `0` | Ring electrodes and which IMU unit's accelerometer is used |
| `TARGET_FS` | `1000` | Unified rate (`500` also supported; filters adapt) |
| `SPLIT_MODE` | `"loso"` | `"loso"`; `"cross_session"` needs ≥ 2 sessions per subject (DB7 has one) |
| `TRANSDUCTIVE` | `False` | Pre-train on the target's unlabelled data; report as a separate benchmark |
| `TRIM_MODE` | `"realtime"` | `"academic"` (250 ms trim both ends) or `"realtime"` (75 ms at onset) |
| `CALIB_POOL` / `TEST_REPS` / `BUDGETS` | `[0,2,3,5]` / `[1,4]` / `[1,2,4]` | 0-based repetitions: calibrate on reps 1,3,4,6, test on reps 2,5; budgets are the number of calibration reps used |
| `TEST_SUBJECTS` | `None` | All loaded subjects. Use e.g. `[1, 2]` for a quick run (Wilcoxon then not meaningful) |

### Notes and caveats

- **Not yet executed end-to-end by the author** (the build environment could not install PyTorch, and no DB7 files were available); the code cells were only syntax-checked. If a cell errors on first run in Colab, please report it. Start with `MAX_SUBJECTS = 3` and `TEST_SUBJECTS=[...]` of one or two subjects to check it works before a full run.
- The continuous recordings are used as per-repetition trials with rest padding, so the SSL pool contains rest, transitions and movements but not the long inter-movement rest stretches.
- The Wilcoxon test needs ≥ 6 subjects to reach p < 0.05 (the default loads 8).
- Offline preprocessing is zero-phase; the real-time loop necessarily uses causal filters, so streaming accuracy can differ slightly from the offline numbers.
- The 250 ms budget is checked two ways: measured compute per step, and onset-to-command delay (which includes 200 ms window fill plus EMA/gate lag).
- VICReg's variance/covariance terms are averaged over dimensions (as in the original VICReg implementation).
- Map movement classes to actuator commands in `GESTURE_TO_ARM` (last cell).

---

<div align="center">

👨‍💻 **Team:** Shimul Kumar · Farzana Yeasmin Keya · Shormin Fiza · Anika Nawar<br>
🎓 **Supervisor:** Dr. Md. Tauhid Bin Iqbal, Assistant Professor, CSE, East West University<br>
📬 [Profiles and email addresses](../README.md#team) · [⬆️ Back to home](../README.md)

</div>
