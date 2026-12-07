# Self-Supervised MKA-CNN: experimental setup

Colab setup for *"Self-Supervised MKA-CNN: A Label-Efficient Multi-Kernel Attention Framework for Multimodal Gesture Decoding"* (`../LaTeX/`), rebuilt from the paper **and** the code in `../MKA_CNN_V0.1/`.

Where the two disagree, the notebook follows the **code**, because that is what produced the paper's numbers.

| File | Runs on | Purpose |
|---|---|---|
| `prepare_data.py` | your computer (SSD attached) | Turns raw DB7 / DB3 files into a small cache |
| `MKA_CNN_SSL_Experiments.ipynb` | Google Colab (GPU) | All experiments, tables and figures |

> **Before quoting any number, read [Paper vs. code](#paper-vs-code-please-fix-before-submitting).** Several statements in the manuscript do not match what was run.

## Quick start

### 1. Build the cache from your SSD

Colab cannot see a drive plugged into your computer, so build the cache locally.

```bash
pip install numpy scipy
```

Replace the two paths with your SSD folders (`ls /Volumes` shows the drive name on macOS):

```bash
python prepare_data.py --db7 "/Volumes/MySSD/DB7" --db3 "/Volumes/MySSD/DB3" --out ~/ssl_cache
```

- All sub-folders are searched for `S<n>_E1_A1.mat` and `S<n>_E2_A1.mat`, inside `.zip` files too. The SSD is only read.
- Keep DB7 and DB3 in **separate** folders, because their file names are identical.
- It prints windows, classes and flat channels per subject. DB7 should total **87,614** windows.
- You can stop and rerun it; finished subjects are skipped (`--overwrite` redoes them).
- Output is about 38 KB per window, so roughly 3.4 GB for DB7.

Optional variants, each written to its own folder:

| Option | Folder | What it is | Notebook setting |
|---|---|---|---|
| *(none)* | `db7`, `db3` | The paper's runs: labels 13–29, 200 ms windows, no filtering | defaults |
| `--classes B` | `db7_B` | Exercise B (17 movements), as the paper's text says | `classes="B"` |
| `--filter` | `db7_filtered` | Adds the filtering the paper's text describes | `filtered=True` |
| `--design fixed` | `db7_fixed` | Your `-fixed` notebooks: filtered, 400 ms windows | `RUN_FIXED=True` |

### 2. Upload to Google Drive

Copy `ssl_cache` to the top level of *My Drive*:

```
MyDrive/
└── ssl_cache/
    ├── db7/S01.npz … S22.npz
    └── db3/S01.npz … S11.npz
```

### 3. Run in Colab

1. Upload `MKA_CNN_SSL_Experiments.ipynb` (*File → Upload notebook*).
2. *Runtime → Change runtime type → T4 GPU*.
3. *Runtime → Run all* and allow Drive access. The first run uses `RUN_MODE = "smoke"` (2 subjects, 2 epochs). It only checks that the code runs; its numbers mean nothing.
4. Set `RUN_MODE = "paper"` in section 2 and run all again.

Results go to `MyDrive/mka_ssl_results/<run id>/`: `config.json`, `results.json`, `results_table.md`, figures and model weights.

## Plan the run time

A full run takes **days**. In your saved runs on a T4, pre-training alone took about 3.2 h (BYOL), 3.7 h (SimCLR), 3.8 h (SimCLRv2) and 8.2 h (TNC): roughly 19 h per split protocol on DB7, before fine-tuning, Table I and DB3. This notebook has not been timed on a GPU.

Work through it in pieces by editing these switches. Results accumulate in the same run folder.

| Switch | Default | Effect |
|---|---|---|
| `PROTOCOLS` | both | `"random_window"`, `"heldout_rep"` |
| `METHODS` | all four | `"simclr"`, `"simclr2"`, `"byol"`, `"tnc"` |
| `RUN_TABLE1` | `True` | all nine split ratios (otherwise 90:10 only) |
| `RUN_DB3` | `True` | amputee extension |
| `RUN_LABEL_EFF_FT` | `False` | also fine-tune with 1–50 % of labels |
| `RUN_FIXED` | `False` | the `-fixed` design (forced on in smoke mode) |

**Disconnects:** run all again. Finished experiments are loaded from Drive, and pre-training resumes from its last checkpoint (every 5 epochs). A supervised or fine-tuning run stopped midway starts again.

Changing `CFG`, `RATIOS` or `FIXED` creates a new run folder. Editing the **code** does not, so delete the run folder after a code change.

## The two split protocols

| Protocol | How it splits | Use it for |
|---|---|---|
| `random_window` | Individual overlapping windows, at random | Reproducing the paper's numbers |
| `heldout_rep` | Whole movement repetitions | An honest estimate |

With 50 % overlap, a random split puts almost the same signal in train and test (over 90 % of test windows share samples with training data). Expect clearly lower accuracy under `heldout_rep`. On one DB7 subject, `../DB7_Analysis/results/leakage_experiment.csv` shows 1-nearest-neighbour at 99.1 % with a random split and 81.0 % with held-out repetitions.

Both protocols are subject-dependent. Neither is leave-one-subject-out.

## Experimental setup

| Item | Value |
|---|---|
| Data | NinaPro DB7, 22 subjects; labels 13–29; rest excluded |
| Input | 48 channels (12 sEMG + 36 ACC), 2 kHz |
| Windows | 200 ms, 100 ms stride, no filtering |
| Normalisation | per channel across subjects, from training windows |
| Split (SSL, 90:10) | 70,091 train / 8,761 validation / 8,762 test under `random_window` |
| Seed | 42 |
| Supervised MKA-CNN | 515,329 parameters; Adam 1e-3, weight decay 1e-4, batch 256, cosine, early stopping (patience 20) |
| SSL encoder | 513,392 parameters; three double-convolution stages (k = 7, 5, 3), channel attention, 128-d |
| Pre-training | 250 epochs, Adam 3e-4, 10-epoch warm-up, cosine, batch 256, gradient accumulation 4 |
| SimCLR / SimCLRv2 | strong + strong views, τ = 0.07; 2-layer / 3-layer head |
| BYOL | weak + strong views, momentum 0.996 → 1 |
| TNC | weak views, neighbourhood ±1,000 samples, 5 negatives |
| Linear probe | logistic regression on frozen features, all labels, C chosen on validation |
| Label efficiency | the same probe with 1, 5, 10, 25, 50 % of labels |
| Fine-tuning | 100 epochs, encoder 1e-4, head 1e-3, early stopping |
| DB3 (not in the paper) | the same on DB3, plus transfer from DB7-pre-trained encoders |

### Where each result comes from

| Paper | Notebook |
|---|---|
| Table I, MKA column | section 6 |
| Tables II–IV, MKA only (parameters, FLOPs, latency) | sections 5 and 11 |
| Table V (linear probe), Table VI (fine-tuning) | section 8 |
| Table VII, MKA rows | section 8 |
| Figures 6–9 | section 11 |

### Differences from your original code

- Augmentations are vectorised: same strengths, different random draws.
- The cache stores `float16`.
- Mixed precision is on (`amp=True`); the original scripts I checked did not use it. Set `False` to match them.

Expect results close to your saved ones, not identical.

## Paper vs. code (please fix before submitting)

**These change what the results mean**

| # | Paper says | The code did |
|---|---|---|
| 1 | Table V: linear probe with **10 % labels** | The values are the probe with **all** labels. At 10 %: SimCLR 54.21, SimCLRv2 62.75, BYOL 58.16, TNC 64.27 % |
| 2 | "1.10 **ms** per window" inference | 1.10 **s** in total for 8,762 test windows |
| 3 | 1 s buffer between train and test | Random split of overlapping windows, no buffer |
| 4 | Exercise B | Labels 13–29: five Exercise B movements (13–17) and **12 Exercise C grasps** (18–29) |
| 5 | Band-pass, notch and ACC low-pass filtering | No filtering |
| 6 | Per-subject normalisation | One set of channel statistics across subjects |

Item 1 also affects the Discussion, which repeats "as few as 10 % of labeled samples". The "SimCLR 68.75" entry is SimCLRv2; SimCLR is 58.95.

**A bug in the SSL code.** It floors the variance at 1e-8, but sEMG is stored in volts, so sEMG channels are never scaled to unit variance and stay much smaller than ACC. The notebook reproduces this by default. Set `ssl_var_floor=0` to fix it, and report that as a separate run.

**Settings and numbers to correct**

| Topic | Paper | Code |
|---|---|---|
| Parameters | 555,328, four convolutions, 512-d | 515,329 supervised; 513,392 encoder, 128-d |
| FLOPs | 0.076 G (no source found) | SSL code reported 0.149 G; the notebook measures 0.148 G |
| Temperature | 0.1 | 0.07 |
| BYOL optimiser | LARS, 0.3 | Adam, 3e-4 |
| TNC learning rate | 5e-4 | 3e-4 |
| SSL training windows | 78,852 | 70,091 (the rest is validation) |
| Pre-training hours (SimCLR / BYOL / TNC) | 4.2 / 5.1 / 3.6 | about 3.7 / 3.2 / 8.2 |

**Also check**

- The text uses 98.76 % for the supervised model, which is the **80:20** value, and compares it with BYOL's **90:10** 98.92 %. The 90:10 supervised value is 98.72 %.
- The DNN is said to use 126 features; RMS, MAV and WL on 48 channels give 144.
- The methods differ by a few tenths of a percent on one seed. Repeat with several seeds before ranking them.
- Some citation numbers point to the wrong reference (for example, MKA-CNN is cited as [7], which is BYOL).
- Figures 1–9 are still placeholders. The notebook produces 6–9.

Table I's MKA column and the fine-tuning accuracies match your saved outputs.

## Still missing

Their code is not in `MKA_CNN_V0.1`, so they are **not** in the notebook:

| Paper item | What to add to the folder |
|---|---|
| Table I DeepCNN column; Table VII ResNet rows | supervised and SSL code for the residual 1D-CNN |
| Table I DNN column; Table VII DNN rows | feature extraction and DNN code |
| Table I TinyMyo (97.81 %) | the TinyMyo run |

## Troubleshooting

| Problem | Fix |
|---|---|
| `No cache in …/db7` | Check the folder under `MyDrive/ssl_cache/` matches `classes` and `filtered`, or edit `CACHE_DIR` |
| `No S*_E…_A1.mat found` | Check the `--db7` / `--db3` path |
| DB7 total is not 87,614 | Check that all 22 subjects have both E1 and E2, and that you used the default options |
| Out of memory | Lower `batch` (this changes SimCLR's number of negatives) |

To keep the data on your own machine, connect Colab to a [local runtime](https://research.google.com/colaboratory/local-runtimes.html) and set the `MKA_CACHE_DIR` and `MKA_OUT_DIR` environment variables. Without an NVIDIA GPU, only smoke mode is practical.

## Data licence

NinaPro data are not included. Get them from <https://ninapro.hevs.ch> and follow its terms and citation requirements.
