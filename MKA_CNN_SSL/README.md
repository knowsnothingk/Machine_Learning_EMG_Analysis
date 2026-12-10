<!-- nav -->
[🏠 Home](../README.md) › **MKA_CNN_SSL**

---

# Self-Supervised MKA-CNN: experimental setup

> 🔁 Rerun the paper's experiments from one notebook.

```mermaid
flowchart LR
    A["💽 Raw DB7 / DB3"] --> B["prepare_data.py"] --> C["☁️ Google Drive cache"] --> D["📓 Experiments notebook"] --> E["📊 Tables and figures"]
```

🖼️ Saved plots: [`saved_figures/`](saved_figures/README.md)

Colab setup for *"Self-Supervised MKA-CNN: A Label-Efficient Multi-Kernel Attention Framework for Multimodal Gesture Decoding"* (`../LaTeX/`), rebuilt from the paper **and** the code in `../MKA_CNN_V0.1/`.

Where the two disagree, the notebook follows the **code**, because that is what produced the paper's numbers.

| File | Runs on | Purpose |
|---|---|---|
| `prepare_data.py` | your computer (SSD attached) | Turns raw DB7 / DB3 files into a small cache |
| `MKA_CNN_SSL_Experiments.ipynb` | Google Colab (GPU) | All experiments, tables and figures |

> **Before quoting any number, read [Paper vs. code](#paper-vs-code-please-fix-before-submitting).** Several statements in the manuscript do not match what was run.

## All 22 subjects on Kaggle (`RUN_MODE = "full"`)

Import the notebook, choose *GPU T4 x2*, turn *Internet* on. Run once with `PART = "test"`, then save one
committed version with `PART = "A"` and one with `PART = "B"`. Combine the two `results.json` files afterwards.
Same preprocessing as the 7-subject run, 100 pre-training epochs, `heldout_rep` split.

## 7-subject run (`RUN_MODE = "seven"`)

Upload only the notebook to Colab; it builds the cache itself from the raw DB7 files in Drive.

1. Missing raw DB7 files are downloaded from ninapro.hevs.ch into `DATA_DIR` (`DOWNLOAD_DB7 = True`). The `s<n>.npz` files made by `conver_to_npz.py` cannot be used: they have no accelerometer channels.
2. Run all with `RUN_MODE = "smoke"`, then with `RUN_MODE = "seven"`.
3. Afterwards, optionally set `SEVEN_PROTOCOLS = ["heldout_rep", "random_window"]` and run all again.

Follows the paper's text: 20-450 Hz band-pass, 50 Hz notch, ACC 10 Hz low-pass, per-subject z-score, temperature 0.1, TNC learning rate 5e-4. Still differs from the text: BYOL uses Adam (not LARS), the encoder is the one in the original code, and there are 100 pre-training epochs (not 250). Tables for the paper are saved as `paper_tables.md`.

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
- It also stores the DNN baseline's 336 hand-crafted features, computed on the raw signal.
- You can stop and rerun it; finished subjects are skipped (`--overwrite` redoes them). A cache built before the DNN features were added is rebuilt automatically.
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

## Preliminary results in a few hours

Set `RUN_MODE = "quick"` in section 2. It overrides the other switches (except `METHODS`) and runs:

- DB7 subjects S1–S6 (of 22), all 17 gestures, `random_window` split, 90:10
- Supervised MKA-CNN, DeepCNN and DNN (plus the DNN without ACC)
- SimCLR, SimCLRv2, BYOL and TNC with the MKA encoder: 100 pre-training epochs (not 250), linear probe, fine-tuning

Estimated time: about 3 h on a Colab T4, perhaps 1.5–2 h on an RTX A4000 (neither measured). Only `db7/S01.npz`–`S06.npz` of the cache are needed. Results go to their own `quick_…` folder.

Report these as preliminary, with the subject count and epoch count. They are not comparable with the 22-subject numbers: fewer subjects means less variation to learn, and the SSL methods get far fewer training steps.

## Plan the run time

Running everything takes **more than a week** of T4 time. Times from your saved runs, per split protocol on DB7:

| Part | Time |
|---|---|
| SSL pre-training, MKA encoder (4 methods) | about 19 h (BYOL 3.2, SimCLR 3.7, SimCLRv2 3.8, TNC 8.2) |
| SSL pre-training, ResNet1D and DNN encoders | 3–9 h per method and encoder |
| DeepCNN, nine split ratios | about 9 h |
| TinyMyo, 90:10 | about 11 min per epoch, 173 epochs |

Fine-tuning, the other classifiers and DB3 come on top. This notebook has not been timed on a GPU.

Work in stages by editing these switches. Results accumulate in the same run folder, and sections run in the order MKA → DB3 → baselines → other encoders.

| Switch | Default | Effect |
|---|---|---|
| `PROTOCOLS` | both | `"random_window"`, `"heldout_rep"` |
| `METHODS` | all four | `"simclr"`, `"simclr2"`, `"byol"`, `"tnc"` |
| `RUN_TABLE1` | `True` | all nine split ratios (otherwise 90:10 only) |
| `RUN_SHALLOW` | `True` | MLP, SVM, decision tree, random forest, k-NN on frozen features |
| `RUN_DB3` | `True` | amputee extension |
| `RUN_BASELINES` | `True` | DeepCNN and DNN (Table I) |
| `TABLE7_BACKBONES` | `["resnet", "dnn"]` | SSL with the other encoders (`[]` to skip) |
| `RUN_TINYMYO` | `False` | TinyMyo (Table I) |
| `RUN_BYOL_ABLATION` | `False` | BYOL at 9 splits × 150/200/250 epochs (not in the paper; the longest part) |
| `RUN_LABEL_EFF_FT` | `False` | also fine-tune with 1–50 % of labels |
| `RUN_FIXED` | `False` | the `-fixed` design |

A good first pass: `PROTOCOLS = ["heldout_rep"]`, `TABLE7_BACKBONES = []`. Smoke mode switches TinyMyo, the ablation and the `-fixed` design on so their code is exercised.

**Disconnects:** run all again. Finished experiments are loaded from Drive. Interrupted training resumes from its last checkpoint (every 5 epochs).

Changing `CFG`, `RATIOS`, `FIXED` or `BASE` creates a new run folder. Editing the **code** does not, so delete the run folder after a code change.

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
| Other classifiers | MLP (256, 128), linear SVM, decision tree (depth 20), random forest (100), cosine k-NN (1, 5, 20) |
| ResNet1D / DNN encoders | 564,608 / 404,864 parameters; same SSL settings |
| DeepCNN | 5,941,649 parameters; trained like the MKA-CNN, 100–150 epochs |
| DNN | 376,081 parameters; 336 features; Adam 5e-3, weight decay 1e-5, no scheduler |
| TinyMyo | 900,625 parameters; trained from scratch, 90:10, 100–250 epochs |
| DB3 (not in the paper) | MKA supervised and SSL on DB3, plus transfer from DB7-pre-trained encoders |

### Where each result comes from

| Paper | Notebook |
|---|---|
| Table I: MKA / DeepCNN, DNN, TinyMyo | section 6 / section 10 |
| Tables II–IV (parameters, FLOPs, latency) | sections 5 and 14 |
| Table V (linear probe), Table VI (fine-tuning) | section 8 |
| Table VII: MKA rows / ResNet and DNN rows | section 8 / section 11 |
| Figures 6–9 | section 14 |
| Not in the paper: DB3, BYOL ablation, `-fixed` | sections 9, 12, 13 |

### Differences from your original code

- Augmentations are vectorised: same strengths, different random draws.
- TinyMyo is rewritten without `timm` and `einops`; parameter count is identical.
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
| MKA parameters | 555,328, four convolutions, 512-d | 515,329 supervised; 513,392 encoder, 128-d |
| MKA FLOPs | 0.076 GFLOPs | 0.076 matches the **MAC** count (74.8 M in `GFLOPs.ipynb`); FLOPs are about 0.15 G |
| DNN input | 126 features (RMS, MAV, WL) | 336 features: RMS, MAV, 2 × MAV slope, zero crossings, slope sign changes, WL |
| TinyMyo | about 3.6 M parameters, foundation model | 900,625 parameters, trained from scratch on DB7 |
| DeepCNN / TinyMyo FLOPs | 0.876 / 0.450 G | about 0.43 / 3.4 G for the trained models (counted by the notebook) |
| Temperature | 0.1 | 0.07 |
| BYOL optimiser | LARS, 0.3 | Adam, 3e-4 |
| TNC learning rate | 5e-4 | 3e-4 |
| SSL training windows | 78,852 | 70,091 (the rest is validation) |
| Pre-training hours (SimCLR / BYOL / TNC) | 4.2 / 5.1 / 3.6 | about 3.7 / 3.2 / 8.2 |

- `02_supervised_baselines/flops/GFLOPs.ipynb` measures networks called DeepCNN (431,761 parameters) and TinyMyo (102,929) that are **not** the models you trained. Do not take their numbers for Table IV.
- I found no measurement behind the latencies of 12.4 ms (DeepCNN) and 6.8 ms (TinyMyo). Section 14 measures them.
- Table IV's efficiency gains use the wrong parameter counts: against 515,329, DeepCNN is 11.5 × larger and TinyMyo 1.7 ×.

**Also check**

- The text uses 98.76 % for the supervised model, which is the **80:20** value, and compares it with BYOL's **90:10** 98.92 %. The 90:10 supervised value is 98.72 %.
- The methods differ by a few tenths of a percent on one seed. Repeat with several seeds before ranking them.
- Some citation numbers point to the wrong reference (for example, MKA-CNN is cited as [7], which is BYOL).
- Figures 1–9 are still placeholders. The notebook produces 6–9.

The accuracies in Table I and Table VII match your saved outputs.

## Not ported

These are in `MKA_CNN_V0.1` but are not part of the paper, so the notebook leaves them out:

- SSL with a PatchTST encoder (`03_ssl_benchmark/patchtst_encoder`)
- TinyMyo's own masked-patch pre-training
- `05_leakage_free_17class/` (per-subject and pooled model comparisons)
- `06_ensemble_40class/` (a 40-class, 20-subject ensemble study)
- the exploratory analysis notebooks

`99_archive/broken/lstm-sub-independent.ipynb` and `bi-lstm-sub-independent.ipynb` are **cut off** at 50 MB and cannot be opened. Re-export them if you need them.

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

---

<div align="center">

👨‍💻 **Team:** Shimul Kumar · Farzana Yeasmin Keya · Shormin Fiza · Anika Nawar<br>
🎓 **Supervisor:** Dr. Md. Tauhid Bin Iqbal, Assistant Professor, CSE, East West University<br>
📬 [Profiles and email addresses](../README.md#team) · [⬆️ Back to home](../README.md)

</div>
