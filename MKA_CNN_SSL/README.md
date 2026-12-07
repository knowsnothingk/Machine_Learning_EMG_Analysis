# Self-Supervised MKA-CNN: experimental setup

Colab code for *"Self-Supervised MKA-CNN: A Label-Efficient Multi-Kernel Attention Framework for Multimodal Gesture Decoding"* (`../LaTeX/`).

| File | Runs on | Purpose |
|---|---|---|
| `prepare_data.py` | your computer (SSD attached) | Filters and windows raw DB7 / DB3 into a small cache |
| `MKA_CNN_SSL_Experiments.ipynb` | Google Colab (GPU) | All experiments, tables and figures |

> Read [Differences from the paper](#differences-from-the-paper-please-check-these) before quoting any number.

## Quick start

### 1. Build the cache from your SSD

Colab cannot see a drive plugged into your computer, and the raw files are large. This step keeps only what the experiments need (Exercise B, 12 sEMG + 36 ACC channels).

```bash
pip install numpy scipy
```

Replace the two paths with your SSD folders (`ls /Volumes` shows the drive name on macOS):

```bash
python prepare_data.py --db7 "/Volumes/MySSD/DB7" --db3 "/Volumes/MySSD/DB3" --out ~/ssl_cache
```

- The script searches all sub-folders for `S<n>_E1_A1.mat`, inside `.zip` files too. The SSD is only read.
- Keep DB7 and DB3 in **separate** folders: their file names are identical.
- It prints windows, classes and flat channels per subject. It can be stopped and rerun; finished subjects are skipped (`--overwrite` redoes them).
- Expect a few GB of output (about 38 KB per window).

### 2. Upload to Google Drive

Copy the whole `ssl_cache` folder to the top level of *My Drive*:

```
MyDrive/
└── ssl_cache/
    ├── db7/S01.npz … S22.npz
    └── db3/S01.npz … S11.npz
```

### 3. Run in Colab

1. Upload `MKA_CNN_SSL_Experiments.ipynb` (*File → Upload notebook*).
2. *Runtime → Change runtime type → T4 GPU*.
3. *Runtime → Run all* and allow Drive access. The first run uses `RUN_MODE = "smoke"`: 2 subjects, 2 epochs, every code path. It only checks that things work.
4. Set `RUN_MODE = "paper"` in section 2 and run all again.

Results go to `MyDrive/mka_ssl_results/<run id>/`.

**Disconnects:** run all again. Finished experiments are loaded from Drive and an interrupted SSL pre-training resumes from its last checkpoint (every 10 epochs). Supervised and fine-tuning runs interrupted midway restart. Changing the configuration creates a new run folder, so old results are never mixed in. If you edit the **code**, delete the run folder first.

**Run time:** a full `paper` run is long (many hours: 4 SSL methods on DB7 and again on DB3). On free Colab, expect several sessions. To shorten it, set `RUN_DB3 = False` or trim `METHODS` for the first pass (the figure cells expect `byol` to stay in the list).

### Alternative: keep the data on the SSD

Colab can connect to a [local runtime](https://research.google.com/colaboratory/local-runtimes.html). Then set `CACHE_DIR` and `OUT_DIR` (or the `MKA_CACHE_DIR` / `MKA_OUT_DIR` environment variables) to local folders. Without an NVIDIA GPU the notebook runs on CPU, which is only practical for smoke mode.

## Experimental setup

| Item | Value |
|---|---|
| Data | NinaPro DB7 (22 subjects, incl. 2 amputees), Exercise B, 17 classes (G13–G29), rest excluded |
| Extension | NinaPro DB3 (11 transradial amputees), same movements |
| Input | 48 channels (12 sEMG + 36 ACC), 2 kHz |
| Filters | sEMG 20–450 Hz band-pass + 50 Hz notch; ACC 10 Hz low-pass (zero-phase) |
| Windows | 200 ms, 100 ms stride, within one movement repetition |
| Split | 90:10, stratified by class, 1 s buffer, subject-dependent |
| Normalisation | per subject and channel, fitted on training windows only |
| Seed | 42 |
| SSL | SimCLR, SimCLRv2, BYOL (LARS 0.3, cosine), TNC (Adam 5e-4); 250 epochs, batch 256 |
| Linear probe | frozen encoder, 10 % labels, 50 epochs |
| Fine-tuning | all labels, 100 epochs, cosine from 1e-4 |
| Supervised | MKA-CNN, residual 1D-CNN, DNN; 150 epochs |

## What reproduces which result

| Paper | Notebook | Switch |
|---|---|---|
| Table I (split ratios) | §6 | `RUN_TABLE1 = True` |
| Tables II–IV (architecture, FLOPs, latency) | §5, §10 | always |
| Tables V, VI (probe, fine-tune) | §8 | always |
| Table VII (3 backbones) | §8 | `RUN_TABLE7 = True` |
| Figs. 6–9 | §10 | always |
| DB3 (not in paper) | §9 | `RUN_DB3 = True` |

Outputs: `config.json`, `results.json`, `results_table.md`, `fig*.png`, model weights (`*.pt`).

## Differences from the paper (please check these)

The paper does not fully specify the experiment, and some statements disagree with each other. If you have the original training code, compare it with these points.

**May change the results**

1. **Split.** The default `protocol="segment"` assigns whole movement repetitions to train or test. The paper says "stratified 90:10" with a 1 s buffer, but its counts (78,852 + 8,761 = 87,613 of 87,614) show that essentially no window was discarded and the test set is exactly 10 %. That looks like a split of individual windows. With 50 % overlap, such a split puts nearly identical signal in train and test. Set `protocol="random_window"` to measure the difference. On one DB7 subject, `../DB7_Analysis/results/leakage_experiment.csv` shows 1-nearest-neighbour at 99.1 % with a random split and 81.0 % with held-out repetitions. Expect lower accuracy than published under `segment`.
2. **No attention in Tables II/III.** The text and Fig. 1 describe multi-kernel branches and spatial-temporal attention; the tables describe four sequential convolutions. The default `arch="table2"` follows the tables. `arch="attention"` is one possible reading of the text.
3. **Missing hyper-parameters.** Augmentation strengths, TNC neighbourhood size, supervised and probe learning rates, SimCLR optimiser and epochs, weight decay and warm-up are not given. They are marked `ASSUMPTION` in section 2.

**Numbers or wording to fix in the manuscript**

- 555,328 parameters counts a single 512→128 projection layer and no BatchNorm, and the projection head is not part of the classifier. The text describes a two-layer head. The notebook prints measured counts and MACs/FLOPs.
- The DNN is said to use 126 features; RMS, MAV and WL on 48 channels give 144.
- DeepCNN (5,941,649 parameters) is not specified; the notebook uses a residual network of similar size.
- TinyMyo is not reimplemented, so its Table I entry cannot be reproduced here.
- §VI-A and the contributions use 98.76 % for the supervised model, which is the **80:20** value in Table I, and compare it with BYOL's **90:10** 98.92 %. The 90:10 supervised value is 98.72 %.
- The methods differ by a few tenths of a percent on one seed. Repeat with several values of `seed` before ranking them.
- Several citation numbers in Related Work point to the wrong reference (for example, MKA-CNN is cited as [7], which is BYOL).
- Figures 1–9 in the PDF are still placeholders. Section 10 produces 6–9.

## Troubleshooting

| Problem | Fix |
|---|---|
| `No cache in …/db7` | Check the folder is `MyDrive/ssl_cache/db7/`, or edit `CACHE_DIR` |
| `No S*_E1_A1.mat found` | Check the `--db7` / `--db3` path; subject archives must be `.mat` or `.zip` |
| Out of memory | Lower `batch` (this changes SimCLR's number of negatives) |
| Window count differs from 87,614 | Compare per-subject output of `prepare_data.py`; the paper does not state its exact labelling rule |

## Data licence

NinaPro data are not included. Get them from <https://ninapro.hevs.ch> and follow its terms and citation requirements.
