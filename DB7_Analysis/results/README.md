<!-- nav -->
[🏠 Home](../../README.md) › [DB7_Analysis](../README.md) › **results**

---

# 📋 Results tables and protocol files

> Output of the DB7 analysis, **Subject 1 only**.

| Group | File | Contents |
|---|---|---|
| 🧾 Overview | `summary.json` | All headline numbers in one place |
| 🧾 Overview | `dataset_facts.csv` | Participants, sensors, movements |
| 📏 Protocol | `db7_protocol.json` | Protocol P1 and secondary protocols |
| 📏 Protocol | `split_manifest.csv` | Which segment goes to train, validation or test |
| 📏 Protocol | `window_counts.csv` | Number of windows per setting |
| 🩺 Quality | `integrity_audit.csv` | File integrity checks |
| 🩺 Quality | `signal_quality_summary.csv`, `signal_quality_by_channel.csv` | Noise and signal level per electrode |
| 🎵 Frequency | `spectral_by_channel.csv`, `powerline_peak_ratio.csv`, `imu_bandwidth.csv` | Frequency content |
| 🎵 Frequency | `preprocessing_effect.csv` | Before and after filtering |
| 🏷️ Labels | `label_lag_summary.csv`, `label_lag_by_exercise.csv`, `label_alignment_per_repetition.csv`, `segment_durations.csv` | Label timing |
| 🔁 Variation | `repetition_drift.csv`, `fisher_ratio.csv` | Drift and class separability |
| 🎯 Models | `baseline_protocol_P1.csv` | LDA baselines under P1 |
| 🎯 Models | `leakage_experiment.csv` | Random vs held-out split |
| 🎯 Models | `window_length_sweep.csv` | Accuracy per window length |
| 🎯 Models | `top_confusions.csv` | Most confused gesture pairs |

## ⭐ Headline baseline (LDA, Subject 1, Protocol P1)

| Input | 41 classes | 40 classes (no rest) |
|---|---|---|
| sEMG | 77.62 % | 68.59 % |
| sEMG + ACC | 85.15 % | 87.23 % |
| sEMG + ACC + gyro + mag | 86.82 % | 95.28 % |

Always predicting "rest" already scores 51.48 % on 41 classes, so also check balanced accuracy.

---

<div align="center">

👨‍💻 **Team:** Shimul Kumar · Farzana Yeasmin Keya · Shormin Fiza · Anika Nawar<br>
🎓 **Supervisor:** Dr. Md. Tauhid Bin Iqbal, Assistant Professor, CSE, East West University<br>
📬 [Profiles and email addresses](../../README.md#team) · [⬆️ Back to home](../../README.md)

</div>
