<!-- nav -->
[🏠 Home](../README.md) › **DB7_Analysis**

---

# 🔬 DB7 Analysis: know the data before modelling

> Exploratory analysis of NinaPro DB7, a fixed and leak-free test protocol, and a written report.

> [!NOTE]
> Every measured number here comes from **DB7 Subject 1 only**. It is not a result for all 22 subjects.

```mermaid
flowchart LR
    A["📥 Raw .mat files"] --> B["🩺 Quality checks"] --> C["🧹 Filtering"] --> D["📏 Protocol P1"] --> E["📊 Baselines"] --> F["📝 Report"]
```

## 🗂️ Contents

| Item | What it is |
|---|---|
| `DB7_EDA_Signal_Analysis.ipynb` | The analysis notebook |
| `DB7_Report.docx` | Written report: findings, protocol, comparison with published work |
| `EMG_with_DTBI.pdf` | Copy of the report with highlights and review notes |
| `requirements.txt` | Python packages |
| [`figures/`](figures/README.md) | 🖼️ 19 figures |
| [`results/`](results/README.md) | 📋 Tables and protocol files |
| [`matToNpz/`](matToNpz/README.md) | 🔄 Data converter |
| [`manuscript_revision/`](manuscript_revision/README.md) | ✍️ Revised manuscript and notes |

## 📸 A first look

| Raw muscle signals (12 channels) | Where muscles activate |
|:---:|:---:|
| <img src="figures/fig04_raw_emg_12ch.png" width="420"> | <img src="figures/fig13_activation_map.png" width="420"> |
| **Before and after filtering** | **Accuracy vs window length** |
| <img src="figures/fig12_before_after_filtering.png" width="420"> | <img src="figures/fig19_window_length.png" width="420"> |

## 📏 Protocol P1 (the fixed rules)

| Setting | Value |
|---|---|
| Model per | Subject |
| Classes | 41 (40 movements + rest) |
| Training repetitions | 1, 3, 4, 6 |
| Test repetitions | 2, 5 |
| Window / stride | 200 ms / 10 ms |
| sEMG filter | 20–450 Hz band-pass, 50 Hz notch |
| Seeds | 42, 137, 2026 |

## 🚀 Run it

```bash
pip install -r requirements.txt
```

```bash
jupyter lab DB7_EDA_Signal_Analysis.ipynb
```

---

<div align="center">

👨‍💻 **Team:** Shimul Kumar · Farzana Yeasmin Keya · Shormin Fiza · Anika Nawar<br>
🎓 **Supervisor:** Dr. Md. Tauhid Bin Iqbal, Assistant Professor, CSE, East West University<br>
📬 [Profiles and email addresses](../README.md#team) · [⬆️ Back to home](../README.md)

</div>
