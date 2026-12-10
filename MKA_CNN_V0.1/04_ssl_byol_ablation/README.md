<!-- nav -->
[🏠 Home](../../README.md) › [MKA_CNN_V0.1](../README.md) › **04_ssl_byol_ablation**

---

# 🔧 04 · BYOL ablation

> How much do **training data** and **pre-training length** matter for BYOL?

> [!WARNING]
> Uses a **random-window split**: scores are optimistic.

| Split | 250 epochs | 200 epochs | 150 epochs |
|---|---|---|---|
| 90:10 | 98.92 | 98.77 | 98.72 |
| 50:50 | 96.78 | 96.70 | 96.71 |
| 10:90 | 86.01 | 86.90 | 86.56 |

💡 The amount of labelled data matters far more than the number of epochs.

| Folder | Pre-training |
|---|---|
| [`epochs_250/`](epochs_250/README.md) | 250 epochs |
| [`epochs_200/`](epochs_200/README.md) | 200 epochs |
| [`epochs_150/`](epochs_150/README.md) | 150 epochs |

📊 All nine splits: [`report.md`](report.md)

---

<div align="center">

👨‍💻 **Team:** Shimul Kumar · Farzana Yeasmin Keya · Shormin Fiza · Anika Nawar<br>
🎓 **Supervisor:** Dr. Md. Tauhid Bin Iqbal, Assistant Professor, CSE, East West University<br>
📬 [Profiles and email addresses](../../README.md#team) · [⬆️ Back to home](../../README.md)

</div>
