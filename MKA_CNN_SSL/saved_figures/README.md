<!-- nav -->
[🏠 Home](../../README.md) › [MKA_CNN_SSL](../README.md) › **saved_figures**

---

# 🖼️ Saved figures

> Plots from earlier 90:10 runs on a **random-window split**, so read the accuracies as optimistic.

## 🎯 Supervised MKA-CNN

<img src="supervised_learning_curves.png" alt="Training and validation curves" width="850">

<img src="supervised_confusion_matrix.png" alt="Confusion matrices" width="850">

## 🧠 Self-supervised pre-training loss

| SimCLR | SimCLRv2 |
|:---:|:---:|
| <img src="ssl_loss_simclrv1.png" width="420"> | <img src="ssl_loss_simclrv2.png" width="420"> |
| **BYOL** | **TNC** |
| <img src="ssl_loss_byol.png" width="420"> | <img src="ssl_loss_tnc.png" width="420"> |

Loss values cannot be compared between methods, because each method optimises something different.

## 🗺️ t-SNE of BYOL features

<img src="byol_tsne.png" alt="t-SNE of BYOL features" width="600">

Each dot is a window and each colour a gesture. In this plot the colours are **mixed** within the groups, so it does not show separate gesture clusters.

---

<div align="center">

👨‍💻 **Team:** Shimul Kumar · Farzana Yeasmin Keya · Shormin Fiza · Anika Nawar<br>
🎓 **Supervisor:** Dr. Md. Tauhid Bin Iqbal, Assistant Professor, CSE, East West University<br>
📬 [Profiles and email addresses](../../README.md#team) · [⬆️ Back to home](../../README.md)

</div>
