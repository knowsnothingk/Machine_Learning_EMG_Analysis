<!-- nav -->
[🏠 Home](../../README.md) › [MKA_CNN_V0.1](../README.md) › **03_ssl_benchmark**

---

# 🧠 03 · Self-supervised benchmark

> Which learning-without-labels method works best, and with which network?

> [!WARNING]
> Uses a **random-window split**: scores are optimistic.

```mermaid
flowchart LR
    A["Unlabelled windows"] --> B["SimCLR · SimCLRv2<br/>BYOL · TNC"] --> C["Encoder"] --> D["Linear probe<br/>or fine-tune"]
```

| Folder | Encoder |
|---|---|
| [`mka_cnn_encoder/`](mka_cnn_encoder/README.md) | 🧠 Proposed MKA-CNN |
| [`resnet1d_encoder/`](resnet1d_encoder/README.md) | 🏗️ ResNet1D |
| [`dnn_encoder/`](dnn_encoder/README.md) | 📐 DNN |
| [`patchtst_encoder/`](patchtst_encoder/README.md) | 🔭 PatchTST (not in the paper) |

📊 Full tables: [`report.md`](report.md)

| Fine-tuned (%) | MKA | ResNet1D | DNN |
|---|---|---|---|
| SimCLR | 98.12 | **98.33** | 86.69 |
| SimCLRv2 | **98.36** | 98.21 | 86.57 |
| BYOL | **98.92** | 98.68 | 85.53 |
| TNC | **98.68** | 98.40 | 90.69 |

---

<div align="center">

👨‍💻 **Team:** Shimul Kumar · Farzana Yeasmin Keya · Shormin Fiza · Anika Nawar<br>
🎓 **Supervisor:** Dr. Md. Tauhid Bin Iqbal, Assistant Professor, CSE, East West University<br>
📬 [Profiles and email addresses](../../README.md#team) · [⬆️ Back to home](../../README.md)

</div>
