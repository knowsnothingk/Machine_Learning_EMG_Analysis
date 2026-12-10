<div align="center">

<img src="assets/banner.svg" alt="Machine Learning EMG Analysis banner" width="100%">

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-deep%20learning-EE4C2C?logo=pytorch&logoColor=white)
![Colab](https://img.shields.io/badge/Google-Colab-F9AB00?logo=googlecolab&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-NinaPro%20DB7-6A5ACD)
![Status](https://img.shields.io/badge/Status-research%20in%20progress-yellow)

[💡 Idea](#idea) · [🗂️ Folders](#folders) · [📊 Results](#results) · [🚀 Start](#start) · [👥 Team](#team)

</div>

---

<a id="idea"></a>
## 💡 What is this project? (in plain words)

When you move your hand, the muscles in your forearm produce tiny electrical signals. Sensors on the skin can record them. This is called **surface electromyography (sEMG)**.

This project teaches a computer to **look at those signals and tell which hand gesture you made**. That is useful for:

| 🦾 Prosthetic hands | 🏥 Rehabilitation | 🎮 Touch-free control |
|:---:|:---:|:---:|
| Let an artificial hand follow the user's intent | Track recovery of movement | Control devices with gestures |

**The research question:** labelling signals by hand is slow and tiring. Can a model first learn from **unlabelled** signals (*self-supervised learning*), and then need less labelled data?

### 🔄 How it works

```mermaid
flowchart LR
    A["💪 Forearm muscles"] --> B["📡 12 wireless sensors<br/>sEMG + motion"]
    B --> C["🧹 Clean and cut<br/>into 200 ms windows"]
    C --> D["🧠 Pre-train without labels<br/>SimCLR · BYOL · TNC"]
    D --> E["🎯 Fine-tune with labels"]
    E --> F["✋ Predicted gesture"]
```

### 📖 Words you will see

| Term | Meaning |
|---|---|
| **sEMG** | Electrical muscle signal measured on the skin |
| **ACC** | Accelerometer, which measures how the arm moves |
| **NinaPro DB7** | Public dataset: 22 people (20 intact, 2 amputees) |
| **MKA-CNN** | Our compact neural network (*Multi-Kernel Attention 1D CNN*) |
| **SSL** | Self-supervised learning: learning without labels first |
| **Window** | A short slice of signal (usually 200 ms) that gets one prediction |
| **Held-out repetition** | The model is tested on movement attempts it never saw |

---

<a id="folders"></a>
## 🗂️ Repository map

```mermaid
flowchart TD
    ROOT["📦 Machine_Learning_EMG_Analysis"]
    ROOT --> A["🔬 DB7_Analysis<br/>explore the data, fix the rules"]
    ROOT --> B["🧪 MKA_CNN_V0.1<br/>original experiments"]
    ROOT --> C["🔁 MKA_CNN_SSL<br/>clean rerun of the paper"]
    ROOT --> D["⚡ SSL_Pipeline<br/>signal to real-time control"]
    ROOT --> E["📐 MFFNet_Replication<br/>reproduce a published model"]
    ROOT --> F["📄 LaTeX<br/>paper and slides"]
```

| Folder | What you find there | Best for |
|---|---|---|
| [🔬 `DB7_Analysis/`](DB7_Analysis/README.md) | Data exploration, 19 figures, fixed test protocol, report | Understanding the data |
| [🧪 `MKA_CNN_V0.1/`](MKA_CNN_V0.1/README.md) | All original notebooks and result tables | Seeing what was tried |
| [🔁 `MKA_CNN_SSL/`](MKA_CNN_SSL/README.md) | One Colab notebook that reruns the paper | Reproducing results |
| [⚡ `SSL_Pipeline/`](SSL_Pipeline/README.md) | VICReg pipeline with a streaming demo | Real-time ideas |
| [📐 `MFFNet_Replication/`](MFFNet_Replication/README.md) | Re-implementation of MFF-Net | Comparing with published work |
| [📄 `LaTeX/`](LaTeX/README.md) | Manuscript and presentation | Reading the story |
| [🖼️ `assets/`](assets/README.md) | Images used by these pages | — |

---

<a id="results"></a>
## 📊 Results

> [!IMPORTANT]
> **How the data is split changes the score a lot.** Windows overlap, so splitting them at random puts nearly the same signal in both training and testing. Scores near 99 % come from that kind of split and are **optimistic**. Testing on held-out repetitions is the fairer measure.

<div align="center">
<img src="DB7_Analysis/figures/fig18_leakage.png" alt="Accuracy with random windows compared with held-out repetitions" width="80%"><br>
<sub>Same data, same models, different split rule (DB7 Subject 1 only).</sub>
</div>

### ✅ Held-out repetitions (17 gestures), as reported in our [presentation](LaTeX/PPTX/README.md)

| Model | Accuracy |
|---|---|
| Fine-tuned SSL (range over the four methods) | **82.51 – 83.10 %** |
| MKA-CNN, trained from scratch | 80.91 % |
| DeepCNN | 83.88 % |
| DNN (sEMG + ACC) | 82.22 % |
| DNN (sEMG only) | 66.75 % |

**What we learned**

- 📈 Adding motion data (ACC) helps a lot: **+15.47 points** for the DNN.
- 🪶 MKA-CNN has **11.5× fewer parameters** than DeepCNN (515 k vs 5.94 M).
- ⚖️ Fine-tuned SSL scored 1.6 – 2.2 points above MKA-CNN from scratch, but one run cannot establish a ranking.
- 🏷️ With only 10 % of labels, frozen encoders reached 43 – 60 %, so label savings are **not yet shown**.

### ⚠️ Random-window split (optimistic, 90:10), from the saved notebooks

| Supervised | Accuracy | | Fine-tuned SSL (MKA encoder) | Accuracy |
|---|---|---|---|---|
| MKA 1D-CNN | 98.72 % | | BYOL | 98.92 % |
| DeepCNN | 98.03 % | | TNC | 98.68 % |
| TinyMyo | 97.81 % | | SimCLRv2 | 98.36 % |
| DNN | 92.83 % | | SimCLR | 98.12 % |

> Do not compare these two groups of numbers with each other, or with published papers that use another protocol. All results here are subject-dependent: none tests a completely new person.

---

<a id="start"></a>
## 🚀 Getting started

**1. Clone the repository**

```bash
git clone https://github.com/shimulshoishob/Machine_Learning_EMG_Analysis.git
```

**2. Get the data.** NinaPro DB7 is **not** included. Download it from <https://ninapro.hevs.ch> and follow its terms and citation requirements.

**3. Choose your path**

| I want to… | Go to |
|---|---|
| 👀 Just read about it | [Presentation](LaTeX/PPTX/README.md) or [paper](LaTeX/README.md) |
| 🔬 Explore the signals | [DB7 analysis](DB7_Analysis/README.md) |
| 🔁 Rerun the paper's experiments | [MKA_CNN_SSL](MKA_CNN_SSL/README.md) |
| ⚡ Try the pipeline in Colab | [Open in Colab](https://colab.research.google.com/github/shimulshoishob/Machine_Learning_EMG_Analysis/blob/main/SSL_Pipeline/EMG_SSL_Pipeline.ipynb) (see [notes](SSL_Pipeline/README.md) first) |

**Main tools:** Python · NumPy · SciPy · pandas · scikit-learn · PyTorch · Matplotlib · Jupyter / Google Colab

---

<a id="team"></a>
## 👥 Team & Supervisor

**Department of Computer Science and Engineering, East West University, Dhaka, Bangladesh**

### 👨‍💻 Researchers

| Name | Student ID | Email | Profile |
|---|---|---|---|
| **Shimul Kumar** | 2023-3-60-157 | [2023-3-60-157@std.ewubd.edu](mailto:2023-3-60-157@std.ewubd.edu)<br>[shimulkumarshoishob@gmail.com](mailto:shimulkumarshoishob@gmail.com) | [GitHub](https://github.com/shimulshoishob) |
| **Farzana Yeasmin Keya** | 2023-3-60-245 | [2023-3-60-245@std.ewubd.edu](mailto:2023-3-60-245@std.ewubd.edu) | — |
| **Shormin Fiza** | 2023-3-60-243 | [2023-3-60-243@std.ewubd.edu](mailto:2023-3-60-243@std.ewubd.edu)<br>[shorminfiza@gmail.com](mailto:shorminfiza@gmail.com) | — |
| **Anika Nawar** | 2023-3-60-115 | [2023-3-60-115@std.ewubd.edu](mailto:2023-3-60-115@std.ewubd.edu) | — |

### 🎓 Supervisor

| Name | Position | Email | Profile |
|---|---|---|---|
| **Dr. Md. Tauhid Bin Iqbal** | Assistant Professor, Dept. of CSE, East West University | [tauhid.iqbal@ewubd.edu](mailto:tauhid.iqbal@ewubd.edu) | [Faculty page](https://fse.ewubd.edu/computer-science-engineering/faculty-view/tauhid.iqbal) · [Google Scholar](https://scholar.google.com/citations?user=eoNUvjEAAAAJ) |

---

<div align="center">

⭐ If this work helps you, please star the repository.

<sub>Academic research project. Not a medical device and not for clinical use.</sub>

</div>
