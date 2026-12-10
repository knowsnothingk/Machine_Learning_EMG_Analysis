<!-- nav -->
[🏠 Home](../../README.md) › [DB7_Analysis](../README.md) › **matToNpz**

---

# 🔄 `.mat` to `.npz` converter

> Turns raw NinaPro DB7 files into compact per-subject files of filtered, windowed EMG.

```mermaid
flowchart LR
    A["S1_E1_A1.mat<br/>S1_E2_A1.mat"] --> B["conver_to_npz.py<br/>filter + window"] --> C["s1.npz<br/>X, y, rep"]
```

| Output array | Shape | Meaning |
|---|---|---|
| `X` | (N, 12, window) | EMG windows |
| `y` | (N,) | Gesture label |
| `rep` | (N,) | Repetition number |

## 🚀 Usage

```bash
python conver_to_npz.py --root ./ninapro_db7
```

```bash
python conver_to_npz.py --subjects 1 2 3
```

---

<div align="center">

👨‍💻 **Team:** Shimul Kumar · Farzana Yeasmin Keya · Shormin Fiza · Anika Nawar<br>
🎓 **Supervisor:** Dr. Md. Tauhid Bin Iqbal, Assistant Professor, CSE, East West University<br>
📬 [Profiles and email addresses](../../README.md#team) · [⬆️ Back to home](../../README.md)

</div>
