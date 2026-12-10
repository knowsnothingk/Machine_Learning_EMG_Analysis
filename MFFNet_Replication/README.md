<!-- nav -->
[🏠 Home](../README.md) › **MFFNet_Replication**

---

# MFF-Net replication

> 📐 A rebuild of a published model, so we can compare fairly.

```mermaid
flowchart LR
    A["prepare_data.py<br/>(optional, local zips)"] --> B["MFFNet_Replication.ipynb<br/>Google Colab"] --> C["📊 Tables in Drive"]
```

| File | Purpose |
|---|---|
| `MFFNet_Replication.ipynb` | Full replication notebook |
| `prepare_data.py` | Builds small data files from local NinaPro zips |

> The [presentation](../LaTeX/PPTX/README.md) reports 67.19 % for a re-implementation against the published 92.47 %. Those outputs are not saved here.

Re-implementation of Chen et al., "sEMG-Based Gesture Recognition via Multi-Feature Fusion Network",
IEEE J. Biomed. Health Inform. 29(4), 2025, doi:10.1109/JBHI.2024.3522306.

## Run in Google Colab
1. Upload `MFFNet_Replication.ipynb` (File -> Upload notebook).
2. Runtime -> Change runtime type -> T4 GPU.
3. Run all and allow the Google Drive prompt. With `FAST_DEMO = True` (default) this only checks the pipeline.
4. Set `FAST_DEMO = False` and run all again for the full replication.

Outputs are saved under `MyDrive/MFFNet_Replication/results_*/`. Features and finished training runs are cached,
so after a disconnect, running all again resumes.

| Run | Subjects | Approximate download |
|---|---|---|
| `FAST_DEMO = True` | DB7 1-3, 21, 22; DB3 1, 2 | 3.5 GB |
| `FAST_DEMO = False` | DB7 1-22; DB3 1-11 | 15 GB |

The full run trains 7 module combinations x 3 groups on the intact subjects, plus 12 amputee runs and the baselines.
Expect it to take several Colab sessions.

## Status
The data, filtering, feature and split cells were run on synthetic recordings. The PyTorch, training, baseline and
table cells have only been syntax-checked, and nothing has been run on real NinaPro data yet.

Choices made where the paper is unclear are listed in the first cell of the notebook.

---

<div align="center">

👨‍💻 **Team:** Shimul Kumar · Farzana Yeasmin Keya · Shormin Fiza · Anika Nawar<br>
🎓 **Supervisor:** Dr. Md. Tauhid Bin Iqbal, Assistant Professor, CSE, East West University<br>
📬 [Profiles and email addresses](../README.md#team) · [⬆️ Back to home](../README.md)

</div>
