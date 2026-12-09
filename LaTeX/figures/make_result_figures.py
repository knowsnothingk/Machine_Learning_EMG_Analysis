#!/usr/bin/env python3
"""Draw Figures 6, 8 and 9 of the paper from results.json.

    python make_result_figures.py path/to/results.json

Figure 7 (t-SNE) needs the trained weights, so it is the image saved by the notebook.
Use the results.json of the last run (part B): it holds every method.
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({"font.family": "serif", "font.size": 8, "pdf.fonttype": 42})

with open(sys.argv[1]) as f:
    R = json.load(f)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), bbox_inches="tight")
    plt.close(fig)


# Figure 6: pre-training loss
fig, axes = plt.subplots(2, 2, figsize=(3.5, 3.2), sharex=True)
for ax, (m, title) in zip(axes.ravel(), [("simclr", "SimCLR"), ("simclr2", "SimCLRv2"),
                                         ("byol", "BYOL"), ("tnc", "TNC")]):
    h = R[f"heldout_rep/db7/ssl/{m}"]
    x = np.arange(1, len(h["train"]) + 1)
    ax.plot(x, h["train"], label="train", lw=1)
    ax.plot(x, h["val"], label="validation", lw=1, ls="--")
    ax.set_title(title)
for ax in axes[1]:
    ax.set_xlabel("Epoch")
for ax in axes[:, 0]:
    ax.set_ylabel("Loss")
axes[0, 0].legend(frameon=False)
save(fig, "fig6_ssl_loss.pdf")

# Figure 8: supervised learning curves
h = R["heldout_rep/db7/sup/90"]["history"]
x = np.arange(1, len(h["train_loss"]) + 1)
fig, (a, b) = plt.subplots(1, 2, figsize=(3.5, 1.8))
a.plot(x, h["train_loss"], label="train", lw=1)
a.plot(x, h["val_loss"], label="validation", lw=1, ls="--")
a.set_ylabel("Loss")
a.set_ylim(0, 1.6)
a.legend(frameon=False, loc="upper right")
b.plot(x, 100 * np.array(h["val_acc"]), lw=1)
b.set_ylabel("Validation accuracy (%)")
for ax in (a, b):
    ax.set_xlabel("Epoch")
    ax.axvline(h["best_epoch"], color="grey", lw=0.8, ls=":")
save(fig, "fig8_supervised_curves.pdf")

# Figure 9: confusion matrices of the supervised MKA-CNN
cm = np.array(R["heldout_rep/db7/sup/90"]["confusion"])
names = [f"G{i}" for i in range(13, 30)]
fig, axes = plt.subplots(1, 2, figsize=(7.16, 3.2))
for ax, m, title in zip(axes, [cm, 100 * cm / cm.sum(1, keepdims=True)], ["Count", "Row-normalised (%)"]):
    im = ax.imshow(m, cmap="Blues")
    ax.set_xticks(range(17), names, rotation=90, fontsize=6)
    ax.set_yticks(range(17), names, fontsize=6)
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    fig.colorbar(im, ax=ax, fraction=0.046)
save(fig, "fig9_confusion.pdf")

# numbers quoted in the text
recall = np.diag(cm) / cm.sum(1)
off = cm / cm.sum(1, keepdims=True)
np.fill_diagonal(off, 0)
order = np.argsort(recall)
print("supervised: best epoch", h["best_epoch"], "of", len(x))
print("lowest recall:", [(names[i], round(100 * float(recall[i]), 1)) for i in order[:4]])
print("highest recall:", [(names[i], round(100 * float(recall[i]), 1)) for i in order[-3:]])
for k in np.argsort(off.ravel())[::-1][:4]:
    i, j = divmod(int(k), 17)
    print(f"confused: {names[i]} -> {names[j]} {100 * off[i, j]:.1f}%")
for m in ("simclr", "simclr2", "byol", "tnc"):
    h = R[f"heldout_rep/db7/ssl/{m}"]
    ft = R[f"heldout_rep/db7/{m}/finetune"]
    print(f"{m}: loss train {h['train'][0]:.3f}->{h['train'][-1]:.3f} val {h['val'][0]:.3f}->{h['val'][-1]:.3f} "
          f"(min {min(h['val']):.3f} at {int(np.argmin(h['val'])) + 1}) | fine-tune {ft['minutes']:.1f} min, "
          f"best epoch {ft['history']['best_epoch']}")
for k in ("sup", "sup_deepcnn", "sup_dnn"):
    r = R[f"heldout_rep/db7/{k}/90"]
    print(k, f"{r['minutes']:.1f} min, per subject {100 * r['subj_mean']:.1f} +- {100 * r['subj_std']:.1f}")
