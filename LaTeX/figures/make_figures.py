"""Draw Figures 1-5 of the paper from the architecture in MKA_CNN_SSL (one IEEE column wide).

    python make_figures.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})

DATA, CONV, ATT, HEAD, LOSS, AUG = "#eeeeee", "#cfe2f3", "#fce5cd", "#d9ead3", "#f4cccc", "#e6dcf0"
W = 3.5  # inches; one coordinate unit = 0.1 inch


def canvas(height):
    fig = plt.figure(figsize=(W, height / 10))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W * 10)
    ax.set_ylim(0, height)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, text, color, size=6.8, dashed=False):
    """Box centred on (x, y)."""
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.5",
                                fc=color, ec="#333333", lw=0.7, ls="--" if dashed else "-"))
    ax.text(x, y, text, ha="center", va="center", fontsize=size, linespacing=1.25)


def arrow(ax, a, b, dashed=False, both=False):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="<|-|>" if both else "-|>", mutation_scale=7,
                                 lw=0.8, color="#333333", ls="--" if dashed else "-", shrinkA=0, shrinkB=0))


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(HERE, f"{name}.{ext}"), dpi=300)
    plt.close(fig)


def chain(ax, x, top, items, w, gap=1.3):
    """Stack boxes downwards, joined by arrows. items = (text, colour, height). Returns the bottom edge."""
    y = top
    for i, (text, color, h) in enumerate(items):
        if i:
            arrow(ax, (x, y), (x, y - gap))
            y -= gap
        box(ax, x, y - h / 2, w, h, text, color)
        y -= h
    return y


# ---------------------------------------------------------------- Figure 1: overview
fig, ax = canvas(55)
bottom = chain(ax, 17.5, 54, [
    ("Input window: 48 channels × 400 samples\n(12 sEMG + 36 ACC, 200 ms at 2 kHz)", DATA, 5),
    ("Stage 1: two Conv1D, 64 filters, k = 7\n+ max pooling", CONV, 5),
    ("Channel attention", ATT, 3),
    ("Stage 2: two Conv1D, 128 filters, k = 5\n+ max pooling", CONV, 5),
    ("Channel attention", ATT, 3),
    ("Stage 3: two Conv1D, 256 filters, k = 3", CONV, 4),
    ("Global average pooling (256)", DATA, 3.5),
], 29)
for x in (9, 26):
    arrow(ax, (17.5, bottom), (x, bottom - 3.4))
top = bottom - 3.4
ax.text(9, 1.8, "Self-supervised pre-training", ha="center", fontsize=6.8, style="italic")
ax.text(26, 1.8, "Supervised model", ha="center", fontsize=6.8, style="italic")
chain(ax, 9, top, [("Linear 128 + BN", HEAD, 4), ("Projection head\nand SSL loss", LOSS, 5)], 15)
chain(ax, 26, top, [("Linear 128, ReLU,\ndropout 0.3", HEAD, 4), ("Linear 17\ngesture classes", LOSS, 5)], 15)
save(fig, "fig1_mka_overview")

# ---------------------------------------------------------------- Figure 2: layer by layer
rows = [
    ("Input", "48 × 400", "0", DATA),
    ("Conv1D(64, k=7) + BN + ReLU, ×2", "64 × 400", "50,432", CONV),
    ("MaxPool(2)", "64 × 200", "0", DATA),
    ("Channel attention (64→16→64)", "64 × 200", "2,128", ATT),
    ("Conv1D(128, k=5) + BN + ReLU, ×2", "128 × 200", "123,392", CONV),
    ("MaxPool(2)", "128 × 100", "0", DATA),
    ("Channel attention (128→32→128)", "128 × 100", "8,352", ATT),
    ("Conv1D(256, k=3) + BN + ReLU, ×2", "256 × 100", "295,936", CONV),
    ("Global average pooling", "256", "0", DATA),
    ("Linear(128) + BN", "128", "33,152", HEAD),
]
assert sum(int(r[2].replace(",", "")) for r in rows) == 513_392      # the notebook's encoder size
fig, ax = canvas(40)
for x, title in ((10.5, "Layer"), (25, "Output"), (31.5, "Params")):
    ax.text(x, 38.3, title, ha="center", va="center", fontsize=7, weight="bold")
for i, (layer, shape, params, color) in enumerate(rows):
    y = 35.5 - 3.1 * i
    box(ax, 10.5, y, 20, 2.7, layer, color, size=6.3)
    box(ax, 25, y, 7, 2.7, shape, "white", size=6.3)
    box(ax, 31.5, y, 5.5, 2.7, params, "white", size=6.3)
ax.text(17.5, 3.5, "SSL encoder total: 513,392 parameters", ha="center", fontsize=7, weight="bold")
ax.text(17.5, 1.3, "Supervised model (own 17-class head): 515,329", ha="center", fontsize=6.5)
save(fig, "fig2_mka_layers")

# ---------------------------------------------------------------- Figure 3: SimCLR
fig, ax = canvas(39)
box(ax, 17.5, 36.5, 16, 3.4, "Input window x", DATA)
for x, n in ((9, 1), (26, 2)):
    arrow(ax, (17.5, 34.8), (x, 32.4))
    chain(ax, x, 32.4, [(f"Strong augmentation\nview {n}", AUG, 4.4), ("Encoder f", CONV, 3.4),
                        ("Projection head g", HEAD, 3.4), (f"z{'₁' if n == 1 else '₂'}", DATA, 3)], 14.5, gap=1.6)
    arrow(ax, (x, 13.4), (17.5, 9.2))
arrow(ax, (16.3, 24.7), (18.7, 24.7), both=True)
ax.text(17.5, 26, "shared\nweights", ha="center", va="bottom", fontsize=5.8)
box(ax, 17.5, 6.5, 31, 5.4, "NT-Xent loss (temperature 0.1)\npull z₁ and z₂ together,\npush apart all other windows in the batch", LOSS)
ax.text(17.5, 1.5, "SimCLRv2: three-layer head, first layer kept afterwards", ha="center", fontsize=6.2, style="italic")
save(fig, "fig3_simclr")

# ---------------------------------------------------------------- Figure 4: BYOL
fig, ax = canvas(44)
box(ax, 17.5, 41.5, 16, 3.4, "Input window x", DATA)
arrow(ax, (17.5, 39.8), (9, 37.4))
arrow(ax, (17.5, 39.8), (26, 37.4))
ax.text(0.6, 41.5, "Online", fontsize=7, weight="bold", va="center")
ax.text(34.4, 41.5, "Target", fontsize=7, weight="bold", va="center", ha="right")
chain(ax, 9, 37.4, [("Weak augmentation", AUG, 3.6), ("Encoder fθ", CONV, 3.4),
                    ("Projector gθ", HEAD, 3.4), ("Predictor qθ", HEAD, 3.4)], 14, gap=1.6)
chain(ax, 26, 37.4, [("Strong augmentation", AUG, 3.6), ("Encoder fξ", CONV, 3.4),
                     ("Projector gξ", HEAD, 3.4), ("Stop gradient", DATA, 3.4)], 14, gap=1.6)
for y in (30.5, 25.5):
    arrow(ax, (16, y), (19, y), dashed=True)
ax.text(17.5, 22.3, "EMA\nof θ", ha="center", va="center", fontsize=5.8)
arrow(ax, (9, 18.8), (14, 13))
arrow(ax, (26, 18.8), (21, 13))
box(ax, 17.5, 10.5, 24, 4.6, "Loss: 2 − 2 · cosine similarity\n(also computed with views swapped)", LOSS)
ax.text(17.5, 5, "ξ ← τξ + (1 − τ)θ,   τ rises from 0.996 to 1", ha="center", fontsize=6.8)
ax.text(17.5, 2, "No negative pairs", ha="center", fontsize=6.5, style="italic")
save(fig, "fig4_byol")

# ---------------------------------------------------------------- Figure 5: TNC
fig, ax = canvas(45)
t = np.linspace(1, 34, 900)
rng = np.random.default_rng(3)
envelope = 0.35 + 1.6 * np.exp(-((t - 8) / 3) ** 2) + 1.3 * np.exp(-((t - 25) / 4) ** 2)
ax.plot(t, 38 + envelope * rng.normal(0, 1, len(t)) * 0.9, color="#555555", lw=0.4)
ax.text(17.5, 44, "One subject's recording over time (schematic)", ha="center", fontsize=6.5, style="italic")
ax.axvspan(11, 21, ymin=32 / 45, ymax=42.5 / 45, color="#d9ead3", alpha=0.45, lw=0)
for x, color in ((15, "#1c4587"), (18, "#38761d"), (4, "#990000"), (29, "#990000")):
    ax.add_patch(plt.Rectangle((x - 1, 33.5), 2, 8, fill=False, ec=color, lw=1.1))
for x, text in ((15, "xₜ"), (18, "x₊"), (4, "x₋"), (29, "x₋")):
    ax.text(x, 32.7, text, ha="center", va="top", fontsize=7)
arrow(ax, (11, 29.6), (21, 29.6), both=True)
ax.text(16, 28.6, "neighbourhood ±1,000 samples (±0.5 s)", ha="center", va="top", fontsize=6)
for x, text in ((6, "Anchor xₜ"), (17.5, "Neighbour x₊"), (29, "5 non-neighbours x₋")):
    box(ax, x, 23.5, 10.6, 3.2, text, DATA, size=6.3)
    arrow(ax, (x, 21.9), (x, 20.3))
box(ax, 17.5, 18.6, 33, 3.2, "Weak augmentation", AUG)
arrow(ax, (17.5, 17), (17.5, 15.4))
box(ax, 17.5, 13.7, 33, 3.2, "Shared MKA-CNN encoder", CONV)
arrow(ax, (17.5, 12.1), (17.5, 10.5))
box(ax, 17.5, 8.3, 29, 4.2, "Discriminator: pair (xₜ, x) → 512 → 1\nis x a neighbour of xₜ?", HEAD)
arrow(ax, (17.5, 6.2), (17.5, 4.6))
box(ax, 17.5, 2.7, 29, 3.6, "Binary cross-entropy: x₊ → 1,  x₋ → 0", LOSS)
save(fig, "fig5_tnc")
print("saved 5 figures in", HERE)
