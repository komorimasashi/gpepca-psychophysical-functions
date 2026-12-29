"""Render the 90 observed-candidate shapes used in the paper."""

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/gpepca-shampoo-b7-mpl")
import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[2]
HERE = REPO / "results/shapes"
HERE.mkdir(parents=True, exist_ok=True)
DATA = REPO / "results/gpepca"
SRC = REPO / "analysis/shampoo"
COEFFICIENTS = REPO / "data/shape"
FIG = REPO / "results/figures"
FIG.mkdir(exist_ok=True)
SD_MULTIPLIER = 2.0
POSITIONS = ["-2 SD", "Mean", "+2 SD"]

rotation = np.genfromtxt(COEFFICIENTS / "rotation.csv", delimiter=",", skip_header=1)
mshape = np.genfromtxt(
    COEFFICIENTS / "mshape.csv", delimiter=",", skip_header=1
).reshape(-1)
sdev = np.genfromtxt(COEFFICIENTS / "sdev.csv", delimiter=",", skip_header=1).reshape(
    -1
)
assert rotation.shape == (400, 24) and mshape.shape == (400,) and sdev.shape == (24,)


def contour(x):
    # Exact convention of the saved reconstruction script: no extra factor 2.
    pc = np.zeros(24)
    pc[:3] = x
    pc[1] *= -1
    coeff = rotation @ (pc * sdev) + mshape
    t = np.linspace(0, 2 * np.pi, 241)
    h = np.arange(1, 81)[:, None]
    cos = np.cos(h * t)
    sin = np.sin(h * t)
    xc = cos.T @ coeff[200:280] + sin.T @ coeff[300:380]
    yc = cos.T @ coeff[:80] + sin.T @ coeff[100:180]
    return np.stack([xc, yc], axis=1)


outlines = {}
selections = {}
for concept in "ABCDE":
    with np.load(DATA / f"shampoo_{concept}_curves.npz") as a:
        scores = a["unregularized_scores"]
        np.testing.assert_allclose(scores.T @ scores, np.eye(3), atol=1e-10)
        np.testing.assert_allclose(scores.std(0), 1 / np.sqrt(12), atol=1e-10)
        selections[concept] = a["indices"].tolist()
        for i in range(3):
            for j, pos in enumerate(POSITIONS):
                for h, extreme in enumerate(["max", "min"]):
                    outlines[concept, extreme, i, pos] = contour(a["coords"][i, j, h])
(HERE / "selections.json").write_text(json.dumps(selections))
np.savez_compressed(
    HERE / "contours.npz",
    **{("_".join(map(str, k))).replace(" ", ""): v for k, v in outlines.items()},
)
all_xy = np.concatenate(list(outlines.values()))
lo = all_xy.min(0)
hi = all_xy.max(0)
pad = (hi - lo) * 0.04
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42})


def draw(group, extreme, stem, pdf=True):
    width = 3.7 * len(group)
    label_size = 12 if len(group) == 3 else 10
    heading_size = 14 if len(group) == 3 else 12
    fig, axes = plt.subplots(3, 3 * len(group), figsize=(width, 5.8), squeeze=False)
    fig.subplots_adjust(
        left=0.065 if len(group) > 1 else 0.11,
        right=0.995,
        bottom=0.025,
        top=0.90,
        wspace=0.045,
        hspace=0.07,
    )
    for ci, concept in enumerate(group):
        mid = axes[0, 3 * ci + 1].get_position()
        fig.text(
            (mid.x0 + mid.x1) / 2,
            0.975,
            f"Concept {concept}",
            ha="center",
            va="top",
            fontsize=heading_size,
            weight="bold",
        )
        for col, pos in enumerate(POSITIONS):
            axes[0, ci * 3 + col].set_title(pos, fontsize=label_size, pad=8)
        for row in range(3):
            for col, pos in enumerate(POSITIONS):
                ax = axes[row, ci * 3 + col]
                xy = outlines[(concept, extreme, row, pos)]
                ax.plot(xy[:, 0], xy[:, 1], color="#111111", lw=1.0)
                ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0])
                ax.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
                ax.set_aspect("equal")
                ax.axis("off")
            if ci == 0:
                axes[row, 0].text(
                    -0.12,
                    0.5,
                    f"PC{row + 1}",
                    transform=axes[row, 0].transAxes,
                    ha="right",
                    va="center",
                    fontsize=label_size,
                )
    fig.savefig(FIG / f"{stem}.png", dpi=180, facecolor="white")
    if pdf:
        fig.savefig(FIG / f"{stem}.pdf", facecolor="white")
    plt.close(fig)


for extreme in ["max", "min"]:
    draw("CD", extreme, f"shampoo_CD_pc123_{extreme}_2sd")
    draw("ABE", extreme, f"shampoo_ABE_pc123_{extreme}_2sd")
