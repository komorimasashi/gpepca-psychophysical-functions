"""Draw Figure 11 using individual GPPL predictions before GP-ePCA."""

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

REPO = Path(__file__).resolve().parents[2]
HERE = REPO / "results/posteriors"
HERE.mkdir(parents=True, exist_ok=True)
OUT = REPO / "results/figures"
OUT.mkdir(exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.labelsize": 10,
        "axes.titlesize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


concept = "C"
with np.load(REPO / "results/gpepca/shampoo_C_curves.npz") as data:
    grid, means, lo, hi = [
        data[key] for key in ("input_grid", "mean", "lower", "upper")
    ]
    if not np.all((lo <= means) & (means <= hi)):
        raise ValueError("Invalid posterior band")
    lower = float(np.floor(lo.min()))
    upper = float(np.ceil(hi.max()))
    fig, axes = plt.subplots(3, 4, figsize=(7.2, 5.3), sharex=True, sharey=True)
    for index, ax in enumerate(axes.flat):
        ax.fill_between(grid[:, 0], lo[index], hi[index], color="#d5d5d5", lw=0)
        ax.plot(grid[:, 0], means[index], color="#111111", lw=1.4)
        ax.axhline(0, color="#929292", lw=0.55, ls=":", zorder=0)
        ax.set_title(f"P{index + 1:02d}", loc="left", pad=3)
        ax.set_xlim(-1, 1)
        ax.set_ylim(lower, upper)
        ax.set_xticks([-1, 0, 1])
        ax.tick_params(length=3, width=0.6)
    fig.supxlabel(
        "Shape PC1 coordinate (shape PC2 = shape PC3 = 0)", y=0.035, fontsize=10
    )
    fig.supylabel("Latent utility", x=0.025, fontsize=10)
    fig.suptitle(f"Concept {concept}: individual GPPL posteriors", y=0.99, fontsize=11)
    handles = [
        Line2D([], [], color="#111111", lw=1.4, label="Posterior mean"),
        Patch(facecolor="#d5d5d5", edgecolor="none", label="Pointwise 95% interval"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.53, 0.954),
        ncol=2,
        frameon=False,
        fontsize=8,
    )
    fig.subplots_adjust(
        left=0.105, right=0.985, bottom=0.14, top=0.86, hspace=0.4, wspace=0.21
    )
    stem = OUT / f"shampoo_{concept}_individual_posteriors_pc1_slice"
    fig.savefig(
        stem.with_suffix(".pdf"),
        metadata={"Title": f"Concept {concept}: individual GPPL posteriors"},
    )
    fig.savefig(stem.with_suffix(".png"), dpi=220)
    plt.close(fig)
