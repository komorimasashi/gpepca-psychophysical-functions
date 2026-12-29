"""Render saved leave-one-out curves with the manuscript's PC3 display sign.

No GP estimation, eigenvalue decomposition, or leave-one-out analysis runs here.
The saved analysis arrays and the original sensitivity figure remain unchanged.
"""

from pathlib import Path
import hashlib
import os
import tempfile

os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "sjpr_ch4_display_mpl")
)

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2] / "results"
SOURCE = ROOT / "leave_one_out"
INPUT = SOURCE / "curves.npz"
OUTPUT = ROOT / "figures" / "rectangle_leave_one_out.png"
DISPLAY_SIGNS = np.array([1.0, 1.0, -1.0])


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    originals = [INPUT, SOURCE / "component_sensitivity.png", SOURCE / "summary.json"]
    original_hashes = {path: digest(path) for path in originals}
    with np.load(INPUT) as data:
        x = data["x"]
        full = data["full_component_curves"]
        loo = data["loo_component_curves"]

    assert full.shape == (len(x), 3)
    assert loo.shape == (20, len(x), 3)
    shown_full = full * DISPLAY_SIGNS
    shown_loo = loo * DISPLAY_SIGNS
    assert np.array_equal(shown_full[:, :2], full[:, :2])
    assert np.array_equal(shown_loo[:, :, :2], loo[:, :, :2])
    assert np.array_equal(shown_full[:, 2], -full[:, 2])
    assert np.array_equal(shown_loo[:, :, 2], -loo[:, :, 2])

    # Keep the plotting style and labels of the original analyze.py.
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.7))
    for j, axis in enumerate(axes):
        for curve in shown_loo:
            axis.plot(x, curve[:, j], color="gray", alpha=0.35, lw=0.8)
        axis.plot(
            x,
            shown_full[:, j],
            color="tab:blue",
            lw=2,
            label="All 20 participants",
        )
        axis.plot([], [], color="gray", label="Leave one participant out")
        axis.set_title(f"PC{j + 1}: mean-relative +2 SD")
        axis.set_xlabel("Transformed log aspect ratio r")
    axes[0].set_ylabel("Standardized rating")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    OUTPUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUTPUT, dpi=160)
    plt.close(fig)

    assert all(digest(path) == expected for path, expected in original_hashes.items())
    print(f"Saved {OUTPUT}")
    print("Display signs: [1, 1, -1]; original arrays, figure, and summary unchanged.")


if __name__ == "__main__":
    main()
