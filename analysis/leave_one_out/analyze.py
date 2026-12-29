import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/gpepca-mpl")
from pathlib import Path
import sys, json, csv
import numpy as np
from scipy.linalg import (
    cho_factor,
    cho_solve,
    cholesky,
    solve_triangular,
    subspace_angles,
)
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "results/leave_one_out"
ROOT.mkdir(parents=True, exist_ok=True)
SOURCE = REPO / "analysis/rectangle"
sys.path.insert(0, str(SOURCE))


def sym(a):
    return (a + a.T) / 2


m = joblib.load(REPO / "models/rectangle.pkl")
x = np.linspace(-1, 1, 1601)
q = np.full(x.size, 2 / (x.size - 1))
q[[0, -1]] *= 0.5
cross = m.params["signal_variance"] * np.exp(
    -0.5 * ((x[:, None] - m.x_all.T) / m.params["length"]) ** 2
)
T = cho_solve(cho_factor(sym(m.K), lower=True), cross.T).T
Cfull = sym(m.A.mean(0))
white = cholesky(Cfull, lower=True)


def fit(ids):
    mu = m.a[ids]
    mean = mu.mean(0)
    M = (mu - mean).T
    C = sym(m.A[ids].mean(0))
    e, w = np.linalg.eigh(sym(M.T @ cho_solve(cho_factor(C, lower=True), M)))
    e = np.maximum(e[::-1], 0)
    w = w[:, ::-1][:, :3]
    U = M @ w
    curves = T @ U * 2 / np.sqrt(len(ids))
    rec = T @ (mean[:, None] + U @ w.T)
    assert np.allclose(w.T @ w, np.eye(3))
    return U, curves, rec, e, mean


U0, curves0, rec0, e0, mean0 = fit(np.arange(20))
# Eigenvector signs are arbitrary; choose full axes to match prior comparison.
reference = np.load(ROOT.parent / "fpca/comparison_arrays.npz")["GP_component_2sd"]
for j in range(3):
    if np.dot(curves0[:, j] * q, reference[:, j]) < 0:
        U0[:, j] *= -1
        curves0[:, j] *= -1
rows = []
allcurves = []
allrecs = []
for omit in range(20):
    ids = np.delete(np.arange(20), omit)
    U, curves, rec, e, mean = fit(ids)
    for j in range(3):
        if np.dot(q * curves0[:, j], curves[:, j]) < 0:
            U[:, j] *= -1
            curves[:, j] *= -1
    row = {"excluded_participant": omit + 1}
    for L in [2, 3]:
        row[f"angle_Cfull_{L}d_deg"] = float(
            np.degrees(
                subspace_angles(
                    solve_triangular(white, U0[:, :L], lower=True),
                    solve_triangular(white, U[:, :L], lower=True),
                )
            ).max()
        )
        row[f"angle_L2_{L}d_deg"] = float(
            np.degrees(
                subspace_angles(
                    np.sqrt(q[:, None]) * (T @ U0[:, :L]),
                    np.sqrt(q[:, None]) * (T @ U[:, :L]),
                )
            ).max()
        )
    for j in range(3):
        row[f"PC{j + 1}_curve_cosine"] = float(
            np.dot(q * curves0[:, j], curves[:, j])
            / np.sqrt(np.dot(q, curves0[:, j] ** 2) * np.dot(q, curves[:, j] ** 2))
        )
    delta = rec - rec0[:, ids]
    row["reconstruction_RMSE"] = float(
        np.sqrt(np.sum(q[:, None] * delta**2) / (2 * len(ids)))
    )
    row["reconstruction_max_abs"] = float(abs(delta).max())
    row["cumulative_ratio_3"] = float(e[:3].sum() / e.sum())
    row["lambda3_over_lambda4"] = float(e[2] / e[3])
    rows.append(row)
    allcurves.append(curves)
    allrecs.append(rec)
with (ROOT / "leave_one_out.csv").open("w") as h:
    w = csv.DictWriter(h, fieldnames=rows[0])
    w.writeheader()
    w.writerows(rows)
summary = {
    "full_cumulative_ratio_3": float(e0[:3].sum() / e0.sum()),
    "full_lambda3_over_lambda4": float(e0[2] / e0[3]),
    "metrics": {},
}
for key in rows[0]:
    if key == "excluded_participant":
        continue
    a = np.array([r[key] for r in rows])
    summary["metrics"][key] = {
        "min": float(a.min()),
        "median": float(np.median(a)),
        "max": float(a.max()),
        "max_participant": int(np.argmax(a) + 1),
        "min_participant": int(np.argmin(a) + 1),
    }
(ROOT / "summary.json").write_text(json.dumps(summary, indent=2))
np.savez_compressed(
    ROOT / "curves.npz",
    x=x,
    full_component_curves=curves0,
    loo_component_curves=np.array(allcurves),
    full_reconstruction=rec0,
    loo_reconstruction=np.array(allrecs),
)
fig, axs = plt.subplots(1, 3, figsize=(12, 3.7))
for j, ax in enumerate(axs):
    for c in allcurves:
        ax.plot(x, c[:, j], color="gray", alpha=0.35, lw=0.8)
    ax.plot(x, curves0[:, j], color="tab:blue", lw=2, label="All 20 participants")
    ax.plot([], [], color="gray", label="Leave one participant out")
    ax.set_title(f"PC{j + 1}: mean-relative +2 SD")
    ax.set_xlabel("Transformed log aspect ratio r")
axs[0].set_ylabel("Standardized rating")
axs[0].legend(fontsize=7)
fig.tight_layout()
fig.savefig(ROOT / "component_sensitivity.png", dpi=160)
plt.close(fig)
print(json.dumps(summary, indent=2))
