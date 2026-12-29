"""A2: same frozen GP posterior means; only the PCA metric changes."""

import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/gpepca-mpl")
from pathlib import Path
import sys, json, csv
import numpy as np
import joblib
from scipy.linalg import cho_factor, cho_solve, subspace_angles, orthogonal_procrustes
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "results/fpca"
ROOT.mkdir(parents=True, exist_ok=True)
SOURCE = REPO / "analysis/rectangle"
sys.path.insert(0, str(SOURCE))


def sym(a):
    return (a + a.T) / 2


def eigen(a):
    e, w = np.linalg.eigh(sym(a))
    return np.maximum(e[::-1], 0), w[:, ::-1]


def fractions(w, G):
    return float(np.trace(w.T @ G @ w) / np.trace(G))


def main():
    m = joblib.load(REPO / "models/rectangle.pkl")
    n = m.task_size
    mean = m.a.mean(0)
    M = (m.a - mean).T
    C = sym(m.A.mean(0))
    c = cho_factor(C, lower=True)
    G = sym(M.T @ cho_solve(c, M))
    eg, wg = eigen(G)
    Kc = cho_factor(sym(m.K), lower=True)
    grids = {}
    convergence = {}
    for size in (401, 801, 1601):
        x = np.linspace(-1, 1, size)[:, None]
        q = np.ones(size) * 2 / (size - 1)
        q[[0, -1]] *= 0.5
        cross = m.params["signal_variance"] * np.exp(
            -0.5 * ((x - m.x_all.T) / m.params["length"]) ** 2
        )
        T = cho_solve(Kc, cross.T).T
        F = T @ M
        H = sym(F.T @ (q[:, None] * F))
        el, wl = eigen(H)
        grids[size] = (x[:, 0], q, T, F, H, el, wl)
        convergence[str(size)] = {"ratios": (el[:5] / el.sum()).tolist()}
    x, q, T, F, H, el, wl = grids[1601]
    for size in (401, 801):
        convergence[str(size)]["max_subspace_angle_3d_vs_1601"] = float(
            np.degrees(subspace_angles(grids[size][-1][:, :3], wl[:, :3])).max()
        )
    # Fix signs only, preserving eigenvalue ordering and all axis differences.
    for j in range(n):
        pivot = np.argmax(abs(wg[:, j]))
        wg[:, j] *= np.sign(wg[pivot, j]) or 1
        if np.dot(wl[:, j], wg[:, j]) < 0:
            wl[:, j] *= -1
    prev = json.loads((ROOT.parent / "gpepca/rectangle_result.json").read_text())
    fullkl = (
        prev["variants"]["unregularized"]["global_formula_objective"]
        - n / 2 * np.log1p(eg[3:] / n).sum()
    )
    rows = []
    for L in range(1, 6):
        for method, W in [("GP", wg), ("L2", wl)]:
            W = W[:, :L]
            P = W @ W.T
            R = F - F @ P
            Q = np.eye(n) - P
            residual_eig = np.maximum(np.linalg.eigvalsh(sym(Q @ G @ Q)), 0)
            kl = float(fullkl + n / 2 * np.log1p(residual_eig / n).sum())
            rows.append(
                {
                    "components": L,
                    "method": method,
                    "L2_captured_fraction": fractions(W, H),
                    "uncertainty_captured_fraction": fractions(W, G),
                    "mean_integrated_squared_error": float(
                        np.sum(q[:, None] * R**2) / n
                    ),
                    "rms_error_over_interval_and_people": float(
                        np.sqrt(np.sum(q[:, None] * R**2) / (2 * n))
                    ),
                    "KL_sum_profiled": kl,
                }
            )
    corr = wg[:, :5].T @ wl[:, :5]
    angles = np.degrees(subspace_angles(wg[:, :3], wl[:, :3]))
    a = wg[:, :3]
    b = wl[:, :3]
    rotation, _ = orthogonal_procrustes(b, a)
    geom = {}
    for L in (2, 3):
        # Native metric-scaled scores; normalize total scale only for shape comparison.
        zg = wg[:, :L] * np.sqrt(eg[:L])
        zl = wl[:, :L] * np.sqrt(el[:L])
        dg = pdist(zg)
        dl = pdist(zl)
        geom[str(L)] = {
            "native_distance_pearson": float(np.corrcoef(dg, dl)[0, 1]),
            "native_distance_spearman": float(spearmanr(dg, dl).statistic),
            "orthonormal_score_distance_pearson": float(
                np.corrcoef(pdist(wg[:, :L]), pdist(wl[:, :L]))[0, 1]
            ),
        }
    old = F @ a @ a.T
    new = F @ b @ b.T
    difference = old - new
    participant_rmse = np.sqrt(np.sum(q[:, None] * difference**2, axis=0) / 2)
    gfun = F @ a * 2 / np.sqrt(n)
    lfun = F @ b * 2 / np.sqrt(n)
    cos = np.sum(q[:, None] * gfun * lfun, axis=0) / np.sqrt(
        np.sum(q[:, None] * gfun * gfun, axis=0)
        * np.sum(q[:, None] * lfun * lfun, axis=0)
    )
    result = {
        "n": n,
        "common_points": m.N,
        "interval": [-1, 1],
        "integration": "trapezoidal; Lebesgue dr; 1601 equally spaced points",
        "GP_ratios": (eg[:5] / eg.sum()).tolist(),
        "L2_ratios": (el[:5] / el.sum()).tolist(),
        "rank_comparisons": rows,
        "score_correlations_5x5": corr.tolist(),
        "principal_angles_3d_deg": angles.tolist(),
        "orthonormal_scores_procrustes_relative_error": float(
            np.linalg.norm(b @ rotation - a) / np.linalg.norm(a)
        ),
        "geometry": geom,
        "same_rank_component_function_L2_cosines": cos.tolist(),
        "between_methods_reconstruction_rms": float(
            np.sqrt(np.mean(participant_rmse**2))
        ),
        "between_methods_reconstruction_max_abs": float(abs(difference).max()),
        "participant_reconstruction_rms": participant_rmse.tolist(),
        "quadrature_convergence": convergence,
        "interpretation": "Descriptive reconstruction of estimated functions, not held-out predictive accuracy or psychological validity.",
    }
    # Numerical checks: both methods optimize their own metric, full centered rank reconstructs.
    assert np.linalg.norm(M @ np.ones(n)) < 1e-9
    for L in range(1, 6):
        gr, lr = [v for v in rows if v["components"] == L]
        assert lr["L2_captured_fraction"] >= gr["L2_captured_fraction"] - 1e-10
        assert (
            gr["uncertainty_captured_fraction"]
            >= lr["uncertainty_captured_fraction"] - 1e-10
        )
        assert gr["KL_sum_profiled"] <= lr["KL_sum_profiled"] + 1e-8
    assert (
        np.linalg.norm(F - F @ wl[:, : n - 1] @ wl[:, : n - 1].T) / np.linalg.norm(F)
        < 1e-10
    )
    (ROOT / "results.json").write_text(json.dumps(result, indent=2))
    with (ROOT / "rank_comparisons.csv").open("w") as h:
        writer = csv.DictWriter(h, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(
        ROOT / "comparison_arrays.npz",
        x=x,
        quadrature_weights=q,
        posterior_means=T @ m.a.T,
        GP_scores=wg,
        L2_scores=wl,
        GP_eigenvalues=eg,
        L2_eigenvalues=el,
        GP_reconstruction=old + T @ mean[:, None],
        L2_reconstruction=new + T @ mean[:, None],
        GP_component_2sd=gfun,
        L2_component_2sd=lfun,
    )
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.6))
    for j, ax in enumerate(axs):
        ax.plot(x, gfun[:, j], label="GP closed form")
        ax.plot(x, lfun[:, j], "--", label="L2-FPCA")
        ax.axhline(0, color="gray", lw=0.5)
        ax.set_title(f"PC{j + 1}: mean-relative +2 SD")
        ax.set_xlabel("Transformed log aspect ratio r")
        ax.set_ylabel("Within-person standardized rating")
    axs[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ROOT / "component_functions.png", dpi=170)
    plt.close(fig)
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.3))
    for ax, W, e, name in zip(axs, [wg, wl], [eg, el], ["GP closed form", "L2-FPCA"]):
        z = W[:, :2] * np.sqrt(e[:2])
        z /= np.sqrt(e[:2].sum() / n)
        ax.scatter(*z.T, s=22)
        for i in range(n):
            ax.annotate(
                str(i + 1), z[i], xytext=(3, 3), textcoords="offset points", fontsize=8
            )
        ax.axhline(0, color="gray", lw=0.5)
        ax.axvline(0, color="gray", lw=0.5)
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_title(name + " (native metric)")
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
    fig.suptitle(
        "Participant scores; each panel has unit mean squared radius", fontsize=10
    )
    fig.tight_layout()
    fig.savefig(ROOT / "participant_configuration.png", dpi=170)
    plt.close(fig)
    fig, axs = plt.subplots(4, 5, figsize=(14, 9), sharex=True, sharey=True)
    for i, ax in enumerate(axs.flat):
        ax.plot(x, (T @ m.a.T)[:, i], color="gray", lw=1, label="Original GP mean")
        ax.plot(x, (old + T @ mean[:, None])[:, i], lw=1, label="GP, 3 PCs")
        ax.plot(x, (new + T @ mean[:, None])[:, i], "--", lw=1, label="L2, 3 PCs")
        ax.set_title(f"Participant {i + 1}", fontsize=9)
    axs[0, 0].legend(fontsize=6)
    fig.supxlabel("Transformed log aspect ratio r")
    fig.supylabel("Standardized rating")
    fig.tight_layout()
    fig.savefig(ROOT / "participant_reconstructions.png", dpi=150)
    plt.close(fig)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
