"""Compute closed-form GP-ePCA from saved rectangle GP posteriors. Shampoo GPPL is handled by refit.py."""

import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/gpepca-mpl")
from pathlib import Path
import sys, json, gc
import numpy as np
from scipy.linalg import cho_factor, cho_solve, subspace_angles
import matplotlib

matplotlib.use("Agg")
import joblib
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "results/gpepca"
ROOT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(REPO / "analysis/rectangle"))


def sym(a):
    return (a + a.T) / 2


def chol(a):
    return cho_factor(sym(a), lower=True, check_finite=False)


def ld(c):
    return 2 * np.log(np.diag(c[0])).sum()


def eig(g):
    e, w = np.linalg.eigh(sym(g))
    return np.maximum(e[::-1], 0), w[:, ::-1]


def rel(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(a), 1e-30))


def compare(name, m):
    mu, cs, z = m.a, m.A, m.Z
    oldrec, olds, oldrho = m.a_pos, m.cov_mean, m.explained_variance_ratio_
    jitter = m.precision_jitter
    n, d = mu.shape
    mean = mu.mean(0)
    M = (mu - mean).T
    C = sym(cs.mean(0))
    I = np.eye(d)
    base = chol(C)
    const = sum(ld(chol(c)) for c in cs)
    R = M - M @ z @ z.T

    def objective(S, R):
        fac = chol(S)
        return float(
            0.5
            * (
                n * ld(fac)
                - const
                - n * d
                + n * np.trace(cho_solve(fac, C, check_finite=False))
                + np.sum(R * cho_solve(fac, R, check_finite=False))
            )
        )

    result = {
        "n": n,
        "d": d,
        "jitter": jitter,
        "old_iterations": int(m.n_iter_),
        "old_converged": bool(m.converged_),
        "old_ratio": oldrho[:3].tolist(),
        "old_objective": objective(olds, R),
        "old_profile_objective": objective(C + R @ R.T / n, R),
        "variants": {},
    }
    # Predict continuously, fixing the same original kernel and numerical convention.
    grid = np.linspace(-1, 1, 401)[:, None]
    length = m.params["length"]
    variance = m.params.get("signal_variance", 1.0)
    K = m.K
    cross = variance * np.exp(
        -0.5 * np.sum(((grid[:, None, :] - m.x_all[None, :, :]) / length) ** 2, axis=2)
    )
    projection = cho_solve(chol(K), cross.T, check_finite=False).T
    oldfunc = projection @ oldrec.T
    oldbasis = projection @ M @ z
    arrays = {
        "grid": grid,
        "old_reconstruction": oldfunc,
        "old_basis": oldbasis,
        "old_scores": z,
    }
    for tag, eps in [("same_jitter", jitter), ("unregularized", 0.0)]:
        e, w = eig(M.T @ cho_solve(chol(C + eps * I), M, check_finite=False))
        w = w[:, :3]
        for j in range(3):
            if np.dot(w[:, j], z[:, j]) < 0:
                w[:, j] *= -1
        residual = M - M @ w @ w.T
        S = C + residual @ residual.T / n
        recon = mean[:, None] + M @ w @ w.T
        func = projection @ recon
        basis = projection @ M @ w
        common_diff = projection @ (S - olds) @ projection.T
        v = {
            "ratio": (e[:3] / e.sum()).tolist(),
            "objective_original": objective(S, residual),
            "objective_gap_old_minus_closed": result["old_objective"]
            - objective(S, residual),
            "max_subspace_angle_deg": float(np.degrees(subspace_angles(z, w)).max()),
            "score_correlations": np.diag(z.T @ w).tolist(),
            "basis_relative_difference": rel(oldbasis, basis),
            "reconstruction_relative_difference": rel(oldfunc, func),
            "reconstruction_max_absolute_difference": float(abs(oldfunc - func).max()),
            "covariance_relative_difference": rel(olds, S),
            "max_predictive_variance_difference_without_solve_jitter": float(
                abs(np.diag(common_diff)).max()
            ),
            "global_formula_objective": float(
                0.5 * (n * ld(base) - const + n * np.log1p(e[3:] / n).sum())
            )
            if eps == 0
            else None,
        }
        result["variants"][tag] = v
        arrays[tag + "_reconstruction"] = func
        arrays[tag + "_basis"] = basis
        arrays[tag + "_scores"] = w
    np.savez_compressed(ROOT / (name + "_curves.npz"), **arrays)
    (ROOT / (name + "_result.json")).write_text(json.dumps(result, indent=2))
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.3))
    for j in range(3):
        ax[j].plot(
            grid[:, 0], oldbasis[:, j] * 2 / np.sqrt(n), label="Alternating", lw=2
        )
        ax[j].plot(
            grid[:, 0],
            arrays["same_jitter_basis"][:, j] * 2 / np.sqrt(n),
            "--",
            label="Closed (same jitter)",
        )
        ax[j].plot(
            grid[:, 0],
            arrays["unregularized_basis"][:, j] * 2 / np.sqrt(n),
            ":",
            label="Closed (no extra jitter)",
        )
        ax[j].set_xlabel("Log aspect-ratio input")
        ax[j].set_ylabel("Mean-relative +2 SD function")
        ax[j].set_title(name + " PC" + str(j + 1))
    ax[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(ROOT / (name + "_components.png"), dpi=160)
    plt.close(fig)
    print(json.dumps(result), flush=True)
    return result


if __name__ == "__main__":
    results = {}
    m = joblib.load(REPO / "models/rectangle.pkl")
    results["rectangle"] = compare("rectangle", m)
    del m
    gc.collect()
