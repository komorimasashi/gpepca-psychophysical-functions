"""Refit all GPPL hyperparameters and compute the exact closed-form GP-ePCA."""

import csv
import json
from pathlib import Path

import numpy as np
from gppl import J, factor, fit, kernel, mode, solve
from pairwise_gppca.datasets.shampoo import load_shampoo_raw_multioutput_data

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/shampoo"
GP = ROOT / "results/gpepca"
NAMES = dict(
    A="ふんわりとしたボリュームのあるスタイリング",
    B="しっとりとしたまとまりのあるスタイリング",
    C="男性向け",
    D="女性向け",
    E="家族向け",
)
# Eigenvectors are defined only up to sign. Orient each column by the sign
# of a single participant's score, in S01...S12 order (one-based, signed).
ANCHORS = {
    "A": [11, -8, -11],
    "B": [12, -7, -12],
    "C": [-8, -11, 3],
    "D": [-5, -12, 5],
    "E": [7, 11, 6],
}


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            obj, ensure_ascii=False, allow_nan=False, default=lambda x: x.tolist()
        ),
        encoding="utf-8",
    )


def concept(c):
    ss, blocks = load_shampoo_raw_multioutput_data(ROOT / "data/shampoo", (c,))
    folder = OUT / "shampoo_constrained_gpepca_2400" / f"concept_{c}"
    folder.mkdir(parents=True, exist_ok=True)
    ids = [x.label.split("_")[-1] for x in ss]
    if ids != [f"S{i:02}" for i in range(1, 13)]:
        raise ValueError(f"Unexpected subject order for {c}")
    blocks.to_csv(folder / "subject_task_blocks.csv", index=False)
    p, diagnostics = fit(ss)
    write(folder / "optimization.json", diagnostics)
    with (folder / "kernel_hyperparameters.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["parameter", "value"])
        w.writerows(
            zip(
                [
                    "length_feature_1",
                    "length_feature_2",
                    "length_feature_3",
                    "kernel_variance",
                    "preference_noise",
                ],
                [*p, 1.0],
            )
        )
    print(c, "fit", p, "NLL range", diagnostics["nll_range"], flush=True)
    X = np.vstack([s.x for s in ss])

    def k(x, y):
        return kernel(x, y, p[:3], p[3])

    # At the observed union, accumulate mean covariance directly rather than
    # retaining 12 full 2400 by 2400 matrices. No extra GP-ePCA regularizer.
    K = k(X, X) + J * np.eye(len(X))
    C = K.copy()
    means = []
    grid = np.zeros((161, 3))
    grid[:, 0] = np.linspace(-1, 1, len(grid))
    kfac = factor(K)
    proj = solve(kfac, k(X, grid))
    prior = p[3] - np.sum(k(grid, X) * proj.T, axis=1)
    common = prior + np.sum(proj * (K @ proj), axis=0) + J * (proj**2).sum(0)
    variances = []
    for s in ss:
        a = s.x[np.r_[s.winner_indices, s.loser_indices]]
        A = k(a, a) + J * np.eye(200)
        G = A[:100, :100] + A[100:, 100:] - A[:100, 100:] - A[100:, :100]
        z, _, r, w, _ = mode(G)
        if np.max(abs(G @ r - z)) > 1e-7:
            raise RuntimeError("Posterior mode residual too large")
        H = np.block(
            [[np.diag(w), -np.diag(w)], [-np.diag(w), np.diag(w)]]
        ) + J * np.eye(200)
        L = np.linalg.cholesky(A)
        V = L @ solve(factor(np.eye(200) + L.T @ H @ L), L.T)
        R = H - H @ V @ H
        U = k(X, a)
        means.append(U @ np.r_[r, -r])
        C -= ((U @ R) @ U.T) / len(ss)
        Q = U.T @ proj
        variances.append(common - np.sum(Q * (R @ Q), axis=0))
    C = (C + C.T) / 2 + J * np.eye(len(X))
    M = np.array(means).T
    avg = M.mean(1)
    M = M - avg[:, None]
    gram = M.T @ solve(factor(C), M)
    e, W = np.linalg.eigh((gram + gram.T) / 2)
    e = np.maximum(e[::-1], 0)
    W = W[:, ::-1][:, :3]
    for i, j in enumerate(ANCHORS[c]):
        if W[abs(j) - 1, i] * j < 0:
            W[:, i] *= -1
    ratio = e[:3] / e.sum()
    basis = M @ W
    # Evaluate mean and +/-2 population SD reconstructions at all 2400 shapes.
    utilities = avg[:, None, None] + basis[:, :, None] * np.array(
        [-2.0, 0.0, 2.0]
    ) / np.sqrt(len(ss))
    idx = np.stack([utilities.argmax(0), utilities.argmin(0)], axis=-1)
    curves = np.array(means) @ proj
    if np.min(variances) < -1e-8:
        raise ValueError("Negative variance")
    band = 1.959963984540054 * np.sqrt(np.maximum(variances, 0))
    np.savez_compressed(
        GP / f"shampoo_{c}_curves.npz",
        unregularized_scores=W,
        input_grid=grid,
        mean=curves,
        lower=curves - band,
        upper=curves + band,
        indices=idx,
        coords=X[idx],
        functions=np.array(means),
        unregularized_basis=basis,
        gram=gram,
        eigenvalues=e,
    )
    write(
        GP / f"shampoo_{c}_result.json",
        dict(
            n=len(ss), d=len(X), variants={"unregularized": {"ratio": ratio}}, params=p
        ),
    )
    print(c, "PC1-3 (%)", 100 * ratio, "total", 100 * ratio.sum(), flush=True)
    # For the interactive view, scale PC scores by sqrt(Gram eigenvalue).
    components = basis[:, :2] / np.sqrt(e[:2])
    coef = solve(kfac, components)
    g = np.linspace(-1, 1, 13)
    cube = np.stack(np.meshgrid(g, g, g), axis=-1).reshape(-1, 3)
    q = float(np.quantile(np.linalg.norm(k(cube, X) @ coef, axis=1), 0.9))
    return dict(
        concept_label=c,
        concept_name=NAMES[c],
        basis=X,
        subject_ids=list(range(1, 13)),
        subject_names=ids,
        alpha=solve(kfac, np.array(means).T),
        lengths=p[:3],
        kernel_variance=p[3],
        pc_scores=W[:, :2] * np.sqrt(e[:2]),
        utility_range=[np.min(means), np.max(means)],
        pca_eigenvalues=dict(
            component=[1, 2, 3],
            eigenvalue=e[:3] / len(ss),
            explained_variance_ratio=ratio,
            cumulative_explained_variance_ratio=ratio.cumsum(),
        ),
        component_alpha=coef,
        component_axis_range=[components.min(), components.max()],
        component_gradient_reference_strength=q,
        component_gradient_reference_quantile=0.9,
        arrow_reference_strength=q,
        arrow_reference_quantile=0.9,
    )


if __name__ == "__main__":
    GP.mkdir(exist_ok=True, parents=True)
    payload = json.loads(
        (ROOT / "data/shape/base_payload.json").read_text(encoding="utf-8")
    )
    payload.update(
        concept_order=list(NAMES), input_dim=3, concepts={c: concept(c) for c in NAMES}
    )
    write(
        OUT / "tool_payload/shampoo_gppca_interactive_payload_direct_gradient.json",
        payload,
    )
