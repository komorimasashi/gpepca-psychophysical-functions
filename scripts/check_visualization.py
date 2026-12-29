"""Check GP-ePCA fields at 41 shape positions and score scaling. No image copying."""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/visualization"
OUT.mkdir(parents=True, exist_ok=True)
payload = json.loads(
    (
        ROOT
        / "results/shampoo/tool_payload/shampoo_gppca_interactive_payload_direct_gradient.json"
    ).read_text(encoding="utf-8")
)
checks = {}
for c, axis in [("C", 0), ("D", 1)]:
    p = payload["concepts"][c]
    x = np.array(p["basis"])
    alpha = np.array(p["alpha"])
    coef = np.array(p["component_alpha"])
    scores = np.array(p["pc_scores"])

    def kernel(t):
        return p["kernel_variance"] * np.exp(
            -0.5 * np.sum(((t[:, None, :] - x) / p["lengths"]) ** 2, axis=2)
        )

    a = np.load(ROOT / f"results/gpepca/shampoo_{c}_curves.npz")
    W = a["unregularized_scores"][:, :2]
    scale = np.sqrt(a["eigenvalues"][:2])
    np.testing.assert_allclose(scores, W * scale, atol=1e-10)
    np.testing.assert_allclose(
        scores.std(0), np.sqrt(p["pca_eigenvalues"]["eigenvalue"][:2]), atol=1e-10
    )
    grid = np.zeros((41, 3))
    grid[:, axis] = np.linspace(-1, 1, 41)
    k = kernel(grid)
    path = k @ coef
    values = k @ alpha
    # Project individual functions onto the two orthonormal columns independently.
    np.testing.assert_allclose(path, values @ W / scale, atol=1e-7, rtol=0)
    u = np.linspace(-1, 1, 13)
    ref = np.quantile(
        np.linalg.norm(
            kernel(np.stack(np.meshgrid(u, u, u), axis=-1).reshape(-1, 3)) @ coef,
            axis=1,
        ),
        0.9,
    )
    np.testing.assert_allclose(
        ref, p["component_gradient_reference_strength"], atol=1e-10
    )
    rel = np.linalg.norm(path, axis=1).max() / ref
    if rel >= 1.25:
        raise ValueError("Arrow clipping")
    checks[c] = dict(
        gradient=path.tolist(),
        max_ratio=float(rel),
        span=np.ptp(path, axis=0).tolist(),
        end=path[-1].tolist(),
    )
    print(c, "41 gradients checked, endpoint:", path[-1])
(OUT / "checks.json").write_text(json.dumps(checks, indent=2))
