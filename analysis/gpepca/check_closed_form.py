from pathlib import Path
import json
import numpy as np

rng = np.random.default_rng(20261126)


def objective(M, covs, Z):
    n = M.shape[1]
    residual = M - (M @ Z.T) @ Z
    S = covs.mean(axis=0) + residual @ residual.T / n
    # Exact profiled Gaussian KL sum; all covariances here are positive definite.
    return float(
        (n * np.linalg.slogdet(S)[1] - sum(np.linalg.slogdet(C)[1] for C in covs)) / 2
    )


cases = []
for d, n, L in [(3, 7, 1), (3, 7, 2), (8, 6, 3), (2, 5, 2)]:
    M = rng.normal(size=(d, n))
    M -= M.mean(axis=1, keepdims=True)
    covs = []
    for _ in range(n):
        T = rng.normal(size=(d, d))
        covs.append(T @ T.T + 0.5 * np.eye(d))
    covs = np.array(covs)
    Sbar = covs.mean(axis=0)
    G = M.T @ np.linalg.solve(Sbar, M)
    lam, W = np.linalg.eigh(G)
    lam, W = lam[::-1], W[:, ::-1]
    Z = W[:, :L].T
    actual = objective(M, covs, Z)
    bound = (
        n * np.linalg.slogdet(Sbar)[1]
        - sum(np.linalg.slogdet(C)[1] for C in covs)
        + n * np.log1p(np.maximum(lam[L:], 0) / n).sum()
    ) / 2
    gaps = []
    for _ in range(1000):
        R = rng.normal(size=(n, L))
        R -= R.mean(axis=0, keepdims=True)
        Q, _ = np.linalg.qr(R)
        gaps.append(objective(M, covs, Q.T) - actual)
    assert abs(actual - bound) < 1e-9
    assert min(gaps) > -1e-9
    assert np.linalg.norm(Z @ np.ones(n)) < 1e-9
    cases.append(
        dict(
            d=d,
            participants=n,
            L=L,
            objective=actual,
            lower_bound=float(bound),
            min_random_gap=float(min(gaps)),
        )
    )

# Non-global fixed point of the original alternating optimization.
w1 = np.array([1.0, -1.0, 0.0]) / np.sqrt(2)
w2 = np.array([1.0, 1.0, -2.0]) / np.sqrt(6)
M = np.diag(np.sqrt([10.0, 5.0])) @ np.stack([w1, w2])
covs = np.repeat(np.eye(2)[None, :, :], 3, axis=0)
Zbad = w2[None, :]
R = M - (M @ Zbad.T) @ Zbad
Sbad = np.eye(2) + R @ R.T / 3
lam, W = np.linalg.eigh(M.T @ np.linalg.solve(Sbad, M))
alignment = float(abs(W[:, -1] @ w2))
assert alignment > 1 - 1e-12
best = objective(M, covs, w1[None, :])
bad = objective(M, covs, Zbad)
assert bad > best
result = dict(
    random_checks=cases,
    alternating_counterexample=dict(
        gram_eigenvalues=[10, 5, 0],
        updated_covariance=Sbad.tolist(),
        updated_gram_eigenvalues=lam[::-1].tolist(),
        retained_axis_alignment=alignment,
        global_objective=best,
        nonglobal_fixed_point_objective=bad,
    ),
)
output = Path(__file__).resolve().parents[2] / "results/gpepca/closed_form_check.json"
output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
print(json.dumps(result, ensure_ascii=False, indent=2))
