"""Laplace evidence for one concept with fixed probit scale 1.
Each response is the preference for the first item after reordering the design.
The symmetric difference covariance is D K D.T with D = [I, -I].
"""

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.special import log_ndtr

J = 1e-6
BOUNDS = [(np.log(0.03), np.log(200.0))] * 4
# Deliberately include long length scales and large variances.
STARTS = [
    [1, 1, 1, 1],
    [0.4, 0.5, 0.6, 1],
    [2, 2, 2, 5],
    [3, 1, 5, 3],
    [1, 3, 2, 8],
    [1, 1, 1, 12],
    [2, 2, 120, 20],
    [2, 2, 5, 50],
    [1, 2, 4, 4],
    [2, 3, 12, 10],
]


def kernel(x, y, length, variance):
    scaled = (x[:, None, :] - y[None, :, :]) / length
    return variance * np.exp(-0.5 * np.sum(scaled * scaled, axis=2))


def factor(x):
    return cho_factor(x, lower=True, check_finite=False)


def solve(f, b):
    return cho_solve(f, b, check_finite=False)


def stats(z):
    ll = log_ndtr(z)
    r = np.exp(-0.5 * z * z - 0.5 * np.log(2 * np.pi) - ll)
    w = r * (r + z)
    return ll, r, w


def mode(G):
    # z = D f, G = D K D'.  alpha parametrizes z = G alpha.
    a = np.zeros(len(G))
    eye = np.eye(len(a))
    for it in range(60):
        z = G @ a
        ll, r, w = stats(z)
        if np.max(abs(a - r)) < 2e-12:
            return z, ll, r, w, it
        s = np.sqrt(w)
        b = r + w * z
        da = b - s * solve(factor(eye + s[:, None] * G * s), s * (G @ b)) - a
        v = ll.sum() - 0.5 * a @ z
        step = 1.0
        while step > 1e-10:
            t = a + step * da
            u = G @ t
            if log_ndtr(u).sum() - 0.5 * t @ u >= v - 1e-12:
                break
            step *= 0.5
        a = t
    raise ValueError("mode failed to converge")


class Evidence:
    def __init__(self, ss):
        self.X = []
        for p in ss:
            i = np.r_[p.winner_indices, p.loser_indices]
            if not len(np.unique(i)) == len(i) == 200:
                raise ValueError("Expected 100 disjoint comparisons")
            x = p.x[i]
            self.X.append(((x[:, None] - x[None, :]) ** 2).transpose(2, 0, 1).copy())
        self.D = np.hstack([np.eye(100), -np.eye(100)])

    def __call__(self, t, precision_jitter=J):
        l = np.exp(t)
        V = 0.0
        grad = np.zeros(4)
        D = self.D
        I = np.eye(200)
        E = np.eye(100)
        for d in self.X:
            q = d / (l[:3, None, None] ** 2)
            k = l[3] * np.exp(-0.5 * q.sum(0))
            K = k + J * I
            G = K[:100, :100] - K[:100, 100:] - K[100:, :100] + K[100:, 100:]
            z, ll, r, w, it = mode(G)
            # H = D' W D + jitter I, as in the original determinant.
            H = (
                np.block([[np.diag(w), -np.diag(w)], [-np.diag(w), np.diag(w)]])
                + precision_jitter * I
            )
            L = np.linalg.cholesky(K)
            B = factor(I + L.T @ H @ L)
            V += 0.5 * r @ z - ll.sum() + np.log(B[0].diagonal()).sum()
            C = L @ solve(B, L.T)
            # Differentiate logdet wrt K directly and via the varying mode.
            R = H - H @ C @ H
            wp = r - w * (2 * r + z)
            v = (
                0.5
                * wp
                * (C.diagonal()[:100] + C.diagonal()[100:] - 2 * np.diag(C[:100, 100:]))
            )
            s = np.sqrt(w)
            adj = v - s * solve(factor(E + s[:, None] * G * s), s * (G @ v))
            P = 0.5 * R + D.T @ (np.outer(adj - 0.5 * r, r)) @ D
            grad[:3] += np.einsum("ij,kij->k", P * k, q)
            grad[3] += (P * k).sum()
        return float(V), grad


def central(fun, t, h):
    return np.array(
        [(fun(t + e * h) - fun(t - e * h)) / (2 * h) for e in np.eye(len(t))]
    )


def fit(subjects):
    evidence = Evidence(subjects)
    runs = []
    for x in STARTS:
        result = minimize(
            evidence,
            np.log(x),
            jac=True,
            method="L-BFGS-B",
            bounds=BOUNDS,
            options=dict(maxiter=200, gtol=1e-7, ftol=1e-13, maxls=50),
        )
        if (
            not result.success
            or not np.isfinite(result.fun)
            or not np.isfinite(result.jac).all()
        ):
            raise RuntimeError(f"Optimization failed for {x}: {result.message}")
        runs.append(
            dict(
                start=x,
                estimate=np.exp(result.x).tolist(),
                nll=result.fun,
                gradient=result.jac.tolist(),
                iterations=int(result.nit),
                success=bool(result.success),
                message=str(result.message),
            )
        )
    # Near a flat maximum prefer a smaller gradient among numerical ties.
    spread = np.ptp([r["nll"] for r in runs])
    if spread > 1e-7:
        raise RuntimeError(
            f"Starts disagree (NLL range {spread}); inspect before reporting."
        )
    best = min(runs, key=lambda r: max(abs(g) for g in r["gradient"]))
    params = np.array(best["estimate"])
    if max(abs(g) for g in best["gradient"]) > 1e-5 or not np.all(
        (params > 0.03) & (params < 200)
    ):
        raise RuntimeError(f"Check stationarity and search limits: {best}")
    fd = central(lambda x: evidence(x)[0], np.log(params), 1e-5)
    if max(abs(fd - best["gradient"])) > 2e-5:
        raise RuntimeError("Gradient check failed")
    return params, dict(
        runs=runs, best=best, nll_range=float(spread), central=fd.tolist()
    )
