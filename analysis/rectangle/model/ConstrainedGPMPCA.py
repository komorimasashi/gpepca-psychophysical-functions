"""API-compatible common-covariance GP-ePCA.

This module keeps the public API of the original ``ConstrainedGPMPCA.py``
while replacing its mixed GP-mPCA/GP-ePCA ``fit`` implementation with the
updates in the supplied GP-ePCA note and author reference implementation.
"""

from __future__ import annotations

import numpy as np


class SparseGPMPCA(object):
    """Common-covariance GP-ePCA with the legacy ``SparseGPMPCA`` API."""

    def __init__(
        self,
        x_list,
        y_list,
        params,
        modelDim=1,
        basis_size=None,
        jitter=1e-8,
    ):
        if len(x_list) == 0 or len(x_list) != len(y_list):
            raise ValueError(
                "x_list and y_list must be non-empty and have equal length."
            )
        if int(modelDim) < 1:
            raise ValueError("modelDim must be at least one.")
        if (
            params["length"] <= 0
            or params["noise_level"] <= 0
            or params.get("signal_variance", 1.0) <= 0
        ):
            raise ValueError(
                "length, noise_level, and signal_variance must be positive."
            )
        if jitter < 0:
            raise ValueError("jitter must be non-negative.")

        self.task_size = len(x_list)
        self.x_list = [self._as_training_input(x) for x in x_list]
        self.y_list = [np.asarray(y, dtype=float).reshape(-1) for y in y_list]
        self.D = self.x_list[0].shape[1]
        if any(x.shape[1] != self.D for x in self.x_list):
            raise ValueError("All tasks must use the same input dimension.")
        if any(x.shape[0] != y.size for x, y in zip(self.x_list, self.y_list)):
            raise ValueError("Each x array must match its y array.")

        self.basis_size = basis_size
        self.x_all = self._build_basis(self.x_list, basis_size)
        self.N = self.x_all.shape[0]
        self.kernel = self.rbf
        self.params = params
        self.jitter = float(jitter)
        self.L = int(modelDim)
        maximum_dim = min(self.task_size - 1, self.N)
        if self.L > maximum_dim:
            raise ValueError(f"modelDim must not exceed {maximum_dim}.")

        raw_kernel = self.kernel(self.x_all, self.x_all, self.params["length"])
        self.K = self._symmetrize(raw_kernel) + self.jitter * np.eye(self.N)
        self.Kinv = np.linalg.solve(self.K, np.eye(self.N))

        # These are function-value posterior parameters on x_all.  The original
        # coefficient-space calculation is retained, but direct inverses are
        # replaced by solves.
        self.a, self.A = self.calc_pos()
        self.theta = self.ConvertCovToTheta(self.A)
        self.theta_mean = self.theta.mean(axis=0)  # diagnostic compatibility
        self.a_mean = self.a.mean(axis=0)

        # CHANGED: GP-ePCA starts from the arithmetic covariance mean.  The old
        # inverse-mean-precision value is the GP-mPCA equation (12).
        self.cov_mean = self._symmetrize(self.A.mean(axis=0))
        self.cov_mean_initial = self.cov_mean.copy()
        self.common_precision, self.cov_mean_regularized, self.precision_jitter = (
            self._stable_precision(self.cov_mean)
        )

        # Attributes expected by the legacy plotting scripts.
        self.Z = None
        self.W = None
        self.a_pos = None
        self.eVal = None
        self.eVec = None
        self.n_iter_ = 0
        self.converged_ = False

    @staticmethod
    def _as_training_input(x):
        array = np.asarray(x, dtype=float)
        if array.ndim == 1:
            array = array[:, None]
        if array.ndim != 2 or array.shape[0] == 0:
            raise ValueError("Input arrays must have shape (observations, dimensions).")
        return array

    def _as_prediction_input(self, x):
        array = np.asarray(x, dtype=float)
        if array.ndim == 1:
            if self.D == 1:
                array = array[:, None]
            elif array.size == self.D:
                array = array[None, :]
        if array.ndim != 2 or array.shape[1] != self.D:
            raise ValueError(f"x_new must have shape (observations, {self.D}).")
        return array

    @staticmethod
    def _build_basis(x_list, basis_size):
        combined = np.concatenate(x_list, axis=0)
        unique = np.unique(combined, axis=0)
        if basis_size is None or int(basis_size) >= unique.shape[0]:
            # Duplicate evaluation points are mathematically redundant and make
            # K singular.  Removing them preserves the non-sparse GP posterior.
            return unique
        basis_size = int(basis_size)
        if basis_size < 2:
            raise ValueError("basis_size must be at least two.")
        if combined.shape[1] == 1:
            return np.linspace(
                float(combined.min()), float(combined.max()), basis_size
            )[:, None]

        # Deterministic maximin subset for vector-valued inputs.
        center = unique.mean(axis=0)
        first = int(np.argmax(np.sum((unique - center) ** 2, axis=1)))
        chosen = [first]
        min_distance = np.sum((unique - unique[first]) ** 2, axis=1)
        for _ in range(1, min(basis_size, unique.shape[0])):
            next_index = int(np.argmax(min_distance))
            chosen.append(next_index)
            distance = np.sum((unique - unique[next_index]) ** 2, axis=1)
            min_distance = np.minimum(min_distance, distance)
        return unique[np.asarray(chosen)]

    @staticmethod
    def _symmetrize(matrix):
        return 0.5 * (matrix + matrix.T)

    def _stable_precision(self, covariance):
        covariance = self._symmetrize(np.asarray(covariance, dtype=float))
        identity = np.eye(covariance.shape[0])
        diagonal_jitter = max(self.jitter, 1e-12)
        for _ in range(10):
            regularized = covariance + diagonal_jitter * identity
            try:
                chol = np.linalg.cholesky(regularized)
                precision = np.linalg.solve(chol.T, np.linalg.solve(chol, identity))
                return self._symmetrize(precision), regularized, diagonal_jitter
            except np.linalg.LinAlgError:
                diagonal_jitter *= 10.0
        raise np.linalg.LinAlgError("Could not regularize the common covariance.")

    def calc_pos(self):
        a = np.zeros((self.task_size, self.N))
        A = np.zeros((self.task_size, self.N, self.N))
        beta = 1.0 / self.params["noise_level"]
        for i in range(self.task_size):
            Ki = self.kernel(self.x_list[i], self.x_all, self.params["length"])
            Pi = self.K + beta * (Ki.T @ Ki)
            p = beta * Ki.T @ self.y_list[i]
            coefficient_mean = np.linalg.solve(Pi, p)
            solved_kernel = np.linalg.solve(Pi, self.K)
            a[i] = self.K @ coefficient_mean
            A[i] = self._symmetrize(self.K @ solved_kernel)
        return a, A

    def ConvertCovToTheta(self, cov):
        cov = np.asarray(cov, dtype=float)
        if cov.ndim == 2:
            precision, _, _ = self._stable_precision(cov)
            return -0.5 * precision
        precision = np.empty_like(cov)
        for i, covariance in enumerate(cov):
            precision[i], _, _ = self._stable_precision(covariance)
        return -0.5 * precision

    def ConvertCovToEta(self, cov):
        return cov

    def ConvertEtaToSigma(self, eta):
        return eta

    def ConvertThetaToCov(self, theta):
        theta = np.asarray(theta, dtype=float)
        return -0.5 * np.linalg.solve(theta, np.eye(theta.shape[-1]))

    def ConvertMeanToTheta(self, mean, cov):
        accuracy = np.linalg.solve(cov, np.eye(cov.shape[-1]))
        return np.einsum("...ij,...j->...i", accuracy, mean)

    def fit(self, max_iter=100, tolerance=1e-9):
        """Fit the common-covariance GP-ePCA updates from the supplied note.

        For centered task means M (tasks x evaluation points), each iteration
        solves the eigenproblem M Sigma^-1 M.T with orthonormal score columns,
        reconstructs the affine mean subspace, and updates

            Sigma = mean_i[A_i + r_i r_i.T].

        Calling ``fit()`` without arguments remains compatible with the legacy
        scripts.
        """
        if int(max_iter) < 1:
            raise ValueError("max_iter must be at least one.")
        if tolerance < 0:
            raise ValueError("tolerance must be non-negative.")

        centered = self.a - self.a_mean[None, :]
        covariance = self._symmetrize(self.A.mean(axis=0))
        self.converged_ = False

        for iteration in range(1, int(max_iter) + 1):
            precision, regularized, precision_jitter = self._stable_precision(
                covariance
            )
            gram = self._symmetrize(centered @ precision @ centered.T)
            eigenvalues, eigenvectors = np.linalg.eigh(gram)
            order = np.argsort(eigenvalues)[::-1]
            eigenvalues = eigenvalues[order]
            eigenvectors = eigenvectors[:, order]
            scores = eigenvectors[:, : self.L].copy()

            # Fix otherwise arbitrary eigenvector signs for reproducible files.
            for component in range(self.L):
                pivot = int(np.argmax(np.abs(scores[:, component])))
                if scores[pivot, component] < 0:
                    scores[:, component] *= -1.0
                    eigenvectors[:, component] *= -1.0

            # CHANGED: PDF constraint Z Z^T = I.  Legacy code stores tasks in
            # rows, hence self.Z.T @ self.Z = I.
            self.Z = scores
            self.W = scores.T @ centered
            self.a_pos = self.Z @ self.W + self.a_mean

            residual = self.a - self.a_pos
            updated = self.A.mean(axis=0) + residual.T @ residual / self.task_size
            updated = self._symmetrize(updated)
            relative_change = np.linalg.norm(updated - covariance, ord="fro") / max(
                np.linalg.norm(covariance, ord="fro"), 1e-15
            )
            covariance = updated

            self.eVal = eigenvalues
            self.eVec = eigenvectors
            self.n_iter_ = iteration
            if relative_change <= tolerance:
                self.converged_ = True
                break

        self.cov_mean = covariance
        self.common_precision, self.cov_mean_regularized, self.precision_jitter = (
            self._stable_precision(self.cov_mean)
        )

        # Author-reference aliases make the mathematical correspondence clear.
        self.Z_ = self.Z.T
        self.V_ = self.W.T
        self.v0_ = self.a_mean
        self.Sigma_ = self.cov_mean
        self.mus_ = self.a
        self.Sigmas_ = self.A
        self.eigenvalues_ = self.eVal[: self.L]
        positive_total = np.clip(self.eVal, 0.0, None).sum()
        self.explained_variance_ratio_ = (
            np.clip(self.eVal, 0.0, None) / positive_total
            if positive_total > 0
            else np.zeros_like(self.eVal)
        )
        return self

    def getEta(self, Z):
        if self.W is None:
            raise RuntimeError("Call fit() before requesting latent predictions.")
        Z = np.asarray(Z, dtype=float)
        Z = np.atleast_2d(Z)
        if Z.shape[1] != self.L:
            raise ValueError(f"Z must have {self.L} columns.")
        return Z @ self.W + self.a_mean

    def _projection_terms(self, x_new):
        x_new = self._as_prediction_input(x_new)
        Knn = self.kernel(x_new, x_new, self.params["length"])
        Kn = self.kernel(x_new, self.x_all, self.params["length"])
        projection = Kn @ self.Kinv
        conditional = self._symmetrize(Knn - projection @ Kn.T)
        return x_new, projection, conditional

    def predict(self, x_new):
        """Return each original task posterior at new inputs."""
        _, projection, conditional = self._projection_terms(x_new)
        mu = np.einsum("nk,ik->in", projection, self.a)
        sigma = conditional[None, :, :] + np.einsum(
            "nk,ikl,ml->inm", projection, self.A, projection
        )
        return mu, np.asarray([self._symmetrize(item) for item in sigma])

    def predict_approx(self, x_new):
        """Return reconstructed means with the shared GP-ePCA covariance."""
        if self.a_pos is None:
            raise RuntimeError("Call fit() before predict_approx().")
        _, projection, conditional = self._projection_terms(x_new)
        mu = np.einsum("nk,ik->in", projection, self.a_pos)
        common = self._symmetrize(
            conditional + projection @ self.cov_mean @ projection.T
        )
        sigma = np.broadcast_to(
            common, (self.task_size, common.shape[0], common.shape[1])
        ).copy()
        return mu, sigma

    def generate_pos(self, x_new, Z):
        """Generate posterior distributions at arbitrary latent coordinates."""
        latent_mean = self.getEta(Z)
        _, projection, conditional = self._projection_terms(x_new)
        mu = np.einsum("nk,ik->in", projection, latent_mean)
        common = self._symmetrize(
            conditional + projection @ self.cov_mean @ projection.T
        )
        sigma = np.broadcast_to(
            common, (latent_mean.shape[0], common.shape[0], common.shape[1])
        ).copy()
        return mu, sigma

    def predict_mean(self, x_new, Z):
        """Mean-only alias corresponding to the author reference implementation."""
        Z_array = np.asarray(Z)
        single = Z_array.ndim == 1
        mean, _ = self.generate_pos(x_new, Z_array)
        return mean[0] if single else mean

    def eigenfunctions(self, x_new):
        """Evaluate phi(x) = V.T K^-1 k(x), returned as (points, L)."""
        if self.W is None:
            raise RuntimeError("Call fit() before eigenfunctions().")
        _, projection, _ = self._projection_terms(x_new)
        return projection @ self.W.T

    def mean_function(self, x_new):
        _, projection, _ = self._projection_terms(x_new)
        return projection @ self.a_mean

    def variation_direction(self, x_new):
        """Return phi(x), its unit direction, and its norm as in the PDF note."""
        phi = self.eigenfunctions(x_new)
        norm = np.linalg.norm(phi, axis=1)
        unit = phi / np.where(norm[:, None] > 0.0, norm[:, None], 1.0)
        return phi, unit, norm

    def rbf(self, x1, x2, length):
        x1 = self._as_training_input(x1)
        x2 = self._as_training_input(x2)
        if x1.shape[1] != x2.shape[1]:
            raise ValueError("Kernel inputs must have the same dimension.")
        dist = ((x1[:, None, :] - x2[None, :, :]) ** 2).sum(axis=2)
        signal_variance = float(self.params.get("signal_variance", 1.0))
        return signal_variance * np.exp(-dist / (2.0 * length**2))
