"""既存5-fold実装から共通部分をコピーしたGP周辺尤度最適化関数。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize


JITTER = 1e-6
PARAMETER_NAMES = ("signal_variance", "length", "noise_variance")
LOG_BOUNDS = tuple(
    (np.log(lower), np.log(upper))
    for lower, upper in ((1e-3, 100.0), (0.02, 2.0), (1e-4, 2.0))
)
INITIAL_VALUES = (
    np.array([1.0, 0.25, 0.01]),
    np.array([0.5, 0.10, 0.05]),
    np.array([2.0, 0.50, 0.20]),
)


@dataclass(frozen=True)
class Dataset:
    squared_distance: np.ndarray
    y: np.ndarray


def make_dataset(x: np.ndarray, y: np.ndarray) -> Dataset:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float).reshape(-1)
    squared_distance = ((x[:, None, :] - x[None, :, :]) ** 2).sum(axis=2)
    return Dataset(squared_distance=squared_distance, y=y)


def covariance_and_derivatives(squared_distance, log_parameters):
    signal_variance, length, noise_variance = np.exp(log_parameters)
    base = np.exp(-squared_distance / (2.0 * length**2))
    signal_kernel = signal_variance * base
    identity = np.eye(squared_distance.shape[0])
    covariance = signal_kernel + (noise_variance + JITTER) * identity
    derivatives = (
        signal_kernel,
        signal_kernel * squared_distance / length**2,
        noise_variance * identity,
    )
    return covariance, derivatives


def shared_negative_log_marginal_likelihood(log_parameters, datasets):
    value = 0.0
    gradient = np.zeros(3, dtype=float)
    for dataset in datasets:
        covariance, derivatives = covariance_and_derivatives(
            dataset.squared_distance, log_parameters
        )
        cholesky = np.linalg.cholesky(covariance)
        alpha = np.linalg.solve(cholesky.T, np.linalg.solve(cholesky, dataset.y))
        inverse = np.linalg.solve(
            cholesky.T, np.linalg.solve(cholesky, np.eye(dataset.y.size))
        )
        value += (
            0.5 * dataset.y @ alpha
            + np.log(np.diag(cholesky)).sum()
            + 0.5 * dataset.y.size * np.log(2.0 * np.pi)
        )
        common = inverse - np.outer(alpha, alpha)
        for index, derivative in enumerate(derivatives):
            gradient[index] += 0.5 * np.sum(common * derivative)
    return float(value), gradient


def optimize_shared_parameters(datasets, initial_values=INITIAL_VALUES):
    candidates = []
    for initial in initial_values:
        result = minimize(
            shared_negative_log_marginal_likelihood,
            np.log(np.asarray(initial, dtype=float)),
            args=(datasets,),
            method="L-BFGS-B",
            jac=True,
            bounds=LOG_BOUNDS,
            options={"maxiter": 300, "ftol": 1e-10, "gtol": 1e-6},
        )
        candidates.append(result)
    return min(candidates, key=lambda result: float(result.fun))


def predictive_metrics(x_train, y_train, x_validation, y_validation, parameters):
    signal_variance, length, noise_variance = parameters

    def kernel(left, right):
        distance = ((left[:, None, :] - right[None, :, :]) ** 2).sum(axis=2)
        return signal_variance * np.exp(-distance / (2.0 * length**2))

    train_covariance = kernel(x_train, x_train) + (noise_variance + JITTER) * np.eye(
        y_train.size
    )
    cross_covariance = kernel(x_validation, x_train)
    validation_covariance = kernel(x_validation, x_validation) + (
        noise_variance + JITTER
    ) * np.eye(y_validation.size)
    cholesky = np.linalg.cholesky(train_covariance)
    alpha = np.linalg.solve(cholesky.T, np.linalg.solve(cholesky, y_train))
    mean = cross_covariance @ alpha
    solved_cross = np.linalg.solve(
        cholesky.T, np.linalg.solve(cholesky, cross_covariance.T)
    )
    predictive_covariance = validation_covariance - cross_covariance @ solved_cross
    predictive_covariance = 0.5 * (predictive_covariance + predictive_covariance.T)
    predictive_covariance += JITTER * np.eye(y_validation.size)
    predictive_cholesky = np.linalg.cholesky(predictive_covariance)
    residual = y_validation - mean
    predictive_alpha = np.linalg.solve(
        predictive_cholesky.T,
        np.linalg.solve(predictive_cholesky, residual),
    )
    nlpd = (
        0.5 * residual @ predictive_alpha
        + np.log(np.diag(predictive_cholesky)).sum()
        + 0.5 * y_validation.size * np.log(2.0 * np.pi)
    )
    return float(nlpd), float(np.sum(residual**2))
