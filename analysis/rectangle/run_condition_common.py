"""長方形のGP推定とGP-ePCA実行処理。"""

from __future__ import annotations

import importlib
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from model.ConstrainedGPMPCA import SparseGPMPCA

ROOT = Path(__file__).resolve().parent


def save_figure(figure, output_dir: Path, name: str):
    output_dir.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_dir / f"{name}.pdf", bbox_inches="tight")
    figure.savefig(output_dir / f"{name}.png", dpi=180, bbox_inches="tight")
    plt.close(figure)


def make_figures(model, output_dir: Path, display_signs: np.ndarray):
    node = np.linspace(-1.0, 1.0, 100)[:, None]
    colors = plt.cm.rainbow(np.linspace(0.0, 1.0, model.task_size))

    # Figure 1 needs only pointwise posterior variances.  Computing the full
    # covariance through the common evaluation basis is needlessly expensive,
    # so use the algebraically equivalent ordinary GP equations participant by
    # participant.
    means = []
    variances = []
    prior_node = model.kernel(node, node, model.params["length"])
    prior_diagonal = np.diag(prior_node)
    for x_train, y_train in zip(model.x_list, model.y_list):
        training_covariance = model.kernel(x_train, x_train, model.params["length"]) + (
            model.params["noise_level"] + model.jitter
        ) * np.eye(y_train.size)
        cross_covariance = model.kernel(node, x_train, model.params["length"])
        cholesky = np.linalg.cholesky(training_covariance)
        alpha = np.linalg.solve(cholesky.T, np.linalg.solve(cholesky, y_train))
        solved_cross = np.linalg.solve(cholesky, cross_covariance.T)
        means.append(cross_covariance @ alpha)
        variances.append(
            np.clip(prior_diagonal - np.sum(solved_cross**2, axis=0), 0.0, None)
        )
    means = np.asarray(means)
    variances = np.asarray(variances)
    figure, axis = plt.subplots(figsize=(10, 8))
    for participant, color in enumerate(colors):
        standard_error = np.sqrt(variances[participant])
        axis.plot(
            node[:, 0],
            means[participant],
            color=color,
            label=f"participant {participant + 1}",
        )
        axis.fill_between(
            node[:, 0],
            means[participant] - 1.96 * standard_error,
            means[participant] + 1.96 * standard_error,
            color=color,
            alpha=0.12,
        )
    axis.set_xlabel("Rectangle Aspect Ratio")
    axis.set_ylabel("Standardized Beauty Rating")
    axis.set_xlim(-1.0, 1.0)
    axis.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=7)
    figure.tight_layout()
    save_figure(figure, output_dir, "golden_within_gp_posteriors")

    # Typesetting only: offsets in points to prevent label collisions.
    offsets = {
        2: (5, 7),
        4: (-11, -10),
        5: (-12, -10),
        9: (6, -8),
        11: (8, 4),
        12: (-13, 8),
        14: (7, -8),
        15: (-13, 8),
        16: (-13, -8),
        18: (7, 8),
        20: (-13, 8),
    }
    scores = np.asarray(model.Z[:, :3], dtype=float) * display_signs
    extent = float(np.max(np.abs(scores))) * 1.08
    figure, axes = plt.subplots(1, 2, figsize=(10, 5))
    for axis, y_component, title in (
        (axes[0], 1, "PC1-PC2 plane"),
        (axes[1], 2, "PC1-PC3 plane"),
    ):
        axis.scatter(scores[:, 0], scores[:, y_component], c=colors, s=28)
        for participant, point in enumerate(scores, start=1):
            axis.annotate(
                str(participant),
                (point[0], point[y_component]),
                xytext=offsets.get(participant, (3, 3)),
                textcoords="offset points",
                fontsize=8,
            )
        axis.set_xlim(-extent, extent)
        axis.set_ylim(-extent, extent)
        axis.set_aspect("equal", adjustable="box")
        axis.set_xlabel("PC1")
        axis.set_ylabel(f"PC{y_component + 1}")
        axis.set_title(title)
    figure.tight_layout()
    save_figure(figure, output_dir, "golden_within_latent_space")

    score_mean = scores.mean(axis=0)
    score_sd = scores.std(axis=0)
    positions = []
    for component in range(3):
        minus = score_mean.copy()
        plus = score_mean.copy()
        minus[component] -= 2.0 * score_sd[component]
        plus[component] += 2.0 * score_sd[component]
        positions.extend((minus, score_mean.copy(), plus))

    # 図3の線は主成分得点の平均・±2SDにおける復元関数の
    # 事後平均。帯はGP-ePCAの共通事後共分散に基づく95%事後区間。
    reconstructed, predictive_covariances = model.generate_pos(
        node, np.asarray(positions) * display_signs
    )
    posterior_standard_error = np.sqrt(
        np.clip(np.diag(predictive_covariances[0]), 0.0, None)
    )

    figure, axes = plt.subplots(3, 3, figsize=(9, 9), sharex=True, sharey=True)
    for component in range(3):
        for column, title in enumerate(("-2SD", "MEAN", "+2SD")):
            axis = axes[component, column]
            function_mean = reconstructed[3 * component + column]
            axis.plot(node[:, 0], function_mean, color="black")
            axis.fill_between(
                node[:, 0],
                function_mean - 1.96 * posterior_standard_error,
                function_mean + 1.96 * posterior_standard_error,
                color="black",
                alpha=0.14,
                linewidth=0.0,
            )
            if component == 0:
                axis.set_title(title)
            if column == 0:
                axis.set_ylabel(f"PC{component + 1}")
            if component == 2:
                axis.set_xlabel("Rectangle Aspect Ratio")
    figure.tight_layout()
    for axis in axes[-1]:
        axis.set_xlabel(
            r"Rectangle Aspect-Ratio Parameter $r$",
            fontsize=11,
            family=["Arial", "DejaVu Sans"],
        )
    save_figure(figure, output_dir, "golden_within_component_functions")


def run_condition(
    loader_module: str,
    estimator_module: str,
    result_name: str,
    standardization: str,
    display_signs,
):
    result_dir = ROOT.parents[1] / "results/rectangle"
    hyperparameter_dir = result_dir / "hyperparameters"
    figure_dir = ROOT.parents[1] / "results/figures"

    loader = importlib.import_module(loader_module)
    estimator = importlib.import_module(estimator_module)
    x_train, y_train = loader.load_data()
    x_train = [np.asarray(x, dtype=float) for x in x_train]
    y_train = [np.asarray(y, dtype=float) for y in y_train]

    optimization = estimator.estimate(
        x_train, y_train, hyperparameter_dir, standardization
    )
    optimized = optimization["final_full_data_parameters"]
    if not optimization["optimizer_success"]:
        raise RuntimeError(optimization["optimizer_message"])
    parameters = {
        "signal_variance": float(optimized["signal_variance"]),
        "length": float(optimized["length"]),
        "noise_level": float(optimized["noise_variance"]),
    }

    np.random.seed(2)
    model = SparseGPMPCA(
        x_train,
        y_train,
        parameters,
        modelDim=3,
        basis_size=None,
        jitter=1e-6,
    )
    model.fit()
    result_dir.mkdir(parents=True, exist_ok=True)
    model_dir = ROOT.parents[1] / "models"
    model_dir.mkdir(exist_ok=True)
    joblib.dump(model, model_dir / "rectangle.pkl", compress=3)
    make_figures(model, figure_dir, np.asarray(display_signs, dtype=float))
    print("Rectangle GP fitted", parameters)
