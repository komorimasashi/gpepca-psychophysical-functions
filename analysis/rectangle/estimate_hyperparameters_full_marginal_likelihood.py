"""全データの参加者別対数周辺尤度の和だけで共通ハイパラを推定する。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from gp_hyperparameter_core import (
    JITTER,
    PARAMETER_NAMES,
    make_dataset,
    optimize_shared_parameters,
)


def estimate(x_all, y_all, output_dir: Path, standardization: str):
    datasets = [make_dataset(x, y) for x, y in zip(x_all, y_all)]
    result = optimize_shared_parameters(datasets)
    parameters = np.exp(result.x)
    document = {
        "method": (
            "Shared parameters maximize the sum of participant log marginal "
            "likelihoods using all observations; no cross-validation."
        ),
        "standardization": standardization,
        "jitter": JITTER,
        "final_full_data_parameters": dict(zip(PARAMETER_NAMES, parameters.tolist())),
        "final_full_data_negative_log_marginal_likelihood": float(result.fun),
        "optimizer_success": bool(result.success),
        "optimizer_message": str(result.message),
        "optimizer_iterations": int(result.nit),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "optimized_common_hyperparameters.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(document, handle, ensure_ascii=False, indent=2)
    return document
