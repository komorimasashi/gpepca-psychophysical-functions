from __future__ import annotations

import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

from ..types import SubjectPreferenceData, empirical_pairwise_scores

SCALE_FACTORS_6D = np.asarray([1.0, 2.0, 4.0, 1.0, 2.0, 4.0], dtype=np.float64)


def _subject_sort_key(name: str) -> str:
    # Preserve the original macOS participant order after an NFC Git checkout.
    return unicodedata.normalize("NFD", name)


def _restrict_to_compared_stimuli(
    x: np.ndarray,
    winners: np.ndarray,
    losers: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Drop result rows that are not referenced by any pairwise response."""

    compared = np.unique(np.concatenate([winners, losers])).astype(np.int64)
    remap = np.full(x.shape[0], -1, dtype=np.int64)
    remap[compared] = np.arange(compared.shape[0], dtype=np.int64)
    return x[compared], remap[winners], remap[losers]


def _default_raw_data_dir() -> Path:
    return Path(__file__).resolve().parents[4] / "data/shampoo"


def load_shampoo_raw_multioutput_data(
    data_dir: str | Path | None = None,
    task_labels: tuple[str, ...] = ("A", "B", "C"),
    subject_names: tuple[str, ...] | None = None,
) -> tuple[list[SubjectPreferenceData], pd.DataFrame]:
    """Load raw shampoo data as a subject-by-output task matrix.

    Subjects are not treated as output tasks. Each cell in the returned matrix
    is one observed subject-task block. The model still receives one block per
    cell because each block has its own pairwise observations, but the output
    identity is the task label, not the subject.
    """

    data_dir = Path(data_dir) if data_dir is not None else _default_raw_data_dir()
    if subject_names is None:
        names = sorted(
            {
                path.name[1 : -len("_result.txt")]
                for path in data_dir.glob("*_result.txt")
                if len(path.name) > len("_result.txt") + 1
            },
            key=_subject_sort_key,
        )
        subject_names = tuple(names)

    subjects: list[SubjectPreferenceData] = []
    matrix_rows: list[dict[str, object]] = []
    running_block_id = 1

    for subject_id, subject_name in enumerate(subject_names, start=1):
        matrix_row: dict[str, object] = {
            "subject_id": subject_id,
            "subject_name": subject_name,
        }
        for task_id, task_label in enumerate(task_labels, start=1):
            result_file = data_dir / f"{task_label}{subject_name}_result.txt"
            response_file = data_dir / f"{task_label}{subject_name}_response.txt"
            if not result_file.exists() or not response_file.exists():
                raise FileNotFoundError(
                    f"Missing raw shampoo files for subject={subject_name}, task={task_label}"
                )

            x = np.loadtxt(result_file, dtype=np.float64)
            if x.ndim == 1:
                x = x.reshape(1, -1)

            responses = np.loadtxt(response_file, dtype=np.float64)
            if responses.ndim == 1:
                responses = responses.reshape(1, -1)
            pair_indices = responses[:, :2].astype(np.int64)
            winners = pair_indices[:, 0]
            losers = pair_indices[:, 1]

            if np.any(
                (winners < 0)
                | (losers < 0)
                | (winners >= x.shape[0])
                | (losers >= x.shape[0])
            ):
                raise ValueError(f"Pairwise indices out of range in {response_file}")

            x, winners, losers = _restrict_to_compared_stimuli(x, winners, losers)

            label = f"task{task_label}_subject{subject_id}_{subject_name}"
            subjects.append(
                SubjectPreferenceData(
                    subject_id=running_block_id,
                    x=x,
                    winner_indices=winners,
                    loser_indices=losers,
                    initial_targets=empirical_pairwise_scores(
                        winners, losers, x.shape[0]
                    ),
                    label=label,
                    dataset_name="shampoo_multioutput_pairwise",
                )
            )
            matrix_row[f"task_{task_label}"] = running_block_id
            running_block_id += 1
        matrix_rows.append(matrix_row)

    return subjects, pd.DataFrame(matrix_rows)
