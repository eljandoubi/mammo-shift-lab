"""Metrics and a patient-level bootstrap."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from sklearn.metrics import roc_auc_score


def auc(y: np.ndarray, score: np.ndarray) -> float:
    """ROC AUC. Raises ValueError when y holds one class (recent scikit-learn only warns)."""
    if len(np.unique(y)) < 2:
        raise ValueError("AUC needs both classes")
    return float(roc_auc_score(y, score))


def brier(y: np.ndarray, prob: np.ndarray) -> float:
    return float(np.mean((prob - y) ** 2))


def ece(y: np.ndarray, prob: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error with equal-width bins."""
    edges = np.linspace(0.0, 1.0, bins + 1)
    which = np.clip(np.digitize(prob, edges[1:-1]), 0, bins - 1)
    total = 0.0
    for b in range(bins):
        inside = which == b
        if inside.any():
            total += inside.mean() * abs(y[inside].mean() - prob[inside].mean())
    return float(total)


class Clusters:
    """Row indices grouped by patient, so that whole patients can be resampled."""

    def __init__(self, patients: np.ndarray) -> None:
        groups: dict[str, list[int]] = {}
        for row, patient in enumerate(patients):
            groups.setdefault(str(patient), []).append(row)
        self.groups = [np.asarray(rows) for rows in groups.values()]

    def sample(self, rng: np.random.Generator) -> np.ndarray:
        picks = rng.integers(0, len(self.groups), len(self.groups))
        return np.concatenate([self.groups[k] for k in picks])


def paired_bootstrap(
    clusters: Clusters,
    statistics: dict[str, Callable[[np.ndarray], float]],
    n: int = 1000,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Evaluate every statistic on the same patient resamples.

    A resample that holds one class only is skipped for all statistics.
    """
    rng = np.random.default_rng(seed)
    values: dict[str, list[float]] = {name: [] for name in statistics}
    for _ in range(n):
        rows = clusters.sample(rng)
        try:
            row = {name: stat(rows) for name, stat in statistics.items()}
        except ValueError:
            continue
        for name, value in row.items():
            values[name].append(value)
    return {name: np.asarray(v) for name, v in values.items()}


def interval(values: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    tail = (1.0 - level) / 2.0 * 100.0
    low, high = np.percentile(values, [tail, 100.0 - tail])
    return float(low), float(high)
