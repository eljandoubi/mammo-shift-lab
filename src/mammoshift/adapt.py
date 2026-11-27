"""Label-free feature alignment between a source and a target site."""

from __future__ import annotations

import numpy as np


def fit_standardizer(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std[std < 1e-6] = 1.0
    return mean, std


def standardize(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (x - mean) / std


def fit_pca(x: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    mean = x.mean(axis=0)
    _, _, components = np.linalg.svd(x - mean, full_matrices=False)
    return mean, components[:k]


def apply_pca(x: np.ndarray, mean: np.ndarray, components: np.ndarray) -> np.ndarray:
    return (x - mean) @ components.T


def _power(matrix: np.ndarray, power: float) -> np.ndarray:
    values, vectors = np.linalg.eigh(matrix)
    return (vectors * np.maximum(values, 1e-12) ** power) @ vectors.T


def coral_matrix(source: np.ndarray, target: np.ndarray, ridge: float) -> np.ndarray:
    """Matrix A such that source @ A has the covariance of target (CORAL, ridge-stabilised)."""
    eye = np.eye(source.shape[1])
    cov_source = np.cov(source, rowvar=False) + ridge * eye
    cov_target = np.cov(target, rowvar=False) + ridge * eye
    return _power(cov_source, -0.5) @ _power(cov_target, 0.5)
