"""Evaluation protocols: within site, cross site (raw and aligned), pooled, controls."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from mammoshift.adapt import (
    apply_pca,
    coral_matrix,
    fit_pca,
    fit_standardizer,
    standardize,
)
from mammoshift.stats import auc

CS = (1e-3, 1e-2, 1e-1, 1.0)
METHODS = ("raw", "zscore", "coral")
PCA_DIM = 128


@dataclass
class Data:
    x: np.ndarray
    y: np.ndarray
    patient: np.ndarray
    site: np.ndarray

    def rows(self, site: str) -> np.ndarray:
        return np.flatnonzero(self.site == site)


def grouped_folds(y: np.ndarray, groups: np.ndarray, seed: int, n_splits: int):
    """Shuffled folds in which every patient sits in exactly one test fold."""
    return GroupKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(y, y, groups)


def classifier(x: np.ndarray, y: np.ndarray, groups: np.ndarray, seed: int) -> LogisticRegression:
    """L2 logistic regression; C picked by patient-grouped 3-fold AUC inside the training rows."""
    folds = list(grouped_folds(y, groups, seed, 3))

    def score(c: float, train: np.ndarray, valid: np.ndarray) -> float:
        model = LogisticRegression(C=c, max_iter=3000).fit(x[train], y[train])
        return auc(y[valid], model.decision_function(x[valid]))

    scores = Parallel(n_jobs=4, prefer="threads")(
        delayed(score)(c, train, valid) for c in CS for train, valid in folds
    )
    mean_auc = np.asarray(scores).reshape(len(CS), len(folds)).mean(axis=1)
    return LogisticRegression(C=CS[int(np.argmax(mean_auc))], max_iter=3000).fit(x, y)


def _grouped_oof(
    x: np.ndarray, y: np.ndarray, groups: np.ndarray, seed: int, folds: int = 5
) -> np.ndarray:
    prob = np.zeros(len(y))
    for train, test in grouped_folds(y, groups, seed, folds):
        mean, std = fit_standardizer(x[train])
        model = classifier(standardize(x[train], mean, std), y[train], groups[train], seed)
        prob[test] = model.predict_proba(standardize(x[test], mean, std))[:, 1]
    return prob


def within(data: Data, site: str, seed: int = 0, by_patient: bool = True) -> np.ndarray:
    """Out-of-fold probabilities for every row of one site (5-fold).

    Folds keep each patient whole. With by_patient False they split patients across folds,
    which leaks: it is only there to show what the grouping prevents.
    """
    rows = data.rows(site)
    groups = data.patient[rows] if by_patient else np.arange(len(rows))
    return _grouped_oof(data.x[rows], data.y[rows], groups, seed)


def cross(data: Data, source: str, target: str, method: str, seed: int = 0) -> np.ndarray:
    """Train on every row of the source, score every row of the target.

    raw: source statistics for both. zscore: each site standardised with its own statistics.
    coral: zscore, then the top PCA directions of the pooled features, then CORAL.
    """
    s, t = data.rows(source), data.rows(target)
    xs, xt = data.x[s], data.x[t]
    if method == "raw":
        mean, std = fit_standardizer(xs)
        xs, xt = standardize(xs, mean, std), standardize(xt, mean, std)
    elif method in ("zscore", "coral"):
        xs = standardize(xs, *fit_standardizer(xs))
        xt = standardize(xt, *fit_standardizer(xt))
    else:
        raise ValueError(f"unknown method {method!r}")
    if method == "coral":
        mean, components = fit_pca(np.vstack([xs, xt]), PCA_DIM)
        xs, xt = apply_pca(xs, mean, components), apply_pca(xt, mean, components)
        ridge = 1e-3 * np.trace(np.cov(xs, rowvar=False)) / xs.shape[1]
        xs = xs @ coral_matrix(xs, xt, ridge)
    model = classifier(xs, data.y[s], data.patient[s], seed)
    return model.predict_proba(xt)[:, 1]


def pooled(data: Data, seed: int = 0) -> np.ndarray:
    """Out-of-fold probabilities for all rows when the training folds mix both sites."""
    return _grouped_oof(data.x, data.y, data.patient, seed)


def shuffled_labels(data: Data, site: str, seed: int) -> Data:
    """Copy of the data in which the patient-level labels of one site are permuted."""
    rows = data.rows(site)
    patients = np.unique(data.patient[rows])
    label_of = {p: int(data.y[rows][data.patient[rows] == p].max()) for p in patients}
    permuted = np.random.default_rng(seed).permutation([label_of[p] for p in patients])
    new_of = dict(zip(patients, permuted, strict=True))
    y = data.y.copy()
    y[rows] = [new_of[p] for p in data.patient[rows]]
    return Data(data.x, y, data.patient, data.site)


def site_probe(data: Data, sites: tuple[str, str], seed: int = 0):
    """Can a linear probe tell the two sites apart? Returns (rows used, out-of-fold probability)."""
    rows = np.concatenate([data.rows(sites[0]), data.rows(sites[1])])
    label = (data.site[rows] == sites[1]).astype(int)
    return rows, _grouped_oof(data.x[rows], label, data.patient[rows], seed)


def zero_shot(features: np.ndarray, text: np.ndarray) -> np.ndarray:
    """Cosine similarity to the 'malignant' prompt minus the 'benign' prompt (rows 1 and 0)."""
    f = features / np.linalg.norm(features, axis=1, keepdims=True)
    t = text / np.linalg.norm(text, axis=1, keepdims=True)
    return f @ t[1] - f @ t[0]
