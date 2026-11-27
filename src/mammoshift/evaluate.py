"""Run every protocol for one encoder, with patient-level bootstrap intervals."""

from __future__ import annotations

import numpy as np

from mammoshift.labels import Record
from mammoshift.protocols import (
    METHODS,
    Data,
    cross,
    pooled,
    shuffled_labels,
    site_probe,
    within,
    zero_shot,
)
from mammoshift.stats import Clusters, auc, brier, ece, interval, paired_bootstrap

SITES = ("cbis", "cmmd")
DIFFERENCES = {
    "gap_raw": ("within", "cross_raw"),
    "gap_zscore": ("within", "cross_zscore"),
    "gap_coral": ("within", "cross_coral"),
    "gain_zscore": ("cross_zscore", "cross_raw"),
    "gain_coral": ("cross_coral", "cross_raw"),
    "pooled_minus_within": ("pooled", "within"),
    "leak_image_folds": ("within_image_folds", "within"),
}


def merge_duplicate_labels(
    rows: list[dict], dropped: list[dict], manifest: list[Record]
) -> tuple[list[dict], int]:
    """Give a kept image the malignant label when a copy of it from the same patient had it.

    Consolidation keeps the first of several images with the same pixels. If the copies came from
    series with different labels, the image is malignant when any of its findings is. A copy that
    belongs to another patient is a data error, not a finding, and changes nothing.
    """
    by_suffix = {(r.dataset, r.series_uid[-10:]): r for r in manifest}
    if len(by_suffix) != len(manifest):
        raise ValueError("two series share the last ten characters of their UID")
    kept = {row["id"]: row for row in rows}
    changed = 0
    for item in dropped:
        dataset, suffix, _ = item["id"].split("-")
        record, target = by_suffix.get((dataset, suffix)), kept.get(item["same_as"])
        if record is None or target is None or record.patient != target["patient"]:
            continue
        if record.label > target["label"]:
            target["label"] = record.label
            changed += 1
    return rows, changed


def make_data(rows: list[dict], x: np.ndarray) -> Data:
    return Data(
        x=np.asarray(x, dtype=np.float32),
        y=np.array([int(r["label"]) for r in rows]),
        patient=np.array([f"{r['dataset']}:{r['patient']}" for r in rows]),
        site=np.array([r["dataset"] for r in rows]),
    )


def describe(data: Data) -> dict:
    out = {}
    for site in SITES:
        rows = data.rows(site)
        out[site] = {
            "images": int(len(rows)),
            "patients": int(len(np.unique(data.patient[rows]))),
            "malignant_images": int(data.y[rows].sum()),
            "base_rate": float(data.y[rows].mean()),
        }
    return out


def _entry(values: np.ndarray, estimate: float) -> dict:
    low, high = interval(values)
    return {"est": float(estimate), "lo": low, "hi": high, "resamples": int(len(values))}


def evaluate_target(
    data: Data,
    target: str,
    probs: dict[str, np.ndarray],
    labels: dict[str, np.ndarray],
    n_boot: int,
    seed: int,
) -> dict:
    """AUC with intervals, paired differences and calibration for one target site."""
    rows = data.rows(target)
    clusters = Clusters(data.patient[rows])
    statistics = {
        name: (lambda idx, p=prob, y=labels[name]: auc(y[idx], p[idx]))
        for name, prob in probs.items()
    }
    boot = paired_bootstrap(clusters, statistics, n=n_boot, seed=seed)
    estimates = {name: auc(labels[name], prob) for name, prob in probs.items()}
    result = {"auc": {name: _entry(boot[name], estimates[name]) for name in probs}, "diff": {}}
    for name, (left, right) in DIFFERENCES.items():
        if left in probs and right in probs:
            result["diff"][name] = _entry(
                boot[left] - boot[right], estimates[left] - estimates[right]
            )
    result["calibration"] = {
        name: {
            "brier": brier(labels[name], probs[name]),
            "ece": ece(labels[name], probs[name]),
            "mean_probability": float(probs[name].mean()),
        }
        for name in ("within", "cross_raw", "cross_zscore", "cross_coral", "pooled")
        if name in probs
    }
    return result


def evaluate_encoder(
    rows: list[dict],
    x: np.ndarray,
    text: np.ndarray | None,
    n_boot: int = 1000,
    seed: int = 0,
    log=print,
) -> dict:
    data = make_data(rows, x)
    pooled_prob = pooled(data, seed)
    log("pooled done")
    out = {"data": describe(data), "targets": {}, "settings": {"n_boot": n_boot, "seed": seed}}
    for target in SITES:
        source = SITES[1 - SITES.index(target)]
        idx = data.rows(target)
        y = data.y[idx]
        probs = {"within": within(data, target, seed), "pooled": pooled_prob[idx]}
        probs["within_image_folds"] = within(data, target, seed, by_patient=False)
        for method in METHODS:
            probs[f"cross_{method}"] = cross(data, source, target, method, seed)
        shuffled = shuffled_labels(data, target, seed)
        probs["shuffled"] = within(shuffled, target, seed)
        labels = {name: y for name in probs}
        labels["shuffled"] = shuffled.y[idx]
        if text is not None:
            probs["zero_shot"] = zero_shot(data.x, text)[idx]
            labels["zero_shot"] = y
        out["targets"][target] = evaluate_target(data, target, probs, labels, n_boot, seed)
        log(f"{target} done")
    used, prob = site_probe(data, SITES, seed)
    truth = (data.site[used] == SITES[1]).astype(int)
    boot = paired_bootstrap(
        Clusters(data.patient[used]),
        {"auc": lambda idx: auc(truth[idx], prob[idx])},
        n=n_boot,
        seed=seed,
    )
    out["site_probe"] = _entry(boot["auc"], auc(truth, prob))
    return out
