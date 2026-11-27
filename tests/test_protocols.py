from __future__ import annotations

import numpy as np
import pytest
from conftest import synthetic_table
from sklearn.linear_model import LogisticRegression

from mammoshift import evaluate as evaluate_module
from mammoshift import protocols
from mammoshift.evaluate import describe, evaluate_encoder, make_data, merge_duplicate_labels
from mammoshift.labels import Record
from mammoshift.stats import auc


def data_for(**kwargs):
    rows, x = synthetic_table(**kwargs)
    return make_data(rows, x)


def site_auc(data, probs, site):
    return auc(data.y[data.rows(site)], probs)


def test_within_site_recovers_the_signal():
    data = data_for()
    for site in ("cbis", "cmmd"):
        probs = protocols.within(data, site, seed=0)
        assert len(probs) == len(data.rows(site))
        assert site_auc(data, probs, site) > 0.8


def test_grouped_folds_put_every_patient_in_exactly_one_test_fold():
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(40), rng.integers(1, 4, 40))
    y = rng.integers(0, 2, len(groups))
    tested = []
    for train, test in protocols.grouped_folds(y, groups, seed=1, n_splits=5):
        assert not set(groups[train]) & set(groups[test])
        tested.extend(test)
    assert sorted(tested) == list(range(len(groups)))
    first = [t.tolist() for _, t in protocols.grouped_folds(y, groups, 1, 5)]
    again = [t.tolist() for _, t in protocols.grouped_folds(y, groups, 1, 5)]
    other = [t.tolist() for _, t in protocols.grouped_folds(y, groups, 2, 5)]
    assert first == again and first != other


def test_classifier_picks_the_regularisation_with_the_best_validation_auc():
    rng = np.random.default_rng(4)
    groups = np.repeat(np.arange(60), 2)
    y = np.repeat(rng.integers(0, 2, 60), 2)
    x = rng.normal(size=(120, 150))
    x[:, 0] += 1.0 * (2 * y - 1)
    model = protocols.classifier(x, y, groups, seed=3)
    folds = list(protocols.grouped_folds(y, groups, 3, 3))

    def mean_auc(c):
        return np.mean(
            [
                auc(
                    y[v],
                    LogisticRegression(C=c, max_iter=3000).fit(x[t], y[t]).decision_function(x[v]),
                )
                for t, v in folds
            ]
        )

    scores = {c: mean_auc(c) for c in protocols.CS}
    assert len(set(np.round(list(scores.values()), 6))) > 1
    assert model.C == max(scores, key=scores.get)


def test_folds_that_split_patients_leak_and_patient_folds_do_not():
    rows, x = synthetic_table(patients=100, dim=200, patient_effect=3.0)
    data = make_data(rows, x)
    idx = data.rows("cbis")
    grouped = auc(data.y[idx], protocols.within(data, "cbis", seed=0))
    leaky = auc(data.y[idx], protocols.within(data, "cbis", seed=0, by_patient=False))
    assert leaky - grouped > 0.2


def test_cross_site_loses_auc_when_the_signal_moves_and_recovers_nothing_by_alignment():
    data = data_for(rotate=True)
    same = site_auc(data, protocols.within(data, "cmmd"), "cmmd")
    raw = site_auc(data, protocols.cross(data, "cbis", "cmmd", "raw"), "cmmd")
    assert same - raw > 0.05


def test_standardising_each_site_repairs_a_variance_mismatch():
    data = data_for(nuisance=True)
    raw = site_auc(data, protocols.cross(data, "cbis", "cmmd", "raw"), "cmmd")
    z = site_auc(data, protocols.cross(data, "cbis", "cmmd", "zscore"), "cmmd")
    assert z - raw > 0.1


def test_coral_returns_valid_probabilities_and_useful_scores():
    data = data_for(offset=2.0)
    probs = protocols.cross(data, "cbis", "cmmd", "coral")
    assert probs.shape == (len(data.rows("cmmd")),)
    assert ((probs >= 0) & (probs <= 1)).all()
    assert site_auc(data, probs, "cmmd") > 0.7


def test_unknown_method_is_refused():
    with pytest.raises(ValueError, match="unknown method"):
        protocols.cross(data_for(patients=20), "cbis", "cmmd", "magic")


def test_pooled_predicts_every_row_once():
    data = data_for(patients=40)
    probs = protocols.pooled(data, seed=2)
    assert probs.shape == (len(data.y),) and ((probs > 0) & (probs < 1)).all()


def test_shuffled_labels_keep_patient_level_counts_and_one_label_per_patient():
    data = data_for(patients=60)
    shuffled = protocols.shuffled_labels(data, "cmmd", seed=3)
    rows = data.rows("cmmd")
    assert np.array_equal(shuffled.y[data.rows("cbis")], data.y[data.rows("cbis")])
    assert shuffled.y[rows].sum() == data.y[rows].sum()
    assert not np.array_equal(shuffled.y[rows], data.y[rows])
    for patient in np.unique(data.patient[rows]):
        assert len(set(shuffled.y[rows][data.patient[rows] == patient])) == 1
    assert data.y[rows].tolist() == data_for(patients=60).y[rows].tolist()


def test_shuffled_control_stays_near_chance():
    data = data_for(patients=150)
    shuffled = protocols.shuffled_labels(data, "cbis", seed=1)
    probs = protocols.within(shuffled, "cbis", seed=1)
    assert abs(site_auc(shuffled, probs, "cbis") - 0.5) < 0.1


def test_site_probe_finds_a_large_offset_and_sees_little_without_one():
    data = data_for(offset=4.0)
    rows, probs = protocols.site_probe(data, ("cbis", "cmmd"))
    truth = (data.site[rows] == "cmmd").astype(int)
    assert auc(truth, probs) > 0.99
    data = data_for(offset=0.0)
    rows, probs = protocols.site_probe(data, ("cbis", "cmmd"))
    truth = (data.site[rows] == "cmmd").astype(int)
    assert abs(auc(truth, probs) - 0.5) < 0.15


def test_zero_shot_scores_follow_the_prompt_direction():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    features = rng.normal(size=(300, 8)) * 0.3
    features[:, 0] += 2 * y - 1
    text = np.zeros((2, 8))
    text[0, 0], text[1, 0] = -1.0, 1.0
    assert auc(y, protocols.zero_shot(features, text)) > 0.95
    assert auc(y, protocols.zero_shot(features, text[::-1])) < 0.05


def test_evaluate_encoder_reports_every_protocol_with_consistent_differences():
    rows, x = synthetic_table(patients=60, rotate=True)
    text = np.zeros((2, x.shape[1]))
    text[1, 1] = 1.0
    text[0, 1] = -1.0
    logs = []
    result = evaluate_encoder(rows, x, text, n_boot=40, seed=0, log=logs.append)
    assert set(result["targets"]) == {"cbis", "cmmd"}
    assert logs == ["pooled done", "cbis done", "cmmd done"]
    for entry in result["targets"].values():
        aucs = entry["auc"]
        assert set(aucs) == {
            "within",
            "within_image_folds",
            "pooled",
            "cross_raw",
            "cross_zscore",
            "cross_coral",
            "shuffled",
            "zero_shot",
        }
        assert np.isclose(
            entry["diff"]["gap_raw"]["est"], aucs["within"]["est"] - aucs["cross_raw"]["est"]
        )
        assert np.isclose(
            entry["diff"]["gain_zscore"]["est"],
            aucs["cross_zscore"]["est"] - aucs["cross_raw"]["est"],
        )
        assert all(v["lo"] <= v["hi"] and v["resamples"] > 0 for v in aucs.values())
        assert set(entry["calibration"]) == {
            "within",
            "cross_raw",
            "cross_zscore",
            "cross_coral",
            "pooled",
        }
    assert result["site_probe"]["est"] > 0.4
    assert result["data"] == describe(make_data(rows, x))
    assert result["data"]["cbis"] == {
        "images": 120,
        "patients": 60,
        "malignant_images": 60,
        "base_rate": 0.5,
    }


def test_evaluate_encoder_without_text_has_no_zero_shot_row():
    rows, x = synthetic_table(patients=40)
    result = evaluate_encoder(rows, x, None, n_boot=20, log=lambda message: None)
    assert "zero_shot" not in result["targets"]["cbis"]["auc"]


def test_merge_duplicate_labels_keeps_the_malignant_label():
    manifest = [
        Record("cbis", "P1", "1.2.3.1111111111", 1, "L", "mass"),
        Record("cbis", "P1", "1.2.3.2222222222", 0, "L", "mass"),
        Record("cbis", "P2", "1.2.3.3333333333", 0, "R", "calc"),
        Record("cbis", "P2", "1.2.3.4444444444", 1, "R", "calc"),
        Record("cbis", "P3", "1.2.3.5555555555", 0, "R", "calc"),
        Record("cbis", "P7", "1.2.3.6666666666", 1, "R", "calc"),
    ]
    rows = [
        {"id": "cbis-2222222222-1", "label": 0, "patient": "P1"},
        {"id": "cbis-4444444444-1", "label": 1, "patient": "P2"},
        {"id": "cbis-5555555555-1", "label": 0, "patient": "P3"},
    ]
    dropped = [
        {"id": "cbis-1111111111-1", "same_as": "cbis-2222222222-1"},
        {"id": "cbis-3333333333-1", "same_as": "cbis-4444444444-1"},
        {"id": "cbis-9999999999-1", "same_as": "cbis-5555555555-1"},
        {"id": "cbis-5555555555-1", "same_as": "cbis-0000000000-1"},
        {"id": "cbis-6666666666-1", "same_as": "cbis-5555555555-1"},
    ]
    merged, changed = merge_duplicate_labels(rows, dropped, manifest)
    assert changed == 1
    assert [r["label"] for r in merged] == [1, 1, 0]
    clash = [*manifest, Record("cbis", "P9", "9.9.9.1111111111", 0, "L", "mass")]
    with pytest.raises(ValueError, match="share"):
        merge_duplicate_labels(rows, dropped, clash)


def test_evaluate_encoder_scores_each_protocol_on_the_right_rows_and_labels(monkeypatch):
    """Stand-in protocols that return the labels they were meant to predict: AUC must be 1."""
    rows, x = synthetic_table(patients=40)
    for row in rows:
        if row["dataset"] == "cmmd":
            row["label"] = 1 - row["label"]

    def truth(data, site, seed, by_patient=True):
        return data.y[data.rows(site)].astype(float)

    monkeypatch.setattr(evaluate_module, "within", truth)
    monkeypatch.setattr(evaluate_module, "pooled", lambda data, seed: data.y.astype(float))
    monkeypatch.setattr(
        evaluate_module,
        "cross",
        lambda data, source, target, method, seed: truth(data, target, seed),
    )
    result = evaluate_encoder(rows, x, None, n_boot=20, log=lambda message: None)
    for target in ("cbis", "cmmd"):
        aucs = result["targets"][target]["auc"]
        for name in (
            "within",
            "within_image_folds",
            "pooled",
            "cross_raw",
            "cross_zscore",
            "cross_coral",
            "shuffled",
        ):
            assert aucs[name]["est"] == 1.0, (target, name)
