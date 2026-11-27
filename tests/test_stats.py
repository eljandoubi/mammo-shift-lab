from __future__ import annotations

import numpy as np
import pytest

from mammoshift import embed
from mammoshift.adapt import (
    apply_pca,
    coral_matrix,
    fit_pca,
    fit_standardizer,
    standardize,
)
from mammoshift.stats import Clusters, auc, brier, ece, interval, paired_bootstrap


def test_rgb_batch_copies_grey_to_three_channels_and_normalises():
    canvases = np.array([[[0, 255]], [[51, 102]]], dtype=np.uint8)
    out = embed.rgb_batch(canvases, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    assert out.shape == (2, 3, 1, 2) and out.dtype == np.float32
    assert np.allclose(out[0, :, 0, 0], -1.0) and np.allclose(out[0, :, 0, 1], 1.0)
    assert np.allclose(out[1, 0], out[1, 2])
    assert np.allclose(out[1, 0, 0, 0], (51 / 255 - 0.5) / 0.5)


def test_square_resize_pads_top_left_and_resizes():
    canvas = np.full((8, 4), 200, dtype=np.uint8)
    out = embed.square_resize(canvas[None], 16)
    assert out.shape == (1, 16, 16) and out.dtype == np.uint8
    assert out[0, :4, :4].min() > 100
    assert out[0, :, 10:].max() == 0


def test_embed_missing_embeds_only_new_ids_in_batches_and_logs(tmp_path):
    (tmp_path / "images").mkdir()
    for k in range(10):
        np.save(tmp_path / "images" / f"i{k}.npy", np.full((2, 2), k, dtype=np.uint8))
    seen = []

    def encoder(batch):
        seen.append(len(batch))
        return batch.reshape(len(batch), -1).astype(np.float64)

    ids = [f"i{k}" for k in range(10)]
    old = {"i0": np.zeros(4, dtype=np.float32)}
    logs = []
    out = embed.embed_missing(tmp_path, ids, encoder, old, batch_size=4, log=logs.append)
    assert seen == [4, 4, 1] and logs == ["4/9"]
    assert set(out) == set(ids) and np.array_equal(out["i0"], np.zeros(4))
    assert np.array_equal(out["i7"], np.full(4, 7.0)) and out["i7"].dtype == np.float32
    seen.clear()
    embed.embed_missing(tmp_path, ids, encoder, out)
    assert seen == []


def test_features_round_trip_and_alignment(tmp_path):
    features = {"b": np.array([1.0, 2.0]), "a": np.array([3.0, 4.0])}
    path = tmp_path / "f.npz"
    assert embed.load_features(path) == {}
    embed.save_features(path, features)
    loaded = embed.load_features(path)
    assert set(loaded) == {"a", "b"} and loaded["a"].dtype == np.float16
    matrix = embed.aligned(loaded, ["b", "a", "b"])
    assert matrix.dtype == np.float32
    assert matrix.tolist() == [[1.0, 2.0], [3.0, 4.0], [1.0, 2.0]]
    with pytest.raises(KeyError, match="1 images have no features, for example c"):
        embed.aligned(loaded, ["a", "c"])


def test_encoder_registry_names_match_the_classes():
    assert set(embed.ENCODERS) == {"dinov2", "biomedclip"}
    assert all(cls.name == name for name, cls in embed.ENCODERS.items())


def test_standardizer_leaves_constant_columns_alone():
    x = np.array([[1.0, 5.0], [3.0, 5.0], [5.0, 5.0]])
    mean, std = fit_standardizer(x)
    z = standardize(x, mean, std)
    assert np.allclose(z[:, 0].mean(), 0) and np.isclose(z[:, 0].std(), 1)
    assert np.allclose(z[:, 1], 0)


def test_pca_keeps_the_leading_directions():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(300, 6)) * np.array([10, 5, 1, 1, 1, 1])
    mean, components = fit_pca(x, 2)
    scores = apply_pca(x, mean, components)
    assert scores.shape == (300, 2)
    assert np.allclose(scores.mean(axis=0), 0, atol=1e-6)
    assert np.allclose(np.abs(components[0, :2]).sum(), 1, atol=0.1)
    assert scores[:, 0].var() > scores[:, 1].var() > 10


def test_coral_gives_the_source_the_target_covariance():
    rng = np.random.default_rng(1)
    mix_s = rng.normal(size=(5, 5))
    mix_t = rng.normal(size=(5, 5)) * 2
    source = rng.normal(size=(4000, 5)) @ mix_s
    target = rng.normal(size=(4000, 5)) @ mix_t
    aligned = source @ coral_matrix(source, target, ridge=1e-6)
    assert np.allclose(
        np.cov(aligned, rowvar=False), np.cov(target, rowvar=False), rtol=0.05, atol=0.5
    )


def test_auc_brier_and_ece_on_known_cases():
    y = np.array([0, 0, 1, 1])
    assert auc(y, np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert auc(y, np.array([0.9, 0.8, 0.2, 0.1])) == 0.0
    assert brier(y, np.array([0.0, 0.0, 1.0, 1.0])) == 0.0
    assert np.isclose(brier(y, np.full(4, 0.5)), 0.25)
    assert ece(y, np.array([0.0, 0.0, 1.0, 1.0])) == 0.0
    assert np.isclose(ece(y, np.array([1.0, 1.0, 1.0, 1.0])), 0.5)
    calibrated = np.repeat([0.25, 0.75], 400)
    outcome = np.concatenate([np.arange(400) % 4 == 0, np.arange(400) % 4 != 0]).astype(int)
    assert ece(outcome, calibrated) < 1e-9


def test_clusters_resample_whole_patients():
    patients = np.array(["a", "a", "b", "c", "c", "c"])
    clusters = Clusters(patients)
    rows = clusters.sample(np.random.default_rng(0))
    counts = np.bincount(rows, minlength=6)
    assert counts[0] == counts[1] and counts[3] == counts[4] == counts[5]


def test_clusters_can_draw_every_patient_and_keep_the_patient_count():
    clusters = Clusters(np.array(["a", "b", "c", "d"]))
    rng = np.random.default_rng(1)
    seen = set()
    for _ in range(60):
        rows = clusters.sample(rng)
        assert len(rows) == 4
        seen.update(rows.tolist())
    assert seen == {0, 1, 2, 3}


def test_paired_bootstrap_shares_resamples_and_skips_single_class_draws():
    y = np.array([0] * 3 + [1] * 3)
    clusters = Clusters(np.arange(6))
    score = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    out = paired_bootstrap(
        clusters,
        {"a": lambda idx: auc(y[idx], score[idx]), "b": lambda idx: auc(y[idx], -score[idx])},
        n=200,
        seed=1,
    )
    assert len(out["a"]) == len(out["b"]) and 0 < len(out["a"]) < 200
    assert np.allclose(out["a"] + out["b"], 1.0)


def test_interval_orders_the_percentiles():
    low, high = interval(np.arange(101), level=0.9)
    assert (round(low, 6), round(high, 6)) == (5.0, 95.0)


def test_bootstrap_interval_excludes_chance_for_a_clear_signal():
    rng = np.random.default_rng(3)
    patients = np.repeat(np.arange(150), 2)
    y = np.repeat(rng.integers(0, 2, 150), 2)
    score = y + rng.normal(size=300)
    boot = paired_bootstrap(
        Clusters(patients), {"auc": lambda idx: auc(y[idx], score[idx])}, n=300, seed=0
    )
    low, high = interval(boot["auc"])
    assert 0.5 < low < auc(y, score) < high


@pytest.mark.parametrize("bins", [5, 10])
def test_ece_handles_a_probability_of_exactly_one(bins):
    assert ece(np.array([1, 0]), np.array([1.0, 1.0]), bins=bins) == 0.5
