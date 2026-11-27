from __future__ import annotations

import numpy as np
from conftest import fake_breast, write_dicom

from mammoshift.dicom import read_dicom
from mammoshift.preprocess import (
    CANVAS,
    breast_mask,
    otsu,
    shrink,
    to_canvas,
    trim_bright_edges,
)


def test_read_dicom_applies_rescale_and_reports_header_fields(tmp_path):
    pixels = np.arange(12, dtype=np.uint16).reshape(3, 4) * 10
    path = write_dicom(
        tmp_path / "a.dcm", pixels, laterality="L", slope=2.0, intercept=5.0, spacing=0.07
    )
    image, meta = read_dicom(path)
    assert np.allclose(image, pixels * 2.0 + 5.0)
    assert (meta["rows"], meta["cols"], meta["bits"]) == (3, 4, 16)
    assert meta["laterality"] == "L"
    assert meta["spacing_mm"] == 0.07
    assert meta["photometric"] == "MONOCHROME2"
    assert meta["view"] == ""


def test_read_dicom_inverts_monochrome1(tmp_path):
    pixels = np.array([[0, 100], [200, 300]], dtype=np.uint16)
    image, _ = read_dicom(write_dicom(tmp_path / "m1.dcm", pixels, photometric="MONOCHROME1"))
    assert np.allclose(image, 300 - pixels)


def test_read_dicom_without_laterality_or_spacing(tmp_path):
    pixels = np.ones((2, 2), dtype=np.uint16)
    _, meta = read_dicom(write_dicom(tmp_path / "n.dcm", pixels, laterality=""))
    assert meta["laterality"] == ""
    assert meta["spacing_mm"] is None


def test_otsu_splits_two_clusters():
    rng = np.random.default_rng(0)
    values = np.concatenate([rng.normal(0.2, 0.03, 500), rng.normal(0.8, 0.03, 500)]).clip(0, 1)
    assert 0.25 < otsu(values) < 0.75


def test_shrink_limits_the_long_side_and_leaves_small_images_alone():
    image = np.random.default_rng(0).random((400, 200)).astype(np.float32)
    assert shrink(image, 100).shape == (100, 50)
    assert shrink(image, 1000).shape == (400, 200)
    flat = np.full((100, 100), 7.0, dtype=np.float32)
    assert np.allclose(shrink(flat, 10), 7.0)


def test_breast_mask_keeps_the_largest_region_and_drops_the_marker():
    image = fake_breast(strip=False).astype(np.float32)
    window = np.clip((image - 200) / (4000 - 200), 0, 1)
    mask = breast_mask(window)
    assert mask[400, 5]
    assert not mask[30:50, 430:450].any()


def test_breast_mask_fails_on_an_empty_window():
    try:
        breast_mask(np.zeros((50, 50)))
    except ValueError as exc:
        assert "foreground" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_trim_bright_edges_removes_a_film_strip_with_a_darker_outer_line():
    window = np.full((100, 200), 0.3)
    window[:, 2:10] = 1.0
    window[:, 0] = 0.84
    trimmed = trim_bright_edges(window)
    assert trimmed[:, :10].max() == 0.0
    assert np.allclose(trimmed[:, 10:], 0.3)
    assert np.allclose(window[:, 2:10], 1.0)


def test_trim_bright_edges_leaves_a_tissue_edge_alone():
    window = np.zeros((100, 100))
    window[30:70, :30] = 0.9
    assert np.array_equal(trim_bright_edges(window), window)


def test_trim_bright_edges_handles_each_of_the_other_edges():
    right = np.full((100, 100), 0.2)
    right[:, -6:] = 1.0
    assert trim_bright_edges(right)[:, -6:].max() == 0.0
    bottom = np.full((100, 100), 0.2)
    bottom[-4:, :] = 1.0
    assert trim_bright_edges(bottom)[-4:, :].max() == 0.0
    top = np.full((100, 100), 0.2)
    top[:3, :] = 1.0
    assert trim_bright_edges(top)[:3, :].max() == 0.0


def test_to_canvas_shape_dtype_and_left_anchor():
    canvas, info = to_canvas(fake_breast(strip=True))
    assert canvas.shape == CANVAS and canvas.dtype == np.uint8
    assert not info["flipped"]
    assert canvas[:, :100].mean() > 5 * canvas[:, -100:].mean()
    assert canvas[:, -60:].max() == 0
    assert 0.0 < info["fg_fraction"] < 1.0
    assert len(info["hash"]) == 16


def test_to_canvas_is_mirror_invariant_and_reports_the_flip():
    left, info_left = to_canvas(fake_breast(side="left", strip=True))
    right, info_right = to_canvas(fake_breast(side="right", strip=True))
    assert info_right["flipped"] and not info_left["flipped"]
    assert np.array_equal(left, right)
    assert info_left["hash"] == info_right["hash"]


def test_to_canvas_removes_the_corner_marker():
    with_marker, _ = to_canvas(fake_breast(marker=True))
    assert with_marker[:60, -60:].max() == 0


def test_to_canvas_zeroes_a_bright_object_inside_the_crop_but_apart_from_the_breast():
    image = fake_breast(marker=False).astype(np.float32)
    image[380:420, 400:440] = 4000.0
    canvas, _ = to_canvas(image.astype(np.uint16))
    assert canvas[:, 360:].max() == 0
    assert canvas[:, :200].max() > 0


def test_to_canvas_rejects_a_flat_image():
    try:
        to_canvas(np.full((300, 200), 5.0))
    except ValueError as exc:
        assert "flat" in str(exc)
    else:
        raise AssertionError("expected ValueError")
