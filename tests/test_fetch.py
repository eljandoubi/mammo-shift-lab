from __future__ import annotations

import json

import numpy as np
from conftest import fake_breast, write_dicom

from mammoshift import fetch
from mammoshift.labels import Record
from mammoshift.preprocess import CANVAS


def record(dataset="cbis", uid="1.2.3.4567890123", label=1, side="L", patient="P1"):
    return Record(dataset, patient, uid, label, side, "mass", "train")


def install_downloader(monkeypatch, tmp_path, images):
    """Make download_series write fake DICOM files for the series uid, one per entry of images."""
    calls = []

    def fake(uid, dest, **kwargs):
        calls.append(uid)
        dest.mkdir(parents=True, exist_ok=True)
        paths = []
        for k, (side, seed) in enumerate(images[uid], start=1):
            paths.append(write_dicom(dest / f"{k}.dcm", fake_breast(seed=seed), laterality=side))
        return paths

    monkeypatch.setattr(fetch, "download_series", fake)
    return calls


def test_convert_series_keeps_only_the_side_of_the_finding_for_cmmd(tmp_path):
    paths = [
        write_dicom(tmp_path / "1.dcm", fake_breast(seed=1), laterality="L"),
        write_dicom(tmp_path / "2.dcm", fake_breast(seed=2), laterality="R"),
        write_dicom(tmp_path / "3.dcm", fake_breast(seed=3), laterality="L"),
    ]
    rec = record("cmmd", "9.8.7654321098", label=0, side="L", patient="D1-1")
    converted = fetch.convert_series(rec, paths, CANVAS)
    assert [row["id"] for row, _ in converted] == ["cmmd-7654321098-1", "cmmd-7654321098-3"]
    row, canvas = converted[0]
    assert canvas.shape == CANVAS
    assert (row["dataset"], row["patient"], row["label"], row["laterality"]) == (
        "cmmd",
        "D1-1",
        0,
        "L",
    )


def test_convert_series_keeps_every_image_for_cbis_whatever_the_header_says(tmp_path):
    paths = [write_dicom(tmp_path / "1.dcm", fake_breast(), laterality="R")]
    converted = fetch.convert_series(record(side="L"), paths, CANVAS)
    assert len(converted) == 1


def test_run_fetch_stores_images_and_an_index_and_removes_scratch_files(tmp_path, monkeypatch):
    images = {"u1": [("L", 1)], "u2": [("L", 2), ("L", 3)]}
    install_downloader(monkeypatch, tmp_path, images)
    records = [record(uid="u1", patient="a"), record("cmmd", "u2", 0, "L", "b")]
    logs = []
    stats = fetch.run_fetch(records, tmp_path, workers=2, log=logs.append)
    assert stats == {"saved": 3, "errors": 0, "already_done": 0, "series": 2}
    rows = [json.loads(line) for line in (tmp_path / "index.jsonl").read_text().splitlines()]
    assert len(rows) == 3
    assert {p.name for p in (tmp_path / "images").iterdir()} == {f"{r['id']}.npy" for r in rows}
    assert not any((tmp_path / "tmp").iterdir())
    assert np.load(tmp_path / "images" / f"{rows[0]['id']}.npy").shape == CANVAS


def test_run_fetch_resumes_and_skips_series_already_in_the_index(tmp_path, monkeypatch):
    images = {"u1": [("L", 1)], "u2": [("L", 2)]}
    calls = install_downloader(monkeypatch, tmp_path, images)
    records = [record(uid="u1", patient="a"), record(uid="u2", patient="b")]
    fetch.run_fetch(records[:1], tmp_path, workers=1)
    stats = fetch.run_fetch(records, tmp_path, workers=1)
    assert stats["already_done"] == 1 and stats["series"] == 1
    assert sorted(calls) == ["u1", "u2"]


def test_run_fetch_records_a_failing_series_and_goes_on(tmp_path, monkeypatch):
    images = {"good": [("L", 1)]}
    install_downloader(monkeypatch, tmp_path, images)
    stats = fetch.run_fetch(
        [record(uid="bad", patient="a"), record(uid="good", patient="b")], tmp_path, workers=1
    )
    assert stats["errors"] == 1 and stats["saved"] == 1
    error = json.loads((tmp_path / "errors.jsonl").read_text().splitlines()[0])
    assert error["series_uid"] == "bad" and "KeyError" in error["error"]


def test_run_fetch_starts_nothing_after_the_time_budget(tmp_path, monkeypatch):
    calls = install_downloader(monkeypatch, tmp_path, {"u1": [("L", 1)]})
    stats = fetch.run_fetch([record(uid="u1")], tmp_path, workers=1, minutes=-1)
    assert calls == [] and stats["saved"] == 0 and stats["errors"] == 0


def test_run_fetch_logs_progress_every_25_series(tmp_path, monkeypatch):
    monkeypatch.setattr(
        fetch, "fetch_one", lambda rec, work, canvas: [{"series_uid": rec.series_uid}]
    )
    records = [record(uid=f"u{i}", patient=f"p{i}") for i in range(26)]
    logs = []
    fetch.run_fetch(records, tmp_path, workers=2, log=logs.append)
    assert len(logs) == 1 and logs[0].startswith("25 series")


def test_consolidate_drops_identical_images_and_writes_arrays_and_csv(tmp_path, monkeypatch):
    images = {"u1": [("L", 1)], "u2": [("L", 1)], "u3": [("L", 5)]}
    install_downloader(monkeypatch, tmp_path, images)
    records = [record(uid=f"u{i}", patient=f"p{i}", label=i % 2) for i in (1, 2, 3)]
    fetch.run_fetch(records, tmp_path, workers=1)
    summary = fetch.consolidate(tmp_path)
    assert summary == {"kept": 2, "dropped": 1}
    assert not (tmp_path / "arrays.npy").exists()
    rows = fetch.read_index(tmp_path)
    assert len(rows) == 2 and all(isinstance(r["label"], int) for r in rows)
    dropped = json.loads((tmp_path / "dropped.json").read_text())
    assert len(dropped) == 1 and dropped[0]["same_as"] in {r["id"] for r in rows}
