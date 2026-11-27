from __future__ import annotations

import pytest
from conftest import cbis_row, write_cbis, write_cmmd

from mammoshift.labels import (
    Record,
    balanced_order,
    first_per_dataset,
    read_cbis,
    read_cmmd,
    read_manifest,
    stratified_order,
    write_manifest,
)


def test_cbis_one_record_per_image_and_any_malignant_wins(tmp_path):
    rows = {
        "mass_case_description_train_set.csv": [
            cbis_row("P_1", "LEFT", "MASS", "BENIGN", "11"),
            cbis_row("P_1", "LEFT", "MASS", "MALIGNANT", "11"),
            cbis_row("P_2", "RIGHT", "MASS", "BENIGN_WITHOUT_CALLBACK", "22"),
        ],
        "calc_case_description_test_set.csv": [
            cbis_row("P_3", "RIGHT", "CALCIFICATION", "MALIGNANT", "33"),
            cbis_row("P_2", "RIGHT", "MASS", "BENIGN", "44"),
        ],
    }
    write_cbis(tmp_path, rows)
    records = {r.series_uid: r for r in read_cbis(tmp_path)}
    assert len(records) == 4
    first = records["1.2.3.119"]
    assert (first.patient, first.label, first.side, first.finding, first.split) == (
        "P_1",
        1,
        "L",
        "mass",
        "train",
    )
    assert records["1.2.3.229"].label == 0
    assert records["1.2.3.339"].label == 1
    assert records["1.2.3.449"].label == 0
    assert records["1.2.3.339"].finding == "calc"
    assert records["1.2.3.339"].split == "test"


def test_cbis_image_with_mass_and_calcification_is_both(tmp_path):
    rows = {
        "mass_case_description_train_set.csv": [cbis_row("P_1", "LEFT", "MASS", "BENIGN", "11")],
        "calc_case_description_train_set.csv": [
            cbis_row("P_1", "LEFT", "CALCIFICATION", "BENIGN", "11")
        ],
    }
    write_cbis(tmp_path, rows)
    (record,) = read_cbis(tmp_path)
    assert record.finding == "both"


def test_cmmd_keeps_unambiguous_patients_of_the_chosen_cohort(tmp_path):
    book = tmp_path / "cmmd.xlsx"
    write_cmmd(
        book,
        [
            ("D1-0001", "L", "Malignant", "mass"),
            ("D1-0002", "R", "Benign", "calcification"),
            ("D1-0003", "L", "Benign", "mass"),
            ("D1-0003", "R", "Malignant", "mass"),
            ("D1-0004", "L", "Malignant", "both"),
            ("D2-0005", "L", "Malignant", "mass"),
            ("D1-0006", "L", "Benign", "mass"),
        ],
    )
    series = [
        {"PatientID": "D1-0001", "SeriesInstanceUID": "s1"},
        {"PatientID": "D1-0001", "SeriesInstanceUID": "s1b"},
        {"PatientID": "D1-0002", "SeriesInstanceUID": "s2"},
        {"PatientID": "D1-0003", "SeriesInstanceUID": "s3"},
        {"PatientID": "D2-0005", "SeriesInstanceUID": "s5"},
    ]
    records = read_cmmd(book, series)
    assert [(r.patient, r.series_uid, r.label, r.side, r.finding) for r in records] == [
        ("D1-0001", "s1", 1, "L", "mass"),
        ("D1-0002", "s2", 0, "R", "calc"),
    ]
    with_d2 = read_cmmd(book, series, cohorts=("D1", "D2"))
    assert "D2-0005" in {r.patient for r in with_d2}


def _records(n_a: int, n_b: int) -> list[Record]:
    out = []
    for i in range(n_a):
        out.append(Record("cbis", f"a{i}", f"ua{i}", i % 2, "L", "mass", "train"))
    for i in range(n_b):
        out.append(Record("cmmd", f"b{i}", f"ub{i}", int(i % 3 == 0), "R", "calc"))
    return out


def test_stratified_order_is_deterministic_and_keeps_the_mix_in_every_prefix():
    records = _records(100, 50)
    one = stratified_order(records, seed=3)
    two = stratified_order(list(reversed(records)), seed=3)
    assert [r.series_uid for r in one] == [r.series_uid for r in two]
    assert [r.series_uid for r in one] != [r.series_uid for r in stratified_order(records, seed=4)]
    prefix = one[:60]
    share = sum(r.dataset == "cbis" for r in prefix) / 60
    assert abs(share - 100 / 150) < 0.1
    malignant = sum(r.label for r in prefix if r.dataset == "cbis") / sum(
        r.dataset == "cbis" for r in prefix
    )
    assert abs(malignant - 0.5) < 0.15


def test_balanced_order_alternates_datasets_until_one_runs_out():
    ordered = balanced_order(_records(5, 2), seed=0)
    assert [r.dataset for r in ordered] == ["cbis", "cmmd", "cbis", "cmmd", "cbis", "cbis", "cbis"]


def test_first_per_dataset_keeps_order_and_ignores_unknown_datasets():
    ordered = balanced_order(_records(5, 5), seed=0)
    chosen = first_per_dataset(ordered, {"cbis": 2, "cmmd": 3})
    assert [r.dataset for r in chosen].count("cbis") == 2
    assert [r.dataset for r in chosen].count("cmmd") == 3
    assert chosen == [r for r in ordered if r in chosen]
    assert first_per_dataset(ordered, {"other": 4}) == []


def test_manifest_round_trip(tmp_path):
    records = _records(4, 3)
    write_manifest(records, tmp_path / "m.csv")
    assert read_manifest(tmp_path / "m.csv") == records


def test_read_cbis_rejects_unknown_abnormality(tmp_path):
    write_cbis(
        tmp_path,
        {"mass_case_description_train_set.csv": [cbis_row("P_1", "LEFT", "CYST", "BENIGN", "11")]},
    )
    with pytest.raises(KeyError):
        read_cbis(tmp_path)
