from __future__ import annotations

import json
import zlib

import numpy as np
import pytest
from conftest import cbis_row, fake_breast, write_cbis, write_cmmd, write_dicom

from mammoshift import cli, fetch, report
from mammoshift.evaluate import evaluate_encoder


@pytest.fixture(scope="module")
def results():
    from conftest import synthetic_table

    rows, x = synthetic_table(patients=40, rotate=True)
    text = np.zeros((2, x.shape[1]))
    text[0, 1], text[1, 1] = -1.0, 1.0
    return {
        "dinov2": evaluate_encoder(rows, x, None, n_boot=20, log=lambda message: None),
        "biomedclip": evaluate_encoder(rows, x, text, n_boot=20, log=lambda message: None),
    }


def test_fmt_shows_estimate_and_interval():
    assert report.fmt({"est": 0.8123, "lo": 0.7, "hi": 0.9}) == "0.812 [0.700, 0.900]"


def test_render_contains_every_table_and_both_encoders(results):
    text = report.render(results)
    for heading in (
        "### Data used",
        "### DINOv2 base: AUC with 95% patient-bootstrap intervals",
        "### BiomedCLIP: AUC with 95% patient-bootstrap intervals",
        "Paired differences (DINOv2 base)",
        "Calibration (BiomedCLIP)",
        "### Can the encoder tell the collections apart?",
    ):
        assert heading in text
    assert "Zero-shot prompts" in text.split("### BiomedCLIP")[1]
    assert "Zero-shot prompts" not in text.split("### BiomedCLIP")[0]
    assert "CBIS-DDSM" in text and "CMMD" in text


def test_every_table_row_has_the_same_number_of_cells(results):
    for block in report.render(results).split("\n\n"):
        rows = [line for line in block.splitlines() if line.startswith("|")]
        if rows:
            assert len({line.count("|") for line in rows}) == 1


def test_verdict_rules_follow_the_thresholds_written_in_advance():
    def entry(est, lo, hi):
        return {"est": est, "lo": lo, "hi": hi}

    assert report.verdict_gap(entry(0.1, 0.04, 0.2)) == "supported"
    assert report.verdict_gap(entry(0.0, -0.05, 0.02)) == "refuted"
    assert report.verdict_gap(entry(0.05, 0.01, 0.09)) == "inconclusive"
    assert report.verdict_gap(entry(0.05, 0.03, 0.09)) == "inconclusive"
    assert report.verdict_alignment(entry(0.02, 0.01, 0.03)) == "supported"
    assert report.verdict_alignment(entry(-0.02, -0.03, -0.01)) == "worse than raw"
    assert report.verdict_alignment(entry(0.0, -0.01, 0.01)) == "not shown"
    assert report.verdict_probe(entry(0.96, 0.9, 1.0)) == "supported"
    assert report.verdict_probe(entry(0.89, 0.8, 0.95)) == "refuted"
    assert report.verdict_probe(entry(0.92, 0.9, 0.95)) == "inconclusive"
    assert report.verdict_control(entry(0.55, 0.4, 0.7)) == "ok"
    assert report.verdict_control(entry(0.56, 0.4, 0.7)) == "FAILED"
    assert report.verdict_control(entry(0.44, 0.4, 0.7)) == "FAILED"


def test_the_verdict_table_has_one_row_per_encoder_and_direction(results):
    table = report.verdict_table(results).splitlines()
    assert len(table) == 2 + 4
    directions = {row.split("|")[2].strip() for row in table[2:]}
    assert directions == {"CBIS-DDSM to CMMD", "CMMD to CBIS-DDSM"}
    assert report.render(results).startswith("### Verdicts against the thresholds fixed in advance")


def test_update_readme_replaces_only_the_marked_block(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text("top\n<!-- results:start -->\nold\n<!-- results:end -->\nbottom\n")
    report.update_readme(readme, "new text")
    text = readme.read_text()
    assert text.startswith("top\n<!-- results:start -->") and "old" not in text
    assert "new text" in text and text.endswith("<!-- results:end -->\nbottom\n")
    report.update_readme(readme, "again")
    assert text.count("<!-- results:start -->") == 1


def test_update_readme_refuses_a_file_without_markers(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text("nothing here")
    with pytest.raises(ValueError, match="markers"):
        report.update_readme(readme, "x")


def build_labels(work, patients=30):
    labels = work / "labels"
    mass = [
        cbis_row(f"P_{i}", "LEFT", "MASS", "MALIGNANT" if i % 2 else "BENIGN", f"{i + 10}")
        for i in range(patients)
    ]
    write_cbis(labels, {"mass_case_description_train_set.csv": mass})
    write_cmmd(
        labels / "CMMD_clinicaldata_revision.xlsx",
        [(f"D1-{i:04d}", "L", "Malignant" if i % 2 else "Benign", "mass") for i in range(patients)],
    )
    series = [
        {"PatientID": f"D1-{i:04d}", "SeriesInstanceUID": f"cmmd.series.{i:04d}"}
        for i in range(patients)
    ]
    (work / "cmmd_series.json").write_text(json.dumps(series))


class FakeEncoder:
    repo = "fake/encoder"
    dim = 16
    calls = 0

    def __call__(self, canvases):
        FakeEncoder.calls += len(canvases)
        bands = np.asarray(canvases, dtype=np.float32).reshape(len(canvases), 16, -1)
        return bands.mean(axis=2)


class FakeTextEncoder(FakeEncoder):
    def text(self):
        return np.eye(2, 16)


def test_the_whole_command_line_chain_on_fake_data(tmp_path, monkeypatch, capsys):
    work, out = tmp_path / "work", tmp_path / "out"
    work.mkdir()
    build_labels(work)
    monkeypatch.setattr(cli, "download_labels", lambda dest: None)
    cli.main(["manifest", "--work", str(work), "--seed", "1"])
    assert "cbis 30 records, 15 malignant" in capsys.readouterr().out
    assert (work / "manifest.csv").exists()

    def fake_download(uid, dest, **kwargs):
        dest.mkdir(parents=True, exist_ok=True)
        count = 2 if uid.startswith("cmmd") else 1
        seed = zlib.crc32(uid.encode()) % 100000
        return [
            write_dicom(dest / f"{k}.dcm", fake_breast(seed=seed + k), laterality="L")
            for k in range(count)
        ]

    monkeypatch.setattr(fetch, "download_series", fake_download)
    cli.main(["fetch", "--work", str(work), "--cbis", "30", "--cmmd", "30", "--workers", "2"])
    assert '"errors": 0' in capsys.readouterr().out
    cli.main(["consolidate", "--work", str(work)])
    assert json.loads(capsys.readouterr().out)["kept"] == 90

    from mammoshift import embed

    monkeypatch.setattr(embed, "ENCODERS", {"dinov2": FakeEncoder, "biomedclip": FakeTextEncoder})
    cli.main(["embed", "--work", str(work), "--batch-size", "7"])
    first = embed.load_features(work / "features_dinov2.npz")
    assert len(first) == 90 and len(next(iter(first.values()))) == 16
    assert np.load(work / "text_biomedclip.npy").shape == (2, 16)
    assert not (work / "text_dinov2.npy").exists()
    meta = json.loads((work / "embed_meta.json").read_text())
    assert meta["models"]["dinov2"] == {"repo": "fake/encoder", "dim": 16, "images": 90}
    assert "python" in meta["environment"]
    FakeEncoder.calls = 0
    cli.main(["embed", "--work", str(work)])
    assert FakeEncoder.calls == 0

    cli.main(["evaluate", "--work", str(work), "--out", str(out), "--boot", "20"])
    results = json.loads((out / "results.json").read_text())
    assert set(results) == {"dinov2", "biomedclip"}
    assert results["dinov2"]["settings"]["duplicate_label_merges"] == 0
    assert "zero_shot" in results["biomedclip"]["targets"]["cmmd"]["auc"]
    cli.main(["evaluate", "--work", str(work), "--out", str(work), "--boot", "20"])
    assert (work / "results.json").exists() and (work / "index.csv").exists()
    assert (out / "index.csv").exists() and (out / "embed_meta.json").exists()

    cli.main(["report", "--results", str(out / "results.json")])
    assert "### Data used" in capsys.readouterr().out
    readme = tmp_path / "README.md"
    readme.write_text("<!-- results:start -->\n<!-- results:end -->\n")
    cli.main(["report", "--results", str(out / "results.json"), "--readme", str(readme)])
    assert "Linear probe AUC" in readme.read_text()


def test_fetch_takes_the_first_records_of_each_dataset_by_its_own_limit(tmp_path, monkeypatch):
    work = tmp_path / "work"
    work.mkdir()
    build_labels(work, patients=12)
    monkeypatch.setattr(cli, "download_labels", lambda dest: None)
    cli.main(["manifest", "--work", str(work)])

    def fake_download(uid, dest, **kwargs):
        dest.mkdir(parents=True, exist_ok=True)
        count = 2 if uid.startswith("cmmd") else 1
        seed = zlib.crc32(uid.encode()) % 100000
        return [
            write_dicom(dest / f"{k}.dcm", fake_breast(seed=seed + k), laterality="L")
            for k in range(count)
        ]

    monkeypatch.setattr(fetch, "download_series", fake_download)
    cli.main(["fetch", "--work", str(work), "--cbis", "3", "--cmmd", "5", "--workers", "1"])
    rows = [json.loads(line) for line in (work / "index.jsonl").read_text().splitlines()]
    assert sum(r["dataset"] == "cbis" for r in rows) == 3
    assert sum(r["dataset"] == "cmmd" for r in rows) == 10


def test_the_parser_requires_a_command():
    with pytest.raises(SystemExit):
        cli.main([])
    args = cli.build_parser().parse_args(["fetch", "--work", "w", "--minutes", "2.5"])
    assert args.minutes == 2.5 and args.workers == 8 and args.cbis > 10**6
