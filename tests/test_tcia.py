from __future__ import annotations

import io
import json
import urllib.error
import zipfile

import pytest

from mammoshift import tcia


def make_zip(names: list[str]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name in names:
            archive.writestr(name, name.encode())
    return buffer.getvalue()


def http_error(code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("http://x", code, "err", {}, None)


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(tcia.time, "sleep", lambda seconds: None)


def test_fetch_ignores_environment_proxies_by_default(monkeypatch):
    seen = {}

    class Opener:
        def open(self, url, timeout):
            seen["url"], seen["timeout"] = url, timeout
            return io.BytesIO(b"payload")

    def build_opener(*handlers):
        seen["handlers"] = handlers
        return Opener()

    monkeypatch.delenv("MAMMOSHIFT_PROXY", raising=False)
    monkeypatch.setattr(tcia.urllib.request, "build_opener", build_opener)
    assert tcia._fetch("http://example.org/a", 7) == b"payload"
    assert len(seen["handlers"]) == 1 and seen["timeout"] == 7
    monkeypatch.setenv("MAMMOSHIFT_PROXY", "1")
    tcia._fetch("http://example.org/a", 7)
    assert seen["handlers"] == ()


def test_retry_repeats_on_server_errors_then_succeeds():
    calls = []

    def action():
        calls.append(1)
        if len(calls) < 3:
            raise http_error(503)
        return "ok"

    assert tcia._retry(action, retries=3) == "ok"
    assert len(calls) == 3


def test_retry_does_not_repeat_a_client_error():
    calls = []

    def action():
        calls.append(1)
        raise http_error(404)

    with pytest.raises(urllib.error.HTTPError):
        tcia._retry(action, retries=3)
    assert len(calls) == 1


def test_retry_gives_up_after_the_last_attempt():
    calls = []

    def action():
        calls.append(1)
        raise urllib.error.URLError("down")

    with pytest.raises(urllib.error.URLError):
        tcia._retry(action, retries=2)
    assert len(calls) == 3
    with pytest.raises(urllib.error.HTTPError):
        tcia._retry(lambda: (_ for _ in ()).throw(http_error(429)), retries=0)


def test_retry_treats_a_corrupt_zip_as_transient():
    calls = []

    def action():
        calls.append(1)
        if len(calls) == 1:
            raise zipfile.BadZipFile("truncated")
        return 5

    assert tcia._retry(action, retries=1) == 5


def test_list_series_uses_and_fills_the_cache(tmp_path, monkeypatch):
    payload = [{"SeriesInstanceUID": "a"}]
    calls = []

    def fake_fetch(url, timeout):
        calls.append(url)
        return json.dumps(payload).encode()

    monkeypatch.setattr(tcia, "_fetch", fake_fetch)
    cache = tmp_path / "sub" / "series.json"
    assert tcia.list_series("CMMD", cache=cache) == payload
    assert tcia.list_series("CMMD", cache=cache) == payload
    assert len(calls) == 1 and "Collection=CMMD" in calls[0]
    assert tcia.list_series("CMMD") == payload
    assert len(calls) == 2


def test_download_series_unpacks_only_dicom_files_in_name_order(tmp_path, monkeypatch):
    data = make_zip(["c/003.dcm", "a/001.DCM", "readme.txt", "b/002.dcm", "license.md"])
    monkeypatch.setattr(tcia, "_fetch", lambda url, timeout: data)
    paths = tcia.download_series("1.2.3", tmp_path / "out")
    assert [p.name for p in paths] == ["001.DCM", "002.dcm", "003.dcm"]
    assert all(p.read_bytes() for p in paths)


def test_download_series_retries_a_bad_archive(tmp_path, monkeypatch):
    answers = iter([b"not a zip", make_zip(["x.dcm"])])
    monkeypatch.setattr(tcia, "_fetch", lambda url, timeout: next(answers))
    assert [p.name for p in tcia.download_series("u", tmp_path)] == ["x.dcm"]


def test_download_labels_fetches_missing_files_only(tmp_path, monkeypatch):
    fetched = []
    monkeypatch.setattr(tcia, "_fetch", lambda url, timeout: fetched.append(url) or b"data")
    (tmp_path / tcia.LABEL_FILES[0]).write_bytes(b"old")
    paths = tcia.download_labels(tmp_path)
    assert len(paths) == len(tcia.LABEL_FILES)
    assert len(fetched) == len(tcia.LABEL_FILES) - 1
    assert (tmp_path / tcia.LABEL_FILES[0]).read_bytes() == b"old"
    assert (tmp_path / tcia.LABEL_FILES[1]).read_bytes() == b"data"
