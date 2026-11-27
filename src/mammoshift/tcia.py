"""The public TCIA download API, enough to list series and fetch one at a time."""

from __future__ import annotations

import io
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

BASE = "https://services.cancerimagingarchive.net/nbia-api/services/v1/"
UPLOADS = "https://www.cancerimagingarchive.net/wp-content/uploads/"
LABEL_FILES = (
    "mass_case_description_train_set.csv",
    "mass_case_description_test_set.csv",
    "calc_case_description_train_set.csv",
    "calc_case_description_test_set.csv",
    "CMMD_clinicaldata_revision.xlsx",
)


def _fetch(url: str, timeout: float) -> bytes:
    """Plain GET. Environment proxies are ignored unless MAMMOSHIFT_PROXY is set."""
    handlers = [] if os.environ.get("MAMMOSHIFT_PROXY") else [urllib.request.ProxyHandler({})]
    with urllib.request.build_opener(*handlers).open(url, timeout=timeout) as response:
        return response.read()


def _retry(action, retries: int, pause: float = 2.0):
    for attempt in range(retries + 1):
        try:
            return action()
        except urllib.error.HTTPError as exc:
            if exc.code < 500 and exc.code != 429:
                raise
            if attempt == retries:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError, zipfile.BadZipFile):
            if attempt == retries:
                raise
        time.sleep(min(pause * 2**attempt, 60.0))


def list_series(collection: str, cache: Path | None = None) -> list[dict]:
    if cache is not None and Path(cache).exists():
        return json.loads(Path(cache).read_text())
    url = BASE + "getSeries?" + urllib.parse.urlencode({"Collection": collection, "format": "json"})
    series = json.loads(_retry(lambda: _fetch(url, 300), retries=3))
    if cache is not None:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        Path(cache).write_text(json.dumps(series))
    return series


def download_series(uid: str, dest: Path, retries: int = 4, timeout: float = 300) -> list[Path]:
    """Fetch the zip of one series and unpack its DICOM files into dest."""
    url = BASE + "getImage?" + urllib.parse.urlencode({"SeriesInstanceUID": uid})

    def action() -> list[Path]:
        archive = zipfile.ZipFile(io.BytesIO(_fetch(url, timeout)))
        names = sorted(n for n in archive.namelist() if n.lower().endswith(".dcm"))
        Path(dest).mkdir(parents=True, exist_ok=True)
        paths = []
        for name in names:
            target = Path(dest) / Path(name).name
            target.write_bytes(archive.read(name))
            paths.append(target)
        return paths

    return _retry(action, retries)


def download_labels(dest: Path) -> list[Path]:
    Path(dest).mkdir(parents=True, exist_ok=True)
    paths = []
    for name in LABEL_FILES:
        target = Path(dest) / name
        if not target.exists():
            target.write_bytes(_retry(lambda name=name: _fetch(UPLOADS + name, 120), retries=3))
        paths.append(target)
    return paths
