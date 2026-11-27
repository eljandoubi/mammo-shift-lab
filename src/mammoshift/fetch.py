"""Download the chosen series, turn each image into a canvas and keep an index of what was saved."""

from __future__ import annotations

import csv
import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from mammoshift.dicom import read_dicom
from mammoshift.labels import Record
from mammoshift.preprocess import CANVAS, to_canvas
from mammoshift.tcia import download_series


def convert_series(
    record: Record, paths: list[Path], canvas_hw: tuple[int, int]
) -> list[tuple[dict, np.ndarray]]:
    """Canvases of the images of one series. For CMMD only the side of the finding is kept."""
    converted = []
    for k, path in enumerate(paths, start=1):
        pixels, meta = read_dicom(path)
        if record.dataset == "cmmd" and meta["laterality"] and meta["laterality"] != record.side:
            continue
        canvas, info = to_canvas(pixels, canvas_hw)
        row = {
            "id": f"{record.dataset}-{record.series_uid[-10:]}-{k}",
            "dataset": record.dataset,
            "patient": record.patient,
            "series_uid": record.series_uid,
            "label": record.label,
            "side": record.side,
            "finding": record.finding,
            "split": record.split,
            **meta,
            **info,
        }
        converted.append((row, canvas))
    return converted


def fetch_one(record: Record, work: Path, canvas_hw: tuple[int, int]) -> list[dict]:
    tmp = Path(work) / "tmp" / record.series_uid
    try:
        converted = convert_series(record, download_series(record.series_uid, tmp), canvas_hw)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    for row, canvas in converted:
        np.save(Path(work) / "images" / f"{row['id']}.npy", canvas)
    return [row for row, _ in converted]


def run_fetch(
    records: list[Record],
    work: Path,
    canvas_hw: tuple[int, int] = CANVAS,
    workers: int = 8,
    minutes: float | None = None,
    log=print,
) -> dict:
    """Fetch every record not yet in the index. Stops starting new series after the time budget."""
    work = Path(work)
    (work / "images").mkdir(parents=True, exist_ok=True)
    index_path, errors_path = work / "index.jsonl", work / "errors.jsonl"
    done = set()
    if index_path.exists():
        done = {json.loads(line)["series_uid"] for line in index_path.read_text().splitlines()}
    todo = [r for r in records if r.series_uid not in done]
    deadline = None if minutes is None else time.time() + 60 * minutes
    stats = {"saved": 0, "errors": 0, "already_done": len(records) - len(todo), "series": 0}
    started = time.time()

    def task(record: Record):
        if deadline is not None and time.time() > deadline:
            return record, None, None
        try:
            return record, fetch_one(record, work, canvas_hw), None
        except Exception as exc:
            return record, None, repr(exc)

    with (
        ThreadPoolExecutor(workers) as pool,
        index_path.open("a") as index,
        errors_path.open("a") as bad,
    ):
        for future in as_completed([pool.submit(task, r) for r in todo]):
            record, rows, error = future.result()
            if rows is None and error is None:
                continue
            if error is not None:
                bad.write(json.dumps({"series_uid": record.series_uid, "error": error}) + "\n")
                bad.flush()
                stats["errors"] += 1
                continue
            for row in rows:
                index.write(json.dumps(row) + "\n")
            index.flush()
            stats["saved"] += len(rows)
            stats["series"] += 1
            if stats["series"] % 25 == 0:
                rate = stats["series"] / (time.time() - started)
                log(f"{stats['series']} series, {stats['saved']} images, {rate:.2f} series/s")
    return stats


def consolidate(work: Path) -> dict:
    """Write index.csv without the images whose pixels are identical to an earlier one."""
    work = Path(work)
    rows = [json.loads(line) for line in (work / "index.jsonl").read_text().splitlines()]
    first: dict[str, str] = {}
    kept, dropped = [], []
    for row in sorted(rows, key=lambda r: r["id"]):
        if row["hash"] in first:
            dropped.append({"id": row["id"], "same_as": first[row["hash"]]})
            continue
        first[row["hash"]] = row["id"]
        kept.append(row)
    fields = sorted({key for row in kept for key in row})
    with open(work / "index.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(kept)
    (work / "dropped.json").write_text(json.dumps(dropped, indent=1))
    return {"kept": len(kept), "dropped": len(dropped)}


def read_index(work: Path) -> list[dict]:
    """Rows of index.csv with numeric fields converted back."""
    with open(Path(work) / "index.csv", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["label"] = int(row["label"])
    return rows
