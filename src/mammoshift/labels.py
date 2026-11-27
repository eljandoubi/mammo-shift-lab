"""Label tables of the two public datasets, reduced to one row per image series."""

from __future__ import annotations

import csv
import itertools
import random
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import openpyxl

CBIS_FILES = (
    "mass_case_description_train_set.csv",
    "mass_case_description_test_set.csv",
    "calc_case_description_train_set.csv",
    "calc_case_description_test_set.csv",
)
CMMD_FILE = "CMMD_clinicaldata_revision.xlsx"
FINDINGS = {"mass": "mass", "calcification": "calc", "calc": "calc", "both": "both"}


@dataclass(frozen=True)
class Record:
    dataset: str
    patient: str
    series_uid: str
    label: int
    side: str
    finding: str
    split: str = ""


def read_cbis(folder: Path) -> list[Record]:
    """One record per full mammogram. An image is malignant if any finding on it is."""
    merged: dict[str, dict] = {}
    for name in CBIS_FILES:
        split = "train" if "train" in name else "test"
        with open(Path(folder) / name, newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                uid = row["image file path"].split("/")[2]
                item = merged.setdefault(
                    uid,
                    {
                        "patient": row["patient_id"],
                        "side": row["left or right breast"].strip()[:1].upper(),
                        "labels": [],
                        "findings": set(),
                        "split": split,
                    },
                )
                item["labels"].append(int(row["pathology"].strip().upper() == "MALIGNANT"))
                item["findings"].add(FINDINGS[row["abnormality type"].strip().lower()])
    records = []
    for uid, item in sorted(merged.items()):
        finding = "both" if len(item["findings"]) > 1 else next(iter(item["findings"]))
        records.append(
            Record(
                "cbis",
                item["patient"],
                uid,
                max(item["labels"]),
                item["side"],
                finding,
                item["split"],
            )
        )
    return records


def read_cmmd(xlsx: Path, series: list[dict], cohorts: tuple[str, ...] = ("D1",)) -> list[Record]:
    """One record per patient of the chosen cohorts. D2 has malignant cases only: off by default."""
    uid_of: dict[str, str] = {}
    for item in series:
        uid_of.setdefault(item["PatientID"], item["SeriesInstanceUID"])
    sheet = openpyxl.load_workbook(xlsx, read_only=True, data_only=True).active
    rows = list(sheet.iter_rows(values_only=True))
    header = [str(cell).strip() for cell in rows[0]]
    seen: dict[str, set[tuple[str, int, str]]] = {}
    for values in rows[1:]:
        row = dict(zip(header, values, strict=False))
        pid = str(row.get("ID1") or "").strip()
        if not pid or pid.split("-")[0] not in cohorts:
            continue
        label = int(str(row["classification"]).strip().lower() == "malignant")
        finding = FINDINGS[str(row["abnormality"]).strip().lower()]
        seen.setdefault(pid, set()).add((str(row["LeftRight"]).strip().upper()[:1], label, finding))
    records = []
    for pid, variants in sorted(seen.items()):
        if len(variants) != 1 or pid not in uid_of:
            continue
        side, label, finding = next(iter(variants))
        records.append(Record("cmmd", pid, uid_of[pid], label, side, finding))
    return records


def stratified_order(records: list[Record], seed: int) -> list[Record]:
    """A random order in which every prefix keeps the dataset and label mix."""
    rng = random.Random(seed)
    strata: dict[tuple[str, int], list[Record]] = {}
    for record in sorted(records, key=lambda r: r.series_uid):
        strata.setdefault((record.dataset, record.label), []).append(record)
    keyed = []
    for key in sorted(strata):
        items = strata[key]
        rng.shuffle(items)
        keyed.extend(
            ((i + rng.random()) / len(items), r.series_uid, r) for i, r in enumerate(items)
        )
    keyed.sort(key=lambda t: (t[0], t[1]))
    return [r for _, _, r in keyed]


def first_per_dataset(records: list[Record], limits: dict[str, int]) -> list[Record]:
    """The first limits[name] records of each dataset, in the order of the input."""
    seen: dict[str, int] = {}
    chosen = []
    for record in records:
        if seen.get(record.dataset, 0) < limits.get(record.dataset, 0):
            chosen.append(record)
            seen[record.dataset] = seen.get(record.dataset, 0) + 1
    return chosen


def balanced_order(records: list[Record], seed: int) -> list[Record]:
    """Each dataset in its own stratified order, then interleaved one by one."""
    by_dataset: dict[str, list[Record]] = {}
    for record in records:
        by_dataset.setdefault(record.dataset, []).append(record)
    orders = [stratified_order(by_dataset[name], seed) for name in sorted(by_dataset)]
    return [r for group in itertools.zip_longest(*orders) for r in group if r is not None]


def write_manifest(records: list[Record], path: Path) -> None:
    names = [f.name for f in fields(Record)]
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=names)
        writer.writeheader()
        writer.writerows(asdict(r) for r in records)


def read_manifest(path: Path) -> list[Record]:
    with open(path, newline="") as handle:
        return [Record(**{**row, "label": int(row["label"])}) for row in csv.DictReader(handle)]
