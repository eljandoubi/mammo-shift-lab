"""Shared fixtures: fake DICOM files, fake mammograms and synthetic feature tables."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import openpyxl
import pytest
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid


def write_dicom(
    path: Path,
    pixels: np.ndarray,
    *,
    laterality: str = "R",
    photometric: str = "MONOCHROME2",
    slope: float | None = None,
    intercept: float | None = None,
    spacing: float | None = None,
    bits: int = 16,
) -> Path:
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.1.2"
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
    ds.Rows, ds.Columns = pixels.shape
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = photometric
    ds.BitsAllocated = 16
    ds.BitsStored = bits
    ds.HighBit = bits - 1
    ds.PixelRepresentation = 0
    ds.PixelData = pixels.astype("<u2").tobytes()
    if laterality:
        ds.ImageLaterality = laterality
    if slope is not None:
        ds.RescaleSlope = slope
    if intercept is not None:
        ds.RescaleIntercept = intercept
    if spacing is not None:
        ds.PixelSpacing = [spacing, spacing]
    ds.save_as(path, implicit_vr=False, little_endian=True)
    return path


def fake_breast(
    height: int = 800,
    width: int = 500,
    *,
    side: str = "left",
    marker: bool = True,
    strip: bool = False,
    seed: int = 0,
) -> np.ndarray:
    """A half-ellipse of tissue on the chest-wall edge, optional film strip and a corner marker."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width]
    inside = (xx / (0.7 * width)) ** 2 + ((yy - height / 2) / (0.4 * height)) ** 2 < 1
    image = np.full((height, width), 200.0)
    image[inside] = 2000.0 + 800.0 * rng.random(int(inside.sum())) + 1.5 * (width - xx[inside])
    if marker:
        image[20:60, width - 80 : width - 40] = 4000.0
    if strip:
        image[:, :10] = 4095.0
    if side == "right":
        image = image[:, ::-1]
    return image.astype(np.uint16)


CBIS_HEADER = [
    "patient_id",
    "left or right breast",
    "image view",
    "abnormality type",
    "pathology",
    "image file path",
]


def write_cbis(folder: Path, rows: dict[str, list[list[str]]]) -> None:
    """rows maps a file name to its data rows (without header)."""
    folder.mkdir(parents=True, exist_ok=True)
    for name in (
        "mass_case_description_train_set.csv",
        "mass_case_description_test_set.csv",
        "calc_case_description_train_set.csv",
        "calc_case_description_test_set.csv",
    ):
        with open(folder / name, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(CBIS_HEADER)
            writer.writerows(rows.get(name, []))


def cbis_row(patient: str, side: str, kind: str, pathology: str, series: str) -> list[str]:
    path = f"Mass_{patient}_{side}_CC/1.2.3.{series}/1.2.3.{series}9/000000.dcm"
    return [patient, side, "CC", kind, pathology, path]


def write_cmmd(path: Path, rows: list[tuple]) -> None:
    """rows: (ID1, LeftRight, classification, abnormality)."""
    book = openpyxl.Workbook()
    sheet = book.active
    sheet.append(["ID1", "LeftRight", "Age", "number", "abnormality", "classification", "subtype"])
    for pid, side, label, finding in rows:
        sheet.append([pid, side, 50, 1, finding, label, "x"])
    book.save(path)


def synthetic_table(
    seed: int = 0,
    patients: int = 120,
    dim: int = 24,
    rotate: bool = False,
    nuisance: bool = False,
    offset: float = 0.0,
    patient_effect: float = 0.0,
) -> tuple[list[dict], np.ndarray]:
    """Two sites, two images per patient, label constant per patient.

    The class signal lives on coordinates 1 and 2. With rotate the target signal is partly moved
    to coordinates 3 and 4. With nuisance coordinate 0 carries the signal in the source only and
    is pure large-variance noise in the target. With patient_effect both images of a patient share
    a random vector of that size, so folds that split patients can memorise it.
    """
    rng = np.random.default_rng(seed)
    rows, blocks = [], []
    for site in ("cbis", "cmmd"):
        direction = np.zeros(dim)
        direction[[1, 2]] = 1.0
        if site == "cmmd" and rotate:
            other = np.zeros(dim)
            other[[3, 4]] = 1.0
            direction = 0.3 * direction / np.linalg.norm(direction) + 0.954 * other / np.sqrt(2)
        direction /= np.linalg.norm(direction)
        for k in range(patients):
            label = k % 2
            shared = patient_effect * rng.normal(size=dim) if patient_effect else 0.0
            for image in range(2):
                x = rng.normal(size=dim) + (2 * label - 1) * 1.4 * direction + shared
                if nuisance:
                    x[0] = (
                        1.5 * (2 * label - 1) + rng.normal()
                        if site == "cbis"
                        else 25 * rng.normal()
                    )
                if site == "cmmd":
                    x = x + offset
                blocks.append(x)
                rows.append(
                    {
                        "dataset": site,
                        "patient": f"p{k}",
                        "label": label,
                        "id": f"{site}-{k}-{image}",
                    }
                )
    return rows, np.asarray(blocks, dtype=np.float32)


@pytest.fixture
def table():
    return synthetic_table()
