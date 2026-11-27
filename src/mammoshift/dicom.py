"""Read one mammogram from DICOM into a float image and the header fields that matter here."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pydicom


def read_dicom(path: Path) -> tuple[np.ndarray, dict]:
    dataset = pydicom.dcmread(path)
    pixels = dataset.pixel_array.astype(np.float32)
    if pixels.ndim == 3:
        pixels = pixels.mean(axis=-1)
    slope = float(getattr(dataset, "RescaleSlope", 1) or 1)
    intercept = float(getattr(dataset, "RescaleIntercept", 0) or 0)
    pixels = pixels * slope + intercept
    photometric = str(getattr(dataset, "PhotometricInterpretation", "MONOCHROME2"))
    if photometric == "MONOCHROME1":
        pixels = float(pixels.max()) - pixels
    spacing = getattr(dataset, "PixelSpacing", None) or getattr(dataset, "ImagerPixelSpacing", None)
    meta = {
        "rows": int(dataset.Rows),
        "cols": int(dataset.Columns),
        "bits": int(getattr(dataset, "BitsStored", 0) or 0),
        "photometric": photometric,
        "laterality": str(
            getattr(dataset, "ImageLaterality", "") or getattr(dataset, "Laterality", "") or ""
        ).upper()[:1],
        "view": str(getattr(dataset, "ViewPosition", "") or ""),
        "spacing_mm": float(spacing[0]) if spacing else None,
        "intent": str(getattr(dataset, "PresentationIntentType", "") or ""),
        "manufacturer": str(getattr(dataset, "Manufacturer", "") or ""),
        "model": str(getattr(dataset, "ManufacturerModelName", "") or ""),
    }
    return pixels, meta
