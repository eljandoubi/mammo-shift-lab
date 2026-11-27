"""From a raw mammogram to a fixed-size 8-bit canvas: crop, orient, window, scale."""

from __future__ import annotations

import hashlib

import numpy as np
from PIL import Image
from scipy import ndimage

WORK_SIDE = 1024
MARGIN = 0.02
CANVAS = (672, 448)


def otsu(values: np.ndarray) -> float:
    """Otsu threshold of values in [0, 1]."""
    hist, edges = np.histogram(values, bins=256, range=(0.0, 1.0))
    p = hist / max(int(hist.sum()), 1)
    centers = (edges[:-1] + edges[1:]) / 2
    omega = np.cumsum(p)
    mu = np.cumsum(p * centers)
    between = (mu[-1] * omega - mu) ** 2 / np.maximum(omega * (1 - omega), 1e-12)
    return float(edges[int(np.argmax(between)) + 1])


def shrink(image: np.ndarray, long_side: int) -> np.ndarray:
    """Box-filter the image so its long side is at most long_side."""
    height, width = image.shape
    scale = long_side / max(height, width)
    if scale >= 1:
        return image.astype(np.float32)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return np.asarray(
        Image.fromarray(image.astype(np.float32)).resize(size, Image.Resampling.BOX),
        dtype=np.float32,
    )


def trim_bright_edges(window: np.ndarray, limit: float = 0.06) -> np.ndarray:
    """Zero the bright, constant lines along the edges (film borders), at most `limit` of a side."""
    out = window.copy()
    for axis in (0, 1):
        lines = np.moveaxis(out, axis, 0)
        for reverse in (False, True):
            ordered = lines[::-1] if reverse else lines
            flags = [
                line.mean() > 0.95 and line.std() < 0.05
                for line in ordered[: int(limit * lines.shape[0])]
            ]
            start = next((i for i, flag in enumerate(flags[:3]) if flag), None)
            if start is not None:
                end = start
                while end < len(flags) and flags[end]:
                    end += 1
                ordered[:end] = 0.0
    return out


def breast_mask(window: np.ndarray) -> np.ndarray:
    """Largest bright connected region of a window in [0, 1], holes filled."""
    foreground = ndimage.binary_opening(window > 0.5 * otsu(window), iterations=2)
    labels, count = ndimage.label(foreground)
    if count == 0:
        raise ValueError("no foreground found")
    sizes = ndimage.sum(foreground, labels, range(1, count + 1))
    return ndimage.binary_fill_holes(labels == 1 + int(np.argmax(sizes)))


def to_canvas(image: np.ndarray, canvas_hw: tuple[int, int] = CANVAS) -> tuple[np.ndarray, dict]:
    """Crop to the breast, put the chest wall on the left, rescale to uint8 on a portrait canvas.

    Everything outside the largest bright region is set to zero, which also removes
    the film markers and burned-in text that sit apart from the breast.
    """
    height, width = canvas_hw
    small = shrink(image, WORK_SIDE)
    low, high = np.percentile(small, [1.0, 99.5])
    if high <= low:
        raise ValueError("flat image")
    mask = breast_mask(trim_bright_edges(np.clip((small - low) / (high - low), 0.0, 1.0)))
    ys, xs = np.nonzero(mask)
    flipped = bool(xs.mean() > (mask.shape[1] - 1) / 2)
    if flipped:
        small, mask = small[:, ::-1], mask[:, ::-1]
    rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    pad_r, pad_c = int(MARGIN * small.shape[0]), int(MARGIN * small.shape[1])
    r0, r1 = max(rows[0] - pad_r, 0), min(rows[-1] + 1 + pad_r, small.shape[0])
    c0, c1 = max(cols[0] - pad_c, 0), min(cols[-1] + 1 + pad_c, small.shape[1])
    c1 = min(max(c1, c0 + int(np.ceil((r1 - r0) * width / height))), small.shape[1])
    crop, inside = small[r0:r1, c0:c1], mask[r0:r1, c0:c1]
    low, high = np.percentile(crop[inside], [1.0, 99.5])
    scaled = np.clip((crop - low) / max(high - low, 1e-6), 0.0, 1.0) * inside
    scale = min(height / scaled.shape[0], width / scaled.shape[1])
    new_size = (max(1, round(scaled.shape[1] * scale)), max(1, round(scaled.shape[0] * scale)))
    resized = np.asarray(
        Image.fromarray((scaled * 255).astype(np.uint8)).resize(new_size, Image.Resampling.BOX),
        dtype=np.uint8,
    )
    canvas = np.zeros((height, width), dtype=np.uint8)
    canvas[: resized.shape[0], : resized.shape[1]] = resized
    info = {
        "fg_fraction": float(inside.mean()),
        "flipped": flipped,
        "crop_rows": int(crop.shape[0]),
        "crop_cols": int(crop.shape[1]),
        "hash": hashlib.sha1(canvas.tobytes()).hexdigest()[:16],
    }
    return canvas, info
