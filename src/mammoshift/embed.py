"""Frozen-encoder features. The encoders need the `embed` extra (torch, transformers, open_clip)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
CLIP = ((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))
BIOMEDCLIP = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
PROMPTS = (
    "a mammogram showing a benign finding",
    "a mammogram showing a malignant tumour",
)


def rgb_batch(canvases: np.ndarray, mean, std) -> np.ndarray:
    """uint8 (n, h, w) -> float32 (n, 3, h, w): grey copied to three channels, then normalised."""
    x = np.repeat(canvases.astype(np.float32)[:, None] / 255.0, 3, axis=1)
    mean = np.asarray(mean, dtype=np.float32).reshape(1, 3, 1, 1)
    std = np.asarray(std, dtype=np.float32).reshape(1, 3, 1, 1)
    return (x - mean) / std


def square_resize(canvases: np.ndarray, side: int) -> np.ndarray:
    """Pad every canvas with zeros to a square (image kept top-left), then resize to side x side."""
    out = np.zeros((len(canvases), side, side), dtype=np.uint8)
    for i, canvas in enumerate(canvases):
        edge = max(canvas.shape)
        padded = np.zeros((edge, edge), dtype=np.uint8)
        padded[: canvas.shape[0], : canvas.shape[1]] = canvas
        out[i] = np.asarray(
            Image.fromarray(padded).resize((side, side), Image.Resampling.BICUBIC), dtype=np.uint8
        )
    return out


def embed_missing(
    work: Path,
    ids: list[str],
    encoder,
    features: dict[str, np.ndarray],
    batch_size: int = 16,
    log=print,
) -> dict[str, np.ndarray]:
    """Add the features of the canvases in work/images that are not in `features` yet."""
    todo = [i for i in ids if i not in features]
    for number, start in enumerate(range(0, len(todo), batch_size)):
        batch = todo[start : start + batch_size]
        canvases = np.stack([np.load(Path(work) / "images" / f"{i}.npy") for i in batch])
        for image_id, vector in zip(batch, encoder(canvases), strict=True):
            features[image_id] = np.asarray(vector, dtype=np.float32)
        if number % 25 == 0:
            log(f"{start + len(batch)}/{len(todo)}")
    return features


def load_features(path: Path) -> dict[str, np.ndarray]:
    if not Path(path).exists():
        return {}
    with np.load(path) as data:
        return dict(zip(data["ids"].tolist(), data["x"], strict=True))


def save_features(path: Path, features: dict[str, np.ndarray]) -> None:
    ids = sorted(features)
    x = np.stack([features[i] for i in ids]).astype(np.float16)
    np.savez_compressed(path, ids=np.array(ids), x=x)


def aligned(features: dict[str, np.ndarray], ids: list[str]) -> np.ndarray:
    """Feature matrix in the order of ids; refuses to go on when an image has none."""
    missing = [i for i in ids if i not in features]
    if missing:
        raise KeyError(f"{len(missing)} images have no features, for example {missing[0]}")
    return np.stack([features[i] for i in ids]).astype(np.float32)


def _device(torch, device: str | None) -> str:
    return device or ("cuda" if torch.cuda.is_available() else "cpu")


class Dinov2:
    """DINOv2 base at the canvas resolution. Feature = [CLS token, mean of the patch tokens]."""

    name = "dinov2"
    repo = "facebook/dinov2-base"

    def __init__(self, device: str | None = None) -> None:
        import torch
        from transformers import AutoModel

        self.torch = torch
        self.device = _device(torch, device)
        self.model = AutoModel.from_pretrained(self.repo).to(self.device).eval()
        if self.device == "cuda":
            self.model.half()

    def __call__(self, canvases: np.ndarray) -> np.ndarray:
        x = self.torch.from_numpy(rgb_batch(canvases, *IMAGENET)).to(self.device)
        if self.device == "cuda":
            x = x.half()
        with self.torch.inference_mode():
            tokens = self.model(pixel_values=x).last_hidden_state
        both = self.torch.cat([tokens[:, 0], tokens[:, 1:].mean(dim=1)], dim=1)
        return both.float().cpu().numpy()


class BiomedClip:
    """BiomedCLIP ViT-B/16 on the canvas padded to a square and resized to 224."""

    name = "biomedclip"
    repo = BIOMEDCLIP

    def __init__(self, device: str | None = None) -> None:
        import open_clip
        import torch

        self.torch = torch
        self.device = _device(torch, device)
        model, _ = open_clip.create_model_from_pretrained(self.repo)
        self.model = model.to(self.device).eval()
        self.tokenizer = open_clip.get_tokenizer(self.repo)

    def _autocast(self):
        return self.torch.autocast(
            self.device, dtype=self.torch.float16, enabled=self.device == "cuda"
        )

    def __call__(self, canvases: np.ndarray) -> np.ndarray:
        x = self.torch.from_numpy(rgb_batch(square_resize(canvases, 224), *CLIP)).to(self.device)
        with self.torch.inference_mode(), self._autocast():
            return self.model.encode_image(x).float().cpu().numpy()

    def text(self, prompts: tuple[str, ...] = PROMPTS) -> np.ndarray:
        tokens = self.tokenizer(list(prompts), context_length=256).to(self.device)
        with self.torch.inference_mode(), self._autocast():
            return self.model.encode_text(tokens).float().cpu().numpy()


ENCODERS = {"dinov2": Dinov2, "biomedclip": BiomedClip}
