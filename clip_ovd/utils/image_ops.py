"""Image helpers for loading and region cropping."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Sequence

from PIL import Image


def load_image(image_path: str | Path) -> Image.Image:
    """Load an image and convert it to RGB."""
    return Image.open(image_path).convert("RGB")


def clamp_box(box: Sequence[float], width: int, height: int) -> List[int]:
    """Clamp a box to valid image boundaries."""
    x1, y1, x2, y2 = box
    x1 = max(0, min(int(round(x1)), width - 1))
    y1 = max(0, min(int(round(y1)), height - 1))
    x2 = max(x1 + 1, min(int(round(x2)), width))
    y2 = max(y1 + 1, min(int(round(y2)), height))
    return [x1, y1, x2, y2]


def crop_regions(image: Image.Image, boxes: Iterable[Sequence[float]]) -> List[Image.Image]:
    """Crop multiple proposal regions from a PIL image."""
    width, height = image.size
    crops: List[Image.Image] = []
    for box in boxes:
        clamped_box = clamp_box(box, width=width, height=height)
        crops.append(image.crop(tuple(clamped_box)))
    return crops
