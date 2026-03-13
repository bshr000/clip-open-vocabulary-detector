"""Visualization helpers for detection outputs."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Mapping

from PIL import Image, ImageDraw, ImageFont

from clip_ovd.utils.io import ensure_dir


def _color_from_label(label: str) -> tuple[int, int, int]:
    base = abs(hash(label))
    return (
        80 + base % 150,
        80 + (base // 7) % 150,
        80 + (base // 13) % 150,
    )


def draw_detections(
    image: Image.Image,
    detections: Iterable[Mapping[str, object]],
    line_width: int = 3,
    font_size: int = 16,
) -> Image.Image:
    """Draw boxes and labels on a copy of the image."""
    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", size=font_size)
    except OSError:
        font = ImageFont.load_default()

    for det in detections:
        box = det["bbox"]
        label = str(det["label"])
        score = float(det["score"])
        caption = f"{label}: {score:.2f}"
        color = _color_from_label(label)

        draw.rectangle(box, outline=color, width=line_width)
        left, top, right, bottom = draw.textbbox((box[0], box[1]), caption, font=font)
        text_box = [
            box[0],
            max(0, box[1] - (bottom - top) - 4),
            box[0] + (right - left) + 8,
            max(0, box[1] - 2),
        ]
        draw.rectangle(text_box, fill=color)
        draw.text((text_box[0] + 4, text_box[1] + 2), caption, fill="black", font=font)
    return canvas


def save_visualization(image: Image.Image, output_path: str | Path) -> None:
    """Save a rendered visualization image."""
    path = Path(output_path)
    ensure_dir(path.parent)
    image.save(path)
