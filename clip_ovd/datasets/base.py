"""Lightweight dataset interfaces for future VOC-style evaluation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, List


class BaseDetectionDataset(ABC):
    """Minimal dataset interface reserved for future evaluation extensions."""

    @abstractmethod
    def __len__(self) -> int:
        raise NotImplementedError

    @abstractmethod
    def __getitem__(self, index: int) -> Dict[str, object]:
        """Return image path and optional annotation metadata."""
        raise NotImplementedError


class ImageFolderDataset(BaseDetectionDataset):
    """Simple image folder reader for batch inference demos."""

    def __init__(self, image_dir: str | Path, patterns: List[str] | None = None) -> None:
        self.image_dir = Path(image_dir)
        self.patterns = patterns or ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp"]
        self.image_paths = []
        for pattern in self.patterns:
            self.image_paths.extend(sorted(self.image_dir.glob(pattern)))

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int) -> Dict[str, object]:
        image_path = self.image_paths[index]
        return {"image_path": image_path, "image_id": image_path.stem}
