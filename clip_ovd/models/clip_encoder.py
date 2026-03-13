"""CLIP encoder wrapper for region and text features."""

from __future__ import annotations

from typing import Iterable, List

import open_clip
import torch
from PIL import Image


class CLIPEncoder:
    """Thin wrapper around open_clip for inference-time encoding."""

    def __init__(
        self,
        model_name: str,
        pretrained: str,
        device: str = "cpu",
        batch_size: int = 16,
    ) -> None:
        self.device = device
        self.batch_size = batch_size
        model, _, preprocess = open_clip.create_model_and_transforms(
            model_name=model_name,
            pretrained=pretrained,
        )
        self.model = model.to(device).eval()
        self.preprocess = preprocess
        self.tokenizer = open_clip.get_tokenizer(model_name)

    @torch.inference_mode()
    def encode_images(self, images: Iterable[Image.Image]) -> torch.Tensor:
        """Encode a list of PIL images into normalized CLIP features."""
        image_list = list(images)
        if not image_list:
            feature_dim = getattr(self.model, "text_projection").shape[-1]
            return torch.empty((0, feature_dim), dtype=torch.float32, device=self.device)

        features: List[torch.Tensor] = []
        for start in range(0, len(image_list), self.batch_size):
            batch_images = image_list[start : start + self.batch_size]
            batch = torch.stack([self.preprocess(image) for image in batch_images]).to(
                self.device
            )
            batch_features = self.model.encode_image(batch)
            batch_features = batch_features / batch_features.norm(dim=-1, keepdim=True)
            features.append(batch_features)
        return torch.cat(features, dim=0)

    @torch.inference_mode()
    def encode_texts(self, texts: List[str]) -> torch.Tensor:
        """Encode a list of prompts into normalized CLIP text features."""
        if not texts:
            feature_dim = getattr(self.model, "text_projection").shape[-1]
            return torch.empty((0, feature_dim), dtype=torch.float32, device=self.device)

        tokens = self.tokenizer(texts).to(self.device)
        text_features = self.model.encode_text(tokens)
        return text_features / text_features.norm(dim=-1, keepdim=True)

    @property
    def logit_scale(self) -> torch.Tensor:
        """Return CLIP's learned logit scale."""
        return self.model.logit_scale.exp()
