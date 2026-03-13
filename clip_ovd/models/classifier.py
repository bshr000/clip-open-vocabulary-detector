"""Text prototype construction and CLIP similarity classification."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

import torch

from clip_ovd.models.clip_encoder import CLIPEncoder


@dataclass
class ClassificationOutput:
    """Container for region-text classification outputs."""

    label_indices: torch.Tensor
    label_names: List[str]
    clip_scores: torch.Tensor
    similarity_matrix: torch.Tensor
    prompts: List[str]


class TextPrototypeClassifier:
    """Classify region features with CLIP text prototypes."""

    def __init__(
        self,
        clip_encoder: CLIPEncoder,
        class_names: Sequence[str],
        prompt_template: str,
    ) -> None:
        if not class_names:
            raise ValueError("class_names must contain at least one category.")

        self.clip_encoder = clip_encoder
        self.class_names = list(class_names)
        self.prompt_template = prompt_template
        self.prompts = [prompt_template.format(name) for name in self.class_names]
        self.text_features = self.clip_encoder.encode_texts(self.prompts)

    @torch.inference_mode()
    def classify(self, region_features: torch.Tensor) -> ClassificationOutput:
        """Assign the most similar text label to each region."""
        if region_features.numel() == 0:
            empty_long = torch.empty((0,), dtype=torch.long, device=region_features.device)
            empty_float = torch.empty((0,), dtype=torch.float32, device=region_features.device)
            empty_matrix = torch.empty(
                (0, len(self.class_names)),
                dtype=torch.float32,
                device=region_features.device,
            )
            return ClassificationOutput(
                label_indices=empty_long,
                label_names=[],
                clip_scores=empty_float,
                similarity_matrix=empty_matrix,
                prompts=self.prompts,
            )

        logits = self.clip_encoder.logit_scale * region_features @ self.text_features.T
        probs = logits.softmax(dim=-1)
        clip_scores, label_indices = probs.max(dim=-1)
        label_names = [self.class_names[idx] for idx in label_indices.tolist()]

        return ClassificationOutput(
            label_indices=label_indices,
            label_names=label_names,
            clip_scores=clip_scores,
            similarity_matrix=probs,
            prompts=self.prompts,
        )
