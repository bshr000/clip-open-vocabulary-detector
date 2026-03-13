"""Pretrained detector wrapper used only for proposal generation."""

from __future__ import annotations

from typing import Dict

import torch
from PIL import Image
from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_V2_Weights,
    fasterrcnn_resnet50_fpn_v2,
)


class ProposalDetector:
    """Generate candidate boxes from a pretrained detector."""

    def __init__(
        self,
        name: str = "fasterrcnn_resnet50_fpn_v2",
        device: str = "cpu",
        score_thresh: float = 0.35,
        max_proposals: int = 30,
    ) -> None:
        if name != "fasterrcnn_resnet50_fpn_v2":
            raise ValueError(
                "This MVP currently supports only 'fasterrcnn_resnet50_fpn_v2' "
                "as the proposal detector."
            )

        self.device = device
        self.score_thresh = score_thresh
        self.max_proposals = max_proposals
        weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
        self.transforms = weights.transforms()
        self.model = fasterrcnn_resnet50_fpn_v2(weights=weights).to(device).eval()

    @torch.inference_mode()
    def predict(self, image: Image.Image) -> Dict[str, torch.Tensor]:
        """Return filtered proposal boxes and proposal scores."""
        image_tensor = self.transforms(image).to(self.device)
        output = self.model([image_tensor])[0]

        scores = output["scores"]
        keep = scores >= self.score_thresh

        boxes = output["boxes"][keep][: self.max_proposals]
        scores = scores[keep][: self.max_proposals]

        if boxes.numel() == 0:
            return {
                "boxes": torch.empty((0, 4), dtype=torch.float32, device=self.device),
                "scores": torch.empty((0,), dtype=torch.float32, device=self.device),
            }

        return {"boxes": boxes, "scores": scores}
