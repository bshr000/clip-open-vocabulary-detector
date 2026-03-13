"""Box post-processing helpers."""

from __future__ import annotations

from typing import Tuple

import torch
from torchvision.ops import batched_nms


def combine_scores(
    proposal_scores: torch.Tensor,
    clip_scores: torch.Tensor,
    alpha: float,
) -> torch.Tensor:
    """Blend proposal confidence with CLIP classification confidence."""
    return alpha * proposal_scores + (1.0 - alpha) * clip_scores


def class_aware_nms(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    labels: torch.Tensor,
    iou_thresh: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run per-class NMS using torchvision's batched implementation."""
    keep = batched_nms(boxes, scores, labels, iou_thresh)
    return boxes[keep], scores[keep], labels[keep], keep
