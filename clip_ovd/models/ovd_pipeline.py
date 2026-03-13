"""End-to-end CLIP-aligned open-vocabulary detection pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Sequence

import torch
from PIL import Image

from clip_ovd.models.classifier import TextPrototypeClassifier
from clip_ovd.models.clip_encoder import CLIPEncoder
from clip_ovd.models.detector import ProposalDetector
from clip_ovd.utils.box_ops import class_aware_nms, combine_scores
from clip_ovd.utils.image_ops import clamp_box, crop_regions


class CLIPOVDPipeline:
    """MVP pipeline for proposal-based open-vocabulary detection."""

    def __init__(self, config: Dict[str, Any]) -> None:
        self.config = config
        self.device = self._resolve_device(config["runtime"]["device"])
        self.detector = ProposalDetector(
            name=config["detector"]["name"],
            device=self.device,
            score_thresh=config["detector"]["proposal_score_thresh"],
            max_proposals=config["detector"]["max_proposals"],
        )
        self.clip_encoder = CLIPEncoder(
            model_name=config["clip"]["model_name"],
            pretrained=config["clip"]["pretrained"],
            device=self.device,
            batch_size=config["clip"]["batch_size"],
        )
        self._classifier_cache: Dict[tuple[str, ...], TextPrototypeClassifier] = {}

    @staticmethod
    def _resolve_device(device: str) -> str:
        if device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return device

    def _get_classifier(
        self,
        class_names: Sequence[str],
        prompt_template: str,
    ) -> TextPrototypeClassifier:
        cache_key = (prompt_template, *class_names)
        if cache_key not in self._classifier_cache:
            self._classifier_cache[cache_key] = TextPrototypeClassifier(
                clip_encoder=self.clip_encoder,
                class_names=class_names,
                prompt_template=prompt_template,
            )
        return self._classifier_cache[cache_key]

    @torch.inference_mode()
    def predict(
        self,
        image: Image.Image,
        class_names: Sequence[str],
        prompt_template: str | None = None,
    ) -> Dict[str, Any]:
        """Run proposal generation, CLIP classification, and post-processing."""
        prompt_template = prompt_template or self.config["clip"]["prompt_template"]
        classifier = self._get_classifier(class_names=class_names, prompt_template=prompt_template)

        proposal_outputs = self.detector.predict(image)
        proposal_boxes = proposal_outputs["boxes"]
        proposal_scores = proposal_outputs["scores"]

        if proposal_boxes.numel() == 0:
            return {
                "detections": [],
                "class_names": list(class_names),
                "prompts": classifier.prompts,
                "device": self.device,
            }

        crops = crop_regions(image, proposal_boxes.detach().cpu().tolist())
        region_features = self.clip_encoder.encode_images(crops)
        classification = classifier.classify(region_features)

        final_scores = combine_scores(
            proposal_scores=proposal_scores,
            clip_scores=classification.clip_scores,
            alpha=self.config["postprocess"]["score_combine_alpha"],
        )
        keep = final_scores >= self.config["postprocess"]["final_score_thresh"]

        proposal_boxes = proposal_boxes[keep]
        proposal_scores = proposal_scores[keep]
        final_scores = final_scores[keep]
        label_indices = classification.label_indices[keep]
        label_names = [classification.label_names[idx] for idx in keep.nonzero(as_tuple=False).flatten().tolist()]
        clip_scores = classification.clip_scores[keep]

        if proposal_boxes.numel() == 0:
            return {
                "detections": [],
                "class_names": list(class_names),
                "prompts": classifier.prompts,
                "device": self.device,
            }

        proposal_boxes, final_scores, label_indices, kept_after_nms = class_aware_nms(
            boxes=proposal_boxes,
            scores=final_scores,
            labels=label_indices,
            iou_thresh=self.config["postprocess"]["nms_iou_thresh"],
        )
        proposal_scores = proposal_scores[kept_after_nms]
        clip_scores = clip_scores[kept_after_nms]
        label_names = [label_names[idx] for idx in kept_after_nms.tolist()]

        width, height = image.size
        detections: List[Dict[str, Any]] = []
        for box, label_idx, label_name, proposal_score, clip_score, score in zip(
            proposal_boxes.detach().cpu().tolist(),
            label_indices.detach().cpu().tolist(),
            label_names,
            proposal_scores.detach().cpu().tolist(),
            clip_scores.detach().cpu().tolist(),
            final_scores.detach().cpu().tolist(),
        ):
            detections.append(
                {
                    "bbox": clamp_box(box, width=width, height=height),
                    "label": label_name,
                    "label_index": int(label_idx),
                    "proposal_score": round(float(proposal_score), 4),
                    "clip_score": round(float(clip_score), 4),
                    "score": round(float(score), 4),
                }
            )

        return {
            "detections": detections,
            "class_names": list(class_names),
            "prompts": classifier.prompts,
            "device": self.device,
        }

    def predict_from_path(
        self,
        image_path: str | Path,
        class_names: Sequence[str],
        prompt_template: str | None = None,
    ) -> Dict[str, Any]:
        """Load an image path and return structured detection results."""
        image = Image.open(image_path).convert("RGB")
        result = self.predict(
            image=image,
            class_names=class_names,
            prompt_template=prompt_template,
        )
        result["image_path"] = str(image_path)
        result["image_name"] = Path(image_path).name
        return result
