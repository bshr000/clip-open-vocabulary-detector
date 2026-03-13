"""Application-level helpers for image and folder inference."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

from tqdm import tqdm

from clip_ovd.datasets.base import ImageFolderDataset
from clip_ovd.models.ovd_pipeline import CLIPOVDPipeline
from clip_ovd.utils.image_ops import load_image
from clip_ovd.utils.io import ensure_dir, save_json
from clip_ovd.utils.visualize import draw_detections, save_visualization


def parse_class_names(raw: str | Iterable[str]) -> List[str]:
    """Parse class names from a comma-separated string or iterable."""
    if isinstance(raw, str):
        class_names = [item.strip() for item in raw.split(",")]
    else:
        class_names = [str(item).strip() for item in raw]
    class_names = [name for name in class_names if name]
    if not class_names:
        raise ValueError("At least one class name must be provided.")
    return class_names


def run_image_inference(
    pipeline: CLIPOVDPipeline,
    image_path: str | Path,
    class_names: Sequence[str],
    output_dir: str | Path,
    prompt_template: str | None = None,
    save_json_result: bool = True,
    save_vis_result: bool = True,
) -> Dict[str, Any]:
    """Run inference on a single image and persist artifacts."""
    image_path = Path(image_path)
    output_dir = ensure_dir(output_dir)

    image = load_image(image_path)
    result = pipeline.predict_from_path(
        image_path=image_path,
        class_names=class_names,
        prompt_template=prompt_template,
    )

    if save_vis_result:
        vis_image = draw_detections(
            image=image,
            detections=result["detections"],
            line_width=pipeline.config["visualization"]["line_width"],
            font_size=pipeline.config["visualization"]["font_size"],
        )
        save_visualization(vis_image, output_dir / f"{image_path.stem}_vis.jpg")

    if save_json_result:
        save_json(result, output_dir / f"{image_path.stem}.json")

    return result


def run_folder_inference(
    pipeline: CLIPOVDPipeline,
    image_dir: str | Path,
    class_names: Sequence[str],
    output_dir: str | Path,
    prompt_template: str | None = None,
    save_json_result: bool = True,
    save_vis_result: bool = True,
) -> List[Dict[str, Any]]:
    """Run inference on all images inside a folder."""
    image_dir = Path(image_dir)
    output_dir = ensure_dir(output_dir)
    vis_dir = ensure_dir(output_dir / "visualizations")
    json_dir = ensure_dir(output_dir / "json")

    dataset = ImageFolderDataset(image_dir=image_dir)
    results: List[Dict[str, Any]] = []

    for sample in tqdm(dataset, desc="Running folder inference"):
        image_path = Path(sample["image_path"])
        result = run_image_inference(
            pipeline=pipeline,
            image_path=image_path,
            class_names=class_names,
            output_dir=output_dir,
            prompt_template=prompt_template,
            save_json_result=False,
            save_vis_result=False,
        )

        if save_vis_result:
            image = load_image(image_path)
            vis_image = draw_detections(
                image=image,
                detections=result["detections"],
                line_width=pipeline.config["visualization"]["line_width"],
                font_size=pipeline.config["visualization"]["font_size"],
            )
            save_visualization(vis_image, vis_dir / f"{image_path.stem}_vis.jpg")

        if save_json_result:
            save_json(result, json_dir / f"{image_path.stem}.json")

        results.append(result)

    if save_json_result:
        save_json(results, output_dir / "summary.json")

    return results
