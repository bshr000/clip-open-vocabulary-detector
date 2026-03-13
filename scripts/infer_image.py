"""CLI for single-image open-vocabulary detection inference."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from clip_ovd.models.ovd_pipeline import CLIPOVDPipeline
from clip_ovd.runner import parse_class_names, run_image_inference
from clip_ovd.utils.io import load_config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, help="Path to the input image.")
    parser.add_argument(
        "--classes",
        default="",
        help="Comma-separated class names, e.g. 'person,car,dog'.",
    )
    parser.add_argument(
        "--config",
        default=str(PROJECT_ROOT / "clip_ovd" / "configs" / "default.yaml"),
        help="Path to the YAML config file.",
    )
    parser.add_argument(
        "--config-override",
        default=None,
        help="Optional YAML file used to override default config values.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory to save visualization and JSON outputs.",
    )
    parser.add_argument(
        "--prompt-template",
        default=None,
        help="Optional prompt template, e.g. 'a photo of a {}'.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = load_config(config_path=args.config, override_path=args.config_override)
    class_names = (
        parse_class_names(args.classes)
        if args.classes
        else config["demo"]["class_names"]
    )
    output_dir = args.output_dir or config["runtime"]["output_dir"]

    pipeline = CLIPOVDPipeline(config=config)
    result = run_image_inference(
        pipeline=pipeline,
        image_path=args.image,
        class_names=class_names,
        output_dir=output_dir,
        prompt_template=args.prompt_template,
        save_json_result=config["runtime"]["save_json"],
        save_vis_result=config["runtime"]["save_vis"],
    )

    print(f"Image: {result['image_name']}")
    print(f"Classes: {', '.join(class_names)}")
    print(f"Detections: {len(result['detections'])}")
    for det in result["detections"]:
        print(
            f"  - {det['label']} | score={det['score']:.4f} "
            f"| bbox={det['bbox']}"
        )


if __name__ == "__main__":
    main()
