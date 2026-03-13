"""Unified CLI entrypoint for the CLIP-aligned OVD prototype."""

from __future__ import annotations

import argparse
from pathlib import Path

from clip_ovd.models.ovd_pipeline import CLIPOVDPipeline
from clip_ovd.runner import (
    parse_class_names,
    run_folder_inference,
    run_image_inference,
)
from clip_ovd.utils.io import load_config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    project_root = Path(__file__).resolve().parent
    parser.add_argument(
        "--mode",
        choices=["image", "folder"],
        required=True,
        help="Whether to run single-image or folder inference.",
    )
    parser.add_argument("--image", default=None, help="Path to a single input image.")
    parser.add_argument("--image-dir", default=None, help="Path to an image folder.")
    parser.add_argument(
        "--classes",
        default="",
        help="Comma-separated class names, e.g. 'person,car,dog'.",
    )
    parser.add_argument(
        "--config",
        default=str(project_root / "clip_ovd" / "configs" / "default.yaml"),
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

    if args.mode == "image":
        if not args.image:
            raise ValueError("--image is required when --mode image is used.")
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
        print(f"Detections: {len(result['detections'])}")
        return

    if not args.image_dir:
        raise ValueError("--image-dir is required when --mode folder is used.")

    results = run_folder_inference(
        pipeline=pipeline,
        image_dir=args.image_dir,
        class_names=class_names,
        output_dir=output_dir,
        prompt_template=args.prompt_template,
        save_json_result=config["runtime"]["save_json"],
        save_vis_result=config["runtime"]["save_vis"],
    )
    print(f"Processed images: {len(results)}")


if __name__ == "__main__":
    main()
