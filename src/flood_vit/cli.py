"""Command-line interface (`flood-vit`) for prediction, training, and Gradio serving."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from flood_vit import __version__
from flood_vit.config import (
    DEFAULT_ADAPTER_REPO,
    DEFAULT_BASE_MODEL,
    DEFAULT_KAGGLE_DATASET,
    DEFAULT_SAVE_DIR,
    InferenceConfig,
    LoraSettings,
    TrainingConfig,
)
from flood_vit.data import IMAGE_EXTENSIONS
from flood_vit.model import FloodClassifier, Prediction


def _collect_input_images(inputs: Sequence[str]) -> list[Path]:
    """Expand file and directory paths into a deterministic list of image files."""
    resolved: list[Path] = []
    for raw in inputs:
        path = Path(raw)
        if not path.exists():
            raise FileNotFoundError(f"Input path does not exist: {path}")
        if path.is_dir():
            dir_images = sorted(
                (
                    p
                    for p in path.rglob("*")
                    if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
                ),
                key=lambda p: p.relative_to(path).as_posix(),
            )
            resolved.extend(dir_images)
        else:
            resolved.append(path)
    if not resolved:
        raise ValueError("No supported image files found in the provided input paths.")
    return resolved


def build_parser() -> argparse.ArgumentParser:
    """Create the top-level argument parser for ``flood-vit``."""
    parser = argparse.ArgumentParser(
        prog="flood-vit",
        description="Flood Detection Vision Transformer (ViT + LoRA) CLI.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # predict
    predict_parser = subparsers.add_parser(
        "predict", help="Classify one or more images (or directories of images)."
    )
    predict_parser.add_argument(
        "inputs", nargs="+", help="Image file paths or directories to classify."
    )
    predict_parser.add_argument(
        "--adapter",
        default=DEFAULT_ADAPTER_REPO,
        help=f"Local LoRA adapter path or HF Hub repo ID (default: {DEFAULT_ADAPTER_REPO}).",
    )
    predict_parser.add_argument(
        "--base-model",
        default=DEFAULT_BASE_MODEL,
        help=f"Base ViT checkpoint (default: {DEFAULT_BASE_MODEL}).",
    )
    predict_parser.add_argument(
        "--device",
        default="auto",
        help="Compute device: auto, cpu, cuda, cuda:<idx>, or mps (default: auto).",
    )
    predict_parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Flooded class probability threshold in [0, 1] (default: 0.5).",
    )
    predict_parser.add_argument(
        "--no-merge",
        action="store_true",
        help="Keep LoRA adapters unmerged during inference.",
    )
    predict_parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit machine-readable JSON output.",
    )

    # train
    train_parser = subparsers.add_parser(
        "train", help="Fine-tune a ViT model with LoRA on flood imagery."
    )
    train_parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Local dataset root containing train/ and test/ folders (downloads from Kaggle if omitted).",
    )
    train_parser.add_argument(
        "--kaggle-dataset",
        default=DEFAULT_KAGGLE_DATASET,
        help=f"Kaggle dataset slug when --data-dir is omitted (default: {DEFAULT_KAGGLE_DATASET}).",
    )
    train_parser.add_argument(
        "--base-model",
        default=DEFAULT_BASE_MODEL,
        help=f"Base ViT checkpoint (default: {DEFAULT_BASE_MODEL}).",
    )
    train_parser.add_argument(
        "--save-dir",
        type=Path,
        default=DEFAULT_SAVE_DIR,
        help=f"Output directory for saved LoRA adapters (default: {DEFAULT_SAVE_DIR}).",
    )
    train_parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results"),
        help="Directory for Hugging Face Trainer checkpoints (default: results).",
    )
    train_parser.add_argument("--batch-size", type=int, default=8)
    train_parser.add_argument("--epochs", type=int, default=3)
    train_parser.add_argument("--lr", type=float, default=5e-3)
    train_parser.add_argument("--seed", type=int, default=42)
    train_parser.add_argument("--lora-r", type=int, default=16)
    train_parser.add_argument("--lora-alpha", type=int, default=16)
    train_parser.add_argument("--device", default="auto")

    # serve
    serve_parser = subparsers.add_parser(
        "serve", help="Launch the interactive Gradio inference web app."
    )
    serve_parser.add_argument(
        "--adapter",
        default=DEFAULT_ADAPTER_REPO,
        help=f"Local LoRA adapter path or HF Hub repo ID (default: {DEFAULT_ADAPTER_REPO}).",
    )
    serve_parser.add_argument(
        "--base-model",
        default=DEFAULT_BASE_MODEL,
        help=f"Base ViT checkpoint (default: {DEFAULT_BASE_MODEL}).",
    )
    serve_parser.add_argument("--device", default="auto")
    serve_parser.add_argument("--threshold", type=float, default=0.5)
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=7860)
    serve_parser.add_argument(
        "--share",
        action="store_true",
        help="Create a public Gradio share tunnel (disabled by default).",
    )
    serve_parser.add_argument(
        "--examples-dir",
        type=Path,
        default=None,
        help="Directory of example images to display in the Gradio UI.",
    )

    return parser


def _format_predictions(predictions: Sequence[Prediction], *, as_json: bool) -> str:
    if as_json:
        return json.dumps([p.to_dict() for p in predictions], indent=2, allow_nan=False)
    lines = [f"{p.source or '<image>'}: {p.format_text()}" for p in predictions]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning a POSIX exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "predict":
        image_paths = _collect_input_images(args.inputs)
        config = InferenceConfig(
            base_model=args.base_model,
            adapter_source=args.adapter,
            device=args.device,
            merge_adapter=not args.no_merge,
            threshold=args.threshold,
        )
        classifier = FloodClassifier.from_pretrained(config)
        predictions = classifier.predict_batch(image_paths)
        print(_format_predictions(predictions, as_json=args.as_json))
        return 0

    if args.command == "train":
        from flood_vit.train import train_flood_detector

        train_config = TrainingConfig(
            base_model=args.base_model,
            data_dir=args.data_dir,
            kaggle_dataset=args.kaggle_dataset,
            output_dir=args.output_dir,
            save_dir=args.save_dir,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            num_epochs=args.epochs,
            seed=args.seed,
            device=args.device,
            lora=LoraSettings(r=args.lora_r, lora_alpha=args.lora_alpha),
        )
        metrics = train_flood_detector(train_config)
        print(json.dumps(metrics, indent=2, allow_nan=False))
        return 0

    if args.command == "serve":
        from flood_vit.app import launch_app

        serve_config = InferenceConfig(
            base_model=args.base_model,
            adapter_source=args.adapter,
            device=args.device,
            threshold=args.threshold,
        )
        launch_app(
            serve_config,
            examples_dir=args.examples_dir,
            server_name=args.host,
            server_port=args.port,
            share=args.share,
        )
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
