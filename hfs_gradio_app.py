"""Hugging Face Spaces Gradio entrypoint for Flood Detection ViT (LoRA)."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

from PIL import Image

_SRC_DIR = Path(__file__).resolve().parent / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from flood_vit.app import launch_app  # noqa: E402
from flood_vit.config import (  # noqa: E402
    DEFAULT_ADAPTER_REPO as ADAPTER_REPO_ID,
)
from flood_vit.config import (  # noqa: E402
    DEFAULT_BASE_MODEL as BASE_MODEL_CHECKPOINT,
)
from flood_vit.config import InferenceConfig  # noqa: E402
from flood_vit.model import FloodClassifier, load_inference_model  # noqa: E402


def predict_single_image(
    image: Image.Image | str | Path | None,
    model: Any,
    processor: Any,
    device: Any = "cpu",
) -> str:
    """Backward-compatible single-image prediction returning ``'Label (XX.XX%)'``."""
    if image is None:
        return "No image provided."
    classifier = FloodClassifier(model=model, processor=processor, device=str(device))
    return classifier.predict(image).format_text()


def main() -> None:
    """Load the hosted LoRA adapter and launch the Gradio interface."""
    config = InferenceConfig(
        base_model=os.environ.get("FLOOD_VIT_BASE_MODEL", BASE_MODEL_CHECKPOINT),
        adapter_source=os.environ.get("FLOOD_VIT_ADAPTER", ADAPTER_REPO_ID),
        device=os.environ.get("FLOOD_VIT_DEVICE", "auto"),
    )
    server_name = os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0")
    server_port = int(os.environ.get("GRADIO_SERVER_PORT", "7860"))
    launch_app(config, server_name=server_name, server_port=server_port, share=False)


__all__ = [
    "ADAPTER_REPO_ID",
    "BASE_MODEL_CHECKPOINT",
    "load_inference_model",
    "main",
    "predict_single_image",
]

if __name__ == "__main__":
    main()
