"""Unified Gradio interface for local inference and Hugging Face Spaces."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image

from flood_vit.config import InferenceConfig
from flood_vit.data import discover_example_images
from flood_vit.model import FloodClassifier


def make_gradio_predictor(classifier: FloodClassifier) -> Any:
    """Return a Gradio-compatible prediction callback returning class probabilities."""

    def _predict(image: Image.Image | None) -> dict[str, float]:
        if image is None:
            return {}
        return classifier.predict(image).probabilities

    return _predict


def build_gradio_app(
    classifier: FloodClassifier,
    *,
    examples_dir: str | Path | None = None,
    title: str = "Flood Detection ViT (LoRA)",
    description: str = (
        "Upload an aerial or street-level image to classify whether the scene is "
        "Flooded or Non-Flooded using a LoRA fine-tuned Vision Transformer."
    ),
) -> Any:
    """Build a Gradio ``Interface`` backed by ``classifier``."""
    import gradio as gr

    example_paths = discover_example_images(examples_dir)
    examples = [[str(path)] for path in example_paths] if example_paths else None

    return gr.Interface(
        fn=make_gradio_predictor(classifier),
        inputs=gr.Image(type="pil", label="Upload Scene Image"),
        outputs=gr.Label(num_top_classes=2, label="Flood Classification"),
        title=title,
        description=description,
        examples=examples,
        flagging_mode="never",
    )


def launch_app(
    config: InferenceConfig | None = None,
    *,
    examples_dir: str | Path | None = None,
    server_name: str = "127.0.0.1",
    server_port: int = 7860,
    share: bool = False,
) -> None:
    """Load the model and launch the Gradio web application."""
    classifier = FloodClassifier.from_pretrained(config)
    app = build_gradio_app(classifier, examples_dir=examples_dir)
    app.launch(server_name=server_name, server_port=server_port, share=share)
