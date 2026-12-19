"""Backward-compatible root entrypoint for training or launching the Gradio app.

Prefer the ``flood-vit`` CLI (``flood-vit predict``, ``flood-vit train``,
``flood-vit serve``) or importing from ``flood_vit`` directly.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from PIL import Image

_SRC_DIR = Path(__file__).resolve().parent / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from flood_vit.config import (  # noqa: E402
    DEFAULT_BASE_MODEL as MODEL_CHECKPOINT,
)
from flood_vit.config import (  # noqa: E402
    DEFAULT_SAVE_DIR,
    InferenceConfig,
    TrainingConfig,
)
from flood_vit.data import scan_dataset_directory  # noqa: E402
from flood_vit.model import FloodClassifier  # noqa: E402

SAVE_PATH = str(DEFAULT_SAVE_DIR)


def load_data(data_dir: str | Path) -> tuple[list[str], list[int]]:
    """Backward-compatible wrapper around :func:`flood_vit.data.scan_dataset_directory`."""
    paths, labels = scan_dataset_directory(data_dir)
    return [str(p) for p in paths], labels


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


def main(argv: list[str] | None = None) -> int:
    """Train if ``SAVE_PATH`` does not exist, then launch the local Gradio UI.

    Pass explicit CLI arguments (for example ``predict``, ``train``, or ``serve``)
    to forward directly to :func:`flood_vit.cli.main`.
    """
    args = list(sys.argv[1:] if argv is None else argv)
    if args:
        from flood_vit.cli import main as cli_main

        return cli_main(args)

    save_dir = Path(SAVE_PATH)
    if not save_dir.exists():
        from flood_vit.train import train_flood_detector

        train_flood_detector(TrainingConfig(save_dir=save_dir))

    from flood_vit.app import launch_app

    launch_app(
        InferenceConfig(base_model=MODEL_CHECKPOINT, adapter_source=str(save_dir)),
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
