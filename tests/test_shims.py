"""Tests verifying backward-compatible root shims have no import-time side effects."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import flood_detection_vit
import hfs_gradio_app
import numpy as np
from PIL import Image


@dataclass
class _Outputs:
    logits: np.ndarray


class _Config:
    id2label: ClassVar[dict[int, str]] = {0: "Non-Flooded", 1: "Flooded"}


class _Processor:
    def __call__(self, images: Image.Image, return_tensors: str = "pt") -> dict[str, Any]:
        del return_tensors
        return {"pixel_values": np.asarray(images, dtype=np.float32)}


class _Model:
    config = _Config()

    def eval(self) -> None:
        return None

    def __call__(self, pixel_values: np.ndarray) -> _Outputs:
        del pixel_values
        return _Outputs(logits=np.array([[-1.0, 2.0]]))


def test_root_shims_import_cleanly_and_handle_none() -> None:
    assert flood_detection_vit.predict_single_image(None, _Model(), _Processor()) == (
        "No image provided."
    )
    assert hfs_gradio_app.predict_single_image(None, _Model(), _Processor()) == (
        "No image provided."
    )


def test_root_shims_predict_and_load_data(tmp_path: Path) -> None:
    img = Image.new("RGB", (8, 8), (0, 100, 200))
    assert flood_detection_vit.predict_single_image(img, _Model(), _Processor()).startswith(
        "Flooded ("
    )
    assert hfs_gradio_app.predict_single_image(img, _Model(), _Processor()).startswith("Flooded (")

    (tmp_path / "sample_1.png").write_bytes(b"x")
    (tmp_path / "sample_0.jpg").write_bytes(b"x")
    paths, labels = flood_detection_vit.load_data(tmp_path)
    assert len(paths) == 2
    assert labels == [0, 1]
