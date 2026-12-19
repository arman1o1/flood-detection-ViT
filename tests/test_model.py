"""Unit tests for FloodClassifier, Prediction, and Gradio predictor callback."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest
from PIL import Image

from flood_vit.app import make_gradio_predictor
from flood_vit.data import discover_example_images
from flood_vit.model import FloodClassifier


@dataclass
class _DummyOutputs:
    logits: np.ndarray


class _DummyConfig:
    id2label: ClassVar[dict[int, str]] = {0: "Non-Flooded", 1: "Flooded"}


class _DummyProcessor:
    def __init__(self) -> None:
        self.seen_modes: list[str] = []

    def __call__(
        self, images: Image.Image | list[Image.Image], return_tensors: str = "pt"
    ) -> dict[str, Any]:
        del return_tensors
        imgs = images if isinstance(images, list) else [images]
        for img in imgs:
            self.seen_modes.append(img.mode)
        resized = [np.asarray(img.resize((32, 32)), dtype=np.float32) for img in imgs]
        batch = np.stack(resized, axis=0)
        return {"pixel_values": batch}


class _DummyModel:
    def __init__(self, fixed_logits: np.ndarray) -> None:
        self.fixed_logits = fixed_logits
        self.config = _DummyConfig()
        self.eval_called = False

    def eval(self) -> None:
        self.eval_called = True

    def __call__(self, pixel_values: np.ndarray) -> _DummyOutputs:
        batch_size = pixel_values.shape[0]
        logits = np.broadcast_to(self.fixed_logits, (batch_size, 2)).copy()
        return _DummyOutputs(logits=logits)


def test_classifier_calls_eval_and_normalizes_rgba_input() -> None:
    model = _DummyModel(np.array([-1.0, 2.0]))
    processor = _DummyProcessor()
    clf = FloodClassifier(model=model, processor=processor, device="cpu")

    assert model.eval_called is True

    rgba_img = Image.new("RGBA", (32, 32), (50, 100, 200, 255))
    pred = clf.predict(rgba_img)

    assert processor.seen_modes == ["RGB"]
    assert pred.label == "Flooded"
    assert pred.label_id == 1
    assert pred.confidence == pytest.approx(1.0 / (1.0 + np.exp(-3.0)), rel=1e-5)
    assert sum(pred.probabilities.values()) == pytest.approx(1.0)
    assert pred.format_text().startswith("Flooded (")


def test_classifier_respects_custom_threshold() -> None:
    # softmax([0.0, 0.5]) -> Flooded prob ~= 0.6225
    model = _DummyModel(np.array([0.0, 0.5]))
    processor = _DummyProcessor()

    clf_default = FloodClassifier(model=model, processor=processor, threshold=0.5)
    clf_strict = FloodClassifier(model=model, processor=processor, threshold=0.75)

    img = Image.new("RGB", (16, 16), (0, 0, 0))
    assert clf_default.predict(img).label == "Flooded"
    assert clf_strict.predict(img).label == "Non-Flooded"


def test_classifier_predict_batch_on_real_examples() -> None:
    examples = discover_example_images()
    assert len(examples) == 4

    model = _DummyModel(np.array([1.5, -0.5]))
    processor = _DummyProcessor()
    clf = FloodClassifier(model=model, processor=processor)

    preds = clf.predict_batch(examples, batch_size=2)
    assert len(preds) == 4
    assert all(p.label == "Non-Flooded" for p in preds)
    assert [Path(p.source or "").name for p in preds] == [e.name for e in examples]
    assert clf.predict_batch([]) == []

    with pytest.raises(ValueError, match="batch_size"):
        clf.predict_batch(examples, batch_size=0)


def test_classifier_rejects_non_finite_logits() -> None:
    clf = FloodClassifier(model=_DummyModel(np.array([np.nan, 0.0])), processor=_DummyProcessor())
    with pytest.raises(ValueError, match="non-finite"):
        clf.predict(Image.new("RGB", (8, 8), (0, 0, 0)))


def test_make_gradio_predictor_handles_none_and_image() -> None:
    model = _DummyModel(np.array([-2.0, 2.0]))
    clf = FloodClassifier(model=model, processor=_DummyProcessor())
    predictor = make_gradio_predictor(clf)

    assert predictor(None) == {}
    probs = predictor(Image.new("L", (16, 16), 200))
    assert set(probs) == {"Non-Flooded", "Flooded"}
    assert probs["Flooded"] > 0.95
