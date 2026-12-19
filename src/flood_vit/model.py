"""Model loading, LoRA adapter merging, and structured ViT flood inference."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from flood_vit.config import (
    DEFAULT_ADAPTER_REPO,
    DEFAULT_BASE_MODEL,
    ID2LABEL,
    LABEL2ID,
    InferenceConfig,
    resolve_device,
)
from flood_vit.data import load_image_rgb


@dataclass(frozen=True)
class Prediction:
    """Structured single-image flood classification result."""

    label: str
    label_id: int
    confidence: float
    probabilities: dict[str, float]
    source: str | None = None

    def format_text(self) -> str:
        """Return a concise human-readable summary string."""
        return f"{self.label} ({self.confidence:.2%})"

    def to_dict(self) -> dict[str, Any]:
        """Serialize prediction to a JSON-friendly dictionary."""
        payload: dict[str, Any] = {
            "label": self.label,
            "label_id": self.label_id,
            "confidence": round(self.confidence, 6),
            "probabilities": {k: round(v, 6) for k, v in self.probabilities.items()},
        }
        if self.source is not None:
            payload["source"] = self.source
        return payload


def _softmax(logits: NDArray[np.float64]) -> NDArray[np.float64]:
    """Numerically stable softmax along the last axis."""
    arr = np.asarray(logits, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Logits contain non-finite values (NaN or Inf).")
    shifted = arr - np.max(arr, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return np.asarray(exp / np.sum(exp, axis=-1, keepdims=True), dtype=np.float64)


def _extract_logits_array(outputs: Any) -> NDArray[np.float64]:
    """Extract a 2D NumPy logits array from a HF model output or raw array/tensor."""
    logits = outputs.logits if hasattr(outputs, "logits") else outputs
    if hasattr(logits, "detach"):
        logits = logits.detach()
    if hasattr(logits, "cpu"):
        logits = logits.cpu()
    if hasattr(logits, "numpy"):
        arr: NDArray[np.float64] = np.asarray(logits.numpy(), dtype=np.float64)
    else:
        arr = np.asarray(logits, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[np.newaxis, :]
    return arr


def _move_inputs_to_device(inputs: dict[str, Any], device: str) -> dict[str, Any]:
    """Move tensor values in a processor output mapping onto the target device."""
    moved: dict[str, Any] = {}
    for key, value in inputs.items():
        if hasattr(value, "to"):
            moved[key] = value.to(device)
        else:
            moved[key] = value
    return moved


def load_inference_model(
    config: InferenceConfig | None = None,
    *,
    adapter_source: str | None = None,
    base_model: str | None = None,
    device: str | None = None,
    merge_adapter: bool | None = None,
) -> tuple[Any, Any, str]:
    """Load the base ViT model, attach the LoRA adapter, and return ``(model, processor, device)``."""
    cfg = config or InferenceConfig()
    effective_adapter = adapter_source or cfg.adapter_source or DEFAULT_ADAPTER_REPO
    effective_base = base_model or cfg.base_model or DEFAULT_BASE_MODEL
    effective_device = resolve_device(device if device is not None else cfg.device)
    should_merge = cfg.merge_adapter if merge_adapter is None else merge_adapter

    from peft import PeftModel
    from transformers import ViTForImageClassification, ViTImageProcessor

    try:
        image_processor = ViTImageProcessor.from_pretrained(effective_adapter)
    except OSError:
        image_processor = ViTImageProcessor.from_pretrained(effective_base)

    base = ViTForImageClassification.from_pretrained(
        effective_base,
        num_labels=len(ID2LABEL),
        id2label=dict(ID2LABEL),
        label2id=dict(LABEL2ID),
    )

    model: Any = PeftModel.from_pretrained(base, effective_adapter)
    if should_merge and hasattr(model, "merge_and_unload"):
        model = model.merge_and_unload()

    model.to(effective_device)
    model.eval()
    return model, image_processor, effective_device


class FloodClassifier:
    """High-level inference wrapper around a ViT + LoRA flood classifier."""

    def __init__(
        self,
        model: Any,
        processor: Any,
        *,
        device: str = "cpu",
        threshold: float = 0.5,
        id2label: dict[int, str] | None = None,
    ) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError(f"threshold must be in [0.0, 1.0], got {threshold}.")
        self.model = model
        self.processor = processor
        self.device = device
        self.threshold = threshold
        model_cfg = getattr(model, "config", None)
        raw_map = id2label or getattr(model_cfg, "id2label", None) or ID2LABEL
        self.id2label: dict[int, str] = {int(k): str(v) for k, v in raw_map.items()}
        if hasattr(self.model, "eval"):
            self.model.eval()

    @classmethod
    def from_pretrained(cls, config: InferenceConfig | None = None) -> FloodClassifier:
        """Instantiate a ``FloodClassifier`` from a local adapter directory or HF Hub repo."""
        cfg = config or InferenceConfig()
        model, processor, device = load_inference_model(cfg)
        return cls(model=model, processor=processor, device=device, threshold=cfg.threshold)

    def _inference_context(self) -> Any:
        try:
            import torch

            return torch.inference_mode()
        except ImportError:
            return nullcontext()

    def _probabilities_to_prediction(
        self, prob_row: NDArray[np.float64], source: str | None = None
    ) -> Prediction:
        if prob_row.size < 2:
            raise ValueError(f"Expected at least 2 class logits, got {prob_row.size}.")

        probs_dict = {
            self.id2label.get(idx, str(idx)): float(prob_row[idx]) for idx in range(prob_row.size)
        }

        if prob_row.size == 2:
            flooded_prob = float(prob_row[1])
            predicted_idx = 1 if flooded_prob >= self.threshold else 0
        else:
            predicted_idx = int(np.argmax(prob_row))

        label = self.id2label.get(predicted_idx, str(predicted_idx))
        confidence = float(prob_row[predicted_idx])
        return Prediction(
            label=label,
            label_id=predicted_idx,
            confidence=confidence,
            probabilities=probs_dict,
            source=source,
        )

    def predict(self, image: str | Path | Image.Image) -> Prediction:
        """Classify a single image path or PIL image."""
        source = str(image) if isinstance(image, (str, Path)) else None
        rgb_image = load_image_rgb(image)
        inputs = self.processor(images=rgb_image, return_tensors="pt")
        inputs = _move_inputs_to_device(dict(inputs), self.device)

        with self._inference_context():
            outputs = self.model(**inputs)

        probs = _softmax(_extract_logits_array(outputs))
        return self._probabilities_to_prediction(probs[0], source=source)

    def predict_batch(
        self,
        images: Sequence[str | Path | Image.Image] | Iterable[str | Path | Image.Image],
        *,
        batch_size: int = 32,
    ) -> list[Prediction]:
        """Classify images in chunked forward passes."""
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}.")

        items = list(images)
        if not items:
            return []

        predictions: list[Prediction] = []
        for start in range(0, len(items), batch_size):
            chunk = items[start : start + batch_size]
            sources: list[str | None] = [
                str(item) if isinstance(item, (str, Path)) else None for item in chunk
            ]
            rgb_images = [load_image_rgb(item) for item in chunk]
            inputs = self.processor(images=rgb_images, return_tensors="pt")
            inputs = _move_inputs_to_device(dict(inputs), self.device)

            with self._inference_context():
                outputs = self.model(**inputs)

            probs = _softmax(_extract_logits_array(outputs))
            if probs.shape[0] != len(chunk):
                raise ValueError(
                    f"Model returned {probs.shape[0]} predictions for a batch of {len(chunk)} images."
                )
            predictions.extend(
                self._probabilities_to_prediction(probs[i], source=sources[i])
                for i in range(len(chunk))
            )
        return predictions
