"""Unit tests for configuration dataclasses and device resolution."""

from __future__ import annotations

import pytest

from flood_vit.config import (
    ID2LABEL,
    LABEL2ID,
    InferenceConfig,
    LoraSettings,
    TrainingConfig,
    resolve_device,
)


def test_label_mappings_are_bijective() -> None:
    assert ID2LABEL == {0: "Non-Flooded", 1: "Flooded"}
    assert LABEL2ID == {"Non-Flooded": 0, "Flooded": 1}
    for idx, name in ID2LABEL.items():
        assert LABEL2ID[name] == idx


def test_lora_settings_validation() -> None:
    cfg = LoraSettings()
    assert cfg.r == 16
    assert cfg.lora_alpha == 16
    assert cfg.target_modules == ("query", "value")

    with pytest.raises(ValueError, match="rank"):
        LoraSettings(r=0)
    with pytest.raises(ValueError, match="lora_alpha"):
        LoraSettings(lora_alpha=-1)
    with pytest.raises(ValueError, match="lora_dropout"):
        LoraSettings(lora_dropout=1.0)
    with pytest.raises(ValueError, match="target_modules"):
        LoraSettings(target_modules=())


def test_training_config_validation() -> None:
    cfg = TrainingConfig()
    assert cfg.batch_size == 8
    assert cfg.num_epochs == 3

    with pytest.raises(ValueError, match="batch_size"):
        TrainingConfig(batch_size=0)
    with pytest.raises(ValueError, match="learning_rate"):
        TrainingConfig(learning_rate=-1e-4)
    with pytest.raises(ValueError, match="num_epochs"):
        TrainingConfig(num_epochs=0)


def test_inference_config_validation() -> None:
    cfg = InferenceConfig(threshold=0.75)
    assert cfg.threshold == 0.75
    assert cfg.merge_adapter is True

    with pytest.raises(ValueError, match="threshold"):
        InferenceConfig(threshold=1.5)
    with pytest.raises(ValueError, match="threshold"):
        InferenceConfig(threshold=-0.1)


def test_resolve_device_explicit_and_auto() -> None:
    assert resolve_device("cpu") == "cpu"
    assert resolve_device("CUDA:0") == "cuda:0"
    assert resolve_device("mps") == "mps"
    assert resolve_device("auto") in {"cpu", "cuda", "mps"}

    with pytest.raises(ValueError, match="Unsupported device"):
        resolve_device("tpu")
