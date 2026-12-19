"""Configuration dataclasses and device resolution for Flood Detection ViT."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_BASE_MODEL = "google/vit-base-patch16-224-in21k"
DEFAULT_ADAPTER_REPO = "arman1o1/flood-detection-vit-lora"
DEFAULT_SAVE_DIR = Path("flood_detection_vit_lora")
DEFAULT_KAGGLE_DATASET = "rahultp97/louisiana-flood-2016"

ID2LABEL: dict[int, str] = {0: "Non-Flooded", 1: "Flooded"}
LABEL2ID: dict[str, int] = {"Non-Flooded": 0, "Flooded": 1}


@dataclass(frozen=True)
class LoraSettings:
    """LoRA adapter hyperparameters for ViT fine-tuning."""

    r: int = 16
    lora_alpha: int = 16
    target_modules: tuple[str, ...] = ("query", "value")
    lora_dropout: float = 0.1
    bias: str = "none"
    modules_to_save: tuple[str, ...] = ("classifier",)

    def __post_init__(self) -> None:
        if self.r <= 0:
            raise ValueError(f"LoRA rank 'r' must be positive, got {self.r}.")
        if self.lora_alpha <= 0:
            raise ValueError(f"LoRA 'lora_alpha' must be positive, got {self.lora_alpha}.")
        if not 0.0 <= self.lora_dropout < 1.0:
            raise ValueError(f"LoRA 'lora_dropout' must be in [0.0, 1.0), got {self.lora_dropout}.")
        if not self.target_modules:
            raise ValueError("LoRA 'target_modules' must not be empty.")


@dataclass(frozen=True)
class TrainingConfig:
    """Hyperparameters and paths for fine-tuning ViT with LoRA."""

    base_model: str = DEFAULT_BASE_MODEL
    data_dir: Path | None = None
    kaggle_dataset: str = DEFAULT_KAGGLE_DATASET
    output_dir: Path = Path("results")
    save_dir: Path = DEFAULT_SAVE_DIR
    batch_size: int = 8
    learning_rate: float = 5e-3
    num_epochs: int = 3
    seed: int = 42
    logging_steps: int = 10
    save_total_limit: int = 2
    device: str = "auto"
    lora: LoraSettings = field(default_factory=LoraSettings)

    def __post_init__(self) -> None:
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {self.batch_size}.")
        if self.learning_rate <= 0:
            raise ValueError(f"learning_rate must be positive, got {self.learning_rate}.")
        if self.num_epochs <= 0:
            raise ValueError(f"num_epochs must be positive, got {self.num_epochs}.")
        if self.logging_steps <= 0:
            raise ValueError(f"logging_steps must be positive, got {self.logging_steps}.")
        if self.save_total_limit <= 0:
            raise ValueError(f"save_total_limit must be positive, got {self.save_total_limit}.")


@dataclass(frozen=True)
class InferenceConfig:
    """Configuration for loading a ViT + LoRA flood classifier."""

    base_model: str = DEFAULT_BASE_MODEL
    adapter_source: str = DEFAULT_ADAPTER_REPO
    device: str = "auto"
    merge_adapter: bool = True
    threshold: float = 0.5

    def __post_init__(self) -> None:
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError(f"threshold must be in [0.0, 1.0], got {self.threshold}.")


def resolve_device(requested: str = "auto") -> str:
    """Resolve the compute device ('cuda', 'mps', or 'cpu').

    Falls back cleanly to 'cpu' if PyTorch is not installed or no accelerator
    is available.
    """
    normalized = requested.strip().lower()
    if normalized != "auto":
        if normalized not in {"cpu", "cuda", "mps"} and not normalized.startswith("cuda:"):
            raise ValueError(
                f"Unsupported device '{requested}'. Expected 'auto', 'cpu', 'cuda', 'cuda:<idx>', or 'mps'."
            )
        return normalized

    try:
        import torch
    except ImportError:
        return "cpu"

    if torch.cuda.is_available():
        return "cuda"
    mps_backend = getattr(torch.backends, "mps", None)
    if mps_backend is not None and mps_backend.is_available():
        return "mps"
    return "cpu"
