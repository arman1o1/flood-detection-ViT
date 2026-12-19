"""Deterministic dataset scanning, label inference, and safe RGB image loading."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

IMAGE_EXTENSIONS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp"})

_FLOODED_DIR_NAMES: frozenset[str] = frozenset({"flooded", "flood", "1", "positive"})
_NON_FLOODED_DIR_NAMES: frozenset[str] = frozenset(
    {"non_flooded", "non-flooded", "not_flooded", "not-flooded", "normal", "0", "negative"}
)


@dataclass(frozen=True)
class DatasetSample:
    """A single labeled image entry discovered on disk."""

    path: Path
    label: int


def infer_label_from_path(path: Path) -> int:
    """Infer binary flood label (1 = Flooded, 0 = Non-Flooded) from a file path.

    Resolution order:
    1. Parent folder name matching standard ImageFolder conventions (``flooded`` -> 1,
       ``non_flooded`` / ``not_flooded`` -> 0).
    2. Case-insensitive stem suffix ``_1`` (Louisiana Flood 2016 convention, e.g.,
       ``img_1.png``, ``img_1.JPG``) -> 1; ``_0`` -> 0.
    3. Fallback to 0 (Non-Flooded) for compatibility with the original dataset rule.
    """
    parent_lower = path.parent.name.lower()
    if parent_lower in _FLOODED_DIR_NAMES:
        return 1
    if parent_lower in _NON_FLOODED_DIR_NAMES:
        return 0

    stem_lower = path.stem.lower()
    if stem_lower.endswith("_1"):
        return 1
    if stem_lower.endswith("_0"):
        return 0

    return 0


def scan_dataset_directory(data_dir: str | Path) -> tuple[list[Path], list[int]]:
    """Deterministically scan a directory tree for supported image files and labels.

    Paths are sorted lexicographically by POSIX relative path for reproducibility.
    """
    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Expected a directory, got file: {root}")

    discovered = sorted(
        (p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS),
        key=lambda p: p.relative_to(root).as_posix(),
    )
    labels = [infer_label_from_path(p) for p in discovered]
    return discovered, labels


def load_image_rgb(image_or_path: str | Path | Image.Image) -> Image.Image:
    """Load an image from disk or normalize an existing PIL Image to RGB mode.

    Uses a context manager when reading from disk so file descriptors are never leaked.
    """
    if isinstance(image_or_path, Image.Image):
        return image_or_path.convert("RGB")

    path = Path(image_or_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image file not found: {path}")

    with Image.open(path) as img:
        converted: Image.Image = img.convert("RGB")
        return converted


def discover_example_images(examples_dir: str | Path | None = None) -> list[Path]:
    """Return sorted example image paths from the given or repository ``examples/`` directory."""
    if examples_dir is None:
        # Resolve relative to the repository root (src/flood_vit/data.py -> repo root)
        candidate = Path(__file__).resolve().parents[2] / "examples"
        if not candidate.is_dir():
            candidate = Path.cwd() / "examples"
        target_dir = candidate
    else:
        target_dir = Path(examples_dir)

    if not target_dir.is_dir():
        return []

    return sorted(
        (p for p in target_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS),
        key=lambda p: p.name.lower(),
    )


def build_hf_dataset(image_paths: Sequence[str | Path], labels: Sequence[int]) -> Any:
    """Build a Hugging Face ``Dataset`` lazily from image paths and integer labels."""
    if len(image_paths) != len(labels):
        raise ValueError(
            f"image_paths ({len(image_paths)}) and labels ({len(labels)}) must have equal length."
        )
    if not image_paths:
        raise ValueError("Cannot build dataset from an empty image list.")

    from datasets import Dataset
    from datasets import Image as HFImage

    path_list = [str(Path(p)) for p in image_paths]
    label_list = [int(lbl) for lbl in labels]

    return Dataset.from_dict({"image": path_list, "label": label_list}).cast_column(
        "image", HFImage()
    )
