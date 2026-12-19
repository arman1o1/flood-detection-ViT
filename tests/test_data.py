"""Unit tests for dataset scanning, label inference, and safe RGB loading."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from flood_vit.data import (
    discover_example_images,
    infer_label_from_path,
    load_image_rgb,
    scan_dataset_directory,
)


@pytest.mark.parametrize(
    ("rel_path", "expected"),
    [
        ("train/img_001_1.png", 1),
        ("train/img_002_1.PNG", 1),
        ("train/img_003_1.JPG", 1),
        ("train/img_004_1.jpeg", 1),
        ("train/img_005_0.png", 0),
        ("train/img_006_0.JPG", 0),
        ("train/flooded/scene.jpg", 1),
        ("train/flooded/photo_0.jpg", 1),
        ("train/non_flooded/scene.jpg", 0),
        ("train/non_flooded/photo_1.jpg", 0),
        ("train/not_flooded/scene.jpg", 0),
        ("train/unlabeled_scene.png", 0),
    ],
)
def test_infer_label_from_path(rel_path: str, expected: int) -> None:
    assert infer_label_from_path(Path(rel_path)) == expected


def test_scan_dataset_directory_is_deterministic_and_filters_non_images(tmp_path: Path) -> None:
    (tmp_path / "b_1.JPG").write_bytes(b"fake")
    (tmp_path / "a_0.png").write_bytes(b"fake")
    (tmp_path / "notes.txt").write_text("ignore me", encoding="utf-8")
    sub = tmp_path / "flooded"
    sub.mkdir()
    (sub / "c.jpeg").write_bytes(b"fake")

    paths, labels = scan_dataset_directory(tmp_path)
    rel_paths = [p.relative_to(tmp_path).as_posix() for p in paths]

    assert rel_paths == ["a_0.png", "b_1.JPG", "flooded/c.jpeg"]
    assert labels == [0, 1, 1]


def test_scan_dataset_directory_errors(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        scan_dataset_directory(tmp_path / "missing")

    file_path = tmp_path / "file.png"
    file_path.write_bytes(b"x")
    with pytest.raises(NotADirectoryError):
        scan_dataset_directory(file_path)


def test_load_image_rgb_normalizes_rgba_and_grayscale(tmp_path: Path) -> None:
    rgba_path = tmp_path / "alpha.png"
    Image.new("RGBA", (16, 16), (10, 20, 30, 128)).save(rgba_path)

    loaded = load_image_rgb(rgba_path)
    assert loaded.mode == "RGB"
    assert loaded.size == (16, 16)

    gray_img = Image.new("L", (12, 12), 128)
    converted = load_image_rgb(gray_img)
    assert converted.mode == "RGB"
    assert converted.size == (12, 12)

    with pytest.raises(FileNotFoundError):
        load_image_rgb(tmp_path / "does_not_exist.jpg")


def test_discover_example_images_finds_four_sorted_samples() -> None:
    examples = discover_example_images()
    names = [p.name for p in examples]
    assert names == [
        "flooded_1.jpg",
        "flooded_2.jpg",
        "not_flooded_1.jpg",
        "not_flooded_2.jpg",
    ]
    # Verify real bundled example loads cleanly as RGB
    img = load_image_rgb(examples[0])
    assert img.mode == "RGB"
