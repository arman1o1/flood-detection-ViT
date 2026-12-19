"""Unit tests for the `flood-vit` CLI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from flood_vit import cli
from flood_vit.model import FloodClassifier, Prediction


class _StubClassifier:
    def predict_batch(self, images: list[Path]) -> list[Prediction]:
        return [
            Prediction(
                label="Flooded",
                label_id=1,
                confidence=0.95,
                probabilities={"Non-Flooded": 0.05, "Flooded": 0.95},
                source=str(path),
            )
            for path in images
        ]


def test_cli_predict_json_on_examples_directory(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        FloodClassifier, "from_pretrained", classmethod(lambda cls, cfg=None: _StubClassifier())
    )

    examples_dir = Path(__file__).resolve().parents[1] / "examples"
    exit_code = cli.main(["predict", str(examples_dir), "--json"])
    assert exit_code == 0

    payload = json.loads(capsys.readouterr().out)
    assert len(payload) == 4
    assert all(item["label"] == "Flooded" for item in payload)


def test_cli_predict_text_single_image(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        FloodClassifier, "from_pretrained", classmethod(lambda cls, cfg=None: _StubClassifier())
    )

    sample = Path(__file__).resolve().parents[1] / "examples" / "flooded_1.jpg"
    exit_code = cli.main(["predict", str(sample)])
    assert exit_code == 0

    out = capsys.readouterr().out.strip()
    assert "flooded_1.jpg" in out
    assert "Flooded (95.00%)" in out


def test_cli_predict_missing_path_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        cli.main(["predict", str(tmp_path / "missing.jpg")])


def test_cli_serve_defaults_share_false(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    def _fake_launch(config: Any, **kwargs: Any) -> None:
        captured["config"] = config
        captured["kwargs"] = kwargs

    import flood_vit.app as app_mod

    monkeypatch.setattr(app_mod, "launch_app", _fake_launch)

    assert cli.main(["serve"]) == 0
    assert captured["kwargs"]["share"] is False
    assert captured["kwargs"]["server_name"] == "127.0.0.1"
    assert captured["kwargs"]["server_port"] == 7860

    assert cli.main(["serve", "--share", "--port", "8080"]) == 0
    assert captured["kwargs"]["share"] is True
    assert captured["kwargs"]["server_port"] == 8080
