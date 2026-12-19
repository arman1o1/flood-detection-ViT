# Flood Detection using Vision Transformers (ViT + LoRA)

[![CI](https://github.com/arman1o1/flood-detection-ViT/actions/workflows/ci.yml/badge.svg)](https://github.com/arman1o1/flood-detection-ViT/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue?style=flat-square&logo=python&logoColor=white)
![Hugging Face Transformers](https://img.shields.io/badge/Hugging%20Face-Transformers-yellow?style=flat-square&logo=huggingface&logoColor=black)
![PEFT LoRA](https://img.shields.io/badge/PEFT-LoRA-purple?style=flat-square)
![License: MIT](https://img.shields.io/badge/License-MIT-green?style=flat-square)

Binary flood scene classifier built on [`google/vit-base-patch16-224-in21k`](https://huggingface.co/google/vit-base-patch16-224-in21k) fine-tuned with **LoRA (PEFT)**, packaged as a typed Python library (`flood_vit`), headless CLI (`flood-vit`), and Gradio web studio ready for local use or Hugging Face Spaces.

![Demo Interface](demo.png)

## Features

- **Parameter-Efficient ViT Fine-Tuning:** Attaches LoRA adapters (`r=16`, `alpha=16`) to `query`/`value` attention projections and trains the binary classification head (`Non-Flooded` vs. `Flooded`).
- **Low-Latency Inference:** Optional `merge_and_unload()` adapter merging, `torch.inference_mode()`, automatic `cuda`/`mps`/`cpu` device selection, and automatic RGB normalization for RGBA/grayscale images.
- **Headless CLI (`flood-vit`):** Classify single images or whole directories with `--json` output, train from a local folder or Kaggle (*Louisiana Flood 2016*), or launch the Gradio UI.
- **Unified Gradio Studio:** Displays calibrated class probability bars (`gr.Label`) with bundled example images and safe `share=False` defaults.
- **Fast Offline Test Suite:** CPU-runnable pytest suite, strict mypy typing, and Ruff linting in GitHub Actions CI without downloading model weights.

## Installation

Requires **Python 3.10+**.

```bash
git clone https://github.com/arman1o1/flood-detection-ViT.git
cd flood-detection-ViT

# Core + Gradio inference app
pip install -e ".[app]"

# Or install everything (training + Gradio + dev tools)
pip install -e ".[all,dev]"
```

For Hugging Face Spaces or plain `pip` deployments, a synced `requirements.txt` is also included:

```bash
pip install -r requirements.txt
```

## Quick Start

### 1. CLI Inference

Classify one or more images (or an entire folder) using the hosted LoRA adapter [`arman1o1/flood-detection-vit-lora`](https://huggingface.co/arman1o1/flood-detection-vit-lora) or a local adapter directory:

```bash
# Single image
flood-vit predict examples/flooded_1.jpg

# Batch directory with JSON output and custom threshold
flood-vit predict examples/ --threshold 0.5 --json

# Use a locally trained adapter directory
flood-vit predict examples/flooded_1.jpg --adapter ./flood_detection_vit_lora
```

### 2. Launch the Gradio Web App

```bash
# Local interface (defaults to http://127.0.0.1:7860, share=False)
flood-vit serve

# Or launch the Hugging Face Spaces entrypoint directly (binds 0.0.0.0)
python hfs_gradio_app.py
```

Pass `--share` to `flood-vit serve` if you explicitly want a public Gradio tunnel.

### 3. Fine-Tune with LoRA

```bash
# Train from a local dataset containing train/ and test/ folders
flood-vit train --data-dir /path/to/louisiana-flood --epochs 3 --batch-size 8

# Or auto-download the Louisiana Flood 2016 dataset via kagglehub
flood-vit train --save-dir ./flood_detection_vit_lora
```

Label resolution supports both the Louisiana Flood filename suffix convention (`*_1.<ext>` -> `Flooded`, `*_0.<ext>` -> `Non-Flooded`, case-insensitive) and standard ImageFolder directory names (`flooded/`, `non_flooded/`).

### 4. Python API

```python
from flood_vit import FloodClassifier, InferenceConfig

classifier = FloodClassifier.from_pretrained(
    InferenceConfig(adapter_source="arman1o1/flood-detection-vit-lora")
)
result = classifier.predict("examples/flooded_1.jpg")
print(result.format_text())     # e.g. "Flooded (98.42%)"
print(result.probabilities)     # {"Non-Flooded": 0.0158, "Flooded": 0.9842}
```

## Project Layout

```text
flood-detection-ViT/
├── src/flood_vit/
│   ├── config.py     # Frozen configs (LoraSettings, TrainingConfig, InferenceConfig) & device resolver
│   ├── data.py       # Deterministic dataset scanning, label parsing, safe RGB image loading
│   ├── metrics.py    # Fast offline NumPy binary metrics (accuracy, precision, recall, F1)
│   ├── model.py      # ViT + LoRA loading, adapter merging, and FloodClassifier
│   ├── train.py      # Seeded Hugging Face Trainer fine-tuning pipeline
│   ├── app.py        # Unified Gradio interface
│   └── cli.py        # `flood-vit` CLI (predict, train, serve)
├── tests/            # Offline CPU-runnable pytest suite
├── examples/         # Sample flooded / non-flooded images
├── flood_detection_vit.py  # Backward-compatible root script shim
├── hfs_gradio_app.py       # Hugging Face Spaces entrypoint
├── pyproject.toml
└── requirements.txt
```

## Development & Testing

```bash
pip install -e ".[dev]"
ruff check src tests flood_detection_vit.py hfs_gradio_app.py
ruff format --check src tests flood_detection_vit.py hfs_gradio_app.py
mypy src flood_detection_vit.py hfs_gradio_app.py
pytest -v
```

## Notes & Limitations

- First inference or training run downloads the base ViT checkpoint and LoRA adapter from Hugging Face Hub (cached locally afterward).
- GPU (`cuda`) or Apple Silicon (`mps`) speeds up training and batch inference; CPU is supported out of the box.
- Intended for research and experimentation rather than safety-critical emergency response.

## License

MIT License – see [LICENSE](LICENSE).
