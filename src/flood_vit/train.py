"""Reproducible ViT + LoRA fine-tuning pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from flood_vit.config import ID2LABEL, LABEL2ID, TrainingConfig, resolve_device
from flood_vit.data import build_hf_dataset, load_image_rgb, scan_dataset_directory
from flood_vit.metrics import compute_binary_metrics


def resolve_dataset_dir(config: TrainingConfig) -> Path:
    """Resolve the local dataset directory, downloading from Kaggle if ``data_dir`` is omitted."""
    if config.data_dir is not None:
        root = Path(config.data_dir)
        if not root.is_dir():
            raise FileNotFoundError(f"Configured data_dir does not exist: {root}")
        return root

    import kagglehub

    downloaded = kagglehub.dataset_download(config.kaggle_dataset)
    return Path(downloaded)


def create_lora_model(config: TrainingConfig) -> Any:
    """Initialize a binary ViT classifier wrapped with LoRA adapters."""
    from peft import LoraConfig, get_peft_model
    from transformers import ViTForImageClassification

    base_model = ViTForImageClassification.from_pretrained(
        config.base_model,
        num_labels=len(ID2LABEL),
        id2label=dict(ID2LABEL),
        label2id=dict(LABEL2ID),
    )

    lora_cfg = LoraConfig(
        r=config.lora.r,
        lora_alpha=config.lora.lora_alpha,
        target_modules=list(config.lora.target_modules),
        lora_dropout=config.lora.lora_dropout,
        bias=config.lora.bias,
        modules_to_save=list(config.lora.modules_to_save),
    )
    return get_peft_model(base_model, lora_cfg)


def train_flood_detector(config: TrainingConfig | None = None) -> dict[str, float]:
    """Run end-to-end LoRA fine-tuning and save adapters + image processor to ``config.save_dir``."""
    cfg = config or TrainingConfig()
    dataset_root = resolve_dataset_dir(cfg)
    train_dir = dataset_root / "train"
    test_dir = dataset_root / "test"

    if not train_dir.is_dir() or not test_dir.is_dir():
        raise FileNotFoundError(f"Expected 'train' and 'test' subdirectories under {dataset_root}.")

    train_paths, train_labels = scan_dataset_directory(train_dir)
    test_paths, test_labels = scan_dataset_directory(test_dir)

    if not train_paths or not test_paths:
        raise ValueError(
            f"Found {len(train_paths)} training images and {len(test_paths)} test images; "
            "both splits must be non-empty."
        )

    import torch
    from transformers import Trainer, TrainingArguments, ViTImageProcessor, set_seed

    set_seed(cfg.seed)
    device = resolve_device(cfg.device)

    image_processor = ViTImageProcessor.from_pretrained(cfg.base_model)

    def _transform(example_batch: dict[str, Any]) -> dict[str, Any]:
        images = [load_image_rgb(img) for img in example_batch["image"]]
        inputs = image_processor(images=images, return_tensors="pt")
        inputs["label"] = example_batch["label"]
        return dict(inputs)

    train_dataset = build_hf_dataset(train_paths, train_labels).with_transform(_transform)
    eval_dataset = build_hf_dataset(test_paths, test_labels).with_transform(_transform)

    model = create_lora_model(cfg)
    model.to(device)
    if hasattr(model, "print_trainable_parameters"):
        model.print_trainable_parameters()

    def _compute_metrics(eval_pred: tuple[Any, Any]) -> dict[str, float]:
        logits, labels = eval_pred
        return compute_binary_metrics(logits, labels).to_dict()

    def _collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "pixel_values": torch.stack([item["pixel_values"] for item in batch]),
            "labels": torch.tensor([item["label"] for item in batch], dtype=torch.long),
        }

    training_args = TrainingArguments(
        output_dir=str(cfg.output_dir),
        per_device_train_batch_size=cfg.batch_size,
        per_device_eval_batch_size=cfg.batch_size,
        eval_strategy="epoch",
        save_strategy="epoch",
        num_train_epochs=cfg.num_epochs,
        learning_rate=cfg.learning_rate,
        save_total_limit=cfg.save_total_limit,
        remove_unused_columns=False,
        push_to_hub=False,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        label_names=["labels"],
        use_cpu=(device == "cpu"),
        logging_steps=cfg.logging_steps,
        seed=cfg.seed,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=image_processor,
        compute_metrics=_compute_metrics,
        data_collator=_collate_fn,
    )

    trainer.train()
    eval_metrics: dict[str, float] = {
        str(k): float(v) for k, v in trainer.evaluate().items() if isinstance(v, (int, float))
    }

    cfg.save_dir.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(str(cfg.save_dir))
    image_processor.save_pretrained(str(cfg.save_dir))
    return eval_metrics
