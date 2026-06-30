"""DETR model factory for traffic-participant detection."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn


TRAFFIC_CLASSES = (
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "bus",
    "truck",
)


@dataclass(frozen=True)
class DETRConfig:
    model_name: str = "facebook/detr-resnet-50"
    num_labels: int = len(TRAFFIC_CLASSES)
    pretrained: bool = True
    freeze_backbone: bool = True
    freeze_encoder: bool = False
    image_size: int = 320
    score_thresh: float = 0.05
    learning_rate: float = 1e-5
    weight_decay: float = 1e-4


def id2label() -> dict[int, str]:
    return {index: name for index, name in enumerate(TRAFFIC_CLASSES)}


def label2id() -> dict[str, int]:
    return {name: index for index, name in enumerate(TRAFFIC_CLASSES)}


def freeze_detr_backbone(model: nn.Module) -> nn.Module:
    for name, parameter in model.named_parameters():
        if "backbone" in name:
            parameter.requires_grad = False
    return model


def freeze_detr_encoder(model: nn.Module) -> nn.Module:
    for name, parameter in model.named_parameters():
        if "encoder" in name:
            parameter.requires_grad = False
    return model


def build_detr_model(config: DETRConfig | None = None) -> nn.Module:
    from transformers import DetrConfig as HFDetrConfig
    from transformers import DetrForObjectDetection

    config = config or DETRConfig()
    if config.pretrained:
        model = DetrForObjectDetection.from_pretrained(
            config.model_name,
            num_labels=config.num_labels,
            id2label=id2label(),
            label2id=label2id(),
            ignore_mismatched_sizes=True,
        )
    else:
        hf_config = HFDetrConfig(
            num_labels=config.num_labels,
            id2label=id2label(),
            label2id=label2id(),
            use_pretrained_backbone=False,
        )
        model = DetrForObjectDetection(hf_config)

    if config.freeze_backbone:
        freeze_detr_backbone(model)
    if config.freeze_encoder:
        freeze_detr_encoder(model)
    return model


def trainable_parameters(model: nn.Module) -> list[nn.Parameter]:
    return [parameter for parameter in model.parameters() if parameter.requires_grad]


def build_detr_optimizer(
    model: nn.Module,
    config: DETRConfig | None = None,
) -> torch.optim.Optimizer:
    config = config or DETRConfig()
    return torch.optim.AdamW(
        trainable_parameters(model),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )


def get_detr_model_info(model: nn.Module) -> dict[str, Any]:
    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    return {
        "model": "facebook/detr-resnet-50",
        "classes": list(TRAFFIC_CLASSES),
        "num_classes": len(TRAFFIC_CLASSES),
        "total_parameters": total_parameters,
        "trainable_parameters": trainable,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build DETR.")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--unfreeze-backbone", action="store_true")
    parser.add_argument("--freeze-encoder", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = DETRConfig(
        pretrained=not args.no_pretrained,
        freeze_backbone=not args.unfreeze_backbone,
        freeze_encoder=args.freeze_encoder,
    )
    model = build_detr_model(config)
    optimizer = build_detr_optimizer(model, config)
    info = get_detr_model_info(model)
    print(f"model: {info['model']}")
    print(f"classes: {', '.join(info['classes'])}")
    print(f"total parameters: {info['total_parameters']}")
    print(f"trainable parameters: {info['trainable_parameters']}")
    print(f"optimizer: {optimizer.__class__.__name__}")


if __name__ == "__main__":
    main()
