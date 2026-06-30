"""EfficientDet-D0 model factory for traffic-participant detection."""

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
class EfficientDetConfig:
    name: str = "tf_efficientdet_d0"
    num_classes: int = len(TRAFFIC_CLASSES)
    pretrained: bool = True
    freeze_backbone: bool = True
    image_size: int = 320
    score_thresh: float = 0.05
    max_detections: int = 100
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4


def freeze_efficientdet_backbone(model: nn.Module) -> nn.Module:
    for name, parameter in model.named_parameters():
        if "backbone" in name:
            parameter.requires_grad = False
    return model


def build_efficientdet_train_model(
    config: EfficientDetConfig | None = None,
) -> nn.Module:
    from effdet import create_model

    config = config or EfficientDetConfig()
    model = create_model(
        config.name,
        bench_task="train",
        num_classes=config.num_classes,
        pretrained=config.pretrained,
        pretrained_backbone=config.pretrained,
        bench_labeler=True,
        image_size=(config.image_size, config.image_size),
    )
    if config.freeze_backbone:
        freeze_efficientdet_backbone(model)
    return model


def build_efficientdet_predict_model(
    config: EfficientDetConfig | None = None,
) -> nn.Module:
    from effdet import create_model

    config = config or EfficientDetConfig()
    model = create_model(
        config.name,
        bench_task="predict",
        num_classes=config.num_classes,
        pretrained=False,
        pretrained_backbone=False,
        max_det_per_image=config.max_detections,
        image_size=(config.image_size, config.image_size),
    )
    return model


def load_train_weights_into_predict_model(
    train_model: nn.Module,
    predict_model: nn.Module,
) -> nn.Module:
    source = getattr(train_model, "model", train_model)
    target = getattr(predict_model, "model", predict_model)
    target.load_state_dict(source.state_dict())
    return predict_model


def trainable_parameters(model: nn.Module) -> list[nn.Parameter]:
    return [parameter for parameter in model.parameters() if parameter.requires_grad]


def build_efficientdet_optimizer(
    model: nn.Module,
    config: EfficientDetConfig | None = None,
) -> torch.optim.Optimizer:
    config = config or EfficientDetConfig()
    return torch.optim.AdamW(
        trainable_parameters(model),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )


def get_efficientdet_model_info(model: nn.Module) -> dict[str, Any]:
    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    return {
        "model": "tf_efficientdet_d0",
        "classes": list(TRAFFIC_CLASSES),
        "num_classes": len(TRAFFIC_CLASSES),
        "total_parameters": total_parameters,
        "trainable_parameters": trainable,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build EfficientDet-D0.")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--unfreeze-backbone", action="store_true")
    parser.add_argument("--image-size", type=int, default=320)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = EfficientDetConfig(
        pretrained=not args.no_pretrained,
        freeze_backbone=not args.unfreeze_backbone,
        image_size=args.image_size,
    )
    model = build_efficientdet_train_model(config)
    optimizer = build_efficientdet_optimizer(model, config)
    info = get_efficientdet_model_info(model)
    print(f"model: {info['model']}")
    print(f"classes: {', '.join(info['classes'])}")
    print(f"total parameters: {info['total_parameters']}")
    print(f"trainable parameters: {info['trainable_parameters']}")
    print(f"optimizer: {optimizer.__class__.__name__}")


if __name__ == "__main__":
    main()
