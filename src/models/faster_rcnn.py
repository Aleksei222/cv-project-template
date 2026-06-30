"""Torchvision Faster R-CNN model for traffic-participant detection."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from torchvision.models.detection import (
    FasterRCNN_MobileNet_V3_Large_FPN_Weights,
    fasterrcnn_mobilenet_v3_large_fpn,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor


TRAFFIC_CLASSES = (
    "background",
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "bus",
    "truck",
)


@dataclass(frozen=True)
class FasterRCNNConfig:
    num_classes: int = len(TRAFFIC_CLASSES)
    pretrained: bool = True
    freeze_backbone: bool = True
    trainable_backbone_layers: int = 0
    image_size: int = 320
    score_thresh: float = 0.05
    detections_per_img: int = 100
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4


def replace_faster_rcnn_predictor(
    model: nn.Module,
    num_classes: int,
) -> nn.Module:
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model


def freeze_faster_rcnn_backbone(model: nn.Module) -> nn.Module:
    for parameter in model.backbone.parameters():
        parameter.requires_grad = False
    return model


def build_faster_rcnn_model(config: FasterRCNNConfig | None = None) -> nn.Module:
    config = config or FasterRCNNConfig()
    weights = (
        FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT
        if config.pretrained
        else None
    )
    trainable_backbone_layers = (
        config.trainable_backbone_layers if config.pretrained else None
    )

    model = fasterrcnn_mobilenet_v3_large_fpn(
        weights=weights,
        weights_backbone=None,
        trainable_backbone_layers=trainable_backbone_layers,
        min_size=config.image_size,
        max_size=config.image_size,
        box_score_thresh=config.score_thresh,
        box_detections_per_img=config.detections_per_img,
    )
    replace_faster_rcnn_predictor(model, config.num_classes)
    if config.freeze_backbone:
        freeze_faster_rcnn_backbone(model)
    return model


def trainable_parameters(model: nn.Module) -> list[nn.Parameter]:
    return [parameter for parameter in model.parameters() if parameter.requires_grad]


def build_faster_rcnn_optimizer(
    model: nn.Module,
    config: FasterRCNNConfig | None = None,
) -> torch.optim.Optimizer:
    config = config or FasterRCNNConfig()
    return torch.optim.AdamW(
        trainable_parameters(model),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )


def get_faster_rcnn_model_info(model: nn.Module) -> dict[str, Any]:
    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    return {
        "model": "fasterrcnn_mobilenet_v3_large_fpn",
        "classes": list(TRAFFIC_CLASSES),
        "num_classes": len(TRAFFIC_CLASSES),
        "total_parameters": total_parameters,
        "trainable_parameters": trainable,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the Faster R-CNN model.")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--unfreeze-backbone", action="store_true")
    parser.add_argument("--image-size", type=int, default=320)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = FasterRCNNConfig(
        pretrained=not args.no_pretrained,
        freeze_backbone=not args.unfreeze_backbone,
        image_size=args.image_size,
    )
    model = build_faster_rcnn_model(config)
    optimizer = build_faster_rcnn_optimizer(model, config)
    info = get_faster_rcnn_model_info(model)
    print(f"model: {info['model']}")
    print(f"classes: {', '.join(info['classes'])}")
    print(f"total parameters: {info['total_parameters']}")
    print(f"trainable parameters: {info['trainable_parameters']}")
    print(f"optimizer: {optimizer.__class__.__name__}")


if __name__ == "__main__":
    main()
