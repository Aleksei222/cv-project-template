"""Torchvision SSDLite model for traffic-participant detection.

The model is intended as the first CPU-friendly baseline for the project. It
uses SSDLite320 with a MobileNetV3-Large backbone and adapts the detection head
to six traffic classes plus the background class expected by Torchvision.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from torchvision.models.detection import (
    SSDLite320_MobileNet_V3_Large_Weights,
    ssdlite320_mobilenet_v3_large,
)
from torchvision.models.detection.ssdlite import SSDLiteClassificationHead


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
class SSDLiteConfig:
    """Configuration for the first lightweight detector baseline."""

    num_classes: int = len(TRAFFIC_CLASSES)
    pretrained: bool = True
    freeze_backbone: bool = True
    trainable_backbone_layers: int = 0
    score_thresh: float = 0.05
    detections_per_img: int = 100
    topk_candidates: int = 400
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4


def _classification_head_channels(model: nn.Module) -> list[int]:
    """Infer SSDLite classification-head input channels.

    Torchvision stores one depthwise-separable classifier block per feature map.
    The first convolution in each block receives the feature-map channel count.
    Inferring this from the pretrained model avoids hard-coding implementation
    details and keeps the replacement head tied to the actual architecture.
    """

    module_list = model.head.classification_head.module_list
    return [int(block[0][0].in_channels) for block in module_list]


def _num_anchors(model: nn.Module) -> list[int]:
    return list(model.anchor_generator.num_anchors_per_location())


def replace_ssdlite_classification_head(
    model: nn.Module,
    num_classes: int,
) -> nn.Module:
    """Replace the COCO classification head with a traffic-class head."""

    in_channels = _classification_head_channels(model)
    num_anchors = _num_anchors(model)
    norm_layer = torch.nn.BatchNorm2d
    model.head.classification_head = SSDLiteClassificationHead(
        in_channels=in_channels,
        num_anchors=num_anchors,
        num_classes=num_classes,
        norm_layer=norm_layer,
    )
    return model


def freeze_ssdlite_backbone(model: nn.Module) -> nn.Module:
    """Freeze the feature extractor for fast CPU-oriented fine-tuning."""

    for parameter in model.backbone.parameters():
        parameter.requires_grad = False
    return model


def freeze_ssdlite_regression_head(model: nn.Module) -> nn.Module:
    """Freeze the pretrained box-regression head for head-only baseline tuning."""

    for parameter in model.head.regression_head.parameters():
        parameter.requires_grad = False
    return model


def unfreeze_ssdlite_backbone(model: nn.Module) -> nn.Module:
    for parameter in model.backbone.parameters():
        parameter.requires_grad = True
    return model


def build_ssdlite_model(config: SSDLiteConfig | None = None) -> nn.Module:
    """Build SSDLite320-MobileNetV3 for six traffic classes.

    When ``pretrained`` is enabled, COCO-pretrained detector weights are loaded
    first and only the classification head is replaced. This keeps useful
    backbone and box-regression weights while adapting the classifier to the
    project labels: background + 6 traffic classes.
    """

    config = config or SSDLiteConfig()
    weights = (
        SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
        if config.pretrained
        else None
    )
    trainable_backbone_layers = (
        config.trainable_backbone_layers if config.pretrained else None
    )

    model = ssdlite320_mobilenet_v3_large(
        weights=weights,
        weights_backbone=None,
        trainable_backbone_layers=trainable_backbone_layers,
        score_thresh=config.score_thresh,
        detections_per_img=config.detections_per_img,
        topk_candidates=config.topk_candidates,
    )
    model = replace_ssdlite_classification_head(
        model=model,
        num_classes=config.num_classes,
    )

    if config.freeze_backbone:
        freeze_ssdlite_backbone(model)
        freeze_ssdlite_regression_head(model)
    return model


def trainable_parameters(model: nn.Module) -> list[nn.Parameter]:
    return [parameter for parameter in model.parameters() if parameter.requires_grad]


def build_ssdlite_optimizer(
    model: nn.Module,
    config: SSDLiteConfig | None = None,
) -> torch.optim.Optimizer:
    """Create a conservative optimizer for short CPU fine-tuning."""

    config = config or SSDLiteConfig()
    return torch.optim.AdamW(
        trainable_parameters(model),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )


def get_ssdlite_model_info(model: nn.Module) -> dict[str, Any]:
    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    return {
        "model": "ssdlite320_mobilenet_v3_large",
        "classes": list(TRAFFIC_CLASSES),
        "num_classes": len(TRAFFIC_CLASSES),
        "total_parameters": total_parameters,
        "trainable_parameters": trainable,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the SSDLite baseline model.")
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Do not load COCO-pretrained detector weights.",
    )
    parser.add_argument(
        "--unfreeze-backbone",
        action="store_true",
        help="Fine-tune the MobileNetV3 backbone as well as the detection head.",
    )
    parser.add_argument("--score-thresh", type=float, default=0.05)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = SSDLiteConfig(
        pretrained=not args.no_pretrained,
        freeze_backbone=not args.unfreeze_backbone,
        score_thresh=args.score_thresh,
    )
    model = build_ssdlite_model(config)
    optimizer = build_ssdlite_optimizer(model, config)
    info = get_ssdlite_model_info(model)

    print(f"model: {info['model']}")
    print(f"classes: {', '.join(info['classes'])}")
    print(f"total parameters: {info['total_parameters']}")
    print(f"trainable parameters: {info['trainable_parameters']}")
    print(f"optimizer: {optimizer.__class__.__name__}")


if __name__ == "__main__":
    main()
