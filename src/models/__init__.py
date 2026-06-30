"""Model factories for the traffic-participants detection project."""

from .faster_rcnn import (
    FasterRCNNConfig,
    build_faster_rcnn_model,
    build_faster_rcnn_optimizer,
    freeze_faster_rcnn_backbone,
    get_faster_rcnn_model_info,
)
from .efficientdet import (
    EfficientDetConfig,
    build_efficientdet_optimizer,
    build_efficientdet_predict_model,
    build_efficientdet_train_model,
    freeze_efficientdet_backbone,
    get_efficientdet_model_info,
)
from .detr import (
    DETRConfig,
    build_detr_model,
    build_detr_optimizer,
    freeze_detr_backbone,
    get_detr_model_info,
)
from .ssdlite import (
    SSDLiteConfig,
    build_ssdlite_model,
    build_ssdlite_optimizer,
    freeze_ssdlite_backbone,
    get_ssdlite_model_info,
)

__all__ = [
    "FasterRCNNConfig",
    "build_faster_rcnn_model",
    "build_faster_rcnn_optimizer",
    "freeze_faster_rcnn_backbone",
    "get_faster_rcnn_model_info",
    "EfficientDetConfig",
    "build_efficientdet_optimizer",
    "build_efficientdet_predict_model",
    "build_efficientdet_train_model",
    "freeze_efficientdet_backbone",
    "get_efficientdet_model_info",
    "DETRConfig",
    "build_detr_model",
    "build_detr_optimizer",
    "freeze_detr_backbone",
    "get_detr_model_info",
    "SSDLiteConfig",
    "build_ssdlite_model",
    "build_ssdlite_optimizer",
    "freeze_ssdlite_backbone",
    "get_ssdlite_model_info",
]
