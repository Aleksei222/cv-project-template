"""EfficientDet data adapter for the COCO Traffic subset."""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as F

try:
    from .coco_reader import (
        COCOTrafficReader,
        label_mapping_from_config,
        read_config,
        resolve_split_paths,
    )
except ImportError:
    from coco_reader import (  # type: ignore
        COCOTrafficReader,
        label_mapping_from_config,
        read_config,
        resolve_split_paths,
    )


DEFAULT_IMAGE_SIZE = 320


class EfficientDetTrafficDataset(Dataset):
    """Return tensors and targets in the layout expected by effdet benches."""

    def __init__(
        self,
        annotation_path: str | Path,
        image_dir: str | Path,
        image_size: int = DEFAULT_IMAGE_SIZE,
        train: bool = False,
        augment: bool = False,
        category_id_to_label: dict[int, int] | None = None,
    ) -> None:
        self.reader = COCOTrafficReader(
            annotation_path=annotation_path,
            image_dir=image_dir,
            category_id_to_label=category_id_to_label,
        )
        self.image_size = int(image_size)
        self.train = train
        self.augment = augment and train

    def __len__(self) -> int:
        return len(self.reader)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, dict[str, Any]]:
        sample = self.reader[index]
        image = Image.open(sample.image_path).convert("RGB")
        boxes_xyxy: list[list[float]] = []
        labels: list[int] = []
        for annotation in sample.annotations:
            x, y, width, height = [float(value) for value in annotation["bbox"]]
            boxes_xyxy.append([x, y, x + width, y + height])
            labels.append(self.reader.category_id_to_label[int(annotation["category_id"])])

        boxes = torch.as_tensor(boxes_xyxy, dtype=torch.float32)
        labels_tensor = torch.as_tensor(labels, dtype=torch.int64)
        boxes = self._clamp_boxes(boxes, float(image.width), float(image.height))
        keep = self._valid_box_mask(boxes)
        boxes = boxes[keep]
        labels_tensor = labels_tensor[keep]

        if self.augment:
            image, boxes = self._augment(image, boxes)

        original_height, original_width = image.height, image.width
        image, boxes = self._resize(image, boxes)
        image_tensor = F.convert_image_dtype(F.pil_to_tensor(image), torch.float32)
        bbox_yxyx = boxes[:, [1, 0, 3, 2]]
        target = {
            "bbox": bbox_yxyx,
            "cls": labels_tensor,
            "image_id": int(sample.image_id),
            "orig_size": (original_height, original_width),
            "size": (self.image_size, self.image_size),
        }
        return image_tensor, target

    def _augment(
        self,
        image: Image.Image,
        boxes: torch.Tensor,
    ) -> tuple[Image.Image, torch.Tensor]:
        if random.random() < 0.5:
            image = F.hflip(image)
            width = float(image.width)
            boxes = boxes.clone()
            old_xmin = boxes[:, 0].clone()
            old_xmax = boxes[:, 2].clone()
            boxes[:, 0] = width - old_xmax
            boxes[:, 2] = width - old_xmin

        if random.random() < 0.8:
            image = F.adjust_brightness(image, random.uniform(0.85, 1.15))
            image = F.adjust_contrast(image, random.uniform(0.85, 1.15))
            image = F.adjust_saturation(image, random.uniform(0.90, 1.10))

        return image, boxes

    def _resize(
        self,
        image: Image.Image,
        boxes: torch.Tensor,
    ) -> tuple[Image.Image, torch.Tensor]:
        scale_x = self.image_size / float(image.width)
        scale_y = self.image_size / float(image.height)
        image = F.resize(image, [self.image_size, self.image_size])
        boxes = boxes.clone()
        boxes[:, [0, 2]] *= scale_x
        boxes[:, [1, 3]] *= scale_y
        boxes = self._clamp_boxes(boxes, float(self.image_size), float(self.image_size))
        keep = self._valid_box_mask(boxes)
        return image, boxes[keep]

    @staticmethod
    def _clamp_boxes(boxes: torch.Tensor, width: float, height: float) -> torch.Tensor:
        boxes = boxes.clone()
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clamp(min=0.0, max=width)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clamp(min=0.0, max=height)
        return boxes

    @staticmethod
    def _valid_box_mask(boxes: torch.Tensor) -> torch.Tensor:
        return (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])


def efficientdet_collate_fn(
    batch: list[tuple[torch.Tensor, dict[str, Any]]],
) -> tuple[torch.Tensor, dict[str, torch.Tensor], list[dict[str, Any]]]:
    images, targets = zip(*batch)
    image_batch = torch.stack(list(images), dim=0)
    max_instances = max((len(target["cls"]) for target in targets), default=1)
    max_instances = max(max_instances, 1)

    bbox = torch.zeros((len(targets), max_instances, 4), dtype=torch.float32)
    cls = torch.zeros((len(targets), max_instances), dtype=torch.int64)
    img_size = torch.zeros((len(targets), 2), dtype=torch.float32)
    img_scale = torch.ones((len(targets),), dtype=torch.float32)
    metadata: list[dict[str, Any]] = []

    for index, target in enumerate(targets):
        count = len(target["cls"])
        if count:
            bbox[index, :count] = target["bbox"]
            cls[index, :count] = target["cls"]
        img_size[index] = torch.tensor(target["size"], dtype=torch.float32)
        metadata.append(
            {
                "image_id": target["image_id"],
                "orig_size": target["orig_size"],
                "size": target["size"],
            }
        )

    return image_batch, {"bbox": bbox, "cls": cls, "img_size": img_size, "img_scale": img_scale}, metadata


def build_efficientdet_dataset(
    config_path: str | Path = "configs/default.yaml",
    split: str = "train",
    image_size: int = DEFAULT_IMAGE_SIZE,
    augment: bool | None = None,
) -> EfficientDetTrafficDataset:
    config = read_config(config_path)
    paths = resolve_split_paths(config, split)
    is_train = split == "train"
    return EfficientDetTrafficDataset(
        annotation_path=paths.annotation_path,
        image_dir=paths.image_dir,
        image_size=image_size,
        train=is_train,
        augment=is_train if augment is None else augment,
        category_id_to_label=label_mapping_from_config(config),
    )


def build_efficientdet_dataloader(
    config_path: str | Path = "configs/default.yaml",
    split: str = "train",
    batch_size: int = 1,
    num_workers: int = 0,
    image_size: int = DEFAULT_IMAGE_SIZE,
    shuffle: bool | None = None,
    augment: bool | None = None,
) -> DataLoader:
    dataset = build_efficientdet_dataset(
        config_path=config_path,
        split=split,
        image_size=image_size,
        augment=augment,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == "train" if shuffle is None else shuffle),
        num_workers=num_workers,
        collate_fn=efficientdet_collate_fn,
        pin_memory=False,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Smoke-test EfficientDet adapter.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--split", choices=("train", "val", "test"), default="train")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--image-size", type=int, default=DEFAULT_IMAGE_SIZE)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataloader = build_efficientdet_dataloader(
        config_path=args.config,
        split=args.split,
        batch_size=args.batch_size,
        image_size=args.image_size,
        augment=args.split == "train",
    )
    images, targets, metadata = next(iter(dataloader))
    print("model: efficientdet")
    print(f"split: {args.split}")
    print(f"images: {tuple(images.shape)}")
    print(f"bbox: {tuple(targets['bbox'].shape)}")
    print(f"cls: {tuple(targets['cls'].shape)}")
    print(f"first image id: {metadata[0]['image_id']}")


if __name__ == "__main__":
    main()
