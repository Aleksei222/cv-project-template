"""Torchvision SSDLite data adapter for the filtered COCO traffic dataset."""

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
        read_config,
        resolve_split_paths,
        label_mapping_from_config,
    )
except ImportError:  # Allows running this file directly: python src/dataset/...
    from coco_reader import (  # type: ignore
        COCOTrafficReader,
        read_config,
        resolve_split_paths,
        label_mapping_from_config,
    )


DEFAULT_IMAGE_SIZE = 320


class SSDLiteTrafficDataset(Dataset):
    """Prepare COCO Traffic samples for Torchvision SSDLite training.

    The dataset returns an image tensor in the [0, 1] range and a target dict
    with boxes in xyxy absolute pixel coordinates. Label 0 is reserved for the
    model background class; traffic classes are mapped to labels 1..6.
    """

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

    def __getitem__(self, index: int) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        sample = self.reader[index]
        image = Image.open(sample.image_path).convert("RGB")

        boxes = []
        labels = []
        areas = []
        iscrowd = []
        for annotation in sample.annotations:
            x, y, width, height = [float(value) for value in annotation["bbox"]]
            boxes.append([x, y, x + width, y + height])
            labels.append(self.reader.category_id_to_label[int(annotation["category_id"])])
            areas.append(float(annotation.get("area", width * height)))
            iscrowd.append(int(annotation.get("iscrowd", 0)))

        boxes_tensor = torch.as_tensor(boxes, dtype=torch.float32)
        labels_tensor = torch.as_tensor(labels, dtype=torch.int64)
        areas_tensor = torch.as_tensor(areas, dtype=torch.float32)
        iscrowd_tensor = torch.as_tensor(iscrowd, dtype=torch.int64)

        boxes_tensor = self._clamp_boxes(
            boxes=boxes_tensor,
            width=float(image.width),
            height=float(image.height),
        )
        keep = self._valid_box_mask(boxes_tensor)
        boxes_tensor = boxes_tensor[keep]
        labels_tensor = labels_tensor[keep]
        areas_tensor = areas_tensor[keep]
        iscrowd_tensor = iscrowd_tensor[keep]

        if self.augment:
            image, boxes_tensor = self._augment(image, boxes_tensor)

        original_height, original_width = image.height, image.width
        image, boxes_tensor = self._resize(image, boxes_tensor)
        image_tensor = F.convert_image_dtype(F.pil_to_tensor(image), torch.float32)

        target = {
            "boxes": boxes_tensor,
            "labels": labels_tensor,
            "image_id": torch.tensor([sample.image_id], dtype=torch.int64),
            "area": areas_tensor,
            "iscrowd": iscrowd_tensor,
            "orig_size": torch.tensor(
                [original_height, original_width], dtype=torch.int64
            ),
            "size": torch.tensor(
                [self.image_size, self.image_size], dtype=torch.int64
            ),
        }
        return image_tensor, target

    def _augment(
        self, image: Image.Image, boxes: torch.Tensor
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
        self, image: Image.Image, boxes: torch.Tensor
    ) -> tuple[Image.Image, torch.Tensor]:
        scale_x = self.image_size / float(image.width)
        scale_y = self.image_size / float(image.height)
        image = F.resize(image, [self.image_size, self.image_size])
        boxes = boxes.clone()
        boxes[:, [0, 2]] *= scale_x
        boxes[:, [1, 3]] *= scale_y
        boxes = self._clamp_boxes(
            boxes=boxes,
            width=float(self.image_size),
            height=float(self.image_size),
        )
        keep = self._valid_box_mask(boxes)
        return image, boxes[keep]

    @staticmethod
    def _clamp_boxes(
        boxes: torch.Tensor, width: float, height: float
    ) -> torch.Tensor:
        boxes = boxes.clone()
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clamp(min=0.0, max=width)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clamp(min=0.0, max=height)
        return boxes

    @staticmethod
    def _valid_box_mask(boxes: torch.Tensor) -> torch.Tensor:
        return (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])


def ssdlite_collate_fn(
    batch: list[tuple[torch.Tensor, dict[str, torch.Tensor]]],
) -> tuple[list[torch.Tensor], list[dict[str, torch.Tensor]]]:
    images, targets = zip(*batch)
    return list(images), list(targets)


def build_ssdlite_dataset(
    config_path: str | Path = "configs/default.yaml",
    split: str = "train",
    image_size: int = DEFAULT_IMAGE_SIZE,
    train: bool | None = None,
    augment: bool | None = None,
) -> SSDLiteTrafficDataset:
    config = read_config(config_path)
    paths = resolve_split_paths(config, split)
    is_train = split == "train" if train is None else train
    use_augment = is_train if augment is None else augment
    return SSDLiteTrafficDataset(
        annotation_path=paths.annotation_path,
        image_dir=paths.image_dir,
        image_size=image_size,
        train=is_train,
        augment=use_augment,
        category_id_to_label=label_mapping_from_config(config),
    )


def build_ssdlite_dataloader(
    config_path: str | Path = "configs/default.yaml",
    split: str = "train",
    batch_size: int | None = None,
    num_workers: int | None = None,
    image_size: int = DEFAULT_IMAGE_SIZE,
    shuffle: bool | None = None,
    augment: bool | None = None,
) -> DataLoader:
    config = read_config(config_path)
    dataset = build_ssdlite_dataset(
        config_path=config_path,
        split=split,
        image_size=image_size,
        augment=augment,
    )

    if batch_size is None:
        configured_batch_size = int(config.get("training", {}).get("batch_size", 2))
        batch_size = min(configured_batch_size, 2)
    if num_workers is None:
        num_workers = int(config.get("training", {}).get("num_workers", 0))
    if shuffle is None:
        shuffle = split == "train"

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=ssdlite_collate_fn,
        pin_memory=False,
    )


def build_ssdlite_dataloaders(
    config_path: str | Path = "configs/default.yaml",
    image_size: int = DEFAULT_IMAGE_SIZE,
    batch_size: int | None = None,
) -> dict[str, DataLoader]:
    return {
        split: build_ssdlite_dataloader(
            config_path=config_path,
            split=split,
            image_size=image_size,
            batch_size=batch_size,
            augment=(split == "train"),
        )
        for split in ("train", "val")
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Smoke-test the SSDLite data adapter."
    )
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--split", choices=("train", "val", "test"), default="train")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--image-size", type=int, default=DEFAULT_IMAGE_SIZE)
    parser.add_argument("--no-augment", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataloader = build_ssdlite_dataloader(
        config_path=args.config,
        split=args.split,
        batch_size=args.batch_size,
        image_size=args.image_size,
        augment=not args.no_augment and args.split == "train",
        num_workers=0,
    )
    images, targets = next(iter(dataloader))
    print(f"model: torchvision ssdlite320_mobilenet_v3_large")
    print(f"split: {args.split}")
    print(f"batch images: {len(images)}")
    print(f"image shape: {tuple(images[0].shape)}")
    print(f"target keys: {sorted(targets[0])}")
    print(f"boxes shape: {tuple(targets[0]['boxes'].shape)}")
    print(f"labels: {targets[0]['labels'].tolist()[:10]}")


if __name__ == "__main__":
    main()
