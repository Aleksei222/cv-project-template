"""DETR data adapter for the COCO Traffic subset."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

try:
    from .coco_reader import (
        COCOTrafficReader,
        read_config,
        resolve_split_paths,
    )
except ImportError:
    from coco_reader import COCOTrafficReader, read_config, resolve_split_paths  # type: ignore


DEFAULT_IMAGE_SIZE = 320
DEFAULT_MODEL_NAME = "facebook/detr-resnet-50"


def build_detr_processor(
    model_name: str = DEFAULT_MODEL_NAME,
    image_size: int = DEFAULT_IMAGE_SIZE,
):
    from transformers import DetrImageProcessor

    return DetrImageProcessor.from_pretrained(
        model_name,
        size={"height": int(image_size), "width": int(image_size)},
    )


class DETRTrafficDataset(Dataset):
    """Prepare COCO Traffic samples for Hugging Face DETR."""

    def __init__(
        self,
        annotation_path: str | Path,
        image_dir: str | Path,
        processor: Any,
        category_id_to_label: dict[int, int],
    ) -> None:
        self.reader = COCOTrafficReader(
            annotation_path=annotation_path,
            image_dir=image_dir,
            category_id_to_label=category_id_to_label,
        )
        self.processor = processor
        self.category_id_to_zero_label = {
            coco_id: label - 1 for coco_id, label in category_id_to_label.items()
        }

    def __len__(self) -> int:
        return len(self.reader)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self.reader[index]
        image = Image.open(sample.image_path).convert("RGB")
        annotations = []
        for annotation in sample.annotations:
            category_id = int(annotation["category_id"])
            annotations.append(
                {
                    "bbox": [float(value) for value in annotation["bbox"]],
                    "category_id": self.category_id_to_zero_label[category_id],
                    "area": float(annotation.get("area", 0.0)),
                    "iscrowd": int(annotation.get("iscrowd", 0)),
                }
            )

        encoded = self.processor(
            images=image,
            annotations={"image_id": sample.image_id, "annotations": annotations},
            return_tensors="pt",
        )
        return {
            "pixel_values": encoded["pixel_values"].squeeze(0),
            "pixel_mask": encoded["pixel_mask"].squeeze(0),
            "labels": encoded["labels"][0],
            "metadata": {
                "image_id": sample.image_id,
                "orig_size": (sample.height, sample.width),
            },
        }


def detr_collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "pixel_values": torch.stack([item["pixel_values"] for item in batch]),
        "pixel_mask": torch.stack([item["pixel_mask"] for item in batch]),
        "labels": [item["labels"] for item in batch],
        "metadata": [item["metadata"] for item in batch],
    }


def build_detr_dataset(
    config_path: str | Path = "configs/default.yaml",
    split: str = "train",
    processor: Any | None = None,
    model_name: str = DEFAULT_MODEL_NAME,
    image_size: int = DEFAULT_IMAGE_SIZE,
) -> DETRTrafficDataset:
    config = read_config(config_path)
    paths = resolve_split_paths(config, split)
    category_id_to_label = {
        int(item["coco_id"]): index + 1
        for index, item in enumerate(config["data"]["classes"])
    }
    return DETRTrafficDataset(
        annotation_path=paths.annotation_path,
        image_dir=paths.image_dir,
        processor=processor or build_detr_processor(model_name, image_size),
        category_id_to_label=category_id_to_label,
    )


def build_detr_dataloader(
    config_path: str | Path = "configs/default.yaml",
    split: str = "train",
    batch_size: int = 1,
    num_workers: int = 0,
    processor: Any | None = None,
    model_name: str = DEFAULT_MODEL_NAME,
    image_size: int = DEFAULT_IMAGE_SIZE,
    shuffle: bool | None = None,
) -> DataLoader:
    dataset = build_detr_dataset(
        config_path=config_path,
        split=split,
        processor=processor,
        model_name=model_name,
        image_size=image_size,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == "train" if shuffle is None else shuffle),
        num_workers=num_workers,
        collate_fn=detr_collate_fn,
        pin_memory=False,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Smoke-test DETR adapter.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--split", choices=("train", "val", "test"), default="train")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--image-size", type=int, default=DEFAULT_IMAGE_SIZE)
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    processor = build_detr_processor(args.model_name, args.image_size)
    dataloader = build_detr_dataloader(
        config_path=args.config,
        split=args.split,
        batch_size=args.batch_size,
        image_size=args.image_size,
        model_name=args.model_name,
        processor=processor,
    )
    batch = next(iter(dataloader))
    print("model: detr")
    print(f"split: {args.split}")
    print(f"pixel_values: {tuple(batch['pixel_values'].shape)}")
    print(f"pixel_mask: {tuple(batch['pixel_mask'].shape)}")
    print(f"labels: {len(batch['labels'])}")


if __name__ == "__main__":
    main()
