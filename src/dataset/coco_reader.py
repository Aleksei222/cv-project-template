"""Common COCO reader for the filtered traffic-participant dataset."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import yaml


SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class COCOSplitPaths:
    """Resolved annotation and image paths for one processed split."""

    split: str
    annotation_path: Path
    image_dir: Path


@dataclass(frozen=True)
class COCOTrafficSample:
    """One COCO image record with its target annotations."""

    image_id: int
    file_name: str
    image_path: Path
    width: int
    height: int
    annotations: list[dict[str, Any]]


def read_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as file:
        return json.load(file)


def read_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def resolve_split_paths(config: dict[str, Any], split: str) -> COCOSplitPaths:
    """Resolve processed COCO annotation and image paths from project config."""

    if split not in SPLITS:
        raise ValueError(f"Unknown split '{split}'. Expected one of {SPLITS}.")

    data_config = config["data"]
    annotation_path = (
        Path(data_config["processed_annotations_dir"])
        / data_config[split]["output_annotation_file"]
    )
    image_dir = Path(data_config["processed_dataset_dir"]) / "images" / split
    return COCOSplitPaths(
        split=split,
        annotation_path=annotation_path,
        image_dir=image_dir,
    )


def label_mapping_from_categories(
    categories: Iterable[dict[str, Any]],
) -> dict[int, int]:
    """Map sparse COCO category ids to contiguous detector labels.

    Torchvision detection models reserve label 0 for background, therefore
    target classes start from 1.
    """

    category_ids = sorted(int(category["id"]) for category in categories)
    return {category_id: index + 1 for index, category_id in enumerate(category_ids)}


def label_mapping_from_config(config: dict[str, Any]) -> dict[int, int]:
    category_ids = sorted(int(item["coco_id"]) for item in config["data"]["classes"])
    return {category_id: index + 1 for index, category_id in enumerate(category_ids)}


def is_valid_detection_annotation(annotation: dict[str, Any]) -> bool:
    bbox = annotation.get("bbox", [])
    if annotation.get("iscrowd", 0) == 1:
        return False
    if len(bbox) != 4:
        return False
    return bbox[2] > 0 and bbox[3] > 0


class COCOTrafficReader:
    """Read filtered COCO traffic annotations without model-specific logic."""

    def __init__(
        self,
        annotation_path: str | Path,
        image_dir: str | Path,
        category_id_to_label: dict[int, int] | None = None,
        keep_empty: bool = False,
    ) -> None:
        self.annotation_path = Path(annotation_path)
        self.image_dir = Path(image_dir)
        self.coco = read_json(self.annotation_path)
        self.categories = list(self.coco.get("categories", []))
        self.category_id_to_name = {
            int(category["id"]): str(category["name"]) for category in self.categories
        }
        self.category_id_to_label = (
            category_id_to_label or label_mapping_from_categories(self.categories)
        )

        annotations_by_image_id: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for annotation in self.coco.get("annotations", []):
            category_id = int(annotation.get("category_id", -1))
            if (
                is_valid_detection_annotation(annotation)
                and category_id in self.category_id_to_label
            ):
                annotations_by_image_id[int(annotation["image_id"])].append(annotation)

        self.samples: list[COCOTrafficSample] = []
        for image in self.coco.get("images", []):
            image_id = int(image["id"])
            annotations = annotations_by_image_id.get(image_id, [])
            if not keep_empty and not annotations:
                continue
            self.samples.append(
                COCOTrafficSample(
                    image_id=image_id,
                    file_name=str(image["file_name"]),
                    image_path=self.image_dir / str(image["file_name"]),
                    width=int(image["width"]),
                    height=int(image["height"]),
                    annotations=annotations,
                )
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> COCOTrafficSample:
        return self.samples[index]

    def iter_samples(self) -> Iterable[COCOTrafficSample]:
        return iter(self.samples)

    def annotation_labels(self, sample: COCOTrafficSample) -> list[int]:
        return [
            self.category_id_to_label[int(annotation["category_id"])]
            for annotation in sample.annotations
        ]

    def annotation_category_names(self, sample: COCOTrafficSample) -> list[str]:
        return [
            self.category_id_to_name.get(
                int(annotation["category_id"]), str(annotation["category_id"])
            )
            for annotation in sample.annotations
        ]

    @classmethod
    def from_config(
        cls,
        config_path: str | Path = "configs/default.yaml",
        split: str = "train",
        keep_empty: bool = False,
    ) -> "COCOTrafficReader":
        config = read_config(config_path)
        paths = resolve_split_paths(config, split)
        return cls(
            annotation_path=paths.annotation_path,
            image_dir=paths.image_dir,
            category_id_to_label=label_mapping_from_config(config),
            keep_empty=keep_empty,
        )
