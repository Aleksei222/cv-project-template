"""Export the filtered COCO Traffic subset to Ultralytics YOLO format."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

try:
    from .coco_reader import read_config, read_json, resolve_split_paths
except ImportError:
    from coco_reader import read_config, read_json, resolve_split_paths  # type: ignore


SPLITS = ("train", "val", "test")


def class_names_from_config(config: dict[str, Any]) -> list[str]:
    return [str(item["name"]) for item in config["data"]["classes"]]


def coco_to_yolo_bbox(
    bbox: list[float],
    image_width: float,
    image_height: float,
) -> tuple[float, float, float, float] | None:
    x, y, width, height = [float(value) for value in bbox]
    if width <= 0 or height <= 0 or image_width <= 0 or image_height <= 0:
        return None
    x_center = (x + width / 2.0) / image_width
    y_center = (y + height / 2.0) / image_height
    norm_width = width / image_width
    norm_height = height / image_height
    values = (x_center, y_center, norm_width, norm_height)
    if any(value < 0.0 or value > 1.0 for value in values):
        values = tuple(min(1.0, max(0.0, value)) for value in values)
    return values  # type: ignore[return-value]


def export_yolo_split(config: dict[str, Any], split: str) -> dict[str, Any]:
    paths = resolve_split_paths(config, split)
    coco = read_json(paths.annotation_path)
    output_root = Path(config["data"]["processed_dataset_dir"])
    labels_dir = output_root / "labels" / split
    labels_dir.mkdir(parents=True, exist_ok=True)

    category_id_to_yolo_id = {
        int(item["coco_id"]): index
        for index, item in enumerate(config["data"]["classes"])
    }
    images_by_id = {int(image["id"]): image for image in coco.get("images", [])}
    lines_by_image_id: dict[int, list[str]] = {
        int(image["id"]): [] for image in coco.get("images", [])
    }

    skipped_annotations = 0
    for annotation in coco.get("annotations", []):
        if int(annotation.get("iscrowd", 0)) == 1:
            skipped_annotations += 1
            continue
        category_id = int(annotation["category_id"])
        if category_id not in category_id_to_yolo_id:
            skipped_annotations += 1
            continue
        image = images_by_id[int(annotation["image_id"])]
        yolo_bbox = coco_to_yolo_bbox(
            annotation["bbox"],
            image_width=float(image["width"]),
            image_height=float(image["height"]),
        )
        if yolo_bbox is None:
            skipped_annotations += 1
            continue
        class_id = category_id_to_yolo_id[category_id]
        bbox_text = " ".join(f"{value:.6f}" for value in yolo_bbox)
        lines_by_image_id[int(annotation["image_id"])].append(f"{class_id} {bbox_text}")

    for image_id, image in images_by_id.items():
        label_path = labels_dir / f"{Path(str(image['file_name'])).stem}.txt"
        label_path.write_text(
            "\n".join(lines_by_image_id.get(image_id, [])),
            encoding="utf-8",
        )

    return {
        "split": split,
        "images": len(images_by_id),
        "label_files": len(list(labels_dir.glob("*.txt"))),
        "annotations": sum(len(lines) for lines in lines_by_image_id.values()),
        "skipped_annotations": skipped_annotations,
        "labels_dir": str(labels_dir),
    }


def write_yolo_data_yaml(config: dict[str, Any]) -> Path:
    import yaml

    output_root = Path(config["data"]["processed_dataset_dir"])
    data_yaml_path = output_root / "data.yaml"
    payload = {
        "path": output_root.resolve().as_posix(),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(config["data"]["classes"]),
        "names": {index: name for index, name in enumerate(class_names_from_config(config))},
    }
    with data_yaml_path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(payload, file, sort_keys=False, allow_unicode=True)
    return data_yaml_path


def export_yolo_dataset(
    config_path: str | Path = "configs/default.yaml",
    split: str = "all",
) -> dict[str, Any]:
    config = read_config(config_path)
    splits = SPLITS if split == "all" else (split,)
    summaries = [export_yolo_split(config, split_name) for split_name in splits]
    data_yaml_path = write_yolo_data_yaml(config)
    return {
        "data_yaml": str(data_yaml_path),
        "splits": summaries,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export COCO Traffic to YOLO format.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--split", choices=(*SPLITS, "all"), default="all")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = export_yolo_dataset(config_path=args.config, split=args.split)
    print(f"data yaml -> {summary['data_yaml']}")
    for split_summary in summary["splits"]:
        print(
            f"{split_summary['split']}: "
            f"{split_summary['images']} images, "
            f"{split_summary['label_files']} label files, "
            f"{split_summary['annotations']} labels"
        )


if __name__ == "__main__":
    main()
