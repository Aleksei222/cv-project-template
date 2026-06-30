"""Analyze the filtered COCO traffic dataset and render sample annotations."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median
from typing import Any

import matplotlib.pyplot as plt
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from utils.visualization import annotations_by_image_id, draw_coco_boxes


SPLITS = ("train", "val", "test")


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)


def annotation_path(config: dict[str, Any], split: str) -> Path:
    data_config = config["data"]
    return (
        Path(data_config["processed_annotations_dir"])
        / data_config[split]["output_annotation_file"]
    )


def image_dir(config: dict[str, Any], split: str) -> Path:
    return Path(config["data"]["processed_dataset_dir"]) / "images" / split


def class_names(config: dict[str, Any]) -> list[str]:
    return [item["name"] for item in config["data"]["classes"]]


def split_statistics(
    annotations: dict[str, Any],
    images_root: Path,
) -> dict[str, Any]:
    category_name_by_id = {
        category["id"]: category["name"]
        for category in annotations.get("categories", [])
    }
    image_by_id = {image["id"]: image for image in annotations.get("images", [])}
    annotations_by_image: dict[int, list[dict[str, Any]]] = defaultdict(list)
    class_counts: Counter[str] = Counter()
    bbox_areas_by_class: dict[str, list[float]] = defaultdict(list)

    for annotation in annotations.get("annotations", []):
        image_id = annotation["image_id"]
        class_name = category_name_by_id[annotation["category_id"]]
        bbox = annotation["bbox"]
        annotations_by_image[image_id].append(annotation)
        class_counts[class_name] += 1
        bbox_areas_by_class[class_name].append(float(bbox[2] * bbox[3]))

    objects_per_image = [
        len(annotations_by_image[image_id])
        for image_id in image_by_id
    ]
    missing_images = [
        image["file_name"]
        for image in annotations.get("images", [])
        if not (images_root / image["file_name"]).exists()
    ]
    present_images = len(image_by_id) - len(missing_images)

    bbox_area_summary = {}
    for name, areas in bbox_areas_by_class.items():
        bbox_area_summary[name] = {
            "min": min(areas),
            "mean": mean(areas),
            "median": median(areas),
            "max": max(areas),
        }

    return {
        "images": len(image_by_id),
        "present_images": present_images,
        "missing_images": len(missing_images),
        "missing_image_examples": missing_images[:20],
        "annotations": len(annotations.get("annotations", [])),
        "categories": len(annotations.get("categories", [])),
        "class_counts": dict(sorted(class_counts.items())),
        "objects_per_image": {
            "min": min(objects_per_image) if objects_per_image else 0,
            "mean": mean(objects_per_image) if objects_per_image else 0,
            "median": median(objects_per_image) if objects_per_image else 0,
            "max": max(objects_per_image) if objects_per_image else 0,
        },
        "bbox_area_by_class": bbox_area_summary,
    }


def write_class_counts_csv(
    path: Path,
    split_summaries: dict[str, dict[str, Any]],
    names: list[str],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["split", "class_name", "count"])
        for split, summary in split_summaries.items():
            counts = summary["class_counts"]
            for name in names:
                writer.writerow([split, name, counts.get(name, 0)])


def plot_class_distribution(
    path: Path,
    split_summaries: dict[str, dict[str, Any]],
    names: list[str],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    x = range(len(names))
    width = 0.38
    bar_width = 0.25

    fig, ax = plt.subplots(figsize=(10, 5))
    for index, split in enumerate(SPLITS):
        counts = [
            split_summaries[split]["class_counts"].get(name, 0)
            for name in names
        ]
        offset = (index - 1) * bar_width
        ax.bar([i + offset for i in x], counts, bar_width, label=split)
    ax.set_title("Class distribution")
    ax.set_xlabel("Class")
    ax.set_ylabel("Number of objects")
    ax.set_xticks(list(x))
    ax.set_xticklabels(names, rotation=25, ha="right")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_objects_per_image(
    path: Path,
    annotations_by_split: dict[str, dict[str, Any]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 5))

    for split, annotations in annotations_by_split.items():
        counts_by_image: Counter[int] = Counter(
            annotation["image_id"]
            for annotation in annotations.get("annotations", [])
        )
        values = [
            counts_by_image.get(image["id"], 0)
            for image in annotations.get("images", [])
        ]
        ax.hist(values, bins=range(1, max(values) + 2), alpha=0.55, label=split)

    ax.set_title("Objects per image")
    ax.set_xlabel("Objects")
    ax.set_ylabel("Images")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def draw_sample_images(
    output_dir: Path,
    annotations: dict[str, Any],
    images_root: Path,
    split: str,
    sample_count: int,
) -> list[str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    category_name_by_id = {
        category["id"]: category["name"]
        for category in annotations.get("categories", [])
    }
    grouped_annotations = annotations_by_image_id(annotations.get("annotations", []))

    candidate_images = [
        image
        for image in annotations.get("images", [])
        if (images_root / image["file_name"]).exists()
    ]
    candidate_images.sort(
        key=lambda image: len(grouped_annotations[image["id"]]),
        reverse=True,
    )

    saved_paths = []
    for image in candidate_images[:sample_count]:
        image_path = images_root / image["file_name"]
        pil_image = draw_coco_boxes(
            image_path=image_path,
            image_info=image,
            annotations=grouped_annotations[image["id"]],
            category_name_by_id=category_name_by_id,
        )
        output_path = output_dir / f"{split}_{image['file_name']}"
        pil_image.save(output_path)
        saved_paths.append(str(output_path))

    return saved_paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze filtered COCO traffic annotations and images."
    )
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument(
        "--output-dir",
        default="results/dataset_analysis",
        help="Directory for JSON/CSV/PNG analysis outputs.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml(Path(args.config))
    output_dir = Path(args.output_dir)
    plots_dir = output_dir / "plots"
    samples_dir = output_dir / "samples"
    names = class_names(config)

    annotations_by_split = {
        split: load_json(annotation_path(config, split))
        for split in SPLITS
    }
    summaries = {
        split: split_statistics(annotations, image_dir(config, split))
        for split, annotations in annotations_by_split.items()
    }

    write_json(output_dir / "dataset_summary.json", summaries)
    write_class_counts_csv(output_dir / "class_counts.csv", summaries, names)
    plot_class_distribution(plots_dir / "class_distribution.png", summaries, names)
    plot_objects_per_image(plots_dir / "objects_per_image.png", annotations_by_split)

    sample_paths = {}
    for split, annotations in annotations_by_split.items():
        sample_paths[split] = draw_sample_images(
            output_dir=samples_dir,
            annotations=annotations,
            images_root=image_dir(config, split),
            split=split,
            sample_count=args.samples,
        )
    write_json(output_dir / "sample_images.json", sample_paths)

    for split, summary in summaries.items():
        print(
            f"{split}: {summary['images']} images "
            f"({summary['present_images']} present, "
            f"{summary['missing_images']} missing), "
            f"{summary['annotations']} annotations"
        )
        print(f"  class counts: {summary['class_counts']}")
    print(f"analysis -> {output_dir}")


if __name__ == "__main__":
    main()
