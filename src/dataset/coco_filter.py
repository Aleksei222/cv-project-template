"""Filter COCO instances annotations for the traffic-participant task.

The project uses a deterministic subset of train2017 for training. The
annotated val2017 source is split into two disjoint subsets: validation and
test. COCO crowd regions are excluded because they are not precise boxes for
individual objects.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import yaml


SPLITS = ("train", "val", "test")


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False)


def valid_bbox(annotation: dict[str, Any]) -> bool:
    if annotation.get("iscrowd", 0) == 1:
        return False
    bbox = annotation.get("bbox", [])
    if len(bbox) != 4:
        return False
    return bbox[2] > 0 and bbox[3] > 0


def selection_policy(config: dict[str, Any]) -> dict[str, Any]:
    policy = config["data"]["selection_policy"]
    return {
        "target_category_ids": {int(item) for item in policy["target_class_ids"]},
        "transport_anchor_category_ids": {
            int(item) for item in policy["transport_anchor_class_ids"]
        },
        "person_category_id": int(policy["person_class_id"]),
        "person_context_category_ids": {
            int(item) for item in policy["person_context_class_ids"]
        },
    }


def build_candidate_index(
    coco: dict[str, Any],
    target_category_ids: set[int],
    transport_anchor_category_ids: set[int],
    person_category_id: int,
    person_context_category_ids: set[int],
) -> tuple[list[int], dict[int, str], dict[int, list[dict[str, Any]]]]:
    valid_annotations = [
        ann for ann in coco.get("annotations", []) if valid_bbox(ann)
    ]

    category_ids_by_image: dict[int, set[int]] = defaultdict(set)
    target_annotations_by_image: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for annotation in valid_annotations:
        image_id = annotation["image_id"]
        category_id = annotation["category_id"]
        category_ids_by_image[image_id].add(category_id)
        if category_id in target_category_ids:
            target_annotations_by_image[image_id].append(annotation)

    selection_reasons: dict[int, str] = {}
    for image_id, image_category_ids in category_ids_by_image.items():
        has_transport_anchor = bool(
            image_category_ids & transport_anchor_category_ids
        )
        has_person_with_context = (
            person_category_id in image_category_ids
            and bool(image_category_ids & person_context_category_ids)
        )
        if has_transport_anchor:
            selection_reasons[image_id] = "transport_anchor"
        elif has_person_with_context:
            selection_reasons[image_id] = "person_with_road_context"

    candidate_image_ids = sorted(
        image_id
        for image_id in selection_reasons
        if target_annotations_by_image.get(image_id)
    )
    return candidate_image_ids, selection_reasons, target_annotations_by_image


def select_image_ids(
    candidate_image_ids: list[int],
    max_images: int | None,
    seed: int,
    offset: int = 0,
) -> list[int]:
    shuffled = candidate_image_ids[:]
    random.Random(seed).shuffle(shuffled)
    if max_images is None:
        selected = shuffled[offset:]
    else:
        selected = shuffled[offset : offset + max_images]
    return sorted(selected)


def build_filtered_coco(
    coco: dict[str, Any],
    selected_image_ids: list[int],
    selection_reasons: dict[int, str],
    target_annotations_by_image: dict[int, list[dict[str, Any]]],
    target_category_ids: set[int],
    split_name: str,
    source_path: Path,
    max_images: int | None,
    seed: int,
    candidate_count: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    selected_id_set = set(selected_image_ids)
    images = [
        image
        for image in coco.get("images", [])
        if image.get("id") in selected_id_set
    ]
    annotations = [
        annotation
        for image_id in selected_image_ids
        for annotation in target_annotations_by_image.get(image_id, [])
    ]
    categories = [
        category
        for category in coco.get("categories", [])
        if category.get("id") in target_category_ids
    ]

    category_name_by_id = {category["id"]: category["name"] for category in categories}
    class_counts = Counter(
        category_name_by_id.get(annotation["category_id"], str(annotation["category_id"]))
        for annotation in annotations
    )
    selected_reason_counts = Counter(
        selection_reasons[image_id] for image_id in selected_image_ids
    )

    filtered = {
        "info": coco.get("info", {}),
        "licenses": coco.get("licenses", []),
        "images": images,
        "annotations": annotations,
        "categories": categories,
        "traffic_subset": {
            "split": split_name,
            "source_annotation_file": str(source_path),
            "source": "COCO 2017 instances",
            "selection": "deterministic random sample",
            "seed": seed,
            "target_category_ids": sorted(target_category_ids),
            "selected_reason_counts": dict(sorted(selected_reason_counts.items())),
            "max_images": max_images,
            "candidate_images_before_sampling": candidate_count,
            "exclude_iscrowd": True,
        },
    }
    summary = {
        "split": split_name,
        "images": len(images),
        "annotations": len(annotations),
        "categories": len(categories),
        "class_counts": dict(sorted(class_counts.items())),
        "candidate_images_before_sampling": candidate_count,
        "selection_reason_counts": dict(sorted(selected_reason_counts.items())),
        "source_path": str(source_path),
    }
    return filtered, summary


def process_source_group(
    config: dict[str, Any],
    source_file: str,
    split_names: list[str],
) -> list[dict[str, Any]]:
    data_config = config["data"]
    annotations_dir = Path(data_config["annotations_dir"])
    output_dir = Path(data_config["processed_annotations_dir"])
    seed = int(config["project"].get("seed", 42))
    policy = selection_policy(config)
    source_path = annotations_dir / source_file
    coco = read_json(source_path)
    candidate_image_ids, selection_reasons, target_annotations_by_image = (
        build_candidate_index(coco=coco, **policy)
    )

    summaries = []
    for split_name in split_names:
        split_config = data_config[split_name]
        max_images = split_config.get("max_images")
        offset = 0
        for prior_split in SPLITS:
            if prior_split == split_name:
                break
            prior_config = data_config[prior_split]
            if prior_config["source_annotation_file"] == source_file:
                prior_max_images = prior_config.get("max_images")
                if prior_max_images is None:
                    offset = len(candidate_image_ids)
                else:
                    offset += int(prior_max_images)
        selected_image_ids = select_image_ids(
            candidate_image_ids,
            max_images=max_images,
            seed=seed,
            offset=offset,
        )
        filtered, summary = build_filtered_coco(
            coco=coco,
            selected_image_ids=selected_image_ids,
            selection_reasons=selection_reasons,
            target_annotations_by_image=target_annotations_by_image,
            target_category_ids=policy["target_category_ids"],
            split_name=split_name,
            source_path=source_path,
            max_images=max_images,
            seed=seed,
            candidate_count=len(candidate_image_ids),
        )
        output_path = output_dir / split_config["output_annotation_file"]
        write_json(output_path, filtered)
        summary["output_path"] = str(output_path)
        summaries.append(summary)
    return summaries


def process_splits(config: dict[str, Any], requested_split: str) -> list[dict[str, Any]]:
    if requested_split == "all":
        split_names = list(SPLITS)
    else:
        split_names = [requested_split]

    data_config = config["data"]
    splits_by_source: dict[str, list[str]] = defaultdict(list)
    for split_name in split_names:
        splits_by_source[data_config[split_name]["source_annotation_file"]].append(
            split_name
        )

    summaries: list[dict[str, Any]] = []
    for source_file, source_splits in splits_by_source.items():
        ordered_source_splits = [
            split for split in SPLITS if split in source_splits
        ]
        summaries.extend(process_source_group(config, source_file, ordered_source_splits))
    return summaries


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Filter COCO 2017 annotations for traffic classes."
    )
    parser.add_argument(
        "--config",
        default="configs/default.yaml",
        help="Path to the project YAML config.",
    )
    parser.add_argument(
        "--split",
        choices=(*SPLITS, "all"),
        default="all",
        help="Which split to process.",
    )
    parser.add_argument(
        "--summary",
        default="data/processed/coco_traffic/annotations/summary.json",
        help="Where to save the filtering summary.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(Path(args.config))
    summaries = process_splits(config, args.split)

    summary_path = Path(args.summary)
    write_json(summary_path, {"splits": summaries})

    for summary in summaries:
        print(
            f"{summary['split']}: "
            f"{summary['images']} images, "
            f"{summary['annotations']} annotations -> "
            f"{summary['output_path']}"
        )
        print(f"  class counts: {summary['class_counts']}")
    print(f"summary -> {summary_path}")


if __name__ == "__main__":
    main()
