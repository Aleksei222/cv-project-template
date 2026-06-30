"""Dataset helpers for the filtered COCO traffic-participant subset."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def load_coco_annotations(annotation_path: str | Path) -> dict[str, Any]:
    path = Path(annotation_path)
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def summarize_coco_annotations(annotation_path: str | Path) -> dict[str, int]:
    coco = load_coco_annotations(annotation_path)
    category_name_by_id = {
        category["id"]: category["name"] for category in coco.get("categories", [])
    }
    class_counts: dict[str, int] = defaultdict(int)
    for annotation in coco.get("annotations", []):
        category_id = annotation["category_id"]
        class_counts[category_name_by_id.get(category_id, str(category_id))] += 1

    return {
        "images": len(coco.get("images", [])),
        "annotations": len(coco.get("annotations", [])),
        "categories": len(coco.get("categories", [])),
        **dict(sorted(class_counts.items())),
    }
