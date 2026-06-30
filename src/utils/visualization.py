"""Visualization helpers for object detection annotations."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont


COLORS = {
    "person": "#e41a1c",
    "bicycle": "#377eb8",
    "car": "#4daf4a",
    "motorcycle": "#984ea3",
    "bus": "#ff7f00",
    "truck": "#a65628",
}


def annotations_by_image_id(
    annotations: list[dict[str, Any]],
) -> dict[int, list[dict[str, Any]]]:
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for annotation in annotations:
        grouped[annotation["image_id"]].append(annotation)
    return grouped


def draw_coco_boxes(
    image_path: str | Path,
    image_info: dict[str, Any],
    annotations: list[dict[str, Any]],
    category_name_by_id: dict[int, str],
) -> Image.Image:
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()

    for annotation in annotations:
        x, y, width, height = annotation["bbox"]
        class_name = category_name_by_id[annotation["category_id"]]
        color = COLORS.get(class_name, "#ffff33")
        x1 = max(0.0, x)
        y1 = max(0.0, y)
        x2 = min(float(image_info["width"]), x + width)
        y2 = min(float(image_info["height"]), y + height)

        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        label_box = draw.textbbox((x1, y1), class_name, font=font)
        label_height = label_box[3] - label_box[1]
        label_width = label_box[2] - label_box[0]
        label_top = max(0, y1 - label_height - 4)
        draw.rectangle(
            [x1, label_top, x1 + label_width + 6, label_top + label_height + 4],
            fill=color,
        )
        draw.text((x1 + 3, label_top + 2), class_name, fill="white", font=font)

    return image
