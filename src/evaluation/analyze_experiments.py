"""Analyze baseline and hyperparameter experiment runs.

The script is intentionally read-only for training artifacts: it reads logs and
predictions, recomputes missing COCO metrics when possible, and writes report
tables, plots, prediction examples, and a compact error analysis. Tables are
stored in ``results/experiment_analysis``; report plots and visual prediction
examples are stored in ``results/plots`` to match the coursework structure.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml
from PIL import Image, ImageDraw


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from src.evaluation.coco_metrics import evaluate_coco_predictions
except ModuleNotFoundError:
    evaluate_coco_predictions = None


BASELINE_ORDER = [
    "ssdlite_baseline_3epochs",
    "faster_rcnn_baseline_3epochs",
    "yolo_nano_baseline_3epochs",
    "efficientdet_baseline_3epochs",
    "detr_baseline_1epoch",
]

MODEL_LABELS = {
    "ssdlite": "SSDLite",
    "faster_rcnn": "Faster R-CNN",
    "yolo_nano": "YOLO Nano",
    "efficientdet": "EfficientDet",
    "detr": "DETR",
}


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def read_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def write_json(path: Path, payload: dict[str, Any] | list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def as_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def xyxy_to_xywh(box: list[float]) -> list[float]:
    x_min, y_min, x_max, y_max = [float(value) for value in box]
    return [x_min, y_min, max(0.0, x_max - x_min), max(0.0, y_max - y_min)]


def experiment_name(run_name: str) -> str:
    if "_exp1_" in run_name:
        return "exp1_epochs"
    if "_exp2_" in run_name:
        return "exp2_low_lr"
    if "_exp3_" in run_name:
        return "exp3_img256"
    if "_baseline_" in run_name:
        return "baseline"
    return "other"


def model_key_from_payload(path: Path, payload: dict[str, Any]) -> str:
    explicit = payload.get("model")
    if explicit:
        return str(explicit)
    run_name = str(payload.get("run_name", path.stem))
    if run_name.startswith("faster_rcnn"):
        return "faster_rcnn"
    if run_name.startswith("yolo_nano"):
        return "yolo_nano"
    if run_name.startswith("efficientdet"):
        return "efficientdet"
    if run_name.startswith("detr"):
        return "detr"
    return "ssdlite"


def infer_optimizer(model_key: str) -> str:
    if model_key == "yolo_nano":
        return "Ultralytics auto"
    return "AdamW"


def last_history_item(payload: dict[str, Any]) -> dict[str, Any] | None:
    history = payload.get("history") or []
    return history[-1] if history else None


def extract_losses(payload: dict[str, Any]) -> tuple[float | None, float | None]:
    last = last_history_item(payload)
    if not last:
        return None, None
    train_loss = as_float((last.get("train") or {}).get("total_loss"))
    val_loss = as_float((last.get("val") or {}).get("total_loss"))
    return train_loss, val_loss


def extract_yolo_metrics(payload: dict[str, Any]) -> dict[str, float | None]:
    metrics = payload.get("val_metrics") or {}
    precision = as_float(metrics.get("metrics/precision(B)"))
    recall = as_float(metrics.get("metrics/recall(B)"))
    f1_score = None
    if precision is not None and recall is not None and precision + recall > 0:
        f1_score = 2 * precision * recall / (precision + recall)
    return {
        "mAP": as_float(metrics.get("metrics/mAP50-95(B)")),
        "mAP50": as_float(metrics.get("metrics/mAP50(B)")),
        "precision": precision,
        "recall": recall,
        "f1_score": f1_score,
    }


def extract_logged_metrics(payload: dict[str, Any], model_key: str) -> dict[str, float | None]:
    if model_key == "yolo_nano":
        return extract_yolo_metrics(payload)
    metrics = payload.get("metrics") or {}
    return {
        "mAP": as_float(metrics.get("mAP")),
        "mAP50": as_float(metrics.get("mAP50")),
        "precision": as_float(metrics.get("precision")),
        "recall": as_float(metrics.get("recall")),
        "f1_score": as_float(metrics.get("f1_score")),
    }


def load_annotation_indexes(annotation_path: Path) -> dict[str, Any]:
    annotation = read_json(annotation_path)
    image_by_id = {int(image["id"]): image for image in annotation.get("images", [])}
    image_id_by_file = {
        str(image["file_name"]): int(image["id"])
        for image in annotation.get("images", [])
    }
    gt_by_key: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    for ann in annotation.get("annotations", []):
        if int(ann.get("iscrowd", 0)) == 1:
            continue
        key = (int(ann["image_id"]), int(ann["category_id"]))
        gt_by_key[key].append({"bbox": [float(v) for v in ann["bbox"]], "matched": False})
    return {
        "annotation": annotation,
        "image_by_id": image_by_id,
        "image_id_by_file": image_id_by_file,
        "gt_by_key": gt_by_key,
    }


def class_maps(config: dict[str, Any]) -> tuple[dict[int, int], dict[int, str]]:
    label_to_category = {
        index + 1: int(item["coco_id"])
        for index, item in enumerate(config["data"]["classes"])
    }
    category_to_name = {
        int(item["coco_id"]): str(item["name"])
        for item in config["data"]["classes"]
    }
    return label_to_category, category_to_name


def normalize_predictions(
    predictions: list[dict[str, Any]],
    model_key: str,
    image_id_by_file: dict[str, int],
) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for item in predictions:
        image_id = item.get("image_id")
        if image_id is None:
            image_name = item.get("image")
            image_id = image_id_by_file.get(str(image_name))
        if image_id is None:
            continue
        labels = [int(label) for label in item.get("labels", [])]
        if model_key == "yolo_nano":
            labels = [label + 1 for label in labels]
        normalized.append(
            {
                "image_id": int(image_id),
                "image": item.get("image"),
                "boxes_xyxy": item.get("boxes_xyxy", []),
                "labels": labels,
                "scores": item.get("scores", []),
                "total_predictions": item.get("total_predictions", len(labels)),
            }
        )
    return normalized


def load_run_predictions(
    payload: dict[str, Any],
    model_key: str,
    image_id_by_file: dict[str, int],
) -> list[dict[str, Any]]:
    prediction_path = payload.get("predictions_path")
    if not prediction_path:
        return []
    path = PROJECT_ROOT / str(prediction_path)
    if not path.exists():
        return []
    predictions_payload = read_json(path)
    return normalize_predictions(
        predictions=predictions_payload.get("predictions", []),
        model_key=model_key,
        image_id_by_file=image_id_by_file,
    )


def box_iou_xywh(left: list[float], right: list[float]) -> float:
    left_x1, left_y1, left_w, left_h = left
    right_x1, right_y1, right_w, right_h = right
    left_x2 = left_x1 + left_w
    left_y2 = left_y1 + left_h
    right_x2 = right_x1 + right_w
    right_y2 = right_y1 + right_h
    inter_x1 = max(left_x1, right_x1)
    inter_y1 = max(left_y1, right_y1)
    inter_x2 = min(left_x2, right_x2)
    inter_y2 = min(left_y2, right_y2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    intersection = inter_w * inter_h
    union = left_w * left_h + right_w * right_h - intersection
    return intersection / union if union > 0 else 0.0


def prediction_results(
    predictions: list[dict[str, Any]],
    label_to_category: dict[int, int],
    min_score: float = 0.0,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in predictions:
        for box, label, score in zip(
            item.get("boxes_xyxy", []),
            item.get("labels", []),
            item.get("scores", []),
        ):
            score_value = float(score)
            label_value = int(label)
            if score_value < min_score or label_value not in label_to_category:
                continue
            xywh = xyxy_to_xywh([float(value) for value in box])
            if xywh[2] <= 0.0 or xywh[3] <= 0.0:
                continue
            rows.append(
                {
                    "image_id": int(item["image_id"]),
                    "category_id": label_to_category[label_value],
                    "bbox": xywh,
                    "score": score_value,
                }
            )
    return rows


def match_errors(
    predictions: list[dict[str, Any]],
    gt_by_key_source: dict[tuple[int, int], list[dict[str, Any]]],
    label_to_category: dict[int, int],
    category_to_name: dict[int, str],
    iou_threshold: float = 0.5,
) -> list[dict[str, Any]]:
    gt_by_key = {
        key: [{"bbox": item["bbox"], "matched": False} for item in values]
        for key, values in gt_by_key_source.items()
    }
    stats: dict[int, dict[str, int]] = defaultdict(
        lambda: {"true_positives": 0, "false_positives": 0, "false_negatives": 0}
    )

    for pred in sorted(
        prediction_results(predictions, label_to_category),
        key=lambda item: float(item.get("score", 0.0)),
        reverse=True,
    ):
        category_id = int(pred["category_id"])
        key = (int(pred["image_id"]), category_id)
        candidates = gt_by_key.get(key, [])
        best_iou = 0.0
        best_index = -1
        for index, candidate in enumerate(candidates):
            if candidate["matched"]:
                continue
            iou = box_iou_xywh(pred["bbox"], candidate["bbox"])
            if iou > best_iou:
                best_iou = iou
                best_index = index
        if best_index >= 0 and best_iou >= iou_threshold:
            candidates[best_index]["matched"] = True
            stats[category_id]["true_positives"] += 1
        else:
            stats[category_id]["false_positives"] += 1

    for (_image_id, category_id), candidates in gt_by_key.items():
        stats[category_id]["false_negatives"] += sum(
            1 for candidate in candidates if not candidate["matched"]
        )

    rows = []
    for category_id in sorted(category_to_name):
        row = stats[category_id]
        tp = row["true_positives"]
        fp = row["false_positives"]
        fn = row["false_negatives"]
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append(
            {
                "class": category_to_name[category_id],
                "category_id": category_id,
                "true_positives": tp,
                "false_positives": fp,
                "false_negatives": fn,
                "precision_iou50": precision,
                "recall_iou50": recall,
                "f1_iou50": f1,
            }
        )
    return rows


def analyze_logs(
    config: dict[str, Any],
    annotation_path: Path,
    logs_dir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    indexes = load_annotation_indexes(annotation_path)
    label_to_category, category_to_name = class_maps(config)
    settings_rows: list[dict[str, Any]] = []
    metrics_rows: list[dict[str, Any]] = []
    error_rows: list[dict[str, Any]] = []
    predictions_by_run: dict[str, list[dict[str, Any]]] = {}

    for path in sorted(logs_dir.glob("*.json")):
        if path.stem.startswith("smoke_") or path.stem.endswith("_test_metrics"):
            continue
        payload = read_json(path)
        run_name = str(payload.get("run_name", path.stem))
        model_key = model_key_from_payload(path, payload)
        if experiment_name(run_name) == "other":
            continue

        train_loss, val_loss = extract_losses(payload)
        run_config = payload.get("run_config") or {}
        model_config = config.get("model_configs", {}).get(model_key, {})
        logged_metrics = extract_logged_metrics(payload, model_key)
        predictions = load_run_predictions(payload, model_key, indexes["image_id_by_file"])
        predictions_by_run[run_name] = predictions
        recomputed_metrics: dict[str, float] = {}
        if predictions and evaluate_coco_predictions is not None:
            try:
                recomputed_metrics = evaluate_coco_predictions(
                    annotation_path=annotation_path,
                    predictions=predictions,
                    category_id_by_label=label_to_category,
                )
            except Exception as exc:
                print(f"warning: could not recompute metrics for {run_name}: {exc}")
        elif predictions:
            print(
                "warning: pycocotools is unavailable; "
                f"COCO mAP was not recomputed for {run_name}"
            )

        metrics = {
            key: logged_metrics.get(key)
            if logged_metrics.get(key) is not None
            else recomputed_metrics.get(key)
            for key in ("mAP", "mAP50", "precision", "recall", "f1_score")
        }
        if run_name == "ssdlite_baseline_3epochs" and recomputed_metrics:
            metrics.update(
                {
                    "mAP": recomputed_metrics.get("mAP"),
                    "mAP50": recomputed_metrics.get("mAP50"),
                    "precision": recomputed_metrics.get("precision"),
                    "recall": recomputed_metrics.get("recall"),
                    "f1_score": recomputed_metrics.get("f1_score"),
                }
            )

        inference = payload.get("inference") or {}
        settings_rows.append(
            {
                "run_name": run_name,
                "experiment": experiment_name(run_name),
                "model": model_key,
                "model_display": MODEL_LABELS.get(model_key, model_key),
                "epochs": payload.get("epochs")
                or run_config.get("epochs")
                or (last_history_item(payload) or {}).get("epoch")
                or model_config.get("epochs"),
                "batch_size": payload.get("batch_size")
                or run_config.get("batch_size")
                or model_config.get("batch_size"),
                "image_size": payload.get("image_size")
                or run_config.get("image_size")
                or model_config.get("image_size"),
                "learning_rate": payload.get("learning_rate")
                or run_config.get("learning_rate")
                or (payload.get("model_info") or {}).get("learning_rate")
                or model_config.get("learning_rate"),
                "freeze_backbone": run_config.get(
                    "freeze_backbone",
                    model_config.get("freeze_backbone"),
                ),
                "pretrained": run_config.get(
                    "pretrained",
                    model_config.get("pretrained", bool(payload.get("weights"))),
                ),
                "optimizer": infer_optimizer(model_key),
                "device": payload.get("device")
                or run_config.get("device")
                or model_config.get("device", "cpu"),
                "log_path": path.relative_to(PROJECT_ROOT).as_posix(),
            }
        )

        metrics_rows.append(
            {
                "run_name": run_name,
                "experiment": experiment_name(run_name),
                "model": model_key,
                "model_display": MODEL_LABELS.get(model_key, model_key),
                "train_loss": train_loss,
                "val_loss": val_loss,
                "mAP": metrics.get("mAP"),
                "mAP50": metrics.get("mAP50"),
                "precision": metrics.get("precision"),
                "recall": metrics.get("recall"),
                "f1_score": metrics.get("f1_score"),
                "inference_time_seconds": as_float(inference.get("avg_inference_time_seconds")),
                "avg_predictions_per_image": as_float(inference.get("avg_predictions_per_image")),
                "total_predictions": as_float(inference.get("total_predictions")),
                "coco_detections": recomputed_metrics.get("coco_detections")
                if recomputed_metrics
                else None,
                "true_positives": recomputed_metrics.get("true_positives")
                if recomputed_metrics
                else (payload.get("metrics") or {}).get("true_positives"),
                "false_positives": recomputed_metrics.get("false_positives")
                if recomputed_metrics
                else (payload.get("metrics") or {}).get("false_positives"),
                "false_negatives": recomputed_metrics.get("false_negatives")
                if recomputed_metrics
                else (payload.get("metrics") or {}).get("false_negatives"),
            }
        )

        for row in match_errors(
            predictions=predictions,
            gt_by_key_source=indexes["gt_by_key"],
            label_to_category=label_to_category,
            category_to_name=category_to_name,
        ):
            row = {"run_name": run_name, "model": model_key, **row}
            error_rows.append(row)

    return settings_rows, metrics_rows, error_rows, predictions_by_run


def plot_or_note(path: Path, title: str, message: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.axis("off")
    ax.set_title(title)
    ax.text(0.5, 0.5, message, ha="center", va="center", wrap=True)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def baseline_rows(metrics_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_run = {row["run_name"]: row for row in metrics_rows}
    ordered = [by_run[name] for name in BASELINE_ORDER if name in by_run]
    remaining = [
        row
        for row in metrics_rows
        if row.get("experiment") == "baseline" and row["run_name"] not in by_run
    ]
    return ordered + remaining


def bar_plot(
    rows: list[dict[str, Any]],
    metric: str,
    path: Path,
    title: str,
    ylabel: str,
) -> None:
    rows = [row for row in rows if as_float(row.get(metric)) is not None]
    if not rows:
        plot_or_note(path, title, f"No data for {metric} yet.")
        return
    labels = [str(row["model_display"]) for row in rows]
    values = [float(row[metric]) for row in rows]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(labels, values, color="#4C78A8")
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def speed_quality_plot(rows: list[dict[str, Any]], path: Path) -> None:
    rows = [
        row
        for row in rows
        if as_float(row.get("mAP")) is not None
        and as_float(row.get("inference_time_seconds")) is not None
    ]
    if not rows:
        plot_or_note(path, "Speed vs quality", "No complete mAP and inference data yet.")
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    for row in rows:
        ax.scatter(
            float(row["inference_time_seconds"]),
            float(row["mAP"]),
            s=80,
            label=row["model_display"],
        )
        ax.annotate(row["model_display"], (float(row["inference_time_seconds"]), float(row["mAP"])))
    ax.set_title("Speed vs quality")
    ax.set_xlabel("Inference time, s/image")
    ax.set_ylabel("mAP50-95")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def loss_curves(logs_dir: Path, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    plotted = False
    for log_path in sorted(logs_dir.glob("*.json")):
        if log_path.stem.startswith("smoke_") or log_path.stem.endswith("_test_metrics"):
            continue
        payload = read_json(log_path)
        run_name = str(payload.get("run_name", log_path.stem))
        history = payload.get("history") or []
        if history:
            epochs = [int(item["epoch"]) for item in history]
            train_losses = [float(item["train"]["total_loss"]) for item in history]
            val_losses = [float(item["val"]["total_loss"]) for item in history]
            ax.plot(epochs, train_losses, marker="o", label=f"{run_name} train")
            ax.plot(epochs, val_losses, marker="x", linestyle="--", label=f"{run_name} val")
            plotted = True
            continue

        train_results_dir = payload.get("train_results_dir")
        results_csv = PROJECT_ROOT / str(train_results_dir or "") / "results.csv"
        if results_csv.exists():
            with results_csv.open("r", encoding="utf-8", newline="") as file:
                reader = csv.DictReader(file)
                epochs: list[int] = []
                losses: list[float] = []
                for row in reader:
                    epochs.append(int(float(row.get("epoch", len(epochs)))))
                    for key in ("train/box_loss", "val/box_loss"):
                        value = as_float(row.get(key))
                        if value is not None:
                            losses.append(value)
                            break
                if epochs and losses:
                    ax.plot(epochs[: len(losses)], losses, marker="o", label=f"{run_name} box")
                    plotted = True
    if not plotted:
        plt.close(fig)
        plot_or_note(path, "Loss curves", "No loss history is available yet.")
        return
    ax.set_title("Loss curves")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def hyperparameter_plot(
    rows: list[dict[str, Any]],
    experiment: str,
    metric: str,
    path: Path,
    title: str,
) -> None:
    selected = [
        row
        for row in rows
        if row.get("experiment") in {"baseline", experiment}
        and as_float(row.get(metric)) is not None
    ]
    if len(selected) < 2 or not any(row.get("experiment") == experiment for row in selected):
        plot_or_note(path, title, f"Run {experiment} first to complete this plot.")
        return
    fig, ax = plt.subplots(figsize=(9, 5))
    for model in sorted({row["model"] for row in selected}):
        model_rows = [row for row in selected if row["model"] == model]
        model_rows.sort(key=lambda row: 0 if row["experiment"] == "baseline" else 1)
        labels = [row["experiment"] for row in model_rows]
        values = [float(row[metric]) for row in model_rows]
        ax.plot(labels, values, marker="o", label=MODEL_LABELS.get(model, model))
    ax.set_title(title)
    ax.set_ylabel(metric)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def draw_box(draw: ImageDraw.ImageDraw, box: list[float], color: str, label: str) -> None:
    x1, y1, x2, y2 = box
    draw.rectangle((x1, y1, x2, y2), outline=color, width=3)
    if label:
        text_box = draw.textbbox((x1, y1), label)
        draw.rectangle(text_box, fill=color)
        draw.text((x1, y1), label, fill="white")


def prediction_examples(
    config: dict[str, Any],
    annotation_path: Path,
    predictions_by_run: dict[str, list[dict[str, Any]]],
    output_dir: Path,
    max_images: int = 5,
    score_threshold: float = 0.25,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    indexes = load_annotation_indexes(annotation_path)
    _, category_to_name = class_maps(config)
    label_to_category, _ = class_maps(config)
    selected_images = sorted(indexes["image_by_id"].values(), key=lambda item: int(item["id"]))[:max_images]
    images_dir = PROJECT_ROOT / config["data"]["processed_dataset_dir"] / "images" / "val"
    predictions_by_run_and_image = {
        run_name: {item["image_id"]: item for item in predictions}
        for run_name, predictions in predictions_by_run.items()
    }

    for run_name in sorted(predictions_by_run_and_image):
        for image_info in selected_images:
            image_path = images_dir / image_info["file_name"]
            if not image_path.exists():
                continue
            image = Image.open(image_path).convert("RGB")
            draw = ImageDraw.Draw(image)
            image_id = int(image_info["id"])
            for ann in indexes["annotation"].get("annotations", []):
                if int(ann["image_id"]) != image_id:
                    continue
                x, y, w, h = [float(v) for v in ann["bbox"]]
                name = category_to_name.get(int(ann["category_id"]), str(ann["category_id"]))
                draw_box(draw, [x, y, x + w, y + h], "#2E7D32", f"gt {name}")

            prediction = predictions_by_run_and_image[run_name].get(image_id, {})
            for box, label, score in zip(
                prediction.get("boxes_xyxy", []),
                prediction.get("labels", []),
                prediction.get("scores", []),
            ):
                if float(score) < score_threshold:
                    continue
                category_id = label_to_category.get(int(label))
                name = category_to_name.get(category_id, str(label))
                draw_box(
                    draw,
                    [float(value) for value in box],
                    "#C62828",
                    f"{name} {float(score):.2f}",
                )
            image.save(output_dir / f"{run_name}_{image_info['file_name']}")


def create_plots(
    logs_dir: Path,
    output_dir: Path,
    metrics_rows: list[dict[str, Any]],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    base_rows = baseline_rows(metrics_rows)
    loss_curves(logs_dir, output_dir / "loss_curves.png")
    bar_plot(base_rows, "mAP", output_dir / "baseline_map_comparison.png", "Baseline mAP", "mAP50-95")
    bar_plot(base_rows, "f1_score", output_dir / "baseline_f1_comparison.png", "Baseline F1", "F1")
    bar_plot(
        base_rows,
        "inference_time_seconds",
        output_dir / "baseline_inference_time.png",
        "Baseline inference time",
        "s/image",
    )
    hyperparameter_plot(metrics_rows, "exp1_epochs", "mAP", output_dir / "quality_vs_epochs.png", "Quality vs epochs")
    hyperparameter_plot(
        metrics_rows,
        "exp2_low_lr",
        "mAP",
        output_dir / "quality_vs_learning_rate.png",
        "Quality vs learning rate",
    )
    hyperparameter_plot(
        metrics_rows,
        "exp3_img256",
        "mAP",
        output_dir / "quality_vs_image_size.png",
        "Quality vs image size",
    )
    speed_quality_plot(base_rows, output_dir / "speed_vs_quality.png")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze training experiments.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--logs-dir", default="results/logs")
    parser.add_argument("--output-dir", default="results/experiment_analysis")
    parser.add_argument(
        "--plots-dir",
        default=None,
        help="Directory for PNG plots and prediction examples. Defaults to paths.plots_dir.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = PROJECT_ROOT / args.config
    config = read_config(config_path)
    logs_dir = PROJECT_ROOT / args.logs_dir
    output_dir = PROJECT_ROOT / args.output_dir
    plots_dir = PROJECT_ROOT / (
        args.plots_dir or config.get("paths", {}).get("plots_dir", "results/plots")
    )
    annotation_path = (
        PROJECT_ROOT
        / config["data"]["processed_annotations_dir"]
        / config["data"]["val"]["output_annotation_file"]
    )

    settings_rows, metrics_rows, error_rows, predictions_by_run = analyze_logs(
        config=config,
        annotation_path=annotation_path,
        logs_dir=logs_dir,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "training_settings.csv", settings_rows)
    write_csv(output_dir / "metrics_summary.csv", metrics_rows)
    write_csv(output_dir / "error_analysis.csv", error_rows)
    write_json(output_dir / "metrics_summary.json", metrics_rows)
    create_plots(logs_dir, plots_dir, metrics_rows)
    prediction_examples(
        config=config,
        annotation_path=annotation_path,
        predictions_by_run=predictions_by_run,
        output_dir=plots_dir / "prediction_examples",
    )

    print(f"training settings -> {output_dir / 'training_settings.csv'}")
    print(f"metrics summary -> {output_dir / 'metrics_summary.csv'}")
    print(f"error analysis -> {output_dir / 'error_analysis.csv'}")
    print(f"plots -> {plots_dir}")
    print(f"prediction examples -> {plots_dir / 'prediction_examples'}")


if __name__ == "__main__":
    main()
