"""COCO-style metrics for traffic detection predictions."""

from __future__ import annotations

import contextlib
import io
from pathlib import Path
from typing import Any

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from src.dataset.coco_reader import read_config, resolve_split_paths


def xyxy_to_xywh(box: list[float]) -> list[float]:
    x_min, y_min, x_max, y_max = [float(value) for value in box]
    return [x_min, y_min, max(0.0, x_max - x_min), max(0.0, y_max - y_min)]


def category_id_by_label_from_config(config: dict[str, Any]) -> dict[int, int]:
    return {
        index + 1: int(item["coco_id"])
        for index, item in enumerate(config["data"]["classes"])
    }


def _box_iou_xywh(left: list[float], right: list[float]) -> float:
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
    return intersection / union if union > 0.0 else 0.0


def predictions_to_coco_results(
    predictions: list[dict[str, Any]],
    category_id_by_label: dict[int, int],
    min_score: float = 0.0,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for item in predictions:
        image_id = int(item["image_id"])
        boxes = item.get("boxes_xyxy", [])
        labels = item.get("labels", [])
        scores = item.get("scores", [])
        for box, label, score in zip(boxes, labels, scores):
            score_value = float(score)
            label_value = int(label)
            if score_value < min_score or label_value not in category_id_by_label:
                continue
            xywh = xyxy_to_xywh([float(value) for value in box])
            if xywh[2] <= 0.0 or xywh[3] <= 0.0:
                continue
            results.append(
                {
                    "image_id": image_id,
                    "category_id": category_id_by_label[label_value],
                    "bbox": xywh,
                    "score": score_value,
                }
            )
    return results


def _precision_recall_f1(
    coco_gt: COCO,
    coco_results: list[dict[str, Any]],
    iou_threshold: float,
) -> dict[str, float]:
    gt_by_key: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for annotation in coco_gt.dataset.get("annotations", []):
        if int(annotation.get("iscrowd", 0)) == 1:
            continue
        key = (int(annotation["image_id"]), int(annotation["category_id"]))
        gt_by_key.setdefault(key, []).append(
            {"bbox": [float(v) for v in annotation["bbox"]], "matched": False}
        )

    tp = 0
    fp = 0
    for prediction in sorted(
        coco_results,
        key=lambda item: float(item.get("score", 0.0)),
        reverse=True,
    ):
        key = (int(prediction["image_id"]), int(prediction["category_id"]))
        candidates = gt_by_key.get(key, [])
        best_index = -1
        best_iou = 0.0
        for index, candidate in enumerate(candidates):
            if candidate["matched"]:
                continue
            iou = _box_iou_xywh(prediction["bbox"], candidate["bbox"])
            if iou > best_iou:
                best_iou = iou
                best_index = index
        if best_index >= 0 and best_iou >= iou_threshold:
            candidates[best_index]["matched"] = True
            tp += 1
        else:
            fp += 1

    total_gt = sum(len(items) for items in gt_by_key.values())
    fn = total_gt - tp
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "true_positives": float(tp),
        "false_positives": float(fp),
        "false_negatives": float(fn),
    }


def evaluate_coco_predictions(
    annotation_path: str | Path,
    predictions: list[dict[str, Any]],
    category_id_by_label: dict[int, int],
    min_score: float = 0.0,
    iou_threshold: float = 0.5,
) -> dict[str, float]:
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO(str(annotation_path))
    coco_results = predictions_to_coco_results(
        predictions=predictions,
        category_id_by_label=category_id_by_label,
        min_score=min_score,
    )
    metrics = {
        "mAP": 0.0,
        "mAP50": 0.0,
        "mAP75": 0.0,
        "precision": 0.0,
        "recall": 0.0,
        "f1_score": 0.0,
        "coco_detections": float(len(coco_results)),
    }
    if coco_results:
        with contextlib.redirect_stdout(io.StringIO()):
            coco_dt = coco_gt.loadRes(coco_results)
            coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
            coco_eval.evaluate()
            coco_eval.accumulate()
            coco_eval.summarize()
        metrics.update(
            {
                "mAP": float(coco_eval.stats[0]),
                "mAP50": float(coco_eval.stats[1]),
                "mAP75": float(coco_eval.stats[2]),
            }
        )

    metrics.update(_precision_recall_f1(coco_gt, coco_results, iou_threshold))
    return metrics


def evaluate_split_predictions(
    config_path: str | Path,
    split: str,
    predictions: list[dict[str, Any]],
    min_score: float = 0.0,
    iou_threshold: float = 0.5,
) -> dict[str, float]:
    config = read_config(config_path)
    paths = resolve_split_paths(config, split)
    return evaluate_coco_predictions(
        annotation_path=paths.annotation_path,
        predictions=predictions,
        category_id_by_label=category_id_by_label_from_config(config),
        min_score=min_score,
        iou_threshold=iou_threshold,
    )
