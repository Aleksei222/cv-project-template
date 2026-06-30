"""Run final test evaluation for trained model checkpoints.

This script does not train models. It loads saved checkpoints, runs inference on
the COCO Traffic test split, saves ``*_test_predictions.json`` files, computes
COCO-style metrics, and writes summary CSV/JSON artifacts.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset.coco_reader import read_config, resolve_split_paths
from src.dataset.detr_adapter import build_detr_dataloader, build_detr_processor
from src.dataset.efficientdet_adapter import build_efficientdet_dataloader
from src.dataset.ssdlite_adapter import build_ssdlite_dataloader
from src.evaluation.coco_metrics import evaluate_split_predictions
from src.evaluation.summarize_runs import summarize_runs
from src.models.detr import DETRConfig, build_detr_model
from src.models.efficientdet import EfficientDetConfig, build_efficientdet_predict_model
from src.models.faster_rcnn import FasterRCNNConfig, build_faster_rcnn_model
from src.models.ssdlite import SSDLiteConfig, build_ssdlite_model
from src.training.train_detr import run_inference as run_detr_inference
from src.training.train_efficientdet import run_inference as run_efficientdet_inference
from src.training.train_ssdlite import (
    project_relative,
    resolve_device,
    run_inference as run_torchvision_inference,
    write_json,
)
from src.training.train_yolo_nano import run_yolo_inference


MODEL_ORDER = ("ssdlite", "faster_rcnn", "yolo_nano", "efficientdet", "detr")
MODEL_ALIASES = {"yolo": "yolo_nano"}


@dataclass(frozen=True)
class RunRecord:
    run_name: str
    model: str
    experiment: str
    log_path: Path
    checkpoint_path: Path
    payload: dict[str, Any]
    val_mAP: float | None
    val_precision: float | None
    val_recall: float | None
    val_f1_score: float | None
    val_inference_time_seconds: float | None


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def as_float(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def normalize_model_name(model: str) -> str:
    return MODEL_ALIASES.get(model, model)


def resolve_project_path(path: str | Path | None) -> Path | None:
    if path in (None, ""):
        return None
    resolved = Path(path)
    if not resolved.is_absolute():
        resolved = PROJECT_ROOT / resolved
    return resolved


def resolve_config_path(config: str | Path) -> Path:
    config_path = Path(config)
    if config_path.suffix == "":
        config_path = PROJECT_ROOT / "configs" / f"{config_path.name}.yaml"
    elif not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    return config_path


def experiment_from_run_name(run_name: str) -> str:
    if "_exp1_" in run_name or run_name.endswith("_exp1_epochs"):
        return "exp1_epochs"
    if "_exp2_" in run_name or run_name.endswith("_exp2_low_lr"):
        return "exp2_low_lr"
    if "_exp3_" in run_name or run_name.endswith("_exp3_img256"):
        return "exp3_img256"
    if "baseline" in run_name:
        return "baseline"
    return "other"


def model_from_payload(path: Path, payload: dict[str, Any]) -> str:
    model = str(payload.get("model") or "")
    if model in MODEL_ORDER:
        return model

    run_name = str(payload.get("run_name") or path.stem)
    for candidate in MODEL_ORDER:
        if run_name.startswith(candidate):
            return candidate

    model_info_name = str(payload.get("model_info", {}).get("model") or "").lower()
    if "ssdlite" in model_info_name:
        return "ssdlite"
    if "fasterrcnn" in model_info_name or "faster_rcnn" in model_info_name:
        return "faster_rcnn"
    if "efficientdet" in model_info_name:
        return "efficientdet"
    if "detr" in model_info_name:
        return "detr"
    return ""


def extract_yolo_val_metrics(payload: dict[str, Any]) -> dict[str, float | None]:
    eval_metrics = payload.get("metrics") or {}
    val_metrics = payload.get("val_metrics") or {}
    precision = as_float(eval_metrics.get("precision")) or as_float(
        val_metrics.get("metrics/precision(B)")
    )
    recall = as_float(eval_metrics.get("recall")) or as_float(
        val_metrics.get("metrics/recall(B)")
    )
    f1_score = as_float(eval_metrics.get("f1_score"))
    if f1_score is None and precision is not None and recall is not None:
        f1_score = (
            2.0 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
    return {
        "mAP": as_float(eval_metrics.get("mAP"))
        or as_float(val_metrics.get("metrics/mAP50-95(B)")),
        "precision": precision,
        "recall": recall,
        "f1_score": f1_score,
    }


def extract_val_metrics(payload: dict[str, Any], model: str) -> dict[str, float | None]:
    if model == "yolo_nano":
        return extract_yolo_val_metrics(payload)
    metrics = payload.get("metrics") or {}
    return {
        "mAP": as_float(metrics.get("mAP")),
        "precision": as_float(metrics.get("precision")),
        "recall": as_float(metrics.get("recall")),
        "f1_score": as_float(metrics.get("f1_score")),
    }


def collect_run_records(logs_dir: Path) -> list[RunRecord]:
    records: list[RunRecord] = []
    for path in sorted(logs_dir.glob("*.json")):
        if path.stem.startswith("smoke") or path.stem.endswith("_test_metrics"):
            continue

        payload = read_json(path)
        run_name = str(payload.get("run_name") or path.stem)
        model = model_from_payload(path, payload)
        if model not in MODEL_ORDER:
            continue

        checkpoint_path = resolve_project_path(payload.get("checkpoint_path"))
        if checkpoint_path is None:
            checkpoint_path = PROJECT_ROOT / "results" / "checkpoints" / f"{run_name}.pt"
            if model == "yolo_nano":
                checkpoint_path = (
                    PROJECT_ROOT / "results" / "checkpoints" / f"{run_name}_best.pt"
                )

        val_metrics = extract_val_metrics(payload, model)
        records.append(
            RunRecord(
                run_name=run_name,
                model=model,
                experiment=experiment_from_run_name(run_name),
                log_path=path,
                checkpoint_path=checkpoint_path,
                payload=payload,
                val_mAP=val_metrics["mAP"],
                val_precision=val_metrics["precision"],
                val_recall=val_metrics["recall"],
                val_f1_score=val_metrics["f1_score"],
                val_inference_time_seconds=as_float(
                    payload.get("inference", {}).get("avg_inference_time_seconds")
                ),
            )
        )
    return records


def selection_key(record: RunRecord) -> tuple[float, float, float]:
    map_value = record.val_mAP if record.val_mAP is not None else -1.0
    f1_value = record.val_f1_score if record.val_f1_score is not None else -1.0
    inference_time = (
        record.val_inference_time_seconds
        if record.val_inference_time_seconds is not None
        else float("inf")
    )
    return map_value, f1_value, -inference_time


def select_records(
    records: list[RunRecord],
    model: str,
    selection: str,
) -> list[RunRecord]:
    model = normalize_model_name(model)
    allowed_models = set(MODEL_ORDER if model == "all" else (model,))
    filtered = [
        record
        for record in records
        if record.model in allowed_models and record.experiment != "other"
    ]

    if selection == "all-runs":
        return sorted(filtered, key=lambda record: (MODEL_ORDER.index(record.model), record.run_name))

    if selection == "baseline":
        selected = [record for record in filtered if record.experiment == "baseline"]
        return sorted(selected, key=lambda record: MODEL_ORDER.index(record.model))

    selected: list[RunRecord] = []
    for model_name in MODEL_ORDER:
        candidates = [record for record in filtered if record.model == model_name]
        if candidates:
            selected.append(max(candidates, key=selection_key))
    return selected


def require_checkpoint(record: RunRecord) -> None:
    if not record.checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint for {record.run_name} not found: {record.checkpoint_path}"
        )


def checkpoint_payload(record: RunRecord) -> dict[str, Any]:
    require_checkpoint(record)
    payload = torch.load(record.checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or "model_state_dict" not in payload:
        raise ValueError(f"Unsupported checkpoint format: {record.checkpoint_path}")
    return payload


def run_config_from_checkpoint(checkpoint: dict[str, Any]) -> dict[str, Any]:
    run_config = checkpoint.get("run_config") or {}
    return run_config if isinstance(run_config, dict) else {}


def write_predictions(
    path: Path,
    record: RunRecord,
    predictions: list[dict[str, Any]],
) -> None:
    write_json(
        path,
        {
            "run_name": record.run_name,
            "model": record.model,
            "split": "test",
            "checkpoint_path": project_relative(record.checkpoint_path),
            "predictions": predictions,
        },
    )


def evaluate_ssdlite(
    record: RunRecord,
    config_path: Path,
    config: dict[str, Any],
    max_batches: int | None,
) -> dict[str, Any]:
    checkpoint = checkpoint_payload(record)
    run_config = run_config_from_checkpoint(checkpoint)
    model_config_raw = config.get("model_configs", {}).get("ssdlite", {})
    image_size = int(run_config.get("image_size") or model_config_raw.get("image_size") or 320)
    batch_size = int(run_config.get("batch_size") or model_config_raw.get("batch_size") or 1)
    device = resolve_device(str(run_config.get("device") or model_config_raw.get("device") or "cpu"))
    model_config = SSDLiteConfig(
        pretrained=False,
        freeze_backbone=bool(run_config.get("freeze_backbone", True)),
        score_thresh=float(model_config_raw.get("score_thresh", 0.05)),
        detections_per_img=int(model_config_raw.get("detections_per_img", 100)),
        topk_candidates=int(model_config_raw.get("topk_candidates", 400)),
    )
    model = build_ssdlite_model(model_config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    dataloader = build_ssdlite_dataloader(
        config_path=config_path,
        split="test",
        batch_size=batch_size,
        image_size=image_size,
        shuffle=False,
        augment=False,
    )
    return run_torchvision_inference(
        model=model,
        dataloader=dataloader,
        device=device,
        max_batches=max_batches,
        max_predictions_per_image=model_config.detections_per_img,
    )


def evaluate_faster_rcnn(
    record: RunRecord,
    config_path: Path,
    config: dict[str, Any],
    max_batches: int | None,
) -> dict[str, Any]:
    checkpoint = checkpoint_payload(record)
    run_config = run_config_from_checkpoint(checkpoint)
    model_config_raw = config.get("model_configs", {}).get("faster_rcnn", {})
    image_size = int(run_config.get("image_size") or model_config_raw.get("image_size") or 320)
    batch_size = int(run_config.get("batch_size") or model_config_raw.get("batch_size") or 1)
    device = resolve_device(str(run_config.get("device") or model_config_raw.get("device") or "cpu"))
    model_config = FasterRCNNConfig(
        pretrained=False,
        freeze_backbone=bool(run_config.get("freeze_backbone", True)),
        image_size=image_size,
        score_thresh=float(model_config_raw.get("score_thresh", 0.05)),
        detections_per_img=int(model_config_raw.get("detections_per_img", 100)),
    )
    model = build_faster_rcnn_model(model_config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    dataloader = build_ssdlite_dataloader(
        config_path=config_path,
        split="test",
        batch_size=batch_size,
        image_size=image_size,
        shuffle=False,
        augment=False,
    )
    return run_torchvision_inference(
        model=model,
        dataloader=dataloader,
        device=device,
        max_batches=max_batches,
        max_predictions_per_image=model_config.detections_per_img,
    )


def evaluate_efficientdet(
    record: RunRecord,
    config_path: Path,
    config: dict[str, Any],
    max_batches: int | None,
) -> dict[str, Any]:
    checkpoint = checkpoint_payload(record)
    run_config = run_config_from_checkpoint(checkpoint)
    model_config_raw = config.get("model_configs", {}).get("efficientdet", {})
    image_size = int(run_config.get("image_size") or model_config_raw.get("image_size") or 320)
    batch_size = int(run_config.get("batch_size") or model_config_raw.get("batch_size") or 1)
    device = resolve_device(str(run_config.get("device") or model_config_raw.get("device") or "cpu"))
    model_config = EfficientDetConfig(
        name=str(run_config.get("model") or model_config_raw.get("name") or "tf_efficientdet_d0"),
        pretrained=False,
        freeze_backbone=bool(run_config.get("freeze_backbone", True)),
        image_size=image_size,
        score_thresh=float(model_config_raw.get("score_thresh", 0.05)),
        max_detections=int(model_config_raw.get("max_detections", 100)),
    )
    model = build_efficientdet_predict_model(model_config)
    target = getattr(model, "model", model)
    target.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    dataloader = build_efficientdet_dataloader(
        config_path=config_path,
        split="test",
        batch_size=batch_size,
        image_size=image_size,
        shuffle=False,
        augment=False,
    )
    return run_efficientdet_inference(
        model=model,
        dataloader=dataloader,
        device=device,
        max_batches=max_batches,
        max_predictions_per_image=model_config.max_detections,
    )


def evaluate_detr(
    record: RunRecord,
    config_path: Path,
    config: dict[str, Any],
    max_batches: int | None,
) -> dict[str, Any]:
    checkpoint = checkpoint_payload(record)
    run_config = run_config_from_checkpoint(checkpoint)
    model_config_raw = config.get("model_configs", {}).get("detr", {})
    model_name = str(run_config.get("model") or model_config_raw.get("model_name") or "facebook/detr-resnet-50")
    image_size = int(run_config.get("image_size") or model_config_raw.get("image_size") or 320)
    batch_size = int(run_config.get("batch_size") or model_config_raw.get("batch_size") or 1)
    device = resolve_device(str(run_config.get("device") or model_config_raw.get("device") or "cpu"))
    score_thresh = float(model_config_raw.get("score_thresh", 0.05))
    processor = build_detr_processor(model_name=model_name, image_size=image_size)
    model_config = DETRConfig(
        model_name=model_name,
        pretrained=False,
        freeze_backbone=bool(run_config.get("freeze_backbone", True)),
        freeze_encoder=bool(run_config.get("freeze_encoder", False)),
        image_size=image_size,
        score_thresh=score_thresh,
    )
    model = build_detr_model(model_config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    dataloader = build_detr_dataloader(
        config_path=config_path,
        split="test",
        batch_size=batch_size,
        image_size=image_size,
        model_name=model_name,
        processor=processor,
        shuffle=False,
    )
    return run_detr_inference(
        model=model,
        processor=processor,
        dataloader=dataloader,
        device=device,
        score_thresh=score_thresh,
        max_batches=max_batches,
    )


def test_image_id_by_file(config: dict[str, Any]) -> dict[str, int]:
    paths = resolve_split_paths(config, "test")
    annotation = read_json(paths.annotation_path)
    return {
        str(image["file_name"]): int(image["id"])
        for image in annotation.get("images", [])
    }


def normalize_yolo_predictions(
    predictions: list[dict[str, Any]],
    image_id_by_file: dict[str, int],
) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for item in predictions:
        image_name = str(item.get("image") or "")
        image_id = image_id_by_file.get(image_name)
        if image_id is None:
            continue
        labels = [int(label) + 1 for label in item.get("labels", [])]
        normalized.append(
            {
                "image_id": image_id,
                "image": image_name,
                "boxes_xyxy": item.get("boxes_xyxy", []),
                "labels": labels,
                "scores": item.get("scores", []),
                "stored_predictions": int(item.get("stored_predictions", len(labels))),
                "total_predictions": int(item.get("total_predictions", len(labels))),
            }
        )
    return normalized


def evaluate_yolo(
    record: RunRecord,
    config: dict[str, Any],
    max_images: int | None,
) -> dict[str, Any]:
    require_checkpoint(record)
    from ultralytics import YOLO

    model_config_raw = config.get("model_configs", {}).get("yolo_nano", {})
    image_size = int(record.payload.get("image_size") or model_config_raw.get("image_size") or 320)
    device = str(record.payload.get("device") or model_config_raw.get("device") or "cpu")
    image_dir = Path(config["data"]["processed_dataset_dir"]) / "images" / "test"
    model = YOLO(str(record.checkpoint_path))
    inference = run_yolo_inference(
        model=model,
        image_dir=image_dir,
        image_size=image_size,
        device=device,
        max_images=max_images,
    )
    inference["predictions"] = normalize_yolo_predictions(
        predictions=inference["predictions"],
        image_id_by_file=test_image_id_by_file(config),
    )
    return inference


def evaluate_record(
    record: RunRecord,
    config_path: Path,
    config: dict[str, Any],
    max_batches: int | None,
    max_images: int | None,
) -> dict[str, Any]:
    if record.model == "ssdlite":
        return evaluate_ssdlite(record, config_path, config, max_batches)
    if record.model == "faster_rcnn":
        return evaluate_faster_rcnn(record, config_path, config, max_batches)
    if record.model == "efficientdet":
        return evaluate_efficientdet(record, config_path, config, max_batches)
    if record.model == "detr":
        return evaluate_detr(record, config_path, config, max_batches)
    if record.model == "yolo_nano":
        return evaluate_yolo(record, config, max_images)
    raise ValueError(f"Unsupported model: {record.model}")


def summary_row(
    record: RunRecord,
    predictions_path: Path,
    metrics: dict[str, float],
    inference: dict[str, Any],
) -> dict[str, Any]:
    return {
        "model": record.model,
        "selected_run_name": record.run_name,
        "experiment": record.experiment,
        "checkpoint_path": project_relative(record.checkpoint_path),
        "val_mAP": record.val_mAP,
        "val_precision": record.val_precision,
        "val_recall": record.val_recall,
        "val_f1_score": record.val_f1_score,
        "test_mAP": metrics.get("mAP"),
        "test_mAP50": metrics.get("mAP50"),
        "test_mAP75": metrics.get("mAP75"),
        "test_precision": metrics.get("precision"),
        "test_recall": metrics.get("recall"),
        "test_f1_score": metrics.get("f1_score"),
        "test_inference_time_seconds": inference.get("avg_inference_time_seconds"),
        "test_avg_predictions_per_image": inference.get("avg_predictions_per_image"),
        "test_total_predictions": inference.get("total_predictions"),
        "test_predictions_path": project_relative(predictions_path),
    }


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_test_summary(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = [
        "model",
        "selected_run_name",
        "experiment",
        "checkpoint_path",
        "val_mAP",
        "val_precision",
        "val_recall",
        "val_f1_score",
        "test_mAP",
        "test_mAP50",
        "test_mAP75",
        "test_precision",
        "test_recall",
        "test_f1_score",
        "test_inference_time_seconds",
        "test_avg_predictions_per_image",
        "test_total_predictions",
        "test_predictions_path",
    ]
    write_csv(path, rows, fieldnames)


def write_combined_summary(
    base_summary_path: Path,
    output_path: Path,
    test_rows: list[dict[str, Any]],
) -> None:
    summarize_runs(output=base_summary_path)
    with base_summary_path.open("r", encoding="utf-8", newline="") as file:
        base_rows = list(csv.DictReader(file))

    test_by_run = {row["selected_run_name"]: row for row in test_rows}
    test_fields = [
        "test_mAP",
        "test_mAP50",
        "test_mAP75",
        "test_precision",
        "test_recall",
        "test_f1_score",
        "test_inference_time_seconds",
        "test_avg_predictions_per_image",
        "test_total_predictions",
        "test_predictions_path",
    ]
    for row in base_rows:
        test_row = test_by_run.get(row.get("run_name", ""))
        for field in test_fields:
            row[field] = "" if test_row is None else test_row.get(field)

    fieldnames = list(base_rows[0]) if base_rows else []
    for field in test_fields:
        if field not in fieldnames:
            fieldnames.append(field)
    write_csv(output_path, base_rows, fieldnames)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate trained runs on test split.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument(
        "--model",
        choices=("all", "ssdlite", "faster_rcnn", "yolo", "yolo_nano", "efficientdet", "detr"),
        default="all",
    )
    parser.add_argument(
        "--selection",
        choices=("best-per-model", "baseline", "all-runs"),
        default="best-per-model",
    )
    parser.add_argument("--logs-dir", default="results/logs")
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--max-images", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = resolve_config_path(args.config)
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {args.config}")

    config = read_config(config_path)
    test_paths = resolve_split_paths(config, "test")
    if not test_paths.annotation_path.exists():
        raise FileNotFoundError(f"Test annotation not found: {test_paths.annotation_path}")
    if not test_paths.image_dir.exists():
        raise FileNotFoundError(f"Test image directory not found: {test_paths.image_dir}")

    logs_dir = resolve_project_path(args.logs_dir)
    if logs_dir is None or not logs_dir.exists():
        raise FileNotFoundError(f"Logs directory not found: {args.logs_dir}")

    records = collect_run_records(logs_dir)
    selected = select_records(records, args.model, args.selection)
    if not selected:
        raise RuntimeError(
            f"No runs selected for model={args.model}, selection={args.selection}"
        )

    predictions_dir = PROJECT_ROOT / "results" / "predictions"
    logs_output_dir = PROJECT_ROOT / "results" / "logs"
    predictions_dir.mkdir(parents=True, exist_ok=True)
    logs_output_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for record in selected:
        print(f"=== Test evaluation: {record.run_name} ({record.model}) ===")
        inference = evaluate_record(
            record=record,
            config_path=config_path,
            config=config,
            max_batches=args.max_batches,
            max_images=args.max_images,
        )
        predictions = inference["predictions"]
        metrics = evaluate_split_predictions(
            config_path=config_path,
            split="test",
            predictions=predictions,
            min_score=0.0,
        )

        predictions_path = predictions_dir / f"{record.run_name}_test_predictions.json"
        metrics_path = logs_output_dir / f"{record.run_name}_test_metrics.json"
        write_predictions(predictions_path, record, predictions)
        write_json(
            metrics_path,
            {
                "run_name": record.run_name,
                "model": record.model,
                "experiment": record.experiment,
                "split": "test",
                "selection": args.selection,
                "checkpoint_path": project_relative(record.checkpoint_path),
                "predictions_path": project_relative(predictions_path),
                "metrics": metrics,
                "inference": {
                    key: value for key, value in inference.items() if key != "predictions"
                },
            },
        )
        row = summary_row(record, predictions_path, metrics, inference)
        rows.append(row)
        print(f"predictions -> {predictions_path}")
        print(f"metrics -> {metrics_path}")
        print(
            "test: "
            f"mAP={metrics['mAP']:.6f}, "
            f"precision={metrics['precision']:.6f}, "
            f"recall={metrics['recall']:.6f}, "
            f"f1={metrics['f1_score']:.6f}"
        )

    summary_path = logs_output_dir / "test_metrics_summary.csv"
    combined_path = logs_output_dir / "model_comparison_summary_with_test.csv"
    write_test_summary(summary_path, rows)
    write_combined_summary(
        base_summary_path=logs_output_dir / "model_comparison_summary.csv",
        output_path=combined_path,
        test_rows=rows,
    )
    print(f"test summary -> {summary_path}")
    print(f"combined summary -> {combined_path}")


if __name__ == "__main__":
    main()
