"""Train and validate a YOLO nano baseline with Ultralytics."""

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset.yolo_adapter import export_yolo_dataset


def read_yaml_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def project_relative(path: Path) -> str:
    try:
        return path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)


def write_summary_csv(path: Path, summary: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["key", "value"])
        for key, value in summary.items():
            if isinstance(value, (dict, list)):
                value = json.dumps(value, ensure_ascii=False)
            writer.writerow([key, value])


def load_yolo_model(weights: str, fallback_weights: str):
    from ultralytics import YOLO

    try:
        return YOLO(weights), weights
    except Exception as exc:
        if weights == fallback_weights:
            raise
        print(f"Could not load {weights}: {exc}")
        print(f"Falling back to {fallback_weights}")
        return YOLO(fallback_weights), fallback_weights


def run_yolo_inference(
    model: Any,
    image_dir: Path,
    image_size: int,
    device: str,
    max_images: int | None = None,
) -> dict[str, Any]:
    image_paths = sorted(
        path for path in image_dir.glob("*.jpg") if path.is_file()
    )
    if max_images is not None:
        image_paths = image_paths[:max_images]

    predictions: list[dict[str, Any]] = []
    total_predictions = 0
    total_seconds = 0.0
    for image_path in image_paths:
        started_at = time.perf_counter()
        results = model.predict(
            source=str(image_path),
            imgsz=image_size,
            device=device,
            verbose=False,
            save=False,
        )
        total_seconds += time.perf_counter() - started_at
        result = results[0]
        boxes = result.boxes
        xyxy = boxes.xyxy.cpu().tolist() if boxes is not None else []
        cls = boxes.cls.cpu().int().tolist() if boxes is not None else []
        conf = boxes.conf.cpu().tolist() if boxes is not None else []
        total_predictions += len(xyxy)
        predictions.append(
            {
                "image": image_path.name,
                "boxes_xyxy": xyxy,
                "labels": cls,
                "scores": conf,
                "total_predictions": len(xyxy),
            }
        )

    image_count = len(image_paths)
    return {
        "images": image_count,
        "total_predictions": total_predictions,
        "avg_predictions_per_image": total_predictions / image_count
        if image_count
        else 0.0,
        "avg_inference_time_seconds": total_seconds / image_count
        if image_count
        else 0.0,
        "predictions": predictions,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train YOLO nano on COCO Traffic.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--image-size", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--weights", default=None)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--max-inference-images", type=int, default=None)
    parser.add_argument("--fraction", type=float, default=None)
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-val", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = read_yaml_config(args.config)
    seed = int(config["project"].get("seed", 42))
    set_seed(seed)

    yolo_config = config.get("model_configs", {}).get("yolo_nano", {})
    training_config = config.get("training", {})
    epochs = int(args.epochs or yolo_config.get("epochs") or training_config.get("epochs", 1))
    batch_size = int(args.batch_size or yolo_config.get("batch_size") or training_config.get("batch_size", 1))
    image_size = int(args.image_size or yolo_config.get("image_size") or config["data"].get("image_size", 320))
    device = str(args.device or yolo_config.get("device") or training_config.get("device", "cpu"))
    learning_rate = yolo_config.get("learning_rate")
    learning_rate = float(learning_rate) if learning_rate is not None else None
    weights = str(args.weights or yolo_config.get("weights", "yolo11n.pt"))
    fallback_weights = str(yolo_config.get("fallback_weights", "yolov8n.pt"))
    run_name = args.run_name or yolo_config.get("run_name") or time.strftime("yolo_nano_%Y%m%d_%H%M%S")
    fraction = args.fraction if args.fraction is not None else yolo_config.get("fraction")
    max_inference_images = (
        args.max_inference_images
        if args.max_inference_images is not None
        else yolo_config.get("max_inference_images")
    )
    skip_train = bool(args.skip_train or yolo_config.get("skip_train", False))
    skip_val = bool(args.skip_val or yolo_config.get("skip_val", False))

    export_summary = export_yolo_dataset(args.config, split="all")
    data_yaml = export_summary["data_yaml"]

    model, resolved_weights = load_yolo_model(weights, fallback_weights)
    ultralytics_project = PROJECT_ROOT / "results" / "ultralytics"
    train_seconds = 0.0
    train_results_dir = None
    if not skip_train:
        train_kwargs = {}
        if fraction is not None:
            train_kwargs["fraction"] = fraction
        if learning_rate is not None:
            train_kwargs["lr0"] = learning_rate
        started_at = time.perf_counter()
        train_result = model.train(
            data=data_yaml,
            epochs=epochs,
            imgsz=image_size,
            batch=batch_size,
            device=device,
            project=str(ultralytics_project),
            name=run_name,
            exist_ok=True,
            workers=0,
            seed=seed,
            verbose=True,
            val=not skip_val,
            **train_kwargs,
        )
        train_seconds = time.perf_counter() - started_at
        train_results_dir = getattr(train_result, "save_dir", None)

    val_results = {}
    if not skip_val:
        metrics = model.val(
            data=data_yaml,
            imgsz=image_size,
            batch=batch_size,
            device=device,
            split="val",
            project=str(ultralytics_project),
            name=f"{run_name}_val",
            exist_ok=True,
            verbose=False,
        )
        val_results = getattr(metrics, "results_dict", {})

    val_image_dir = Path(config["data"]["processed_dataset_dir"]) / "images" / "val"
    inference_metrics = run_yolo_inference(
        model=model,
        image_dir=val_image_dir,
        image_size=image_size,
        device=device,
        max_images=max_inference_images,
    )

    logs_dir = PROJECT_ROOT / "results" / "logs"
    checkpoints_dir = PROJECT_ROOT / "results" / "checkpoints"
    predictions_dir = PROJECT_ROOT / "results" / "predictions"
    summary_path = logs_dir / f"{run_name}.json"
    csv_path = logs_dir / f"{run_name}.csv"
    checkpoint_path = checkpoints_dir / f"{run_name}_best.pt"
    predictions_path = predictions_dir / f"{run_name}_val_predictions.json"

    copied_checkpoint_path = None
    if train_results_dir:
        best_weights = Path(train_results_dir) / "weights" / "best.pt"
        if best_weights.exists():
            checkpoints_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(best_weights, checkpoint_path)
            copied_checkpoint_path = checkpoint_path

    summary = {
        "run_name": run_name,
        "model": "yolo_nano",
        "weights": resolved_weights,
        "checkpoint_path": project_relative(copied_checkpoint_path)
        if copied_checkpoint_path
        else None,
        "data_yaml": project_relative(Path(data_yaml)),
        "train_results_dir": project_relative(Path(train_results_dir))
        if train_results_dir
        else None,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "image_size": image_size,
        "device": device,
        "seed": seed,
        "train_seconds": train_seconds,
        "fraction": fraction,
        "skip_train": skip_train,
        "skip_val": skip_val,
        "val_metrics": val_results,
        "inference": {
            key: value
            for key, value in inference_metrics.items()
            if key != "predictions"
        },
        "predictions_path": project_relative(predictions_path),
        "export_summary": export_summary,
    }
    write_json(summary_path, summary)
    write_summary_csv(csv_path, summary)
    write_json(
        predictions_path,
        {
            "run_name": run_name,
            "split": "val",
            "predictions": inference_metrics["predictions"],
        },
    )

    print(f"log json -> {summary_path}")
    print(f"log csv -> {csv_path}")
    print(f"predictions -> {predictions_path}")


if __name__ == "__main__":
    main()
