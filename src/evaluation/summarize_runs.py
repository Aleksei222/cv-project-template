"""Summarize available model run logs into a comparison CSV."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def last_history_item(payload: dict[str, Any]) -> dict[str, Any] | None:
    history = payload.get("history") or []
    return history[-1] if history else None


def summarize_torchvision_run(path: Path, payload: dict[str, Any]) -> dict[str, Any]:
    last = last_history_item(payload)
    model_info = payload.get("model_info", {})
    metrics = payload.get("metrics", {})
    train_loss = last["train"]["total_loss"] if last else None
    val_loss = last["val"]["total_loss"] if last else None
    return {
        "run_name": payload.get("run_name", path.stem),
        "model": model_info.get("model", "unknown"),
        "epochs": last.get("epoch") if last else None,
        "train_loss_or_box_loss": train_loss,
        "val_loss": val_loss,
        "inference_time_seconds": payload.get("inference", {}).get(
            "avg_inference_time_seconds"
        ),
        "mAP": metrics.get("mAP"),
        "precision": metrics.get("precision"),
        "recall": metrics.get("recall"),
        "f1_score": metrics.get("f1_score"),
        "checkpoint_path": payload.get("checkpoint_path"),
        "log_path": path.as_posix(),
    }


def summarize_yolo_run(path: Path, payload: dict[str, Any]) -> dict[str, Any]:
    metrics = payload.get("val_metrics") or {}
    eval_metrics = payload.get("metrics") or {}
    box_loss = metrics.get("val/box_loss") or metrics.get("metrics/mAP50(B)")
    precision = eval_metrics.get("precision") or metrics.get("metrics/precision(B)")
    recall = eval_metrics.get("recall") or metrics.get("metrics/recall(B)")
    f1_score = eval_metrics.get("f1_score")
    if f1_score is None and precision is not None and recall is not None:
        f1_score = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
    return {
        "run_name": payload.get("run_name", path.stem),
        "model": payload.get("model", "yolo_nano"),
        "epochs": payload.get("epochs"),
        "train_loss_or_box_loss": box_loss,
        "val_loss": None,
        "inference_time_seconds": payload.get("inference", {}).get(
            "avg_inference_time_seconds"
        ),
        "mAP": eval_metrics.get("mAP") or metrics.get("metrics/mAP50-95(B)"),
        "precision": precision,
        "recall": recall,
        "f1_score": f1_score,
        "checkpoint_path": payload.get("checkpoint_path"),
        "log_path": path.as_posix(),
    }


def summarize_log(path: Path) -> dict[str, Any] | None:
    payload = read_json(path)
    if payload.get("model") == "yolo_nano":
        return summarize_yolo_run(path, payload)
    if "history" in payload and "model_info" in payload:
        return summarize_torchvision_run(path, payload)
    return None


def summarize_runs(
    logs_dir: str | Path = "results/logs",
    output: str | Path = "results/logs/model_comparison_summary.csv",
) -> list[dict[str, Any]]:
    logs_path = Path(logs_dir)
    rows: list[dict[str, Any]] = []
    for path in sorted(logs_path.glob("*.json")):
        if path.stem.startswith("smoke_") or path.stem.endswith("_test_metrics"):
            continue
        summary = summarize_log(path)
        if summary is not None:
            rows.append(summary)

    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "run_name",
        "model",
        "epochs",
        "train_loss_or_box_loss",
        "val_loss",
        "inference_time_seconds",
        "mAP",
        "precision",
        "recall",
        "f1_score",
        "checkpoint_path",
        "log_path",
    ]
    with output_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize run logs.")
    parser.add_argument("--logs-dir", default="results/logs")
    parser.add_argument("--output", default="results/logs/model_comparison_summary.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = summarize_runs(args.logs_dir, args.output)
    print(f"summary rows: {len(rows)}")
    print(f"summary -> {args.output}")


if __name__ == "__main__":
    main()
