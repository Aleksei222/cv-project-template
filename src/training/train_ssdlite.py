"""Train and validate the SSDLite baseline on the COCO Traffic subset."""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset.ssdlite_adapter import build_ssdlite_dataloader
from src.evaluation.coco_metrics import evaluate_split_predictions
from src.models.ssdlite import (
    SSDLiteConfig,
    build_ssdlite_model,
    build_ssdlite_optimizer,
    get_ssdlite_model_info,
)


def read_yaml_config(path: str | Path) -> dict[str, Any]:
    import yaml

    with Path(path).open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(False)


def move_targets_to_device(
    targets: list[dict[str, torch.Tensor]],
    device: torch.device,
) -> list[dict[str, torch.Tensor]]:
    return [
        {key: value.to(device) for key, value in target.items()}
        for target in targets
    ]


def loss_dict_to_float(loss_dict: dict[str, torch.Tensor]) -> dict[str, float]:
    return {key: float(value.detach().cpu()) for key, value in loss_dict.items()}


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def set_batchnorm_eval(model: torch.nn.Module) -> None:
    """Keep BatchNorm stable for CPU training with batch size 1-2."""

    for module in model.modules():
        if isinstance(module, torch.nn.BatchNorm2d):
            module.eval()


def train_one_epoch(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    max_batches: int | None = None,
) -> dict[str, Any]:
    model.train()
    set_batchnorm_eval(model)
    total_losses: list[float] = []
    component_losses: dict[str, list[float]] = defaultdict(list)
    started_at = time.perf_counter()

    for batch_index, (images, targets) in enumerate(dataloader, start=1):
        if max_batches is not None and batch_index > max_batches:
            break

        images = [image.to(device) for image in images]
        targets = move_targets_to_device(targets, device)

        optimizer.zero_grad(set_to_none=True)
        loss_dict = model(images, targets)
        total_loss = sum(loss for loss in loss_dict.values())
        total_loss.backward()
        optimizer.step()

        total_losses.append(float(total_loss.detach().cpu()))
        for key, value in loss_dict_to_float(loss_dict).items():
            component_losses[key].append(value)

    return {
        "total_loss": mean(total_losses),
        "loss_components": {
            key: mean(values) for key, values in sorted(component_losses.items())
        },
        "batches": len(total_losses),
        "seconds": time.perf_counter() - started_at,
    }


@torch.no_grad()
def validate_loss(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
    max_batches: int | None = None,
) -> dict[str, Any]:
    was_training = model.training
    model.train()
    set_batchnorm_eval(model)
    total_losses: list[float] = []
    component_losses: dict[str, list[float]] = defaultdict(list)
    started_at = time.perf_counter()

    for batch_index, (images, targets) in enumerate(dataloader, start=1):
        if max_batches is not None and batch_index > max_batches:
            break

        images = [image.to(device) for image in images]
        targets = move_targets_to_device(targets, device)
        loss_dict = model(images, targets)
        total_loss = sum(loss for loss in loss_dict.values())

        total_losses.append(float(total_loss.detach().cpu()))
        for key, value in loss_dict_to_float(loss_dict).items():
            component_losses[key].append(value)

    if not was_training:
        model.eval()

    return {
        "total_loss": mean(total_losses),
        "loss_components": {
            key: mean(values) for key, values in sorted(component_losses.items())
        },
        "batches": len(total_losses),
        "seconds": time.perf_counter() - started_at,
    }


@torch.no_grad()
def run_inference(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
    max_batches: int | None = None,
    max_predictions_per_image: int = 50,
) -> dict[str, Any]:
    model.eval()
    predictions: list[dict[str, Any]] = []
    image_count = 0
    prediction_count = 0
    total_inference_seconds = 0.0

    for batch_index, (images, targets) in enumerate(dataloader, start=1):
        if max_batches is not None and batch_index > max_batches:
            break

        images = [image.to(device) for image in images]
        started_at = time.perf_counter()
        outputs = model(images)
        total_inference_seconds += time.perf_counter() - started_at

        for target, output in zip(targets, outputs):
            image_id = int(target["image_id"].item())
            boxes = output["boxes"].detach().cpu()
            labels = output["labels"].detach().cpu()
            scores = output["scores"].detach().cpu()
            keep_count = min(len(scores), max_predictions_per_image)
            prediction_count += int(len(scores))
            image_count += 1
            predictions.append(
                {
                    "image_id": image_id,
                    "boxes_xyxy": boxes[:keep_count].tolist(),
                    "labels": labels[:keep_count].tolist(),
                    "scores": scores[:keep_count].tolist(),
                    "stored_predictions": keep_count,
                    "total_predictions": int(len(scores)),
                }
            )

    average_time = total_inference_seconds / image_count if image_count else 0.0
    return {
        "images": image_count,
        "total_predictions": prediction_count,
        "avg_predictions_per_image": prediction_count / image_count
        if image_count
        else 0.0,
        "avg_inference_time_seconds": average_time,
        "predictions": predictions,
    }


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)


def write_history_csv(path: Path, history: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "epoch",
        "train_total_loss",
        "val_total_loss",
        "train_batches",
        "val_batches",
        "train_seconds",
        "val_seconds",
    ]
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for item in history:
            writer.writerow(
                {
                    "epoch": item["epoch"],
                    "train_total_loss": item["train"]["total_loss"],
                    "val_total_loss": item["val"]["total_loss"],
                    "train_batches": item["train"]["batches"],
                    "val_batches": item["val"]["batches"],
                    "train_seconds": item["train"]["seconds"],
                    "val_seconds": item["val"]["seconds"],
                }
            )


def project_relative(path: Path) -> str:
    try:
        return path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def resolve_device(requested_device: str) -> torch.device:
    if requested_device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested_device)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the SSDLite baseline.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--image-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-val-batches", type=int, default=None)
    parser.add_argument("--max-inference-batches", type=int, default=None)
    parser.add_argument("--no-augment", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = read_yaml_config(args.config)
    seed = int(config["project"].get("seed", 42))
    set_seed(seed)

    training_config = config.get("training", {})
    ssdlite_config = config.get("model_configs", {}).get("ssdlite", {})
    epochs = int(args.epochs or ssdlite_config.get("epochs") or training_config.get("epochs", 1))
    batch_size = int(args.batch_size or ssdlite_config.get("batch_size") or training_config.get("batch_size", 2))
    image_size = int(
        args.image_size
        or ssdlite_config.get("image_size")
        or config.get("data", {}).get("image_size", 320)
    )
    learning_rate = float(args.lr or ssdlite_config.get("learning_rate") or training_config.get("learning_rate", 1e-4))
    requested_device = args.device or ssdlite_config.get("device") or training_config.get("device", "cpu")
    device = resolve_device(str(requested_device))
    run_name = args.run_name or ssdlite_config.get("run_name") or time.strftime("ssdlite_%Y%m%d_%H%M%S")
    augment_train = bool(ssdlite_config.get("augment_train", True)) and not args.no_augment

    train_loader = build_ssdlite_dataloader(
        config_path=args.config,
        split="train",
        batch_size=batch_size,
        image_size=image_size,
        augment=augment_train,
    )
    val_loader = build_ssdlite_dataloader(
        config_path=args.config,
        split="val",
        batch_size=batch_size,
        image_size=image_size,
        shuffle=False,
        augment=False,
    )

    model_config = SSDLiteConfig(
        pretrained=bool(ssdlite_config.get("pretrained", True)),
        freeze_backbone=bool(ssdlite_config.get("freeze_backbone", True)),
        score_thresh=float(ssdlite_config.get("score_thresh", 0.05)),
        detections_per_img=int(ssdlite_config.get("detections_per_img", 100)),
        topk_candidates=int(ssdlite_config.get("topk_candidates", 400)),
        learning_rate=learning_rate,
    )
    model = build_ssdlite_model(model_config).to(device)
    optimizer = build_ssdlite_optimizer(model, model_config)

    history: list[dict[str, Any]] = []
    for epoch in range(1, epochs + 1):
        train_metrics = train_one_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            device=device,
            max_batches=args.max_train_batches,
        )
        val_metrics = validate_loss(
            model=model,
            dataloader=val_loader,
            device=device,
            max_batches=args.max_val_batches,
        )
        history.append(
            {
                "epoch": epoch,
                "train": train_metrics,
                "val": val_metrics,
            }
        )
        print(
            f"epoch {epoch}/{epochs} | "
            f"train_loss={train_metrics['total_loss']:.4f} | "
            f"val_loss={val_metrics['total_loss']:.4f}"
        )

    inference_metrics = run_inference(
        model=model,
        dataloader=val_loader,
        device=device,
        max_batches=args.max_inference_batches,
    )
    eval_metrics = evaluate_split_predictions(
        config_path=args.config,
        split="val",
        predictions=inference_metrics["predictions"],
        min_score=model_config.score_thresh,
    )

    checkpoints_dir = PROJECT_ROOT / "results" / "checkpoints"
    logs_dir = PROJECT_ROOT / "results" / "logs"
    predictions_dir = PROJECT_ROOT / "results" / "predictions"
    checkpoint_path = checkpoints_dir / f"{run_name}.pt"
    summary_path = logs_dir / f"{run_name}.json"
    csv_path = logs_dir / f"{run_name}.csv"
    predictions_path = predictions_dir / f"{run_name}_val_predictions.json"

    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "model_info": get_ssdlite_model_info(model),
            "history": history,
            "run_config": {
                "model": "ssdlite320_mobilenet_v3_large",
                "seed": seed,
                "epochs": epochs,
                "batch_size": batch_size,
                "learning_rate": learning_rate,
                "image_size": image_size,
                "device": str(device),
                "pretrained": model_config.pretrained,
                "freeze_backbone": model_config.freeze_backbone,
                "augment_train": augment_train,
            },
        },
        checkpoint_path,
    )

    write_json(
        summary_path,
        {
            "run_name": run_name,
            "checkpoint_path": project_relative(checkpoint_path),
            "predictions_path": project_relative(predictions_path),
            "model_info": get_ssdlite_model_info(model),
            "history": history,
            "metrics": eval_metrics,
            "inference": {
                key: value
                for key, value in inference_metrics.items()
                if key != "predictions"
            },
        },
    )
    write_history_csv(csv_path, history)
    write_json(
        predictions_path,
        {
            "run_name": run_name,
            "split": "val",
            "predictions": inference_metrics["predictions"],
        },
    )

    print(f"checkpoint -> {checkpoint_path}")
    print(f"log json -> {summary_path}")
    print(f"log csv -> {csv_path}")
    print(f"predictions -> {predictions_path}")


if __name__ == "__main__":
    main()
