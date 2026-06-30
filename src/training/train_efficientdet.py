"""Train and validate EfficientDet-D0 on COCO Traffic."""

from __future__ import annotations

import argparse
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch

try:
    from .train_ssdlite import (
        PROJECT_ROOT,
        mean,
        project_relative,
        read_yaml_config,
        resolve_device,
        set_seed,
        write_history_csv,
        write_json,
    )
except ImportError:
    import sys

    PROJECT_ROOT = Path(__file__).resolve().parents[2]
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    from src.training.train_ssdlite import (
        mean,
        project_relative,
        read_yaml_config,
        resolve_device,
        set_seed,
        write_history_csv,
        write_json,
    )

from src.dataset.efficientdet_adapter import build_efficientdet_dataloader
from src.evaluation.coco_metrics import evaluate_split_predictions
from src.models.efficientdet import (
    EfficientDetConfig,
    build_efficientdet_optimizer,
    build_efficientdet_predict_model,
    build_efficientdet_train_model,
    get_efficientdet_model_info,
    load_train_weights_into_predict_model,
)


def move_target_to_device(
    target: dict[str, torch.Tensor],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    return {key: value.to(device) for key, value in target.items()}


def parse_effdet_loss(output: Any) -> tuple[torch.Tensor, dict[str, float]]:
    if isinstance(output, dict):
        loss = output["loss"] if "loss" in output else sum(
            value for value in output.values() if torch.is_tensor(value)
        )
        components = {
            key: float(value.detach().cpu())
            for key, value in output.items()
            if torch.is_tensor(value)
        }
        return loss, components
    if torch.is_tensor(output):
        return output, {"loss": float(output.detach().cpu())}
    raise TypeError(f"Unsupported EfficientDet output type: {type(output)!r}")


def train_one_epoch(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    max_batches: int | None = None,
) -> dict[str, Any]:
    model.train()
    total_losses: list[float] = []
    component_losses: dict[str, list[float]] = defaultdict(list)
    started_at = time.perf_counter()

    for batch_index, (images, target, _metadata) in enumerate(dataloader, start=1):
        if max_batches is not None and batch_index > max_batches:
            break

        images = images.to(device)
        target = move_target_to_device(target, device)
        optimizer.zero_grad(set_to_none=True)
        output = model(images, target)
        loss, components = parse_effdet_loss(output)
        loss.backward()
        optimizer.step()

        total_losses.append(float(loss.detach().cpu()))
        for key, value in components.items():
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
    total_losses: list[float] = []
    component_losses: dict[str, list[float]] = defaultdict(list)
    started_at = time.perf_counter()

    for batch_index, (images, target, _metadata) in enumerate(dataloader, start=1):
        if max_batches is not None and batch_index > max_batches:
            break
        images = images.to(device)
        target = move_target_to_device(target, device)
        output = model(images, target)
        loss, components = parse_effdet_loss(output)
        total_losses.append(float(loss.detach().cpu()))
        for key, value in components.items():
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
    total_seconds = 0.0

    for batch_index, (images, _target, metadata) in enumerate(dataloader, start=1):
        if max_batches is not None and batch_index > max_batches:
            break
        images = images.to(device)
        started_at = time.perf_counter()
        outputs = model(images)
        total_seconds += time.perf_counter() - started_at
        outputs = outputs.detach().cpu()

        for index, meta in enumerate(metadata):
            detections = outputs[index]
            if detections.numel() == 0:
                boxes = torch.empty((0, 4))
                scores = torch.empty((0,))
                labels = torch.empty((0,), dtype=torch.int64)
            else:
                keep = detections[:, 4] > 0
                detections = detections[keep][:max_predictions_per_image]
                boxes = detections[:, :4]
                scores = detections[:, 4]
                labels = detections[:, 5].to(torch.int64)

            image_count += 1
            prediction_count += int(len(scores))
            predictions.append(
                {
                    "image_id": int(meta["image_id"]),
                    "boxes_xyxy": boxes.tolist(),
                    "labels": labels.tolist(),
                    "scores": scores.tolist(),
                    "stored_predictions": int(len(scores)),
                    "total_predictions": int(len(scores)),
                }
            )

    return {
        "images": image_count,
        "total_predictions": prediction_count,
        "avg_predictions_per_image": prediction_count / image_count
        if image_count
        else 0.0,
        "avg_inference_time_seconds": total_seconds / image_count
        if image_count
        else 0.0,
        "predictions": predictions,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train EfficientDet-D0 baseline.")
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
    parser.add_argument("--no-pretrained", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = read_yaml_config(args.config)
    seed = int(config["project"].get("seed", 42))
    set_seed(seed)

    training_config = config.get("training", {})
    model_config_raw = config.get("model_configs", {}).get("efficientdet", {})
    epochs = int(args.epochs or model_config_raw.get("epochs") or training_config.get("epochs", 1))
    batch_size = int(args.batch_size or model_config_raw.get("batch_size") or training_config.get("batch_size", 1))
    image_size = int(args.image_size or model_config_raw.get("image_size") or config["data"].get("image_size", 320))
    learning_rate = float(args.lr or model_config_raw.get("learning_rate") or training_config.get("learning_rate", 1e-4))
    device = resolve_device(str(args.device or model_config_raw.get("device") or training_config.get("device", "cpu")))
    run_name = args.run_name or model_config_raw.get("run_name") or time.strftime("efficientdet_%Y%m%d_%H%M%S")
    augment_train = bool(model_config_raw.get("augment_train", True)) and not args.no_augment

    train_loader = build_efficientdet_dataloader(
        config_path=args.config,
        split="train",
        batch_size=batch_size,
        image_size=image_size,
        augment=augment_train,
    )
    val_loader = build_efficientdet_dataloader(
        config_path=args.config,
        split="val",
        batch_size=batch_size,
        image_size=image_size,
        shuffle=False,
        augment=False,
    )

    model_config = EfficientDetConfig(
        name=str(model_config_raw.get("name", "tf_efficientdet_d0")),
        pretrained=bool(model_config_raw.get("pretrained", True)) and not args.no_pretrained,
        freeze_backbone=bool(model_config_raw.get("freeze_backbone", True)),
        image_size=image_size,
        score_thresh=float(model_config_raw.get("score_thresh", 0.05)),
        max_detections=int(model_config_raw.get("max_detections", 100)),
        learning_rate=learning_rate,
    )
    model = build_efficientdet_train_model(model_config).to(device)
    optimizer = build_efficientdet_optimizer(model, model_config)

    history: list[dict[str, Any]] = []
    for epoch in range(1, epochs + 1):
        train_metrics = train_one_epoch(model, train_loader, optimizer, device, args.max_train_batches)
        val_metrics = validate_loss(model, val_loader, device, args.max_val_batches)
        history.append({"epoch": epoch, "train": train_metrics, "val": val_metrics})
        print(
            f"epoch {epoch}/{epochs} | "
            f"train_loss={train_metrics['total_loss']:.4f} | "
            f"val_loss={val_metrics['total_loss']:.4f}"
        )

    predict_model = build_efficientdet_predict_model(model_config).to(device)
    load_train_weights_into_predict_model(model, predict_model)
    inference_metrics = run_inference(
        predict_model,
        val_loader,
        device,
        args.max_inference_batches,
        max_predictions_per_image=model_config.max_detections,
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

    raw_model = getattr(model, "model", model)
    torch.save(
        {
            "model_state_dict": raw_model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "model_info": get_efficientdet_model_info(model),
            "history": history,
            "run_config": {
                "model": model_config.name,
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
            "model_info": get_efficientdet_model_info(model),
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
