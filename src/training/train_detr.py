"""Train and validate DETR on COCO Traffic."""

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

from src.dataset.detr_adapter import build_detr_dataloader, build_detr_processor
from src.evaluation.coco_metrics import evaluate_split_predictions
from src.models.detr import (
    DETRConfig,
    build_detr_model,
    build_detr_optimizer,
    get_detr_model_info,
)


def labels_to_device(labels: list[dict[str, torch.Tensor]], device: torch.device) -> list[dict[str, torch.Tensor]]:
    return [{key: value.to(device) for key, value in label.items()} for label in labels]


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

    for batch_index, batch in enumerate(dataloader, start=1):
        if max_batches is not None and batch_index > max_batches:
            break

        optimizer.zero_grad(set_to_none=True)
        outputs = model(
            pixel_values=batch["pixel_values"].to(device),
            pixel_mask=batch["pixel_mask"].to(device),
            labels=labels_to_device(batch["labels"], device),
        )
        outputs.loss.backward()
        optimizer.step()
        total_losses.append(float(outputs.loss.detach().cpu()))
        for key, value in outputs.loss_dict.items():
            component_losses[key].append(float(value.detach().cpu()))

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

    for batch_index, batch in enumerate(dataloader, start=1):
        if max_batches is not None and batch_index > max_batches:
            break
        outputs = model(
            pixel_values=batch["pixel_values"].to(device),
            pixel_mask=batch["pixel_mask"].to(device),
            labels=labels_to_device(batch["labels"], device),
        )
        total_losses.append(float(outputs.loss.detach().cpu()))
        for key, value in outputs.loss_dict.items():
            component_losses[key].append(float(value.detach().cpu()))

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
    processor: Any,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
    score_thresh: float,
    max_batches: int | None = None,
    max_predictions_per_image: int = 50,
) -> dict[str, Any]:
    model.eval()
    predictions: list[dict[str, Any]] = []
    image_count = 0
    prediction_count = 0
    total_seconds = 0.0

    for batch_index, batch in enumerate(dataloader, start=1):
        if max_batches is not None and batch_index > max_batches:
            break
        pixel_values = batch["pixel_values"].to(device)
        pixel_mask = batch["pixel_mask"].to(device)
        started_at = time.perf_counter()
        outputs = model(pixel_values=pixel_values, pixel_mask=pixel_mask)
        total_seconds += time.perf_counter() - started_at
        target_sizes = torch.tensor(
            [metadata["orig_size"] for metadata in batch["metadata"]],
            dtype=torch.int64,
            device=device,
        )
        processed = processor.post_process_object_detection(
            outputs,
            threshold=score_thresh,
            target_sizes=target_sizes,
        )

        for metadata, result in zip(batch["metadata"], processed):
            scores = result["scores"].detach().cpu()[:max_predictions_per_image]
            labels = result["labels"].detach().cpu().to(torch.int64)[:max_predictions_per_image] + 1
            boxes = result["boxes"].detach().cpu()[:max_predictions_per_image]
            image_count += 1
            prediction_count += int(len(scores))
            predictions.append(
                {
                    "image_id": int(metadata["image_id"]),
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
    parser = argparse.ArgumentParser(description="Train DETR baseline.")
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
    parser.add_argument("--no-pretrained", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = read_yaml_config(args.config)
    seed = int(config["project"].get("seed", 42))
    set_seed(seed)

    training_config = config.get("training", {})
    model_config_raw = config.get("model_configs", {}).get("detr", {})
    model_name = str(model_config_raw.get("model_name", "facebook/detr-resnet-50"))
    epochs = int(args.epochs or model_config_raw.get("epochs") or 1)
    batch_size = int(args.batch_size or model_config_raw.get("batch_size") or training_config.get("batch_size", 1))
    image_size = int(args.image_size or model_config_raw.get("image_size") or config["data"].get("image_size", 320))
    learning_rate = float(args.lr or model_config_raw.get("learning_rate") or 1e-5)
    device = resolve_device(str(args.device or model_config_raw.get("device") or training_config.get("device", "cpu")))
    run_name = args.run_name or model_config_raw.get("run_name") or time.strftime("detr_%Y%m%d_%H%M%S")
    score_thresh = float(model_config_raw.get("score_thresh", 0.05))

    processor = build_detr_processor(model_name=model_name, image_size=image_size)
    train_loader = build_detr_dataloader(
        config_path=args.config,
        split="train",
        batch_size=batch_size,
        model_name=model_name,
        image_size=image_size,
        processor=processor,
    )
    val_loader = build_detr_dataloader(
        config_path=args.config,
        split="val",
        batch_size=batch_size,
        model_name=model_name,
        image_size=image_size,
        processor=processor,
        shuffle=False,
    )

    model_config = DETRConfig(
        model_name=model_name,
        pretrained=bool(model_config_raw.get("pretrained", True)) and not args.no_pretrained,
        freeze_backbone=bool(model_config_raw.get("freeze_backbone", True)),
        freeze_encoder=bool(model_config_raw.get("freeze_encoder", False)),
        image_size=image_size,
        score_thresh=score_thresh,
        learning_rate=learning_rate,
    )
    model = build_detr_model(model_config).to(device)
    optimizer = build_detr_optimizer(model, model_config)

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

    inference_metrics = run_inference(
        model,
        processor,
        val_loader,
        device,
        score_thresh,
        args.max_inference_batches,
    )
    eval_metrics = evaluate_split_predictions(
        config_path=args.config,
        split="val",
        predictions=inference_metrics["predictions"],
        min_score=score_thresh,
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
            "model_info": get_detr_model_info(model),
            "history": history,
            "run_config": {
                "model": model_name,
                "seed": seed,
                "epochs": epochs,
                "batch_size": batch_size,
                "learning_rate": learning_rate,
                "image_size": image_size,
                "device": str(device),
                "pretrained": model_config.pretrained,
                "freeze_backbone": model_config.freeze_backbone,
                "freeze_encoder": model_config.freeze_encoder,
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
            "model_info": get_detr_model_info(model),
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
