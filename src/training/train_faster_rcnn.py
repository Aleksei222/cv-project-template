"""Train and validate the Faster R-CNN baseline on COCO Traffic."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import torch

try:
    from .train_ssdlite import (
        PROJECT_ROOT,
        build_ssdlite_dataloader,
        project_relative,
        read_yaml_config,
        resolve_device,
        run_inference,
        set_seed,
        train_one_epoch,
        validate_loss,
        write_history_csv,
        write_json,
    )
except ImportError:
    import sys

    PROJECT_ROOT = Path(__file__).resolve().parents[2]
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    from src.dataset.ssdlite_adapter import build_ssdlite_dataloader
    from src.training.train_ssdlite import (
        project_relative,
        read_yaml_config,
        resolve_device,
        run_inference,
        set_seed,
        train_one_epoch,
        validate_loss,
        write_history_csv,
        write_json,
    )

from src.models.faster_rcnn import (
    FasterRCNNConfig,
    build_faster_rcnn_model,
    build_faster_rcnn_optimizer,
    get_faster_rcnn_model_info,
)
from src.evaluation.coco_metrics import evaluate_split_predictions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the Faster R-CNN baseline.")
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
    model_config_raw = config.get("model_configs", {}).get("faster_rcnn", {})
    epochs = int(args.epochs or model_config_raw.get("epochs") or training_config.get("epochs", 1))
    batch_size = int(args.batch_size or model_config_raw.get("batch_size") or training_config.get("batch_size", 1))
    image_size = int(args.image_size or model_config_raw.get("image_size") or config["data"].get("image_size", 320))
    learning_rate = float(args.lr or model_config_raw.get("learning_rate") or training_config.get("learning_rate", 1e-4))
    device = resolve_device(str(args.device or model_config_raw.get("device") or training_config.get("device", "cpu")))
    run_name = args.run_name or model_config_raw.get("run_name") or time.strftime("faster_rcnn_%Y%m%d_%H%M%S")
    augment_train = bool(model_config_raw.get("augment_train", True)) and not args.no_augment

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

    model_config = FasterRCNNConfig(
        pretrained=bool(model_config_raw.get("pretrained", True)),
        freeze_backbone=bool(model_config_raw.get("freeze_backbone", True)),
        image_size=image_size,
        score_thresh=float(model_config_raw.get("score_thresh", 0.05)),
        detections_per_img=int(model_config_raw.get("detections_per_img", 100)),
        learning_rate=learning_rate,
    )
    model = build_faster_rcnn_model(model_config).to(device)
    optimizer = build_faster_rcnn_optimizer(model, model_config)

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
        history.append({"epoch": epoch, "train": train_metrics, "val": val_metrics})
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
            "model_info": get_faster_rcnn_model_info(model),
            "history": history,
            "run_config": {
                "model": "fasterrcnn_mobilenet_v3_large_fpn",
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
            "model_info": get_faster_rcnn_model_info(model),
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
