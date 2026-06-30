"""Project entry point following the coursework run scenario.

Examples:
    python main.py --model ssdlite
    python main.py --model faster_rcnn
    python main.py --model yolo
    python main.py --model efficientdet
    python main.py --model detr
    python main.py --model detr --config exp1
    python main.py --model all
    python main.py --model all --stage test
    python main.py --model yolo --stage test
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default.yaml"

MODEL_SCRIPTS = {
    "ssdlite": PROJECT_ROOT / "src" / "training" / "train_ssdlite.py",
    "faster_rcnn": PROJECT_ROOT / "src" / "training" / "train_faster_rcnn.py",
    "yolo_nano": PROJECT_ROOT / "src" / "training" / "train_yolo_nano.py",
    "efficientdet": PROJECT_ROOT / "src" / "training" / "train_efficientdet.py",
    "detr": PROJECT_ROOT / "src" / "training" / "train_detr.py",
}
MODEL_ALIASES = {
    "yolo": "yolo_nano",
}
TEST_EVALUATION_SCRIPT = PROJECT_ROOT / "src" / "evaluation" / "evaluate_test.py"


def resolve_config_path(config: str | Path | None = None) -> Path:
    if config is None:
        return DEFAULT_CONFIG_PATH

    config_path = Path(config)
    if config_path.suffix == "":
        config_path = PROJECT_ROOT / "configs" / f"{config_path.name}.yaml"
    elif not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path

    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")
    return config_path


def load_config(config_path: Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def ensure_result_dirs(config: dict[str, Any]) -> None:
    for path in config.get("paths", {}).values():
        (PROJECT_ROOT / path).mkdir(parents=True, exist_ok=True)
    (PROJECT_ROOT / "results" / "checkpoints").mkdir(parents=True, exist_ok=True)
    (PROJECT_ROOT / "results" / "ultralytics").mkdir(parents=True, exist_ok=True)


def print_project_status(config: dict[str, Any], config_path: Path) -> None:
    project = config["project"]
    data = config["data"]
    classes = [item["name"] for item in data["classes"]]
    metrics = config["evaluation"]["metrics"]

    print(f"Project: {project['name']}")
    print(f"Task: {project['task']}")
    print(f"Dataset: {data['dataset']}")
    print(f"Config: {config_path.relative_to(PROJECT_ROOT)}")
    print(f"Classes: {', '.join(classes)}")
    print(f"Trainable models: {', '.join(MODEL_SCRIPTS)}")
    print(f"Metrics: {', '.join(metrics)}")
    print()

    processed_annotations_dir = PROJECT_ROOT / data["processed_annotations_dir"]
    for split in ("train", "val", "test"):
        split_config = data[split]
        output_path = processed_annotations_dir / split_config["output_annotation_file"]
        status = "ready" if output_path.exists() else "missing"
        max_images = split_config.get("max_images") or "all matching images"
        print(f"{split}: {output_path} ({status}, max_images={max_images})")

    print()
    print("Training commands:")
    print("  python main.py --model ssdlite")
    print("  python main.py --model faster_rcnn")
    print("  python main.py --model yolo")
    print("  python main.py --model efficientdet")
    print("  python main.py --model detr")
    print("  python main.py --model detr --config exp1")
    print("  python main.py --model all")
    print()
    print("Final evaluation and analysis commands:")
    print("  python main.py --model all --stage test")
    print("  python src/evaluation/analyze_experiments.py")
    print("  python src/utils/plot_hyperparameter_effects.py")
    print("  python src/utils/plot_loss_curves_by_model.py")


def normalize_model_name(model_name: str) -> str:
    return MODEL_ALIASES.get(model_name, model_name)


def run_python_script(script_path: Path, config_path: Path) -> None:
    subprocess.run(
        [sys.executable, str(script_path), "--config", str(config_path)],
        cwd=PROJECT_ROOT,
        check=True,
    )


def run_test_evaluation(
    model_name: str,
    config_path: Path,
    selection: str,
    max_batches: int | None = None,
    max_images: int | None = None,
    dry_run: bool = False,
) -> None:
    normalized_name = normalize_model_name(model_name)
    if normalized_name != "all" and normalized_name not in MODEL_SCRIPTS:
        raise ValueError(f"Unsupported model: {model_name}")

    command = [
        sys.executable,
        str(TEST_EVALUATION_SCRIPT),
        "--config",
        str(config_path),
        "--model",
        normalized_name,
        "--selection",
        selection,
    ]
    if max_batches is not None:
        command.extend(["--max-batches", str(max_batches)])
    if max_images is not None:
        command.extend(["--max-images", str(max_images)])

    print("\n=== Test evaluation ===")
    print(f"Using config: {config_path.relative_to(PROJECT_ROOT)}")
    print(f"Selection: {selection}")
    print("Command:")
    print("  " + " ".join(command))
    if not dry_run:
        subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def run_training(model_name: str, config_path: Path, dry_run: bool = False) -> None:
    normalized_name = normalize_model_name(model_name)
    if normalized_name not in MODEL_SCRIPTS:
        raise ValueError(f"Unsupported model: {model_name}")

    script_path = MODEL_SCRIPTS[normalized_name]
    print(f"\n=== Training {normalized_name} ===")
    print(f"Using config: {config_path.relative_to(PROJECT_ROOT)}")
    print(f"Script: {script_path.relative_to(PROJECT_ROOT)}")
    if not dry_run:
        run_python_script(script_path, config_path)


def update_summary() -> None:
    summary_script = PROJECT_ROOT / "src" / "evaluation" / "summarize_runs.py"
    if not summary_script.exists():
        return
    print("\n=== Updating results summary ===")
    subprocess.run([sys.executable, str(summary_script)], cwd=PROJECT_ROOT, check=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train project models using configs/default.yaml.",
    )
    parser.add_argument(
        "--model",
        choices=(
            "status",
            "ssdlite",
            "faster_rcnn",
            "yolo",
            "yolo_nano",
            "efficientdet",
            "detr",
            "all",
        ),
        default="status",
        help="Model to train. Use 'yolo' as an alias for 'yolo_nano'.",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Config name or path. Examples: exp1, configs/exp1.yaml.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print resolved training commands without running training.",
    )
    parser.add_argument(
        "--stage",
        choices=("train", "test"),
        default="train",
        help="Run training or final test evaluation.",
    )
    parser.add_argument(
        "--selection",
        choices=("best-per-model", "baseline", "all-runs"),
        default="best-per-model",
        help="Run selection strategy for --stage test.",
    )
    parser.add_argument(
        "--max-batches",
        type=int,
        default=None,
        help="Limit non-YOLO test inference batches for smoke tests.",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=None,
        help="Limit YOLO test inference images for smoke tests.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = resolve_config_path(args.config)
    config = load_config(config_path)
    ensure_result_dirs(config)

    if args.model == "status":
        print_project_status(config, config_path)
        return

    if args.stage == "test":
        run_test_evaluation(
            model_name=args.model,
            config_path=config_path,
            selection=args.selection,
            max_batches=args.max_batches,
            max_images=args.max_images,
            dry_run=args.dry_run,
        )
        return

    models_to_run = list(MODEL_SCRIPTS) if args.model == "all" else [args.model]
    for model_name in models_to_run:
        run_training(model_name, config_path, dry_run=args.dry_run)
    if not args.dry_run:
        update_summary()


if __name__ == "__main__":
    main()
