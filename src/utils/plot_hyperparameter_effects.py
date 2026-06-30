"""Plot quality changes caused by experiment hyperparameters.

This utility reads the experiment summary produced by
``src/evaluation/analyze_experiments.py`` and rebuilds only the three report
plots that show quality dependence on:

* number of epochs;
* learning rate;
* input image size.

It does not recompute COCO metrics and does not train models.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]

EXPERIMENT_CONFIGS = {
    "baseline": "default.yaml",
    "exp1_epochs": "exp1.yaml",
    "exp2_low_lr": "exp2.yaml",
    "exp3_img256": "exp3.yaml",
}

PLOT_SPECS = {
    "epochs": {
        "experiments": ("baseline", "exp1_epochs"),
        "filename": "quality_vs_epochs.png",
        "title": "Quality vs epochs",
        "xlabel": "Epochs",
        "xscale": "linear",
    },
    "learning_rate": {
        "experiments": ("baseline", "exp2_low_lr"),
        "filename": "quality_vs_learning_rate.png",
        "title": "Quality vs learning rate",
        "xlabel": "Learning rate",
        "xscale": "log",
    },
    "image_size": {
        "experiments": ("baseline", "exp3_img256"),
        "filename": "quality_vs_image_size.png",
        "title": "Quality vs image size",
        "xlabel": "Input image size",
        "xscale": "linear",
    },
}

METRIC_LABELS = {
    "mAP": "mAP50-95",
    "mAP50": "mAP50",
    "precision": "Precision",
    "recall": "Recall",
    "f1_score": "F1-score",
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def as_float(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def load_configs(configs_dir: Path) -> dict[str, dict[str, Any]]:
    configs: dict[str, dict[str, Any]] = {}
    for experiment, filename in EXPERIMENT_CONFIGS.items():
        path = configs_dir / filename
        if path.exists():
            configs[experiment] = read_yaml(path)
    return configs


def load_ultralytics_args(run_name: str) -> dict[str, Any]:
    args_path = PROJECT_ROOT / "results" / "ultralytics" / run_name / "args.yaml"
    if not args_path.exists():
        return {}
    return read_yaml(args_path)


def model_config(config: dict[str, Any], model: str) -> dict[str, Any]:
    return config.get("model_configs", {}).get(model, {})


def hyperparameter_from_config(
    experiment: str,
    model: str,
    run_name: str,
    parameter: str,
    configs: dict[str, dict[str, Any]],
) -> float | None:
    if model == "yolo_nano":
        yolo_args = load_ultralytics_args(run_name)
        if parameter == "epochs":
            value = as_float(yolo_args.get("epochs"))
            if value is not None:
                return value
        if parameter == "image_size":
            value = as_float(yolo_args.get("imgsz"))
            if value is not None:
                return value
        if parameter == "learning_rate":
            value = as_float(yolo_args.get("lr0"))
            if value is not None:
                return value

    config = configs.get(experiment)
    if not config:
        return None

    current_model_config = model_config(config, model)
    training_config = config.get("training", {})
    data_config = config.get("data", {})

    if parameter == "epochs":
        return as_float(current_model_config.get("epochs") or training_config.get("epochs"))
    if parameter == "learning_rate":
        return as_float(
            current_model_config.get("learning_rate")
            or training_config.get("learning_rate")
        )
    if parameter == "image_size":
        return as_float(current_model_config.get("image_size") or data_config.get("image_size"))
    raise ValueError(f"Unsupported hyperparameter: {parameter}")


def build_points(
    metrics_rows: list[dict[str, str]],
    configs: dict[str, dict[str, Any]],
    metric: str,
) -> list[dict[str, Any]]:
    points: list[dict[str, Any]] = []
    for row in metrics_rows:
        experiment = row.get("experiment", "")
        if experiment not in EXPERIMENT_CONFIGS:
            continue
        model = row.get("model", "")
        run_name = row.get("run_name", "")
        metric_value = as_float(row.get(metric))
        if metric_value is None:
            continue
        for parameter in PLOT_SPECS:
            value = hyperparameter_from_config(
                experiment=experiment,
                model=model,
                run_name=run_name,
                parameter=parameter,
                configs=configs,
            )
            if value is None:
                continue
            points.append(
                {
                    "experiment": experiment,
                    "model": model,
                    "model_display": row.get("model_display") or model,
                    "run_name": run_name,
                    "parameter": parameter,
                    "parameter_value": value,
                    "metric": metric,
                    "metric_value": metric_value,
                }
            )
    return points


def plot_note(path: Path, title: str, message: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.axis("off")
    ax.set_title(title)
    ax.text(0.5, 0.5, message, ha="center", va="center", wrap=True)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_parameter(
    points: list[dict[str, Any]],
    parameter: str,
    metric: str,
    output_path: Path,
    dpi: int,
) -> None:
    spec = PLOT_SPECS[parameter]
    experiments = set(spec["experiments"])
    selected = [
        point
        for point in points
        if point["parameter"] == parameter and point["experiment"] in experiments
    ]
    if not selected:
        plot_note(
            output_path,
            spec["title"],
            f"No data for {parameter}. Run analyze_experiments.py after training.",
        )
        return

    fig, ax = plt.subplots(figsize=(9, 5.2))
    plotted = False
    for model in sorted({point["model"] for point in selected}):
        model_points = [point for point in selected if point["model"] == model]
        present_experiments = {point["experiment"] for point in model_points}
        if not experiments.issubset(present_experiments):
            continue
        model_points.sort(key=lambda point: float(point["parameter_value"]))
        x_values = [float(point["parameter_value"]) for point in model_points]
        y_values = [float(point["metric_value"]) for point in model_points]
        label = model_points[0]["model_display"]
        ax.plot(x_values, y_values, marker="o", linewidth=2, label=label)
        plotted = True

    if not plotted:
        plt.close(fig)
        plot_note(
            output_path,
            spec["title"],
            f"Missing paired baseline/experiment data for {parameter}.",
        )
        return

    metric_label = METRIC_LABELS.get(metric, metric)
    ax.set_title(spec["title"])
    ax.set_xlabel(spec["xlabel"])
    ax.set_ylabel(metric_label)
    ax.grid(alpha=0.25)
    if spec["xscale"] == "log":
        ax.set_xscale("log")
    ax.legend(fontsize=8)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Rebuild hyperparameter quality plots from experiment CSV files.",
    )
    parser.add_argument(
        "--metrics-csv",
        default="results/experiment_analysis/metrics_summary.csv",
        help="Path to metrics_summary.csv produced by analyze_experiments.py.",
    )
    parser.add_argument(
        "--configs-dir",
        default="configs",
        help="Directory with default.yaml, exp1.yaml, exp2.yaml, exp3.yaml.",
    )
    parser.add_argument(
        "--plots-dir",
        default="results/plots",
        help="Directory where quality_vs_*.png files will be written.",
    )
    parser.add_argument(
        "--points-csv",
        default="results/experiment_analysis/hyperparameter_plot_points.csv",
        help="CSV with plotting points used for audit/debugging.",
    )
    parser.add_argument(
        "--metric",
        default="mAP",
        choices=tuple(METRIC_LABELS),
        help="Quality metric to plot on the Y axis.",
    )
    parser.add_argument("--dpi", type=int, default=160)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metrics_path = PROJECT_ROOT / args.metrics_csv
    configs_dir = PROJECT_ROOT / args.configs_dir
    plots_dir = PROJECT_ROOT / args.plots_dir
    points_path = PROJECT_ROOT / args.points_csv

    metrics_rows = read_csv(metrics_path)
    configs = load_configs(configs_dir)
    points = build_points(metrics_rows=metrics_rows, configs=configs, metric=args.metric)
    write_csv(points_path, points)

    for parameter, spec in PLOT_SPECS.items():
        output_path = plots_dir / spec["filename"]
        plot_parameter(
            points=points,
            parameter=parameter,
            metric=args.metric,
            output_path=output_path,
            dpi=args.dpi,
        )
        print(f"{parameter} plot -> {output_path}")
    print(f"plot points -> {points_path}")


if __name__ == "__main__":
    main()
