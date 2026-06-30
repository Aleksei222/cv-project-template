"""Build separate loss-curve plots for every model.

The script reads already saved training logs and creates one image per model.
Torch/Torchvision/effdet/DETR logs are read from ``results/logs/*.json``.
Ultralytics YOLO losses are read from ``results/ultralytics/<run>/results.csv``.

No training or metric recomputation is performed.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_ORDER = ("ssdlite", "faster_rcnn", "yolo_nano", "efficientdet", "detr")

MODEL_LABELS = {
    "ssdlite": "SSDLite",
    "faster_rcnn": "Faster R-CNN",
    "yolo_nano": "YOLO Nano",
    "efficientdet": "EfficientDet",
    "detr": "DETR",
}

EXPERIMENT_ORDER = ("baseline", "exp1_epochs", "exp2_low_lr", "exp3_img256")

EXPERIMENT_LABELS = {
    "baseline": "baseline",
    "exp1_epochs": "exp1 epochs",
    "exp2_low_lr": "exp2 low lr",
    "exp3_img256": "exp3 img256",
}

EXPERIMENT_COLORS = {
    "baseline": "#1f77b4",
    "exp1_epochs": "#2ca02c",
    "exp2_low_lr": "#ff7f0e",
    "exp3_img256": "#9467bd",
}

SPLIT_STYLES = {
    "train": {"linestyle": "-", "marker": "o"},
    "val": {"linestyle": "--", "marker": "s"},
}


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "model",
        "run_name",
        "experiment",
        "epoch",
        "split",
        "total_loss",
        "source",
    ]
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def as_float(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def experiment_from_run_name(run_name: str) -> str:
    if "_exp1_" in run_name or run_name.endswith("_exp1_epochs"):
        return "exp1_epochs"
    if "_exp2_" in run_name or run_name.endswith("_exp2_low_lr"):
        return "exp2_low_lr"
    if "_exp3_" in run_name or run_name.endswith("_exp3_img256"):
        return "exp3_img256"
    return "baseline"


def model_from_payload(payload: dict[str, Any], path: Path) -> str:
    model = str(payload.get("model") or "")
    if model in MODEL_ORDER:
        return model

    run_name = str(payload.get("run_name") or path.stem)
    for candidate in MODEL_ORDER:
        if run_name.startswith(candidate):
            return candidate

    model_info_name = str(payload.get("model_info", {}).get("model") or "")
    if "ssdlite" in model_info_name:
        return "ssdlite"
    if "fasterrcnn" in model_info_name or "faster_rcnn" in model_info_name:
        return "faster_rcnn"
    if "efficientdet" in model_info_name:
        return "efficientdet"
    if "detr" in model_info_name:
        return "detr"

    return ""


def torch_loss_rows(
    payload: dict[str, Any],
    path: Path,
    model: str,
    run_name: str,
    experiment: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in payload.get("history", []):
        epoch = item.get("epoch")
        for split in ("train", "val"):
            split_payload = item.get(split, {})
            total_loss = as_float(split_payload.get("total_loss"))
            if total_loss is None:
                continue
            rows.append(
                {
                    "model": model,
                    "run_name": run_name,
                    "experiment": experiment,
                    "epoch": epoch,
                    "split": split,
                    "total_loss": total_loss,
                    "source": str(path.relative_to(PROJECT_ROOT)),
                }
            )
    return rows


def sum_yolo_loss(row: dict[str, str], prefix: str) -> float | None:
    parts = [
        as_float(row.get(f"{prefix}/box_loss")),
        as_float(row.get(f"{prefix}/cls_loss")),
        as_float(row.get(f"{prefix}/dfl_loss")),
    ]
    if any(part is None for part in parts):
        return None
    return float(sum(part for part in parts if part is not None))


def yolo_loss_rows(
    payload: dict[str, Any],
    model: str,
    run_name: str,
    experiment: str,
) -> list[dict[str, Any]]:
    results_dir = payload.get("train_results_dir")
    if not results_dir:
        return []

    results_csv = PROJECT_ROOT / str(results_dir) / "results.csv"
    if not results_csv.exists():
        return []

    rows: list[dict[str, Any]] = []
    with results_csv.open("r", encoding="utf-8", newline="") as file:
        for item in csv.DictReader(file):
            epoch_value = item.get("epoch")
            epoch = int(float(epoch_value)) if epoch_value not in (None, "") else None
            for split, prefix in (("train", "train"), ("val", "val")):
                total_loss = sum_yolo_loss(item, prefix)
                if total_loss is None:
                    continue
                rows.append(
                    {
                        "model": model,
                        "run_name": run_name,
                        "experiment": experiment,
                        "epoch": epoch,
                        "split": split,
                        "total_loss": total_loss,
                        "source": str(results_csv.relative_to(PROJECT_ROOT)),
                    }
                )
    return rows


def collect_loss_rows(logs_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(logs_dir.glob("*.json")):
        if path.stem.startswith("smoke"):
            continue

        payload = read_json(path)
        run_name = str(payload.get("run_name") or path.stem)
        model = model_from_payload(payload, path)
        if model not in MODEL_ORDER:
            continue

        experiment = experiment_from_run_name(run_name)
        if model == "yolo_nano":
            rows.extend(yolo_loss_rows(payload, model, run_name, experiment))
        else:
            rows.extend(torch_loss_rows(payload, path, model, run_name, experiment))
    return rows


def sorted_points(rows: list[dict[str, Any]]) -> tuple[list[int], list[float]]:
    cleaned = [
        (int(row["epoch"]), float(row["total_loss"]))
        for row in rows
        if row.get("epoch") not in (None, "")
    ]
    cleaned.sort(key=lambda item: item[0])
    return [item[0] for item in cleaned], [item[1] for item in cleaned]


def plot_no_data(ax: plt.Axes, model: str) -> None:
    ax.text(
        0.5,
        0.5,
        f"No loss data found for {MODEL_LABELS[model]}",
        ha="center",
        va="center",
        fontsize=12,
    )
    ax.set_axis_off()


def plot_model(rows: list[dict[str, Any]], model: str, output_dir: Path, dpi: int) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{model}_loss_curves.png"

    fig, ax = plt.subplots(figsize=(12, 6.5))
    model_rows = [row for row in rows if row["model"] == model]

    if not model_rows:
        plot_no_data(ax, model)
    else:
        for experiment in EXPERIMENT_ORDER:
            experiment_rows = [row for row in model_rows if row["experiment"] == experiment]
            if not experiment_rows:
                continue
            for split in ("train", "val"):
                split_rows = [row for row in experiment_rows if row["split"] == split]
                epochs, losses = sorted_points(split_rows)
                if not epochs:
                    continue

                style = SPLIT_STYLES[split]
                ax.plot(
                    epochs,
                    losses,
                    color=EXPERIMENT_COLORS[experiment],
                    linestyle=style["linestyle"],
                    marker=style["marker"],
                    linewidth=2,
                    markersize=5,
                    label=f"{EXPERIMENT_LABELS[experiment]} {split}",
                )

        ax.set_title(f"{MODEL_LABELS[model]} loss curves", fontsize=14, pad=12)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Total loss")
        ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.35)
        ax.margins(x=0.06, y=0.12)

        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(
                handles,
                labels,
                title="Experiment / split",
                loc="upper left",
                bbox_to_anchor=(1.02, 1.0),
                borderaxespad=0,
                frameon=True,
                fontsize=8,
                title_fontsize=9,
            )

    fig.tight_layout(rect=(0.0, 0.0, 0.76, 1.0))
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create one loss-curve image per model from saved logs."
    )
    parser.add_argument(
        "--logs-dir",
        type=Path,
        default=PROJECT_ROOT / "results" / "logs",
        help="Directory with training JSON logs.",
    )
    parser.add_argument(
        "--plots-dir",
        type=Path,
        default=PROJECT_ROOT / "results" / "plots" / "loss_curves_by_model",
        help="Directory for generated PNG plots.",
    )
    parser.add_argument(
        "--points-csv",
        type=Path,
        default=PROJECT_ROOT
        / "results"
        / "experiment_analysis"
        / "loss_curve_points_by_model.csv",
        help="CSV file with all plotted loss points.",
    )
    parser.add_argument("--dpi", type=int, default=160, help="Output image DPI.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = collect_loss_rows(args.logs_dir)
    write_csv(args.points_csv, rows)

    paths = [plot_model(rows, model, args.plots_dir, args.dpi) for model in MODEL_ORDER]

    print(f"loss points -> {args.points_csv}")
    print("plots:")
    for path in paths:
        print(f"- {path}")


if __name__ == "__main__":
    main()
