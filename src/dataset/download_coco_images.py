"""Download only images referenced by the filtered COCO traffic annotations."""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import yaml


USER_AGENT = "Mozilla/5.0 (compatible; traffic-coco-downloader/1.0)"
SPLITS = ("train", "val", "test")


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)


def annotation_path(config: dict[str, Any], split: str) -> Path:
    data_config = config["data"]
    return (
        Path(data_config["processed_annotations_dir"])
        / data_config[split]["output_annotation_file"]
    )


def image_output_dir(config: dict[str, Any], split: str) -> Path:
    return Path(config["data"]["processed_dataset_dir"]) / "images" / split


def image_url(image: dict[str, Any]) -> str | None:
    return image.get("coco_url") or image.get("flickr_url")


def download_one(
    image: dict[str, Any],
    output_dir: Path,
    overwrite: bool,
    timeout: int,
    retries: int,
) -> dict[str, Any]:
    file_name = image["file_name"]
    output_path = output_dir / file_name
    url = image_url(image)

    if output_path.exists() and not overwrite and output_path.stat().st_size > 0:
        return {
            "file_name": file_name,
            "status": "exists",
            "path": str(output_path),
            "url": url,
        }

    if not url:
        return {
            "file_name": file_name,
            "status": "failed",
            "path": str(output_path),
            "url": None,
            "error": "missing image URL",
        }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    last_error = ""
    for attempt in range(1, retries + 2):
        try:
            request = Request(url, headers={"User-Agent": USER_AGENT})
            with urlopen(request, timeout=timeout) as response:
                data = response.read()
            if not data:
                raise ValueError("empty response")
            output_path.write_bytes(data)
            return {
                "file_name": file_name,
                "status": "downloaded",
                "path": str(output_path),
                "url": url,
                "bytes": len(data),
            }
        except (HTTPError, URLError, TimeoutError, ValueError, OSError) as exc:
            last_error = str(exc)
            if attempt <= retries:
                time.sleep(min(2 * attempt, 10))

    return {
        "file_name": file_name,
        "status": "failed",
        "path": str(output_path),
        "url": url,
        "error": last_error,
    }


def download_split(
    config: dict[str, Any],
    split: str,
    workers: int,
    limit: int | None,
    overwrite: bool,
    timeout: int,
    retries: int,
) -> dict[str, Any]:
    annotations = load_json(annotation_path(config, split))
    images = annotations.get("images", [])
    if limit is not None:
        images = images[:limit]

    output_dir = image_output_dir(config, split)
    output_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [
            executor.submit(
                download_one,
                image=image,
                output_dir=output_dir,
                overwrite=overwrite,
                timeout=timeout,
                retries=retries,
            )
            for image in images
        ]
        for index, future in enumerate(as_completed(futures), start=1):
            result = future.result()
            results.append(result)
            if index % 100 == 0 or index == len(futures):
                print(f"{split}: {index}/{len(futures)} images processed")

    status_counts: dict[str, int] = {}
    for result in results:
        status = result["status"]
        status_counts[status] = status_counts.get(status, 0) + 1

    report = {
        "split": split,
        "annotation_file": str(annotation_path(config, split)),
        "output_dir": str(output_dir),
        "requested_images": len(images),
        "status_counts": dict(sorted(status_counts.items())),
        "failed": [item for item in results if item["status"] == "failed"],
    }
    report_path = output_dir / "download_report.json"
    write_json(report_path, report)
    report["report_path"] = str(report_path)
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download images referenced by filtered COCO annotations."
    )
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--split", choices=(*SPLITS, "all"), default="all")
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Number of parallel download workers.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional per-split image limit for a quick smoke test.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Download again even if a non-empty image file already exists.",
    )
    parser.add_argument("--timeout", type=int, default=30)
    parser.add_argument("--retries", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml(Path(args.config))
    splits = SPLITS if args.split == "all" else (args.split,)

    for split in splits:
        report = download_split(
            config=config,
            split=split,
            workers=args.workers,
            limit=args.limit,
            overwrite=args.overwrite,
            timeout=args.timeout,
            retries=args.retries,
        )
        print(
            f"{split}: {report['status_counts']} -> "
            f"{report['output_dir']}"
        )
        print(f"{split}: report -> {report['report_path']}")


if __name__ == "__main__":
    main()
