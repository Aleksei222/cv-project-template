"""Download COCO 2017 instance annotation files required by the project."""

from __future__ import annotations

import argparse
import shutil
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen

import yaml


DEFAULT_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
REQUIRED_MEMBERS = (
    "annotations/instances_train2017.json",
    "annotations/instances_val2017.json",
)
USER_AGENT = "Mozilla/5.0 (compatible; coco-annotations-downloader/1.0)"


def read_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def download_file(url: str, output_path: Path, overwrite: bool) -> None:
    if output_path.exists() and output_path.stat().st_size > 0 and not overwrite:
        print(f"archive already exists -> {output_path}")
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)
    request = Request(url, headers={"User-Agent": USER_AGENT})
    with urlopen(request, timeout=60) as response, output_path.open("wb") as file:
        shutil.copyfileobj(response, file)
    print(f"downloaded -> {output_path}")


def extract_required_members(
    archive_path: Path,
    annotations_dir: Path,
    overwrite: bool,
) -> None:
    annotations_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path) as archive:
        names = set(archive.namelist())
        missing = [name for name in REQUIRED_MEMBERS if name not in names]
        if missing:
            raise FileNotFoundError(f"Archive is missing members: {missing}")

        for member in REQUIRED_MEMBERS:
            output_path = annotations_dir / Path(member).name
            if output_path.exists() and output_path.stat().st_size > 0 and not overwrite:
                print(f"annotation already exists -> {output_path}")
                continue
            with archive.open(member) as source, output_path.open("wb") as target:
                shutil.copyfileobj(source, target)
            print(f"extracted -> {output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download COCO 2017 train/val instance annotations."
    )
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--keep-zip",
        action="store_true",
        help="Keep the downloaded annotations zip after extraction.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = read_config(Path(args.config))
    annotations_dir = Path(config["data"]["annotations_dir"])
    archive_path = annotations_dir.parent / "annotations_trainval2017.zip"

    download_file(args.url, archive_path, overwrite=args.overwrite)
    extract_required_members(
        archive_path=archive_path,
        annotations_dir=annotations_dir,
        overwrite=args.overwrite,
    )
    if not args.keep_zip and archive_path.exists():
        archive_path.unlink()
        print(f"removed archive -> {archive_path}")


if __name__ == "__main__":
    main()
