"""Download YOLO11n weights and short public demo videos."""

from __future__ import annotations

import shutil
from pathlib import Path

from ultralytics import YOLO
from ultralytics.utils.downloads import safe_download

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
VIDEOS = ROOT / "data" / "videos"


def copy_if_needed(src: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1000:
        print(f"exists: {dest}")
        return
    shutil.copy2(src, dest)
    print(f"copied {src} -> {dest}")


def main() -> None:
    MODELS.mkdir(parents=True, exist_ok=True)
    VIDEOS.mkdir(parents=True, exist_ok=True)

    YOLO("yolo11n.pt")
    weight_src = ROOT / "yolo11n.pt"
    if weight_src.exists():
        copy_if_needed(weight_src, MODELS / "yolo11n.pt")

    mapping = {
        "https://ultralytics.com/assets/solutions_ci_demo.mp4": VIDEOS / "demo.mp4",
        "https://ultralytics.com/assets/People-counting-compressed.mp4": VIDEOS / "people_count.mp4",
        "https://ultralytics.com/images/bus.jpg": VIDEOS / "bus.jpg",
        "https://ultralytics.com/images/zidane.jpg": VIDEOS / "zidane.jpg",
    }
    for url, dest in mapping.items():
        downloaded = Path(safe_download(url))
        copy_if_needed(downloaded, dest)


if __name__ == "__main__":
    main()
