"""Export YOLO11n to ONNX FP32 for ONNX Runtime benchmarks.

Keeps the original models/yolo11n.onnx (static 640, batch=1) and also writes
static 320/480 graphs plus a dynamic-batch graph for the deep benchmark.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "models" / "yolo11n.pt"
MODELS = ROOT / "models"


def export_one(imgsz: int, dest: Path, dynamic: bool = False) -> Path:
    model = YOLO(str(WEIGHTS if WEIGHTS.exists() else "yolo11n.pt"))
    exported = model.export(
        format="onnx",
        imgsz=imgsz,
        simplify=True,
        dynamic=dynamic,
        opset=12,
    )
    exported_path = Path(exported)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if exported_path.resolve() != dest.resolve():
        shutil.copy2(exported_path, dest)
    print(f"onnx -> {dest} ({dest.stat().st_size} bytes) imgsz={imgsz} dynamic={dynamic}")
    return dest


def main() -> None:
    MODELS.mkdir(parents=True, exist_ok=True)
    # Original artifact used by older scripts.
    export_one(640, MODELS / "yolo11n.onnx", dynamic=False)
    export_one(320, MODELS / "yolo11n_320.onnx", dynamic=False)
    export_one(480, MODELS / "yolo11n_480.onnx", dynamic=False)
    export_one(640, MODELS / "yolo11n_640.onnx", dynamic=False)
    export_one(640, MODELS / "yolo11n_dyn.onnx", dynamic=True)
    # Ultralytics always writes models/yolo11n.onnx; restore the static 640 artifact.
    shutil.copy2(MODELS / "yolo11n_640.onnx", MODELS / "yolo11n.onnx")
    print(f"restored static {MODELS / 'yolo11n.onnx'}")


if __name__ == "__main__":
    main()
