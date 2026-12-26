"""Compare person counts between PyTorch and exported ONNX via Ultralytics."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from edge_loop.ort_detect import _register_torch_cuda_dlls
from edge_loop.paths import EXPERIMENTS_DIR, MODELS_DIR

_register_torch_cuda_dlls()

VIDEO = ROOT / "data" / "videos" / "people_count.mp4"


def person_count(model: YOLO, frame) -> int:
    result = model.predict(frame, imgsz=640, device=0, verbose=False, conf=0.35)[0]
    if result.boxes is None:
        return 0
    cls = result.boxes.cls.cpu().numpy().astype(int)
    return int((cls == 0).sum())


def main() -> None:
    pt = YOLO(str(MODELS_DIR / "yolo11n.pt"))
    onnx = YOLO(str(MODELS_DIR / "yolo11n.onnx"))
    cap = cv2.VideoCapture(str(VIDEO))
    rows = []
    diffs = []
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        a = person_count(pt, frame)
        b = person_count(onnx, frame)
        diffs.append(abs(a - b))
        rows.append({"frame": idx, "pytorch_person": a, "onnx_person": b, "abs_diff": abs(a - b)})
        idx += 1
    cap.release()
    EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)
    out = EXPERIMENTS_DIR / "detect_count_proxy.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["frame", "pytorch_person", "onnx_person", "abs_diff"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"frames={idx}")
    print(f"mean abs count diff={np.mean(diffs):.3f}")
    print(f"exact match ratio={np.mean(np.array(diffs) == 0):.3f}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
