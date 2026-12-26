"""Detector-only latency comparison: PyTorch FP32/FP16 vs ONNX Runtime."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from edge_loop.metrics import FrameTimer, append_metrics_row, gpu_used_mb, reset_vram_peak, timer_to_row
from edge_loop.ort_detect import OrtDetector
from edge_loop.paths import MODELS_DIR

VIDEO = ROOT / "data" / "videos" / "people_count.mp4"
PT = MODELS_DIR / "yolo11n.pt"
ONNX = MODELS_DIR / "yolo11n.onnx"
MAX_FRAMES = 120
WARMUP = 10
IMGSZ = 640


def load_frames(limit: int) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(VIDEO))
    frames: list[np.ndarray] = []
    while len(frames) < limit:
        ok, frame = cap.read()
        if not ok:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue
        frames.append(frame)
    cap.release()
    return frames


def bench_pytorch(frames: list[np.ndarray], half: bool) -> dict:
    model = YOLO(str(PT))
    reset_vram_peak()
    timer = FrameTimer(warmup=WARMUP)
    for frame in frames:
        timer.start()
        model.predict(frame, imgsz=IMGSZ, device=0, verbose=False, half=half)
        timer.stop()
    precision = "fp16" if half else "fp32"
    row = timer_to_row(
        timer,
        run_id=f"phase2_pytorch_{precision}",
        stage="phase2_backend",
        backend="pytorch",
        precision=precision,
        model="yolo11n.pt",
        imgsz=IMGSZ,
        source=str(VIDEO.relative_to(ROOT)),
        notes="detector-only; no tracker",
    )
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return row


def bench_ort(frames: list[np.ndarray], providers: list[str], run_id: str, backend: str) -> dict:
    detector = OrtDetector(ONNX, imgsz=IMGSZ, providers=providers)
    reset_vram_peak()
    timer = FrameTimer(warmup=WARMUP)
    for frame in frames:
        timer.start()
        detector.infer(frame)
        timer.stop()
    actual = detector.providers[0] if detector.providers else "unknown"
    if "CUDAExecutionProvider" in providers and actual != "CUDAExecutionProvider":
        raise RuntimeError(
            f"requested CUDA EP but session is using {detector.providers}. "
            "Install a CUDA-12 onnxruntime-gpu build that matches PyTorch."
        )
    row = timer_to_row(
        timer,
        run_id=run_id,
        stage="phase2_backend",
        backend=backend,
        precision="fp32",
        model="yolo11n.onnx",
        imgsz=IMGSZ,
        source=str(VIDEO.relative_to(ROOT)),
        notes=f"providers={detector.providers}; detector-only",
    )
    # ORT CUDA memory is not fully visible in torch allocated stats.
    row["gpu_used_mb"] = round(gpu_used_mb(), 1)
    return row


def main() -> None:
    if not ONNX.exists():
        raise SystemExit("missing models/yolo11n.onnx, run scripts/export_onnx.py first")
    frames = load_frames(MAX_FRAMES + WARMUP)
    rows = [
        bench_pytorch(frames, half=False),
        bench_pytorch(frames, half=True),
        bench_ort(frames, ["CUDAExecutionProvider", "CPUExecutionProvider"], "phase2_ort_cuda", "onnxruntime-cuda"),
        bench_ort(frames, ["CPUExecutionProvider"], "phase2_ort_cpu", "onnxruntime-cpu"),
    ]
    for row in rows:
        append_metrics_row(row)
        print(row)


if __name__ == "__main__":
    main()
