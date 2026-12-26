"""Deep backend comparison: resolution, batch size, and ORT IO Binding."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from edge_loop.metrics import (
    FrameTimer,
    gpu_used_mb,
    reset_vram_peak,
    summarize_latencies,
    vram_peak_mb,
    vram_reserved_mb,
)
from edge_loop.ort_detect import OrtDetector
from edge_loop.paths import EXPERIMENTS_DIR, MODELS_DIR, OUTPUT_DIR

VIDEO = ROOT / "data" / "videos" / "people_count.mp4"
PT = MODELS_DIR / "yolo11n.pt"
CSV_PATH = EXPERIMENTS_DIR / "backend_deep_bench.csv"
WARMUP = 10
RES_FRAMES = 80
BATCH_ITERS = 40

CSV_FIELDS = [
    "imgsz",
    "batch",
    "backend",
    "precision",
    "io_binding",
    "avg_fps",
    "p50_ms",
    "p95_ms",
    "mean_ms",
    "vram_peak_mb",
    "vram_reserved_mb",
    "gpu_used_mb",
    "notes",
]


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


def onnx_for_imgsz(imgsz: int) -> Path:
    mapping = {
        320: MODELS_DIR / "yolo11n_320.onnx",
        480: MODELS_DIR / "yolo11n_480.onnx",
        640: MODELS_DIR / "yolo11n_640.onnx",
    }
    path = mapping[imgsz]
    if path.exists():
        return path
    fallback = MODELS_DIR / "yolo11n.onnx"
    if imgsz == 640 and fallback.exists():
        return fallback
    raise FileNotFoundError(f"missing ONNX for imgsz={imgsz}: {path}")


def row_from_timer(
    timer: FrameTimer,
    *,
    imgsz: int,
    batch: int,
    backend: str,
    precision: str,
    io_binding: bool,
    notes: str,
) -> dict:
    stats = summarize_latencies(timer.latencies_ms)
    # Latency is per inference call; FPS is images per second.
    mean_ms = stats["mean_ms"]
    img_fps = (1000.0 * batch / mean_ms) if mean_ms > 0 else 0.0
    return {
        "imgsz": imgsz,
        "batch": batch,
        "backend": backend,
        "precision": precision,
        "io_binding": io_binding,
        "avg_fps": round(img_fps, 3),
        "p50_ms": round(stats["p50_ms"], 3),
        "p95_ms": round(stats["p95_ms"], 3),
        "mean_ms": round(mean_ms, 3),
        "vram_peak_mb": round(vram_peak_mb(), 1),
        "vram_reserved_mb": round(vram_reserved_mb(), 1),
        "gpu_used_mb": round(gpu_used_mb(), 1),
        "notes": notes,
    }


def fail_row(imgsz: int, batch: int, backend: str, precision: str, io_binding: bool, err: Exception) -> dict:
    return {
        "imgsz": imgsz,
        "batch": batch,
        "backend": backend,
        "precision": precision,
        "io_binding": io_binding,
        "avg_fps": "",
        "p50_ms": "",
        "p95_ms": "",
        "mean_ms": "",
        "vram_peak_mb": round(vram_peak_mb(), 1),
        "vram_reserved_mb": round(vram_reserved_mb(), 1),
        "gpu_used_mb": round(gpu_used_mb(), 1),
        "notes": f"FAILED: {type(err).__name__}: {err}",
    }


def bench_pytorch(frames: list[np.ndarray], imgsz: int, half: bool, batch: int) -> dict:
    model = YOLO(str(PT))
    reset_vram_peak()
    timer = FrameTimer(warmup=WARMUP)
    try:
        if batch == 1:
            for frame in frames:
                timer.start()
                model.predict(frame, imgsz=imgsz, device=0, verbose=False, half=half)
                timer.stop()
        else:
            usable = frames[: (len(frames) // batch) * batch]
            chunks = [usable[i : i + batch] for i in range(0, len(usable), batch)]
            # Repeat chunks if needed to reach warmup + iters.
            while len(chunks) < WARMUP + BATCH_ITERS:
                chunks.extend(chunks)
            for chunk in chunks[: WARMUP + BATCH_ITERS]:
                timer.start()
                model.predict(chunk, imgsz=imgsz, device=0, verbose=False, half=half)
                timer.stop()
        precision = "fp16" if half else "fp32"
        return row_from_timer(
            timer,
            imgsz=imgsz,
            batch=batch,
            backend="pytorch",
            precision=precision,
            io_binding=False,
            notes="detector-only; fps is images/sec",
        )
    except Exception as exc:  # noqa: BLE001
        return fail_row(imgsz, batch, "pytorch", "fp16" if half else "fp32", False, exc)
    finally:
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def bench_ort(
    frames: list[np.ndarray],
    imgsz: int,
    providers: list[str],
    backend: str,
    batch: int,
    io_binding: bool,
    onnx_path: Path,
) -> dict:
    reset_vram_peak()
    timer = FrameTimer(warmup=WARMUP)
    try:
        detector = OrtDetector(onnx_path, imgsz=imgsz, providers=providers)
        if batch == 1:
            for frame in frames:
                timer.start()
                if io_binding:
                    detector.infer_iobinding(frame)
                else:
                    detector.infer(frame)
                timer.stop()
        else:
            usable = frames[: (len(frames) // batch) * batch]
            chunks = [usable[i : i + batch] for i in range(0, len(usable), batch)]
            while len(chunks) < WARMUP + BATCH_ITERS:
                chunks.extend(chunks)
            for chunk in chunks[: WARMUP + BATCH_ITERS]:
                timer.start()
                if io_binding:
                    detector.infer_batch_iobinding(chunk)
                else:
                    detector.infer_batch(chunk)
                timer.stop()
        return row_from_timer(
            timer,
            imgsz=imgsz,
            batch=batch,
            backend=backend,
            precision="fp32",
            io_binding=io_binding,
            notes=f"providers={detector.providers}; fps is images/sec",
        )
    except Exception as exc:  # noqa: BLE001
        return fail_row(imgsz, batch, backend, "fp32", io_binding, exc)


def write_csv(rows: list[dict]) -> None:
    EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)
    with CSV_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def plot_results() -> None:
    df = pd.read_csv(CSV_PATH)
    ok = df[df["avg_fps"].notna() & (df["avg_fps"] != "")]
    ok = ok.copy()
    ok["avg_fps"] = pd.to_numeric(ok["avg_fps"], errors="coerce")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    res = ok[(ok["batch"] == 1) & (ok["io_binding"] == False)]  # noqa: E712
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for backend, group in res.groupby(["backend", "precision"]):
        label = f"{backend[0]}-{backend[1]}"
        ordered = group.sort_values("imgsz")
        ax.plot(ordered["imgsz"], ordered["avg_fps"], marker="o", label=label)
    ax.set_xlabel("imgsz")
    ax.set_ylabel("FPS (images/sec)")
    ax.set_title("Resolution vs backend FPS")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "bench_resolution_fps.png", dpi=140)
    plt.close(fig)

    batch_df = ok[ok["imgsz"] == 640]
    # Keep pytorch fp32, ort cuda run, ort cuda iobinding.
    keep = []
    for _, row in batch_df.iterrows():
        if row["backend"] == "pytorch" and row["precision"] == "fp32":
            keep.append(row)
        elif row["backend"] == "onnxruntime-cuda":
            keep.append(row)
    bdf = pd.DataFrame(keep)
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    labels = []
    series = {}
    for _, row in bdf.iterrows():
        name = row["backend"]
        if row["backend"] == "onnxruntime-cuda":
            name = "ort-cuda-iobind" if bool(row["io_binding"]) else "ort-cuda-run"
        series.setdefault(name, {})[int(row["batch"])] = float(row["avg_fps"])
        if int(row["batch"]) not in labels:
            labels.append(int(row["batch"]))
    labels = sorted(set(labels))
    x = np.arange(len(labels))
    width = 0.25
    for i, (name, mapping) in enumerate(series.items()):
        vals = [mapping.get(b, 0.0) for b in labels]
        ax.bar(x + (i - 1) * width, vals, width=width, label=name)
    ax.set_xticks(x)
    ax.set_xticklabels([str(b) for b in labels])
    ax.set_xlabel("batch size")
    ax.set_ylabel("FPS (images/sec)")
    ax.set_title("Batch size and IO Binding")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "bench_batch_iobinding.png", dpi=140)
    plt.close(fig)
    print(f"wrote {OUTPUT_DIR / 'bench_resolution_fps.png'}")
    print(f"wrote {OUTPUT_DIR / 'bench_batch_iobinding.png'}")


def main() -> None:
    frames = load_frames(max(RES_FRAMES + WARMUP, 8 * (WARMUP + BATCH_ITERS)))
    rows: list[dict] = []

    for imgsz in (320, 480, 640):
        print(f"=== resolution imgsz={imgsz} ===")
        rows.append(bench_pytorch(frames[: RES_FRAMES + WARMUP], imgsz, half=False, batch=1))
        print(rows[-1])
        rows.append(bench_pytorch(frames[: RES_FRAMES + WARMUP], imgsz, half=True, batch=1))
        print(rows[-1])
        onnx_path = onnx_for_imgsz(imgsz)
        rows.append(
            bench_ort(
                frames[: RES_FRAMES + WARMUP],
                imgsz,
                ["CUDAExecutionProvider", "CPUExecutionProvider"],
                "onnxruntime-cuda",
                1,
                False,
                onnx_path,
            )
        )
        print(rows[-1])
        rows.append(
            bench_ort(
                frames[: RES_FRAMES + WARMUP],
                imgsz,
                ["CPUExecutionProvider"],
                "onnxruntime-cpu",
                1,
                False,
                onnx_path,
            )
        )
        print(rows[-1])

    dyn = MODELS_DIR / "yolo11n_dyn.onnx"
    if not dyn.exists():
        raise SystemExit("missing models/yolo11n_dyn.onnx")

    for batch in (1, 4, 8):
        print(f"=== batch={batch} ===")
        rows.append(bench_pytorch(frames, 640, half=False, batch=batch))
        print(rows[-1])
        rows.append(
            bench_ort(
                frames,
                640,
                ["CUDAExecutionProvider", "CPUExecutionProvider"],
                "onnxruntime-cuda",
                batch,
                False,
                dyn,
            )
        )
        print(rows[-1])
        rows.append(
            bench_ort(
                frames,
                640,
                ["CUDAExecutionProvider", "CPUExecutionProvider"],
                "onnxruntime-cuda",
                batch,
                True,
                dyn,
            )
        )
        print(rows[-1])

    write_csv(rows)
    print(f"wrote {CSV_PATH}")
    plot_results()


if __name__ == "__main__":
    main()
