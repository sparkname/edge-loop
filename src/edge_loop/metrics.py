from __future__ import annotations

import csv
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import torch

from edge_loop.paths import METRICS_CSV


CSV_FIELDS = [
    "timestamp",
    "run_id",
    "stage",
    "backend",
    "precision",
    "model",
    "imgsz",
    "source",
    "frames",
    "avg_fps",
    "p50_ms",
    "p95_ms",
    "mean_ms",
    "vram_peak_mb",
    "vram_reserved_mb",
    "gpu_used_mb",
    "notes",
]


@dataclass
class FrameTimer:
    warmup: int = 10
    latencies_ms: list[float] = field(default_factory=list)
    _seen: int = 0
    _t0: float = 0.0

    def start(self) -> None:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self._t0 = time.perf_counter()

    def stop(self) -> float:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - self._t0) * 1000.0
        self._seen += 1
        if self._seen > self.warmup:
            self.latencies_ms.append(dt_ms)
        return dt_ms


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((q / 100.0) * (len(ordered) - 1)))))
    return ordered[idx]


def vram_peak_mb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.max_memory_allocated() / (1024**2)


def vram_reserved_mb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.max_memory_reserved() / (1024**2)


def gpu_used_mb() -> float:
    """Whole-GPU used memory from the driver, closer to what nvidia-smi shows."""
    if not torch.cuda.is_available():
        return 0.0
    free, total = torch.cuda.mem_get_info()
    return (total - free) / (1024**2)


def reset_vram_peak() -> None:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()


def summarize_latencies(latencies_ms: Iterable[float]) -> dict[str, float]:
    values = list(latencies_ms)
    if not values:
        return {"avg_fps": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "mean_ms": 0.0}
    mean_ms = sum(values) / len(values)
    return {
        "avg_fps": 1000.0 / mean_ms if mean_ms > 0 else 0.0,
        "p50_ms": percentile(values, 50),
        "p95_ms": percentile(values, 95),
        "mean_ms": mean_ms,
    }


def append_metrics_row(row: dict, csv_path: Path | None = None) -> Path:
    path = csv_path or METRICS_CSV
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    payload = {key: row.get(key, "") for key in CSV_FIELDS}
    payload["timestamp"] = payload["timestamp"] or datetime.now(timezone.utc).isoformat()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow(payload)
    return path


def timer_to_row(
    timer: FrameTimer,
    *,
    run_id: str,
    stage: str,
    backend: str,
    precision: str,
    model: str,
    imgsz: int,
    source: str,
    notes: str = "",
) -> dict:
    stats = summarize_latencies(timer.latencies_ms)
    return {
        "run_id": run_id,
        "stage": stage,
        "backend": backend,
        "precision": precision,
        "model": model,
        "imgsz": imgsz,
        "source": source,
        "frames": len(timer.latencies_ms),
        **{k: round(v, 3) for k, v in stats.items()},
        "vram_peak_mb": round(vram_peak_mb(), 1),
        "vram_reserved_mb": round(vram_reserved_mb(), 1),
        "gpu_used_mb": round(gpu_used_mb(), 1),
        "notes": notes,
    }
