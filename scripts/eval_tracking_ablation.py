"""ByteTrack ablation under intermittent occlusion and low-light noise."""

from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from edge_loop.metrics import gpu_used_mb, reset_vram_peak, vram_peak_mb
from edge_loop.paths import EXPERIMENTS_DIR, OUTPUT_DIR
from edge_loop.perception import Detection, PerceptionEngine
from edge_loop.perturb import apply_named, intermittent_occlusion_active

VIDEO = ROOT / "data" / "videos" / "people_count.mp4"
CSV_PATH = EXPERIMENTS_DIR / "tracking_ablation.csv"
TRACKERS = {
    "default": ROOT / "configs" / "trackers" / "bytetrack_default.yaml",
    "occlude": ROOT / "configs" / "trackers" / "bytetrack_occlude.yaml",
    "strict": ROOT / "configs" / "trackers" / "bytetrack_strict.yaml",
}
CONDITIONS = ["none", "intermittent_occlude", "dark_noise"]


def iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def people(dets: list[Detection]) -> list[Detection]:
    return [d for d in dets if d.cls_name == "person" and d.track_id is not None]


def run_one(tracker_name: str, tracker_path: Path, condition: str) -> dict:
    engine = PerceptionEngine(tracker=str(tracker_path))
    cap = cv2.VideoCapture(str(VIDEO))
    reset_vram_peak()
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    frame_idx = 0
    latencies: list[float] = []
    track_counts: list[int] = []
    id_switches = 0
    reid_events: list[int] = []
    last_visible: list[Detection] = []
    waiting_reid = False
    reid_wait = 0
    occluded_prev = False

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = apply_named(condition, frame, frame_idx)
        occluded_now = condition == "intermittent_occlude" and intermittent_occlusion_active(frame_idx)

        t0 = time.perf_counter()
        result = engine.infer(frame, track=True)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if frame_idx >= 10:
            latencies.append(dt_ms)

        current = people(result.detections)
        track_counts.append(len(current))

        if condition == "intermittent_occlude":
            if occluded_prev and not occluded_now:
                waiting_reid = True
                reid_wait = 0
            if waiting_reid:
                recovered = False
                for prev in last_visible:
                    for det in current:
                        if iou(prev.xyxy, det.xyxy) > 0.3:
                            recovered = True
                            if det.track_id != prev.track_id:
                                id_switches += 1
                            break
                    if recovered:
                        break
                if recovered:
                    reid_events.append(reid_wait)
                    waiting_reid = False
                else:
                    reid_wait += 1
            if not occluded_now and current:
                last_visible = current
        else:
            # Consecutive-frame IoU match: count ID changes of the same spatial target.
            for prev in last_visible:
                best = None
                best_iou = 0.0
                for det in current:
                    score = iou(prev.xyxy, det.xyxy)
                    if score > best_iou:
                        best_iou = score
                        best = det
                if best is not None and best_iou > 0.5 and best.track_id != prev.track_id:
                    id_switches += 1
            if current:
                last_visible = current

        occluded_prev = occluded_now
        frame_idx += 1

    cap.release()
    mean_ms = float(np.mean(latencies)) if latencies else 0.0
    fps = 1000.0 / mean_ms if mean_ms > 0 else 0.0
    return {
        "tracker": tracker_name,
        "condition": condition,
        "frames": frame_idx,
        "id_switch_proxy": id_switches,
        "reid_frames_mean": round(float(np.mean(reid_events)), 3) if reid_events else "",
        "reid_events": len(reid_events),
        "mean_tracks": round(float(np.mean(track_counts)), 3) if track_counts else 0.0,
        "avg_fps": round(fps, 3),
        "vram_peak_mb": round(vram_peak_mb(), 1),
        "gpu_used_mb": round(gpu_used_mb(), 1),
        "notes": "proxy metrics; no MOT ground truth",
    }


def plot(df: pd.DataFrame) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))
    pivot_sw = df.pivot(index="condition", columns="tracker", values="id_switch_proxy")
    pivot_tr = df.pivot(index="condition", columns="tracker", values="mean_tracks")
    pivot_sw.plot(kind="bar", ax=axes[0])
    axes[0].set_title("ID switch proxy")
    axes[0].set_ylabel("count")
    axes[0].tick_params(axis="x", rotation=20)
    pivot_tr.plot(kind="bar", ax=axes[1])
    axes[1].set_title("Mean person tracks / frame")
    axes[1].tick_params(axis="x", rotation=20)
    fig.tight_layout()
    out = OUTPUT_DIR / "tracking_ablation.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print(f"wrote {out}")


def main() -> None:
    np.random.seed(0)
    rows = []
    for condition in CONDITIONS:
        for name, path in TRACKERS.items():
            print(f"RUN tracker={name} condition={condition}")
            row = run_one(name, path, condition)
            print(row)
            rows.append(row)
    EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    with CSV_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {CSV_PATH}")
    plot(pd.DataFrame(rows))


if __name__ == "__main__":
    main()
