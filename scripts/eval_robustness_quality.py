"""Measure detection/track quality under controlled perturbations."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from edge_loop.paths import EXPERIMENTS_DIR
from edge_loop.perception import PerceptionEngine
from edge_loop.perturb import PERTURBATIONS

VIDEO = ROOT / "data" / "videos" / "people_count.mp4"


def main() -> None:
    engine = PerceptionEngine()
    rows = []
    for name, fn in PERTURBATIONS.items():
        # Recreate engine so tracker state does not leak across conditions.
        engine = PerceptionEngine()
        cap = cv2.VideoCapture(str(VIDEO))
        frames = 0
        person_sum = 0
        ids: set[int] = set()
        empty_frames = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = fn(frame)
            result = engine.infer(frame, track=True)
            people = [d for d in result.detections if d.cls_name == "person"]
            person_sum += len(people)
            if not people:
                empty_frames += 1
            for det in people:
                if det.track_id is not None:
                    ids.add(det.track_id)
            frames += 1
        cap.release()
        row = {
            "perturb": name,
            "frames": frames,
            "mean_person_per_frame": round(person_sum / max(frames, 1), 3),
            "empty_frame_ratio": round(empty_frames / max(frames, 1), 3),
            "unique_person_ids": len(ids),
        }
        rows.append(row)
        print(row)

    EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)
    out = EXPERIMENTS_DIR / "robustness_quality.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
