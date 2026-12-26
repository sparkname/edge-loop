"""Phase 1 baseline: YOLO11n + ByteTrack on the people-count video."""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.argv = [
    "run_baseline",
    "--source",
    "data/videos/people_count.mp4",
    "--command",
    "追踪行人",
    "--headless",
    "--save-metrics",
    "--run-id",
    "phase1_fp32_baseline",
]
runpy.run_path(str(ROOT / "src" / "edge_loop" / "app.py"), run_name="__main__")
