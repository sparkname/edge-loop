"""Launch the interactive visualization loop on the sample video."""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.argv = [
    "run_demo",
    "--source",
    "data/videos/people_count.mp4",
    "--command",
    "追踪行人",
    "--loop",
    "--run-id",
    "interactive_demo",
]
runpy.run_path(str(ROOT / "src" / "edge_loop" / "app.py"), run_name="__main__")
