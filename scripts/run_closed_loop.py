"""Headless closed-loop smoke test for the four canned commands."""

from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = ROOT / ".venv" / "Scripts" / "python.exe"
APP = ROOT / "src" / "edge_loop" / "app.py"

COMMANDS = [
    ("找到人", "loop_search", "none"),
    ("追踪行人", "loop_track", "none"),
    ("统计画面中的人", "loop_count", "none"),
    ("导航到左边区域并寻找人", "loop_nav_left", "none"),
    ("asdf qwer", "loop_degrade", "none"),
    ("追踪行人", "loop_track_occlude", "occlude"),
]


def main() -> None:
    for text, run_id, perturb in COMMANDS:
        cmd = [
            str(PY),
            str(APP),
            "--source",
            "data/videos/people_count.mp4",
            "--command",
            text,
            "--headless",
            "--perturb",
            perturb,
            "--run-id",
            run_id,
        ]
        print("RUN", text, "perturb=", perturb)
        subprocess.check_call(cmd, cwd=str(ROOT))


if __name__ == "__main__":
    main()
