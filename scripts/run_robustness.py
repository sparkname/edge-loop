"""Run the same command under controlled visual perturbations."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = ROOT / ".venv" / "Scripts" / "python.exe"
APP = ROOT / "src" / "edge_loop" / "app.py"


def main() -> None:
    for perturb in ["none", "dark", "bright", "occlude"]:
        cmd = [
            str(PY),
            str(APP),
            "--source",
            "data/videos/people_count.mp4",
            "--command",
            "追踪行人",
            "--headless",
            "--save-metrics",
            "--perturb",
            perturb,
            "--stage",
            "phase5_robustness",
            "--run-id",
            f"phase5_{perturb}",
        ]
        print("RUN", " ".join(cmd))
        subprocess.check_call(cmd, cwd=str(ROOT))


if __name__ == "__main__":
    main()
