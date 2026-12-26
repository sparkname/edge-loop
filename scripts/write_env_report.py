"""Write a reproducible environment snapshot for the interview report."""

from __future__ import annotations

import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "env_report.txt"


def run(cmd: list[str]) -> str:
    try:
        completed = subprocess.run(
            cmd, capture_output=True, text=True, check=False, timeout=30
        )
        text = (completed.stdout or "") + (completed.stderr or "")
        return text.strip() or f"(exit {completed.returncode}, empty output)"
    except Exception as exc:  # noqa: BLE001
        return f"(failed: {exc})"


def main() -> None:
    lines: list[str] = []
    lines.append(f"generated_at: {datetime.now(timezone.utc).isoformat()}")
    lines.append(f"python: {sys.version.replace(chr(10), ' ')}")
    lines.append(f"executable: {sys.executable}")
    lines.append(f"platform: {platform.platform()}")
    lines.append("")
    lines.append("=== nvidia-smi ===")
    lines.append(run(["nvidia-smi"]))
    lines.append("")

    try:
        import torch

        lines.append("=== torch ===")
        lines.append(f"torch: {torch.__version__}")
        lines.append(f"cuda_available: {torch.cuda.is_available()}")
        lines.append(f"cuda_built: {torch.version.cuda}")
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            lines.append(f"device: {torch.cuda.get_device_name(0)}")
            lines.append(f"vram_gb: {round(props.total_memory / 1024**3, 2)}")
            lines.append(f"capability: {props.major}.{props.minor}")
    except Exception as exc:  # noqa: BLE001
        lines.append(f"torch import failed: {exc}")

    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
