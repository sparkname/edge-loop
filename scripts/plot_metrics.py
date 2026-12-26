"""Plot FPS / latency bars from experiments/metrics.csv."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "experiments" / "metrics.csv"
OUT = ROOT / "outputs" / "metrics_fps.png"


def main() -> None:
    if not CSV.exists():
        raise SystemExit(f"missing {CSV}")
    df = pd.read_csv(CSV)
    if df.empty:
        raise SystemExit("metrics.csv is empty")
    latest = df.drop_duplicates(subset=["run_id"], keep="last")
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.bar(latest["run_id"], latest["avg_fps"], color="#3b82f6")
    ax.set_ylabel("Average FPS")
    ax.set_title("EdgeLoop benchmark FPS")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=140)
    print(f"wrote {OUT}")
    print(latest[["run_id", "backend", "precision", "avg_fps", "p95_ms", "vram_peak_mb"]].to_string(index=False))


if __name__ == "__main__":
    main()
