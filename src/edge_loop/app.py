from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from edge_loop.config import load_config
from edge_loop.controller import ClosedLoopController
from edge_loop.hud import draw_overlay
from edge_loop.metrics import (
    FrameTimer,
    append_metrics_row,
    gpu_used_mb,
    reset_vram_peak,
    timer_to_row,
    vram_peak_mb,
)
from edge_loop.nlu import parse_command
from edge_loop.paths import OUTPUT_DIR
from edge_loop.perception import PerceptionEngine
from edge_loop.perturb import PERTURBATIONS, apply_named
from edge_loop.sources import FrameSource, parse_source


CANNED = {
    ord("1"): "找到人",
    ord("2"): "追踪行人",
    ord("3"): "统计画面中的人",
    ord("4"): "导航到左边区域并寻找人",
    ord("5"): "停止",
}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="EdgeLoop demo / baseline runner")
    p.add_argument("--source", default=None, help="video path, phone mp4, or camera index")
    p.add_argument("--command", default="", help="natural language command")
    p.add_argument("--backend", default="rules", choices=["rules", "llm"])
    p.add_argument("--max-frames", type=int, default=0)
    p.add_argument("--headless", action="store_true")
    p.add_argument("--no-track", action="store_true")
    p.add_argument("--half", action="store_true")
    p.add_argument("--imgsz", type=int, default=0, help="override yaml imgsz; 0 keeps default")
    p.add_argument("--perturb", default="none", choices=list(PERTURBATIONS))
    p.add_argument("--save-metrics", action="store_true")
    p.add_argument("--run-id", default="demo")
    p.add_argument("--stage", default="phase1_baseline")
    p.add_argument("--loop", action="store_true")
    return p


def main() -> None:
    args = build_parser().parse_args()
    cfg = load_config()
    source = parse_source(args.source or str(cfg["runtime"]["source"]))
    max_frames = args.max_frames or int(cfg["runtime"].get("max_frames") or 0)
    show = (not args.headless) and bool(cfg["runtime"].get("show", True))

    imgsz = int(args.imgsz) if args.imgsz else int(cfg["model"]["imgsz"])
    engine = PerceptionEngine(
        weights=str(cfg["model"]["name"]),
        imgsz=imgsz,
        conf=float(cfg["model"]["conf"]),
        iou=float(cfg["model"]["iou"]),
        device=cfg["model"]["device"],
        tracker=str(cfg["model"]["tracker"]),
        half=args.half,
    )
    controller = ClosedLoopController()
    current_text = args.command
    if current_text:
        controller.set_command(parse_command(current_text, backend=args.backend))

    try:
        src = FrameSource(source, loop=args.loop)
    except (FileNotFoundError, RuntimeError) as exc:
        raise SystemExit(
            f"无法打开输入源 {source!r}。请传入本地视频路径，例如 --source data/videos/people_count.mp4 "
            f"或手机拍摄的 mp4。原始错误: {exc}"
        ) from exc
    writer = None
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / f"{args.run_id}.mp4"
    timer = FrameTimer(warmup=int(cfg["metrics"]["warmup_frames"]))
    reset_vram_peak()
    fps_ema = 0.0
    frame_idx = 0
    last_mode = None

    try:
        for frame in src.frames(max_frames=max_frames):
            frame = apply_named(args.perturb, frame, frame_idx)
            timer.start()
            perception = engine.infer(frame, track=not args.no_track)
            dt_ms = timer.stop()
            inst_fps = 1000.0 / dt_ms if dt_ms > 0 else 0.0
            fps_ema = inst_fps if fps_ema == 0 else (0.9 * fps_ema + 0.1 * inst_fps)
            h, w = frame.shape[:2]
            state = controller.update(perception, (w, h))
            if state.mode != last_mode:
                print(f"[state] frame={frame_idx} {last_mode} -> {state.mode} | {state.status}")
                last_mode = state.mode
            frame_idx += 1
            vis = draw_overlay(
                frame, perception, state, fps_ema, gpu_used_mb(), current_text or "(none)"
            )

            if writer is None and cfg["runtime"].get("save_video", True):
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(str(out_path), fourcc, src.fps, (vis.shape[1], vis.shape[0]))
            if writer is not None:
                writer.write(vis)

            if show:
                cv2.imshow(cfg["demo"]["window_name"], vis)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key in CANNED:
                    current_text = CANNED[key]
                    controller.set_command(parse_command(current_text, backend=args.backend))
    finally:
        src.release()
        if writer is not None:
            writer.release()
        if show:
            cv2.destroyAllWindows()

    if args.save_metrics:
        row = timer_to_row(
            timer,
            run_id=args.run_id,
            stage=args.stage,
            backend="pytorch",
            precision="fp16" if args.half else "fp32",
            model=str(cfg["model"]["name"]),
            imgsz=imgsz,
            source=str(source),
            notes=f"perturb={args.perturb}; track={not args.no_track}",
        )
        path = append_metrics_row(row)
        print(row)
        print(f"metrics -> {path}")
    print(f"video -> {out_path if out_path.exists() else 'n/a'}")
    print(f"vram_peak_mb -> {vram_peak_mb():.1f}")


if __name__ == "__main__":
    main()
