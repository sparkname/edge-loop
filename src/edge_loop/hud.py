from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from edge_loop.controller import LoopState
from edge_loop.perception import PerceptionResult


COLORS = {
    "person": (80, 200, 120),
    "default": (60, 180, 255),
    "locked": (0, 220, 255),
}

_FONT_CANDIDATES = [
    Path(r"C:\Windows\Fonts\msyh.ttc"),
    Path(r"C:\Windows\Fonts\simhei.ttf"),
]


def _color(name: str, locked: bool) -> tuple[int, int, int]:
    if locked:
        return COLORS["locked"]
    return COLORS.get(name, COLORS["default"])


def _load_font(size: int) -> ImageFont.ImageFont:
    for path in _FONT_CANDIDATES:
        if path.exists():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def _draw_chinese(canvas: np.ndarray, lines: list[str]) -> np.ndarray:
    image = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(image)
    font = _load_font(18)
    y = 8
    for line in lines:
        draw.text((10, y), line, font=font, fill=(240, 240, 240))
        y += 24
    return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)


def draw_overlay(
    frame: np.ndarray,
    perception: PerceptionResult,
    state: LoopState,
    fps: float,
    vram_mb: float,
    command_hint: str,
) -> np.ndarray:
    canvas = frame.copy()
    h, w = canvas.shape[:2]
    locked_id = state.locked_id
    for det in perception.detections:
        x1, y1, x2, y2 = [int(v) for v in det.xyxy]
        locked = locked_id is not None and det.track_id == locked_id
        color = _color(det.cls_name, locked)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        tag = f"{det.cls_name}"
        if det.track_id is not None:
            tag += f" #{det.track_id}"
        tag += f" {det.conf:.2f}"
        cv2.putText(canvas, tag, (x1, max(20, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

    if state.mode == "OCCLUDED" and state.last_xyxy is not None:
        x1, y1, x2, y2 = [int(v) for v in state.last_xyxy]
        ghost = (0, 165, 255)
        for x in range(x1, x2, 12):
            cv2.line(canvas, (x, y1), (min(x + 6, x2), y1), ghost, 2)
            cv2.line(canvas, (x, y2), (min(x + 6, x2), y2), ghost, 2)
        for y in range(y1, y2, 12):
            cv2.line(canvas, (x1, y), (x1, min(y + 6, y2)), ghost, 2)
            cv2.line(canvas, (x2, y), (x2, min(y + 6, y2)), ghost, 2)
        cv2.putText(
            canvas,
            f"ghost #{state.locked_id}",
            (x1, max(20, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            ghost,
            1,
            cv2.LINE_AA,
        )

    if state.command and state.command.region in {"left", "right"}:
        x_mid = w // 2
        cv2.line(canvas, (x_mid, 0), (x_mid, h), (200, 200, 80), 1)

    panel_h = 118
    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (w, panel_h), (20, 20, 20), -1)
    canvas = cv2.addWeighted(overlay, 0.55, canvas, 0.45, 0)

    lines = [
        f"EdgeLoop | {state.mode} | FPS {fps:.1f} | GPU占用 {vram_mb:.0f} MB",
        f"指令: {command_hint}",
        f"状态: {state.status}",
        "按键: 1找人  2追踪  3计数  4左侧区域  5停止  q退出",
    ]
    return _draw_chinese(canvas, lines)
