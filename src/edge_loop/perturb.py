from __future__ import annotations

import cv2
import numpy as np


def apply_dark(frame: np.ndarray, factor: float = 0.35) -> np.ndarray:
    return np.clip(frame.astype(np.float32) * factor, 0, 255).astype(np.uint8)


def apply_bright(frame: np.ndarray, factor: float = 1.6) -> np.ndarray:
    return np.clip(frame.astype(np.float32) * factor, 0, 255).astype(np.uint8)


def apply_occlusion(frame: np.ndarray, ratio: float = 0.25) -> np.ndarray:
    out = frame.copy()
    h, w = out.shape[:2]
    occ_w = int(w * ratio)
    x1 = w // 2 - occ_w // 2
    cv2.rectangle(out, (x1, 0), (x1 + occ_w, h), (0, 0, 0), -1)
    return out


def apply_dark_noise(frame: np.ndarray, factor: float = 0.35, sigma: float = 12.0) -> np.ndarray:
    dark = apply_dark(frame, factor=factor).astype(np.float32)
    noise = np.random.normal(0.0, sigma, size=dark.shape).astype(np.float32)
    return np.clip(dark + noise, 0, 255).astype(np.uint8)


def intermittent_occlusion_active(frame_idx: int, period: int = 50, duration: int = 20) -> bool:
    return (frame_idx % period) < duration


def apply_intermittent_occlusion(
    frame: np.ndarray, frame_idx: int, period: int = 50, duration: int = 20, ratio: float = 0.25
) -> np.ndarray:
    if intermittent_occlusion_active(frame_idx, period=period, duration=duration):
        return apply_occlusion(frame, ratio=ratio)
    return frame


def apply_named(name: str, frame: np.ndarray, frame_idx: int = 0) -> np.ndarray:
    if name == "none":
        return frame
    if name == "dark":
        return apply_dark(frame)
    if name == "bright":
        return apply_bright(frame)
    if name == "occlude":
        return apply_occlusion(frame)
    if name == "dark_noise":
        return apply_dark_noise(frame)
    if name == "intermittent_occlude":
        return apply_intermittent_occlusion(frame, frame_idx)
    raise KeyError(f"unknown perturbation: {name}")


PERTURBATIONS = {
    "none": lambda f: f,
    "dark": apply_dark,
    "bright": apply_bright,
    "occlude": apply_occlusion,
    "dark_noise": apply_dark_noise,
    "intermittent_occlude": lambda f: f,  # frame-index aware path uses apply_named
}
