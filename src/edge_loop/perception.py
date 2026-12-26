from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from ultralytics import YOLO

from edge_loop.paths import MODELS_DIR, ROOT


COCO_NAME_TO_ID = {
    "person": 0,
    "bicycle": 1,
    "car": 2,
    "motorcycle": 3,
    "bus": 5,
    "truck": 7,
    "cat": 15,
    "dog": 16,
    "backpack": 24,
    "umbrella": 25,
    "handbag": 26,
    "bottle": 39,
    "cup": 41,
    "chair": 56,
    "laptop": 63,
    "cell phone": 67,
    "book": 73,
}


@dataclass
class Detection:
    xyxy: tuple[float, float, float, float]
    conf: float
    cls_id: int
    cls_name: str
    track_id: int | None = None

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.xyxy
        return (x1 + x2) / 2.0, (y1 + y2) / 2.0


@dataclass
class PerceptionResult:
    detections: list[Detection] = field(default_factory=list)
    names: dict[int, str] = field(default_factory=dict)

    def filter_class(self, cls_name: str | None) -> list[Detection]:
        if not cls_name:
            return list(self.detections)
        return [d for d in self.detections if d.cls_name == cls_name]


def resolve_weights(name: str) -> str:
    candidate = Path(name)
    if candidate.exists():
        return str(candidate)
    local = MODELS_DIR / name
    if local.exists():
        return str(local)
    root_copy = ROOT / name
    if root_copy.exists():
        return str(root_copy)
    return name


class PerceptionEngine:
    def __init__(
        self,
        weights: str = "yolo11n.pt",
        imgsz: int = 640,
        conf: float = 0.35,
        iou: float = 0.45,
        device: int | str = 0,
        tracker: str = "bytetrack.yaml",
        half: bool = False,
    ) -> None:
        self.weights = resolve_weights(weights)
        self.imgsz = imgsz
        self.conf = conf
        self.iou = iou
        self.device = device
        self.tracker = tracker
        self.half = half
        self.model = YOLO(self.weights)
        self.names = self.model.names

    def infer(self, frame: np.ndarray, track: bool = True) -> PerceptionResult:
        kwargs: dict[str, Any] = dict(
            source=frame,
            imgsz=self.imgsz,
            conf=self.conf,
            iou=self.iou,
            device=self.device,
            verbose=False,
        )
        if self.half:
            kwargs["half"] = True
        if track:
            results = self.model.track(
                persist=True, tracker=self.tracker, **kwargs
            )
        else:
            results = self.model.predict(**kwargs)
        result = results[0]
        detections: list[Detection] = []
        boxes = result.boxes
        if boxes is not None and len(boxes) > 0:
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            clss = boxes.cls.cpu().numpy().astype(int)
            ids = None
            if boxes.id is not None:
                ids = boxes.id.cpu().numpy().astype(int)
            for i in range(len(xyxy)):
                cls_id = int(clss[i])
                detections.append(
                    Detection(
                        xyxy=tuple(float(x) for x in xyxy[i].tolist()),
                        conf=float(confs[i]),
                        cls_id=cls_id,
                        cls_name=str(self.names.get(cls_id, cls_id)),
                        track_id=int(ids[i]) if ids is not None else None,
                    )
                )
        return PerceptionResult(detections=detections, names=dict(self.names))
