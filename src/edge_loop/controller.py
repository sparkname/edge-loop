from __future__ import annotations

from dataclasses import dataclass, field

from edge_loop.nlu import ParsedCommand
from edge_loop.perception import Detection, PerceptionResult


REGIONS = {
    "left": (0.0, 0.0, 0.5, 1.0),
    "right": (0.5, 0.0, 1.0, 1.0),
    "center": (0.25, 0.0, 0.75, 1.0),
}


@dataclass
class LoopState:
    mode: str = "IDLE"
    command: ParsedCommand | None = None
    locked_id: int | None = None
    unique_ids: set[int] = field(default_factory=set)
    last_count: int = 0
    status: str = "等待指令"
    success: bool = False
    lost_frames: int = 0
    lost_timeout: int = 30
    last_xyxy: tuple[float, float, float, float] | None = None
    last_center: tuple[float, float] | None = None


def _in_region(det: Detection, region: str | None, width: int, height: int) -> bool:
    if not region or region not in REGIONS:
        return True
    x1, y1, x2, y2 = REGIONS[region]
    cx, cy = det.center
    return (x1 * width) <= cx <= (x2 * width) and (y1 * height) <= cy <= (y2 * height)


class ClosedLoopController:
    def __init__(self, lost_timeout: int = 30) -> None:
        self.state = LoopState(lost_timeout=lost_timeout)

    def set_command(self, command: ParsedCommand) -> None:
        timeout = self.state.lost_timeout
        self.state = LoopState(lost_timeout=timeout)
        self.state.command = command
        if command.intent == "unknown" or command.intent == "stop":
            self.state.mode = "IDLE"
            self.state.status = command.message or "已停止，回到待机"
            return
        self.state.mode = "SEARCH"
        self.state.status = f"搜索目标: {command.target_class or 'region'}"

    def _remember(self, det: Detection) -> None:
        self.state.last_xyxy = det.xyxy
        self.state.last_center = det.center
        self.state.lost_frames = 0

    def _enter_occluded_or_search(self, cmd: ParsedCommand) -> LoopState:
        if self.state.locked_id is None and self.state.last_xyxy is None:
            self.state.mode = "SEARCH"
            self.state.status = f"未发现 {cmd.target_class}，继续搜索"
            self.state.success = False
            return self.state
        self.state.lost_frames += 1
        remain = max(self.state.lost_timeout - self.state.lost_frames, 0)
        if self.state.lost_frames <= self.state.lost_timeout:
            self.state.mode = "OCCLUDED"
            self.state.status = (
                f"目标遮挡/丢失，保持 ID={self.state.locked_id}，搜索倒计时 {remain} 帧"
            )
            self.state.success = False
            return self.state
        self.state.mode = "SEARCH"
        self.state.locked_id = None
        self.state.last_xyxy = None
        self.state.last_center = None
        self.state.status = f"遮挡超时，回退搜索 {cmd.target_class}"
        self.state.success = False
        return self.state

    def update(self, perception: PerceptionResult, frame_size: tuple[int, int]) -> LoopState:
        width, height = frame_size
        cmd = self.state.command
        if cmd is None or self.state.mode == "IDLE":
            visible = perception.detections
            self.state.last_count = len(visible)
            if cmd is None:
                self.state.status = f"待机 | 当前检出 {len(visible)}"
            return self.state

        targets = [
            d
            for d in perception.filter_class(cmd.target_class)
            if _in_region(d, cmd.region if cmd.intent == "navigate_region" else None, width, height)
        ]
        if cmd.intent != "navigate_region":
            targets = perception.filter_class(cmd.target_class)

        for det in targets:
            if det.track_id is not None:
                self.state.unique_ids.add(det.track_id)
        self.state.last_count = len(targets)

        if cmd.intent == "count":
            self.state.mode = "COUNT"
            self.state.status = (
                f"统计 {cmd.target_class}: 当前帧 {len(targets)} | 累计独立ID {len(self.state.unique_ids)}"
            )
            self.state.success = True
            return self.state

        if cmd.intent == "navigate_region":
            region = cmd.region or "left"
            in_region = [
                d
                for d in perception.filter_class(cmd.target_class)
                if _in_region(d, region, width, height)
            ]
            if in_region:
                self.state.mode = "NAVIGATE"
                self.state.locked_id = in_region[0].track_id
                self._remember(in_region[0])
                self.state.status = f"已到达/观测到 {region} 区域目标，ID={self.state.locked_id}"
                self.state.success = True
            else:
                self.state.mode = "SEARCH"
                self.state.status = f"导航中: 尚未在 {region} 区域发现 {cmd.target_class or '目标'}"
            return self.state

        # search / track
        if self.state.locked_id is not None:
            matched = [d for d in targets if d.track_id == self.state.locked_id]
            if matched:
                self._remember(matched[0])
                self.state.mode = "TRACK"
                self.state.status = f"追踪 {cmd.target_class} ID={self.state.locked_id}"
                self.state.success = True
                return self.state
            return self._enter_occluded_or_search(cmd)

        if not targets:
            self.state.mode = "SEARCH"
            self.state.status = f"未发现 {cmd.target_class}，继续搜索"
            self.state.success = False
            return self.state

        chosen = max(targets, key=lambda d: d.conf)
        self.state.locked_id = chosen.track_id
        self._remember(chosen)
        self.state.mode = "TRACK"
        if cmd.intent == "search":
            self.state.status = f"已找到 {cmd.target_class}，锁定 ID={self.state.locked_id}"
        else:
            self.state.status = f"追踪 {cmd.target_class} ID={self.state.locked_id}"
        self.state.success = True
        return self.state
