"""Unit tests for ClosedLoopController. No GPU, no video, no network."""

from __future__ import annotations

from edge_loop.controller import ClosedLoopController
from edge_loop.nlu import ParsedCommand, parse_rules
from edge_loop.perception import Detection, PerceptionResult


def _cmd(
    intent: str,
    target_class: str | None = "person",
    region: str | None = None,
    raw: str = "",
    degraded: bool = False,
) -> ParsedCommand:
    return ParsedCommand(
        intent=intent,
        target_class=target_class,
        region=region,
        raw=raw or intent,
        confidence=0.9,
        backend="rules",
        degraded=degraded,
        message="test",
    )


def _det(
    track_id: int,
    cls_name: str = "person",
    conf: float = 0.9,
    xyxy: tuple[float, float, float, float] = (10.0, 10.0, 80.0, 120.0),
) -> Detection:
    return Detection(
        xyxy=xyxy,
        conf=conf,
        cls_id=0,
        cls_name=cls_name,
        track_id=track_id,
    )


def _perc(*dets: Detection) -> PerceptionResult:
    return PerceptionResult(detections=list(dets), names={0: "person"})


FRAME = (640, 360)


def test_idle_default_and_null_command():
    ctl = ClosedLoopController()
    assert ctl.state.mode == "IDLE"
    state = ctl.update(_perc(_det(1)), FRAME)
    assert state.mode == "IDLE"
    assert state.last_count == 1


def test_search_then_track_then_stop():
    ctl = ClosedLoopController()
    ctl.set_command(_cmd("search"))
    assert ctl.state.mode == "SEARCH"
    empty = ctl.update(_perc(), FRAME)
    assert empty.mode == "SEARCH"
    tracked = ctl.update(_perc(_det(7)), FRAME)
    assert tracked.mode == "TRACK"
    assert tracked.locked_id == 7
    assert tracked.success is True
    ctl.set_command(_cmd("stop", target_class=None))
    assert ctl.state.mode == "IDLE"


def test_count_transition():
    ctl = ClosedLoopController()
    ctl.set_command(_cmd("count"))
    state = ctl.update(_perc(_det(1), _det(2)), FRAME)
    assert state.mode == "COUNT"
    assert state.last_count == 2
    assert 1 in state.unique_ids
    assert 2 in state.unique_ids


def test_navigate_region_found_and_missing():
    ctl = ClosedLoopController()
    ctl.set_command(_cmd("navigate_region", region="left"))
    left_box = _det(3, xyxy=(20.0, 20.0, 60.0, 80.0))
    found = ctl.update(_perc(left_box), FRAME)
    assert found.mode == "NAVIGATE"
    assert found.locked_id == 3
    missing = ctl.update(_perc(_det(9, xyxy=(500.0, 20.0, 560.0, 80.0))), FRAME)
    assert missing.mode == "SEARCH"


def test_occlusion_keeps_id_then_timeout_to_search():
    ctl = ClosedLoopController(lost_timeout=3)
    ctl.set_command(_cmd("track"))
    ctl.update(_perc(_det(4, xyxy=(30.0, 30.0, 90.0, 140.0))), FRAME)
    assert ctl.state.mode == "TRACK"
    assert ctl.state.locked_id == 4
    lost = ctl.update(_perc(), FRAME)
    assert lost.mode == "OCCLUDED"
    assert lost.locked_id == 4
    assert lost.last_xyxy is not None
    assert lost.lost_frames == 1
    ctl.update(_perc(), FRAME)
    last = ctl.update(_perc(), FRAME)
    assert last.mode == "OCCLUDED"
    timed_out = ctl.update(_perc(), FRAME)
    assert timed_out.mode == "SEARCH"
    assert timed_out.locked_id is None
    assert timed_out.last_xyxy is None


def test_occlusion_recovers_same_id():
    ctl = ClosedLoopController(lost_timeout=10)
    ctl.set_command(_cmd("track"))
    ctl.update(_perc(_det(11)), FRAME)
    ctl.update(_perc(), FRAME)
    assert ctl.state.mode == "OCCLUDED"
    recovered = ctl.update(_perc(_det(11)), FRAME)
    assert recovered.mode == "TRACK"
    assert recovered.locked_id == 11
    assert recovered.lost_frames == 0


def test_unknown_command_stays_idle_on_update():
    ctl = ClosedLoopController()
    ctl.set_command(_cmd("unknown", target_class=None, degraded=True))
    assert ctl.state.mode == "IDLE"
    state = ctl.update(_perc(_det(1)), FRAME)
    assert state.mode == "IDLE"


def test_illegal_and_empty_perception_do_not_raise():
    ctl = ClosedLoopController(lost_timeout=2)
    ctl.set_command(parse_rules(""))
    assert ctl.state.mode == "IDLE"
    ctl.set_command(parse_rules("今天天气不错"))
    assert ctl.state.mode == "IDLE"
    ctl.set_command(parse_rules("追踪行人"))
    assert ctl.state.mode == "SEARCH"
    ctl.update(_perc(), FRAME)
    ctl.update(_perc(_det(1)), FRAME)
    ctl.update(_perc(), FRAME)
    ctl.update(_perc(), FRAME)
    ctl.update(_perc(), FRAME)
    assert ctl.state.mode in {"SEARCH", "OCCLUDED", "TRACK", "IDLE"}


def test_set_command_resets_lock():
    ctl = ClosedLoopController()
    ctl.set_command(_cmd("track"))
    ctl.update(_perc(_det(5)), FRAME)
    assert ctl.state.locked_id == 5
    ctl.set_command(_cmd("count"))
    assert ctl.state.locked_id is None
    assert ctl.state.mode == "SEARCH"
