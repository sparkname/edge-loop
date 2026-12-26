"""Unit tests for the rule-first NLU parser. No GPU, no network."""

from __future__ import annotations

import json
from urllib.error import URLError

from edge_loop.nlu import parse_command, parse_llm, parse_rules


def _assert_no_crash(text: str) -> None:
    pred = parse_rules(text)
    assert pred.intent in {"search", "track", "count", "navigate_region", "stop", "unknown"}
    pred2 = parse_command(text, backend="rules")
    assert pred2.intent == pred.intent


def test_standard_search():
    pred = parse_rules("找到人")
    assert pred.intent == "search"
    assert pred.target_class == "person"
    assert pred.region is None
    assert pred.degraded is False


def test_standard_track():
    pred = parse_rules("追踪行人")
    assert pred.intent == "track"
    assert pred.target_class == "person"
    assert pred.backend == "rules"


def test_standard_count():
    pred = parse_rules("统计画面中的人")
    assert pred.intent == "count"
    assert pred.target_class == "person"


def test_standard_region_and_stop():
    nav = parse_rules("导航到左边区域并寻找人")
    assert nav.intent == "navigate_region"
    assert nav.target_class == "person"
    assert nav.region == "left"
    stop = parse_rules("停止")
    assert stop.intent == "stop"
    assert stop.target_class is None


def test_english_standard():
    assert parse_rules("find person").intent == "search"
    assert parse_rules("how many cups").target_class == "cup"
    dog = parse_rules("please follow the dog")
    assert dog.intent == "track"
    assert dog.target_class == "dog"


def test_colloquial_and_synonyms():
    pred = parse_rules("帮我盯着穿黑衣服那个")
    assert pred.intent == "track"
    assert pred.target_class == "person"
    watch = parse_rules("看着那个行人")
    assert watch.intent == "track"
    count_left = parse_rules("左上角有几个人")
    assert count_left.intent == "count"
    assert count_left.region == "left"


def test_typo_tolerance():
    typo = parse_rules("追终人")
    assert typo.intent == "track"
    assert typo.target_class == "person"
    follow = parse_rules("跟综行人")
    assert follow.intent == "track"


def test_compound_first_match():
    pred = parse_rules("先去右边区域然后追踪行人")
    assert pred.intent == "navigate_region"
    assert pred.region == "right"
    assert pred.target_class == "person"


def test_empty_and_unrelated_degrade_to_standby():
    empty = parse_rules("")
    assert empty.intent == "unknown"
    assert empty.degraded is True
    noise = parse_rules("今天天气不错")
    assert noise.intent == "unknown"
    assert noise.degraded is True
    asdf = parse_rules("asdf qwer")
    assert asdf.intent == "unknown"


def test_punctuation_and_long_text_do_not_raise():
    for text in ["!!!", "？？？", "..." , "   ", "\n\t"]:
        _assert_no_crash(text)
        assert parse_rules(text).intent == "unknown"
        assert parse_rules(text).degraded is True
    long_text = "无关内容" * 400
    pred = parse_rules(long_text)
    assert pred.intent == "unknown"
    assert pred.degraded is True


def test_parse_command_rules_backend():
    pred = parse_command("统计椅子数量", backend="rules")
    assert pred.intent == "count"
    assert pred.target_class == "chair"


def test_llm_without_key_falls_back(monkeypatch):
    monkeypatch.delenv("EDGELOOP_API_KEY", raising=False)
    pred = parse_llm("追踪行人")
    assert pred.backend == "rules_fallback"
    assert pred.degraded is True
    assert pred.intent == "track"


def test_llm_timeout_falls_back(monkeypatch):
    monkeypatch.setenv("EDGELOOP_API_KEY", "dummy-key")

    def boom(*_args, **_kwargs):
        raise TimeoutError("simulated timeout")

    monkeypatch.setattr("urllib.request.urlopen", boom)
    pred = parse_llm("统计画面中的人", timeout_s=0.1)
    assert pred.backend == "rules_fallback"
    assert pred.degraded is True
    assert pred.intent == "count"
    assert pred.target_class == "person"


def test_llm_url_error_falls_back(monkeypatch):
    monkeypatch.setenv("EDGELOOP_API_KEY", "dummy-key")

    def boom(*_args, **_kwargs):
        raise URLError("simulated network down")

    monkeypatch.setattr("urllib.request.urlopen", boom)
    pred = parse_command("找到人", backend="llm")
    assert pred.backend == "rules_fallback"
    assert pred.intent == "search"
    assert pred.degraded is True


class _FakeResponse:
    def __init__(self, payload: dict | str) -> None:
        if isinstance(payload, str):
            self._raw = payload.encode("utf-8")
        else:
            self._raw = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, *_exc) -> bool:
        return False


def test_llm_invalid_json_falls_back(monkeypatch):
    monkeypatch.setenv("EDGELOOP_API_KEY", "dummy-key")

    def fake_urlopen(*_args, **_kwargs):
        return _FakeResponse({"choices": [{"message": {"content": "这不是JSON"}}]})

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    pred = parse_llm("追踪行人")
    assert pred.backend == "rules_fallback"
    assert pred.intent == "track"
    assert pred.degraded is True


def test_llm_bad_intent_falls_back(monkeypatch):
    monkeypatch.setenv("EDGELOOP_API_KEY", "dummy-key")
    body = {
        "choices": [
            {
                "message": {
                    "content": json.dumps(
                        {"intent": "explode", "target_class": None, "region": None}
                    )
                }
            }
        ]
    }

    def fake_urlopen(*_args, **_kwargs):
        return _FakeResponse(body)

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    pred = parse_llm("停止")
    assert pred.backend == "rules_fallback"
    assert pred.intent == "stop"
    assert pred.degraded is True


def test_llm_valid_json_uses_llm_backend(monkeypatch):
    monkeypatch.setenv("EDGELOOP_API_KEY", "dummy-key")
    body = {
        "choices": [
            {
                "message": {
                    "content": json.dumps(
                        {"intent": "count", "target_class": "cup", "region": None}
                    )
                }
            }
        ]
    }

    def fake_urlopen(*_args, **_kwargs):
        return _FakeResponse(body)

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    pred = parse_llm("随便一句")
    assert pred.backend == "llm"
    assert pred.intent == "count"
    assert pred.target_class == "cup"


def test_crash_rate_zero_on_boundary_suite():
    samples = [
        "",
        "!!!",
        "今天天气不错",
        "随便看看",
        "找到人",
        "追终人",
        "先去右边区域然后追踪行人",
        "a" * 5000,
        "\x00null",
        "停止一下再继续",
    ]
    crashes = 0
    for text in samples:
        try:
            parse_rules(text)
            parse_command(text, backend="rules")
        except Exception:  # noqa: BLE001
            crashes += 1
    assert crashes == 0
