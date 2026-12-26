from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass


CLASS_ALIASES = {
    "person": ["person", "people", "human", "man", "woman", "人", "行人", "人员", "目标人", "黑衣服"],
    "cup": ["cup", "杯子", "水杯"],
    "bottle": ["bottle", "瓶子", "水瓶"],
    "chair": ["chair", "椅子"],
    "laptop": ["laptop", "笔记本", "电脑"],
    "cell phone": ["phone", "cell phone", "手机"],
    "car": ["car", "汽车", "车"],
    "bus": ["bus", "公交", "巴士"],
    "dog": ["dog", "狗"],
    "cat": ["cat", "猫"],
    "backpack": ["backpack", "背包"],
    "book": ["book", "书"],
}

INTENT_PATTERNS = [
    ("stop", [r"停止", r"停下", r"停一下", r"取消", r"stop", r"cancel", r"halt"]),
    ("count", [r"统计", r"计数", r"多少", r"几个", r"几把", r"几只", r"有几", r"数一数", r"count", r"how many"]),
    ("navigate_region", [r"导航", r"前往", r"去.*区域", r"左边", r"右边", r"左侧", r"右侧", r"左上", r"右上", r"左下", r"右下", r"navigate", r"go to", r"left", r"right"]),
    ("track", [r"追踪", r"跟踪", r"跟随", r"跟着", r"盯着", r"看着", r"瞅着", r"追终", r"跟综", r"track", r"follow"]),
    ("search", [r"找到", r"寻找", r"搜索", r"找出", r"找一下", r"find", r"search", r"look for"]),
]


@dataclass
class ParsedCommand:
    intent: str
    target_class: str | None
    region: str | None
    raw: str
    confidence: float
    backend: str
    degraded: bool = False
    message: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def _alias_in_text(alias: str, text: str) -> bool:
    alias_l = alias.lower()
    if alias_l.isascii():
        return re.search(rf"\b{re.escape(alias_l)}(?:s|es)?\b", text) is not None
    return alias_l in text


def _find_class(text: str) -> str | None:
    lowered = text.lower()
    # Longer aliases first so "cell phone" wins over shorter tokens.
    ranked: list[tuple[str, str]] = []
    for cls_name, aliases in CLASS_ALIASES.items():
        for alias in aliases:
            ranked.append((alias, cls_name))
    ranked.sort(key=lambda item: len(item[0]), reverse=True)
    for alias, cls_name in ranked:
        if _alias_in_text(alias, lowered):
            return cls_name
    return None


def _find_region(text: str) -> str | None:
    lowered = text.lower()
    if any(k in lowered for k in ["左边", "左侧", "左上", "左下"]) or _alias_in_text("left", lowered):
        return "left"
    if any(k in lowered for k in ["右边", "右侧", "右上", "右下"]) or _alias_in_text("right", lowered):
        return "right"
    if any(k in lowered for k in ["中间", "中央"]) or _alias_in_text("center", lowered) or _alias_in_text("middle", lowered):
        return "center"
    return None


def _find_intent(text: str) -> str:
    lowered = text.lower()
    for intent, patterns in INTENT_PATTERNS:
        for pat in patterns:
            if re.search(pat, lowered):
                return intent
    return "unknown"


def parse_rules(text: str) -> ParsedCommand:
    raw = (text or "").strip()
    if not raw:
        return ParsedCommand(
            intent="unknown",
            target_class=None,
            region=None,
            raw=raw,
            confidence=0.0,
            backend="rules",
            degraded=True,
            message="空指令，已降级为待机",
        )
    intent = _find_intent(raw)
    target = _find_class(raw)
    region = _find_region(raw)
    if intent == "navigate_region" and region is None:
        region = "left"
    if intent == "unknown":
        return ParsedCommand(
            intent="unknown",
            target_class=target,
            region=region,
            raw=raw,
            confidence=0.2,
            backend="rules",
            degraded=True,
            message="无法解析意图，已降级为待机",
        )
    if intent in {"search", "track", "count"} and target is None:
        target = "person"
    confidence = 0.9 if target or intent in {"stop", "navigate_region"} else 0.6
    return ParsedCommand(
        intent=intent,
        target_class=target,
        region=region,
        raw=raw,
        confidence=confidence,
        backend="rules",
        message="规则解析成功",
    )


def parse_llm(text: str, timeout_s: float = 8.0) -> ParsedCommand:
    """Optional OpenAI-compatible API. Falls back to rules on any failure."""
    api_key = os.environ.get("EDGELOOP_API_KEY", "").strip()
    base_url = os.environ.get("EDGELOOP_API_BASE", "https://api.deepseek.com").rstrip("/")
    model = os.environ.get("EDGELOOP_API_MODEL", "deepseek-chat")
    if not api_key:
        fallback = parse_rules(text)
        fallback.degraded = True
        fallback.message = "未配置 EDGELOOP_API_KEY，已降级为规则解析"
        fallback.backend = "rules_fallback"
        return fallback

    schema_hint = (
        "把用户指令解析成 JSON，字段: intent(search|track|count|navigate_region|stop|unknown), "
        "target_class(person|cup|bottle|chair|laptop|cell phone|car|bus|dog|cat|backpack|book|null), "
        "region(left|right|center|null)。只输出 JSON。"
    )
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": schema_hint},
            {"role": "user", "content": text},
        ],
        "temperature": 0,
    }
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        content = body["choices"][0]["message"]["content"]
        match = re.search(r"\{.*\}", content, flags=re.S)
        data = json.loads(match.group(0) if match else content)
        intent = str(data.get("intent") or "unknown")
        target = data.get("target_class")
        region = data.get("region")
        if intent not in {"search", "track", "count", "navigate_region", "stop", "unknown"}:
            raise ValueError(f"bad intent: {intent}")
        return ParsedCommand(
            intent=intent,
            target_class=target,
            region=region,
            raw=text,
            confidence=0.85,
            backend="llm",
            degraded=intent == "unknown",
            message="LLM 解析成功" if intent != "unknown" else "LLM 返回 unknown，已降级",
        )
    except (urllib.error.URLError, TimeoutError, KeyError, ValueError, json.JSONDecodeError) as exc:
        fallback = parse_rules(text)
        fallback.degraded = True
        fallback.backend = "rules_fallback"
        fallback.message = f"LLM 失败，已降级为规则解析: {exc}"
        return fallback


def parse_command(text: str, backend: str = "rules", timeout_s: float = 8.0) -> ParsedCommand:
    if backend == "llm":
        return parse_llm(text, timeout_s=timeout_s)
    return parse_rules(text)
