"""Evaluate the rule parser on a 65+ command benchmark."""

from __future__ import annotations

import csv
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from edge_loop.nlu import parse_command, parse_llm, parse_rules
from edge_loop.paths import EXPERIMENTS_DIR, OUTPUT_DIR

BENCH = EXPERIMENTS_DIR / "nlu_benchmark_60.jsonl"
OUT_CSV = EXPERIMENTS_DIR / "nlu_eval_results.csv"
LEGACY = [
    ("找到人", "search", "person", None),
    ("追踪行人", "track", "person", None),
    ("统计画面中的人", "count", "person", None),
    ("导航到左边区域并寻找人", "navigate_region", "person", "left"),
    ("去右边", "navigate_region", None, "right"),
    ("停止", "stop", None, None),
    ("find person", "search", "person", None),
    ("track the person", "track", "person", None),
    ("how many cups", "count", "cup", None),
    ("go to left region", "navigate_region", None, "left"),
    ("please follow the dog", "track", "dog", None),
    ("asdf qwer", "unknown", None, None),
    ("", "unknown", None, None),
]


def load_bench() -> list[dict]:
    rows = []
    with BENCH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def match(pred, intent, cls, region) -> bool:
    return pred.intent == intent and pred.target_class == cls and pred.region == region


def eval_mode(cases: list[dict], backend: str) -> tuple[list[dict], dict]:
    detail = []
    by_cat: dict[str, list[int]] = defaultdict(list)
    crashes = 0
    degraded_ok = 0
    degraded_total = 0
    latencies = []
    for case in cases:
        t0 = time.perf_counter()
        crashed = False
        try:
            pred = parse_command(case["text"], backend=backend)
        except Exception as exc:  # noqa: BLE001
            crashed = True
            crashes += 1
            pred = None
            err = str(exc)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(dt_ms)
        if crashed:
            passed = False
            got_intent = got_cls = got_region = ""
            degraded = True
        else:
            passed = match(pred, case["intent"], case["target_class"], case["region"])
            got_intent, got_cls, got_region = pred.intent, pred.target_class, pred.region
            degraded = bool(pred.degraded)
            err = ""
        if case.get("expect_degraded"):
            degraded_total += 1
            if (not crashed) and pred.intent == "unknown":
                degraded_ok += 1
        by_cat[case["category"]].append(int(passed))
        detail.append(
            {
                "backend": backend,
                "text": case["text"],
                "category": case["category"],
                "exp_intent": case["intent"],
                "got_intent": got_intent,
                "exp_class": case["target_class"],
                "got_class": got_cls,
                "exp_region": case["region"],
                "got_region": got_region,
                "pass": passed,
                "degraded": degraded,
                "crashed": crashed,
                "latency_ms": round(dt_ms, 4),
                "error": err,
            }
        )
    summary = {
        "backend": backend,
        "n": len(cases),
        "accuracy": sum(int(r["pass"]) for r in detail) / max(len(detail), 1),
        "crash_rate": crashes / max(len(cases), 1),
        "mean_latency_ms": sum(latencies) / max(len(latencies), 1),
        "degraded_safe_rate": (degraded_ok / degraded_total) if degraded_total else 1.0,
        "by_cat": {k: sum(v) / len(v) for k, v in by_cat.items()},
        "bad_cases": [r for r in detail if not r["pass"]],
    }
    return detail, summary


def plot_by_cat(summary: dict) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cats = list(summary["by_cat"].keys())
    vals = [summary["by_cat"][c] * 100 for c in cats]
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    ax.bar(cats, vals, color="#2563eb")
    ax.set_ylim(0, 105)
    ax.set_ylabel("准确率 (%)")
    ax.set_title("NLU 分类准确率（规则解析）")
    for i, v in enumerate(vals):
        ax.text(i, v + 1.5, f"{v:.1f}", ha="center", fontsize=9)
    fig.tight_layout()
    out = OUTPUT_DIR / "nlu_accuracy_by_cat.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print(f"wrote {out}")


def legacy_regression() -> None:
    ok = 0
    for text, intent, cls, region in LEGACY:
        pred = parse_rules(text)
        passed = match(pred, intent, cls, region)
        ok += int(passed)
        if not passed:
            print(f"LEGACY FAIL {text!r} -> {pred.intent}/{pred.target_class}/{pred.region}")
    print(f"legacy 13-set accuracy {ok}/{len(LEGACY)}")
    if ok != len(LEGACY):
        raise SystemExit("legacy NLU regression failed")


def degradation_probe() -> dict:
    # No key: parse_llm must fall back to rules.
    old = os.environ.pop("EDGELOOP_API_KEY", None)
    try:
        pred = parse_llm("追踪行人", timeout_s=0.2)
        no_key_ok = pred.backend == "rules_fallback" and pred.intent == "track"
        # Simulated timeout / failure: invalid base URL with a dummy key.
        os.environ["EDGELOOP_API_KEY"] = "dummy-not-a-real-key"
        os.environ["EDGELOOP_API_BASE"] = "http://127.0.0.1:9"
        pred2 = parse_llm("统计画面中的人", timeout_s=0.3)
        timeout_ok = pred2.backend == "rules_fallback" and pred2.intent == "count"
    finally:
        os.environ.pop("EDGELOOP_API_KEY", None)
        os.environ.pop("EDGELOOP_API_BASE", None)
        if old is not None:
            os.environ["EDGELOOP_API_KEY"] = old
    return {"no_key_fallback": no_key_ok, "timeout_fallback": timeout_ok}


def main() -> None:
    if not BENCH.exists():
        raise SystemExit(f"missing {BENCH}")
    cases = load_bench()
    if len(cases) < 65:
        raise SystemExit(f"benchmark too small: {len(cases)}")
    legacy_regression()

    detail, summary = eval_mode(cases, "rules")
    print(
        f"rules accuracy {summary['accuracy']:.2%} | crash_rate {summary['crash_rate']:.2%} | "
        f"mean_latency_ms {summary['mean_latency_ms']:.4f} | degraded_safe {summary['degraded_safe_rate']:.2%}"
    )
    for cat, acc in summary["by_cat"].items():
        print(f"  {cat}: {acc:.2%}")
    print(f"bad cases: {len(summary['bad_cases'])}")
    for row in summary["bad_cases"]:
        print(
            f"  FAIL [{row['category']}] {row['text']!r} "
            f"exp={row['exp_intent']}/{row['exp_class']}/{row['exp_region']} "
            f"got={row['got_intent']}/{row['got_class']}/{row['got_region']}"
        )

    probe = degradation_probe()
    print(f"degradation probe: {probe}")

    api_key = os.environ.get("EDGELOOP_API_KEY", "").strip()
    llm_summary = None
    if api_key:
        llm_detail, llm_summary = eval_mode(cases, "llm")
        detail.extend(llm_detail)
        print(f"llm accuracy {llm_summary['accuracy']:.2%}")
    else:
        print("EDGELOOP_API_KEY not set: skipped real LLM scoring; only rules + fallback probe.")

    EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)
    fields = list(detail[0].keys())
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(detail)
        # summary rows
        writer.writerow(
            {
                "backend": "rules_summary",
                "text": json.dumps(summary["by_cat"], ensure_ascii=False),
                "category": "summary",
                "exp_intent": "",
                "got_intent": f"accuracy={summary['accuracy']:.4f}",
                "exp_class": f"crash_rate={summary['crash_rate']:.4f}",
                "got_class": f"mean_latency_ms={summary['mean_latency_ms']:.4f}",
                "exp_region": f"degraded_safe={summary['degraded_safe_rate']:.4f}",
                "got_region": json.dumps(probe, ensure_ascii=False),
                "pass": "",
                "degraded": "",
                "crashed": "",
                "latency_ms": "",
                "error": "llm_skipped" if not api_key else "llm_ran",
            }
        )
    print(f"wrote {OUT_CSV}")
    plot_by_cat(summary)

    # keep old csv for backward compatibility
    legacy_out = EXPERIMENTS_DIR / "nlu_rules.csv"
    with legacy_out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["text", "exp_intent", "got_intent", "exp_class", "got_class", "exp_region", "got_region", "pass"],
        )
        writer.writeheader()
        for text, intent, cls, region in LEGACY:
            pred = parse_rules(text)
            writer.writerow(
                {
                    "text": text,
                    "exp_intent": intent,
                    "got_intent": pred.intent,
                    "exp_class": cls,
                    "got_class": pred.target_class,
                    "exp_region": region,
                    "got_region": pred.region,
                    "pass": match(pred, intent, cls, region),
                }
            )


if __name__ == "__main__":
    main()
