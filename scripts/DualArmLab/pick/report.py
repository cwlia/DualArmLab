"""运动日志关闭后汇总。只读本次事件，绝不从动作请求推断抓取成功。"""

from __future__ import annotations

import json
import sys
from contextlib import contextmanager
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


def summarize(path: Path) -> dict:
    records: list[dict] = []
    ages: list[float] = []
    config, counts, stop = {}, {}, {}
    wrist = {}
    failure = None
    current = None
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            event = row.pop("event")
            row.pop("time", None)
            if event == "pick_config":
                config = row
            elif event in ("wrist_turn_reset", "wrist_turn_verified"):
                wrist[event] = row
            elif event == "counts":
                counts = row
            elif event == "stop":
                stop = row
            elif event == "task_error":
                failure = row["detail"]
            elif event == "target":
                current = {
                    "target": row,
                    "last_stage": "target",
                    "predictions": 0,
                    "j6_current_peak_raw": None,
                    "j6_load_min_raw": None,
                }
                records.append(current)
            elif current is not None:
                if event == "prediction":
                    ages.append(row["age_ms"])
                    current["predictions"] += 1
                elif event == "phase":
                    current["last_stage"] = row["phase"]
                elif event == "frame" and row.get("phase") == "pick":
                    for field, key, extreme in (
                        ("j6_current_raw", "j6_current_peak_raw", max),
                        ("j6_load_raw", "j6_load_min_raw", min),
                    ):
                        if field in row:
                            prior = current[key]
                            current[key] = row[field] if prior is None else extreme(prior, row[field])
                elif event in (
                    "slot",
                    "S",
                    "takeover",
                    "G",
                    "j6_contact",
                    "handoff",
                    "verified",
                    "drop_plan",
                    "aligned",
                    "release_blocked",
                    "release_authorized",
                    "placed",
                    "placement_unverified",
                ):
                    current["last_stage"] = event
                    current[event] = row
    complete = bool(
        config and counts and stop.get("dropped") == 0 and stop.get("reason") == "正常退出" and not failure
    )
    verification = {}
    if config.get("validation") or config.get("act_slots"):
        unverified = sum("placement_unverified" in r for r in records)
        confirmed = counts.get("placed", 0)
        total = confirmed + unverified
        verification = {
            "unverified": unverified,
            "reviewed_releases": total,
            "confirmed_fraction": confirmed / total if total else None,
        }
    return {
        "allowed_for_motion": False,
        "log": path.name,
        "config": config,
        **wrist,
        "counts": counts,
        "records": records,
        **verification,
        "operator_confirmations": sum(r.get("verified", {}).get("source") == "operator_j6" for r in records),
        "prediction_age_p95_ms": float(np.percentile(ages, 95)) if ages else None,
        "session_completed": complete,
        "task_error": failure,
        "stop": stop,
    }


@contextmanager
def record_result(folder: Path) -> Iterator[None]:
    """收尾时写一份小报告。磁盘或日志异常不能覆盖原始退出原因。"""
    try:
        yield
    finally:
        try:
            (path,) = folder.glob("pick_*.jsonl")
            data = summarize(path)
            dest = folder / "result.json"
            with dest.open("x", encoding="utf-8") as out:
                json.dump(data, out, ensure_ascii=False, indent=2, allow_nan=False)
                out.write("\n")
            print("本轮摘要", dest)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            print(f"摘要生成失败，请复核本轮运动日志。{exc}", file=sys.stderr)
