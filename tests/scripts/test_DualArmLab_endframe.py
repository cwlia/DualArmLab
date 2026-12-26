"""Offline regression tests for interrupted SO-101 teleoperation cycles."""

import json
from pathlib import Path
from typing import Any

import pytest

from scripts.DualArmLab import manual_collect as collect

pytestmark = pytest.mark.dataset


@pytest.fixture
def events() -> list[dict[str, Any]]:
    log: list[dict[str, Any]] = [{"event": "start", "source": "teleop"}]
    for seq in range(1, 6):
        log.append(
            {
                "event": "frame",
                "seq": seq,
                "t_obs_ns": collect.NS + round((seq - 1) * collect.NS / 60),
                "status": dict.fromkeys(("J1", "J2", "J3", "J4", "J5", "J6"), 0),
                "state": [0] * 6,
                "action": [0] * 6,
                "write_ok": True,
            }
        )
    log.append({"event": "frame", "seq": 6, "status": log[-1]["status"].copy(), "write_ok": False})
    log.append(
        {"event": "stop", "frames": 6, "dropped": 0, "reason": "KeyboardInterrupt", "torque_release_verified": True}
    )
    return log


def check(tmp_path: Path, events: list[dict[str, Any]]) -> dict[str, Any]:
    path = tmp_path / "teleop.jsonl"
    source = "".join(json.dumps(row) + "\n" for row in events)
    path.write_text(source, encoding="utf-8")
    views = {name: [collect.NS + round(i * collect.NS / 30) for i in range(4)] for name in collect.VIEWS}
    motion = collect.load_motion_log(path)
    assert path.read_text(encoding="utf-8") == source
    return collect.qc_episode(views, motion, collect.align_session(views, motion))


@pytest.mark.parametrize("observed", [False, True])
def test_interrupted_cycle_audited(tmp_path: Path, events: list[dict[str, Any]], observed: bool) -> None:
    if observed:
        events[-2].update(t_obs_ns=collect.NS + round(5 * collect.NS / 60), write_attempted=False)
    qc = check(tmp_path, events)
    assert not qc["hard_errors"]
    assert qc["stats"]["control"]["frames"] == 5
    assert qc["stats"]["control"]["ignored_tail_seq"] == 6
    assert "ignored_tail" in {item["code"] for item in qc["warnings"]}


@pytest.mark.parametrize(
    ("index", "updates"),
    [
        (-1, {"dropped": 1}),
        (-1, {"frames": 7}),
        (-1, {"reason": "ValueError J6 Status 32"}),
        (-1, {"torque_release_verified": False}),
        (-2, {"seq": 7}),
        (-2, {"write_attempted": True}),
        (-2, {"t_write_ns": 5}),
        (-2, {"write_ms": 0.1}),
        (-2, {"action_sent": [0] * 6}),
        (-2, {"status": {}}),
        (-2, {"j6_status": 32}),
        (-2, {"write_ok": True}),
        (2, {"seq": 3}),
        (2, {"write_ok": False}),
        (2, {"t_obs_ns": None}),
        (2, {"j6_status": 32}),
    ],
)
def test_no_tail_exemption_on_anomaly(
    tmp_path: Path, events: list[dict[str, Any]], index: int, updates: dict[str, Any]
) -> None:
    events[index].update(updates)
    qc = check(tmp_path, events)
    assert qc["stats"]["control"]["ignored_tail_seq"] is None
    assert qc["hard_errors"]


def test_write_failure_outside_aligned_windows(tmp_path: Path, events: list[dict[str, Any]]) -> None:
    events[-2].update(t_obs_ns=collect.NS + round(5 * collect.NS / 60), write_attempted=True)
    qc = check(tmp_path, events)
    assert qc["stats"]["control"]["ignored_tail_seq"] is None
    assert "write_failed" in {issue["code"] for issue in qc["hard_errors"]}


def test_frame_must_immediately_precede_stop(tmp_path: Path, events: list[dict[str, Any]]) -> None:
    events.insert(-1, {"event": "error"})
    assert check(tmp_path, events)["hard_errors"]


def test_no_stop(tmp_path: Path, events: list[dict[str, Any]]) -> None:
    assert check(tmp_path, events[:-1])["hard_errors"]


def test_no_events_after_stop(tmp_path: Path, events: list[dict[str, Any]]) -> None:
    events.append({"event": "error"})
    with pytest.raises(ValueError, match="stop"):
        check(tmp_path, events)


def test_stop_after_only_leader_read(tmp_path: Path, events: list[dict[str, Any]]) -> None:
    tail = events[-2]
    del tail["status"]
    tail.update(phase="following", action_source="teleoperate", leader_raw={f"J{i}": 1900 for i in range(1, 7)})
    qc = check(tmp_path, events)
    assert not qc["hard_errors"]
    assert qc["stats"]["control"]["ignored_tail_seq"] == 6
    for extra in (
        {"status": {}}, {"t_obs_ns": None}, {"command": {}}, {"follower_raw": {}}, {"write_attempted": True},
        {"leader_raw": {"J1": 1}}, {"action_source": "replay"}, {"j6_status": 32},
    ):
        events[-2] = tail | extra
        assert check(tmp_path, events)["hard_errors"]


@pytest.fixture
def before_read(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # PIL18 的末周期只有初始化字段，尚无任何关节读数。
    tail = events[-2]
    del tail["status"]
    tail.update(
        phase="following",
        action_source="teleoperate",
        time="2026-12-22T20:00:29.013+08:00",
        elapsed_ms=42041.527,
        dt_ms=16.745,
    )
    return events


def test_interrupted_before_first_read(tmp_path: Path, before_read: list[dict[str, Any]]) -> None:
    qc = check(tmp_path, before_read)
    assert not qc["hard_errors"]
    assert qc["stats"]["control"]["frames"] == 5
    assert qc["stats"]["control"]["ignored_tail_seq"] == 6
    assert "ignored_tail" in {item["code"] for item in qc["warnings"]}


@pytest.mark.parametrize(
    ("index", "updates"),
    [
        (-2, {"leader_raw": None}),
        (-2, {"dt_ms": None}),
        (-2, {"elapsed_ms": -1}),
        (-2, {"time": ""}),
        (-2, {"phase": "holding"}),
        (-2, {"action_source": "replay"}),
        (-2, {"t_obs_ns": None}),
        (-2, {"unexpected": 0}),
        (-2, {"write_attempted": True}),
        (-2, {"action_sent": [0] * 6}),
        (-2, {"seq": 7}),
        (-2, {"j6_status": 32}),
        (-1, {"reason": "ValueError"}),
        (-1, {"torque_release_verified": False}),
        (-1, {"dropped": 1}),
        (2, {"write_ok": False}),
        (2, {"j6_status": 32}),
    ],
)
def test_metadata_only_requires_clean_stop(
    tmp_path: Path, before_read: list[dict[str, Any]], index: int, updates: dict[str, Any]
) -> None:
    before_read[index].update(updates)
    qc = check(tmp_path, before_read)
    assert qc["stats"]["control"]["ignored_tail_seq"] is None
    assert qc["hard_errors"]


def test_missing_metadata_not_exempt(tmp_path: Path, before_read: list[dict[str, Any]]) -> None:
    del before_read[-2]["dt_ms"]
    assert check(tmp_path, before_read)["hard_errors"]
