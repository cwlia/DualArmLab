# 用途  用模拟总线检查 J1 点动、起点复核和退出卸力。
# 环境  仓库根目录，conda activate dualarmlab
# 入口  pytest，不访问相机或串口。
# 帮助  python -m pytest --help
# 示例  python -m pytest -q tests/scripts/test_DualArmLab_vision_jog.py
# 说明  用模拟位置偏移检查旧预演容差，不写入实机或个人校准。
"""Offline checks for the bounded J1 test. No physical port or camera is opened."""

import json
import sys
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from scripts.DualArmLab import vision_jog as jog


def test_scene_and_drift():
    point = {"estimated_base_mm": [10, 20, 30]}
    row = {
        "diagnostic_sha256": "test",
        "status": "diagnostic_only",
        "allowed_for_motion": False,
        "unit": "mm",
        "base_frame": "base_link",
        "cube": point,
        "rim": point,
    }
    p = jog.scene([row] * 8)
    raw = dict.fromkeys(jog.JOINTS, 2000)
    jog.compare(p, p, raw, raw)
    for changes in (
        {"cube": None},
        {"rim": None},
        {"base_frame": "board"},
        {"unit": "m"},
        {"cube": {"estimated_base_mm": [14, 20, 30]}},
        {"diagnostic_sha256": "changed"},
        {"allowed_for_motion": True},
        {"rim": {"estimated_base_mm": [10, 20, float("nan")]}},
    ):
        with pytest.raises(ValueError):
            jog.scene([row] * 7 + [dict(row, **changes)])
    with pytest.raises(ValueError):
        jog.compare(p, p + 4, raw, raw)
    with pytest.raises(ValueError):
        jog.compare(p, p, raw, {**raw, "shoulder_pan": 2004})


@pytest.fixture
def simulated_arm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    pytest.importorskip("rustypot")
    pytest.importorskip("placo")
    from lerobot.motors import MotorCalibration
    from scripts.DualArmLab import devices, executor

    cfg = devices.load_config()
    follower = devices.SO101Follower(replace(cfg.robot, port="fake", calibration_dir=tmp_path, cameras={}))
    bus = follower.bus
    bus.calibration = {n: MotorCalibration(m.id, 0, 0, 1000, 3000) for n, m in bus.motors.items()}
    regs = {
        k: dict.fromkeys(bus.motors, 0)
        for k in ["Status", "Torque_Enable", "Operating_Mode", "Present_Load", "Present_Current"]
    }
    raw = dict.fromkeys(bus.motors, 2000)
    regs["Present_Position"] = raw.copy()
    bus.read_calibration = Mock(return_value=bus.calibration.copy())

    bus.sync_read = Mock(side_effect=lambda k, **kw: regs[k].copy())
    bus.enable_torque = Mock(side_effect=lambda: regs["Torque_Enable"].update(dict.fromkeys(raw, 1)))
    bus.disable_torque = Mock(side_effect=lambda **kw: regs["Torque_Enable"].update(dict.fromkeys(raw, 0)))

    def write(k, data, **kw):
        assert k == "Goal_Position"
        regs[k] = data.copy()
        regs["Present_Position"] = data.copy()

    bus.sync_write = Mock(side_effect=write)
    monkeypatch.setattr(executor.time, "sleep", lambda s: None)
    return follower, regs, raw


@pytest.mark.parametrize("key", ["J1+", "J1-"])
@pytest.mark.parametrize("fault", [None, "mismatch", "read_error"])
def test_jog_on_simulated_bus(key: str, fault: str | None, tmp_path: Path, simulated_arm) -> None:
    from scripts.DualArmLab import executor, pose

    follower, regs, raw = simulated_arm
    bus = follower.bus

    def read(k, **kw):
        result = regs[k].copy()
        if k == "Goal_Position" and result[jog.PAN] != raw[jog.PAN]:
            if fault == "mismatch":
                result["wrist_roll"] += 1
            elif fault == "read_error":
                raise ConnectionError("test read failure")
        return result

    bus.sync_read.side_effect = read
    fk = pose.FollowerFK()
    actions, start, end = jog.plan(bus, fk, jog.sample(bus), key)
    assert not bus.sync_write.called
    assert np.linalg.norm(end - start) > 0
    assert actions[0] == actions[-1]
    assert all(0 <= jog.SIGNS[key] * a[jog.PAN] <= 1 for a in actions)
    assert all(a[n] == actions[0][n] for a in actions for n in raw if n != jog.PAN)
    expected = nullcontext()
    if fault == "mismatch":
        expected = pytest.raises(RuntimeError, match="J5 目标寄存器回读不一致")
    elif fault == "read_error":
        expected = pytest.raises(ConnectionError, match="test read failure")
    with expected, jog.JogLog(tmp_path / "logs").session() as log:
        executor.run_automatic(follower, log, actions=actions, verify_goals=True)
    assert not any(regs["Torque_Enable"].values())
    records = [
        json.loads(line) for line in next((tmp_path / "logs").glob("*.jsonl")).read_text().splitlines()
    ]
    frames = [r for r in records if r["event"] == "frame"]
    if fault:
        assert records[-1]["reason"] != "正常退出"
        assert frames[-1]["write_ok"] and not frames[-1]["goal_verified"]
        assert log.verified == len(frames) - 1
        return
    assert log.verified == len(frames) == 2 * len(actions)
    assert all(r["goal_readback_raw"] == r["command_raw"] for r in frames)
    assert regs["Present_Position"] == raw
    assert max(np.abs(log.angles)) == pytest.approx(11 * 360 / 4095)
    assert records[-1]["dropped"] == 0
    with pytest.raises(ValueError):
        jog.plan(bus, fk, {**raw, "wrist_flex": 3000 + 1}, key)


@pytest.mark.parametrize("key", ["J1+", "J1-"])
@pytest.mark.parametrize(
    ("event", "drift"),
    [("vision_preview", 40), ("alignment", -40), ("alignment", 2), ("following", 4), ("stuck", 0)],
)
def test_jog_uses_final_hold(
    simulated_arm, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, key: str, event: str, drift: int
) -> None:
    """容差内按上力前的位置保持，运行中的微小反馈变化不重复触发预演复核。"""
    from scripts.DualArmLab import devices
    from scripts.DualArmLab.calibration import live_xyz

    follower, regs, raw = simulated_arm
    bus = follower.bus
    monkeypatch.setattr(devices, "open_follower", lambda cfg: nullcontext(follower))
    monkeypatch.setattr(live_xyz, "load_model", lambda *args: (tmp_path, {}, SimpleNamespace(source="mock")))
    monkeypatch.setattr(jog, "capture_scene", lambda *args: np.array([[100, 100, 20], [200, 100, 30]]))
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda prompt: key)
    original_event = jog.JogLog.event

    def shift(log, name, **fields):
        if name == event:
            regs["Present_Position"]["shoulder_lift"] += drift
            if name == "alignment":
                regs["Present_Position"][jog.PAN] -= 1
        original_event(log, name, **fields)

    monkeypatch.setattr(jog.JogLog, "event", shift)
    args = SimpleNamespace(round=1, diagnostic=tmp_path, port=devices.load_config().robot.port, execute=True)
    if event == "stuck":
        # 目标寄存器完全匹配，但 J1 实际未动。
        write = bus.sync_write.side_effect

        def jammed(k, data, **kw):
            write(k, data, **kw)
            regs["Present_Position"][jog.PAN] = raw[jog.PAN]

        bus.sync_write.side_effect = jammed
        with pytest.raises(ValueError, match="反馈与小幅往返"):
            jog.run(args)
        path = next((tmp_path / "运动联调").glob("*.jsonl"))
        events = [json.loads(line) for line in path.read_text().splitlines()]
        summary = next(row for row in events if row["event"] == "jog_feedback")
        assert summary["verified_frames"] > 0 and summary["min_deg"] == summary["max_deg"] == 0
    elif event != "following" and abs(drift) > 2:
        with pytest.raises(ValueError, match="关节已移动"):
            jog.run(args)
        bus.sync_write.assert_not_called()
        bus.enable_torque.assert_not_called()
    else:
        jog.run(args)
        hold = raw.copy()
        if event == "alignment":
            hold["shoulder_lift"] += drift
            hold[jog.PAN] -= 1
        for call in bus.sync_write.call_args_list:
            goal = call.args[1]
            assert all(goal[n] == hold[n] for n in hold if n != jog.PAN)
            assert 0 <= jog.SIGNS[key] * (goal[jog.PAN] - hold[jog.PAN]) <= 11
        assert regs["Present_Position"] == hold
        path = next((tmp_path / "运动联调").glob("*.jsonl"))
        events = [json.loads(line) for line in path.read_text().splitlines()]
        summary = next(row for row in events if row["event"] == "jog_feedback")
        assert summary["verified_frames"] == 2 * len(jog.offsets(jog.SIGNS[key], 11))
        assert summary["final_deg"] == pytest.approx(0.0)
        bus.disable_torque.assert_called()
    assert not any(regs["Torque_Enable"].values())
