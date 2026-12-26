"""实机入口的内存总线回归。不会创建真实相机、连接 USB 或下发硬件命令。"""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from scripts.DualArmLab import executor, hover_trial, teleop_guard
from scripts.DualArmLab.pick import live
from scripts.DualArmLab.pick.demo import Demo, render
from scripts.DualArmLab.pick.plan import GRIP, PICK_Z, Planner
from scripts.DualArmLab.pick.policy import Scripted, View
from scripts.DualArmLab.pick.task import Options
from scripts.DualArmLab.wrist_turns import WristTurns
from tests.scripts.test_DualArmLab_hover import memory_bus as memory_bus, wrapped_bus

pytestmark = pytest.mark.hardware


def test_delayed_lift_compares_feedback_to_verified_goals_only() -> None:
    response = live.JointResponse()
    measured = np.zeros(6)
    measured[1] = 32.571
    verified = np.zeros(6)
    verified[1] = 32.044
    for index in range(30):
        assert response.ready(index / 60, measured, verified, fast_lift=True)
    # 现场末帧 J2 仅动了两格，已回读的目标变化 5.802°，下一条尚未下发。
    measured[1] = 32.396
    verified[1] = 26.242
    assert response.ready(0.5, measured, verified, fast_lift=True)
    verified[1] = 25.56
    assert not response.ready(0.518, measured, verified, fast_lift=True)
    measured[1] = 32.308
    assert response.ready(0.541, measured, verified, fast_lift=True)
    assert response.wait is None


@pytest.mark.parametrize("axis,fast", [(0, True), (1, False), (2, True), (3, True), (4, True)])
def test_other_stalls_do_not_get_lift_grace(axis: int, fast: bool) -> None:
    response = live.JointResponse()
    actual = np.zeros(6)
    for i in range(30):
        assert response.ready(i / 60, actual, actual, fast_lift=fast)
    with pytest.raises(ValueError, match=f"J{axis + 1} 半秒无响应"):
        response.ready(0.5, actual, np.eye(6)[axis] * 7, fast_lift=fast)


@pytest.mark.parametrize("case", ["respond", "stuck", "slip", "status"])
def test_lift_wait_does_not_advance_trajectory(
    case: str, memory_bus, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """内存总线在第 3 次读位置时模拟起抬、丢块或故障。复核期间不能写入下一帧。"""
    follower, registers, raw, state = memory_bus
    clock = teleop_guard.time
    monkeypatch.setattr(live, "time", clock)
    bus = follower.bus
    registers["Torque_Enable"] = dict.fromkeys(raw, 1)
    previous = raw | {"shoulder_lift": raw["shoulder_lift"] - 74}
    registers["Goal_Position"] = previous.copy()
    log = Mock()
    arm = executor.Executor(
        bus,
        previous,
        teleop_guard._step_counts(bus, None),
        "pick",
        log,
        tracking=executor.HoldTracking.for_trial(bus, 40, pick=True),
    )
    arm.first = False
    arm.controller.state = "夹持保持"
    monkeypatch.setattr(arm.controller, "command", Mock(return_value=raw["gripper"]))
    robot = SimpleNamespace(speed_deg_s=40, forward=Mock(return_value=np.array([[0, 0, 10]])))
    station = live.Live(
        arm, SimpleNamespace(arm=robot), Mock(), {}, np.array(state), Mock(), 42, tmp_path, scripted=True
    )
    view = Mock()
    monkeypatch.setattr(station, "view", view)
    for _ in range(30):
        assert station.response.ready(clock.monotonic(), np.array(state), np.array(state), fast_lift=True)
        clock.sleep(0.017)
    station.previous = clock.monotonic()
    read = bus.sync_read.side_effect
    began = clock.monotonic()

    def feedback(key: str, **kwargs):
        if clock.monotonic() - began >= 0.03:
            if case == "respond" and not bus.sync_write.called:
                registers["Present_Position"]["shoulder_lift"] = raw["shoulder_lift"] - 3
            elif case == "slip":
                registers["Present_Position"]["gripper"] = raw["gripper"] + 90
            elif case == "status":
                registers["Status"]["shoulder_lift"] = 32
        return read(key, **kwargs)

    bus.sync_read.side_effect = feedback
    target = np.array(state)
    target[1] -= 7
    if case == "respond":
        station.tick("pick", target)
        assert bus.sync_write.call_count == 2
        assert station.response.wait is None
    else:
        reason = {"stuck": "J2 起抬响应不足", "slip": "夹持状态异常", "status": "Status 为 32"}
        with pytest.raises(ValueError, match=reason[case]):
            station.tick("pick", target)
        bus.sync_write.assert_not_called()
        if case == "stuck":
            assert 0.15 <= clock.monotonic() - began < 0.18
            view.reset_mock()
            station.tick("holding", None)
            view.assert_not_called()
    checks = [call.args[1] for call in log.frame.call_args_list if call.args[1].get("j2_response_wait")]
    assert len(checks) >= 2
    assert all(not row["write_attempted"] and row["goal_verified"] for row in checks)


@pytest.mark.parametrize("lag_ms", [(60, 1), (1, 60), (60, 60)])
def test_scan_skips_late_frames_without_weakening_motion_checks(
    lag_ms: tuple[int, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    unit = 1_000_000
    start = 1_000 * unit
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    now = start + 100 * unit
    late = View(image, image, now - lag_ms[0] * unit, now - lag_ms[1] * unit)
    with pytest.raises(ValueError, match="超过 50 ms.*主摄.*腕摄.*关节"):
        late.check(now, now)
    frames = [late]
    times = [start, now]
    for index in range(1, 7):
        stamp = now + 33 * index * unit
        # 边界值 50 ms 仍可用。重复轮询同一帧只计一次。
        pair = View(image + index, image, stamp, stamp - 50 * unit)
        frames.append(pair)
        times.append(stamp)
        if index == 2:
            frames.append(pair)
            times.append(stamp)
    clock = SimpleNamespace(perf_counter_ns=Mock(side_effect=times), sleep=Mock())
    monkeypatch.setattr(live, "time", clock)
    monkeypatch.setattr(live, "snapshot", Mock(side_effect=frames))
    assert [int(f[0, 0, 0]) for f in live.fresh_frames({})] == [1, 2, 3, 4, 5, 6]
    assert clock.sleep.call_count == 2


def test_scan_stalled_wrist_cannot_extend_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    start = 1_000_000_000
    times = [start, start + 1, start + 100_000_000, start + 1_900_000_000, start + 2_001_000_000]
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    clock = SimpleNamespace(perf_counter_ns=Mock(side_effect=times), sleep=Mock())
    monkeypatch.setattr(live, "time", clock)
    frames = [View(image, image, t, start + 1) for t in times[1:]]
    monkeypatch.setattr(live, "snapshot", Mock(side_effect=frames))
    with pytest.raises(ValueError, match="采图超时.*1/6.*主摄.*0.0 ms.*腕摄 2001.0 ms"):
        live.fresh_frames({})


def test_scan_rejects_invalid_frames_immediately(monkeypatch: pytest.MonkeyPatch) -> None:
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    monkeypatch.setattr(live, "time", SimpleNamespace(perf_counter_ns=Mock(side_effect=[10, 20])))
    monkeypatch.setattr(live, "snapshot", lambda _: View(image, image[1:], 19, 18))
    with pytest.raises(ValueError, match="RGB"):
        live.fresh_frames({})


@pytest.mark.parametrize(
    "case",
    [
        "place",
        "validation",
        "validation_shift",
        "validation_missing",
        "cancel",
        "drift",
        "jam",
        "unplug",
        "empty",
        "grasp",
        "low_current",
        "uncertain",
        "overload",
        "hover",
        "operator",
        "declined",
        "rim_jitter",
        "rim_too_close",
    ],
)
def test_live_registers(case: str, memory_bus, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    pytest.importorskip("placo")
    follower, registers, _, _ = memory_bus
    bus = follower.bus
    speed = 2.0 if case in ("operator", "place", "low_current", "validation") else 1.5
    demo = Demo(1, speed=speed)
    demo.validating = case in ("validation", "validation_shift", "validation_missing")
    if case in ("operator", "declined"):
        demo.scenario = "occluded"
    demo.camera = replace(demo.camera, intrinsics=replace(demo.camera.intrinsics, source="real"))
    camera = demo.camera
    bus.calibration["gripper"] = replace(bus.calibration["gripper"], range_min=600, range_max=2056)
    bus.read_calibration.return_value = bus.calibration.copy()
    arm = hover_trial.ServoArm(hover_trial.ServoFK(bus), 0, speed)
    planner = Planner(arm, demo.planner.ready)
    raw = bus._unnormalize(dict(enumerate(planner.ready, 1)))
    current = {name: raw[m.id] for name, m in bus.motors.items()}
    registers["Present_Position"] = current.copy()
    trial = SimpleNamespace(setup=SimpleNamespace(camera=camera))
    state = np.array(list(teleop_guard._units(bus, current).values()))
    until = case if case in ("hover", "grasp") else "place"
    if case == "rim_too_close":
        until = "hover"
    scene = demo.scan(until)
    route = planner.choose(state, scene, until)
    options = Options(until=until)
    clock = teleop_guard.time
    clock.sleep(1.0)
    monkeypatch.setattr(live, "time", clock)
    # 假时钟直接执行耗时任务，让测试的限时只取决于控制节拍。
    monkeypatch.setattr(live.Live, "compute", lambda self, job: job())

    # 走真实口令后的复拍逻辑。框角相差超过 5 mm 并且中途漏一帧。
    def fresh_frames(cameras: dict, *, timeout: float = 2) -> list[np.ndarray]:
        assert timeout == (3 if demo.validating else 2)
        frames = [demo.view().top] * 6
        if case == "validation_missing":
            frames[3] = np.full_like(frames[0], 165)
        if case in ("rim_jitter", "validation_shift"):
            return [render(camera, demo.blocks, demo.box + [0, 10])] * 6
        if until != "place":
            frames[0] = render(camera, demo.blocks, demo.box + [0, 10])
            frames[2] = render(camera, demo.blocks, demo.box + 1000)
        if case == "rim_too_close":
            frames[5] = render(camera, demo.blocks, demo.box + [0, 36])
        return frames

    monkeypatch.setattr(live, "fresh_frames", fresh_frames)
    finished = Mock()
    monkeypatch.setattr(live.Live, "finish", finished)
    confirm = Mock(return_value=case == "operator")
    monkeypatch.setattr(live.Live, "confirm_grip", confirm)
    monkeypatch.setattr("builtins.input", lambda _: "cancel" if case == "cancel" else until.upper())
    original_write = bus.sync_write.side_effect

    def frame(cameras: dict):
        if case == "unplug" and bus.sync_write.call_count > 8:
            raise ValueError("相机缺帧")
        v = demo.view()
        return replace(v, top_ns=clock.perf_counter_ns(), wrist_ns=clock.perf_counter_ns())

    def write(k: str, data: dict, **kwargs) -> None:
        original_write(k, data, **kwargs)
        actual = registers["Present_Position"]
        q = np.array(list(teleop_guard._units(bus, actual).values()))
        if case == "jam" and bus.sync_write.call_count > 8:
            registers["Goal_Position"]["wrist_flex"] += 1
        centre = arm.forward(np.r_[q[:5], GRIP], require_down=False).mean(axis=0)
        if (
            case != "empty"
            and q[5] <= GRIP
            and abs(centre[2] - PICK_Z) < 4
            and np.linalg.norm(centre[:2] - demo.blocks[0][:2]) < 5
        ):
            demo.held = 0
        if demo.held is not None:
            if q[5] > GRIP + 0.4:
                demo.held = None
                demo.blocks[0][2] = hover_trial.TABLE_Z
            else:
                actual["gripper"] = 746
                demo.blocks[0] = centre - [0, 0, PICK_Z - hover_trial.TABLE_Z]
        blocked = actual["gripper"] > data["gripper"]
        registers["Present_Current"]["gripper"] = 250 if blocked else 0
        registers["Present_Load"]["gripper"] = -350 if blocked else 0
        if blocked and case in ("low_current", "uncertain"):
            # 本机闭合受阻时约 70/-167。减小预压后模拟电流回落。
            pressing = actual["gripper"] - data["gripper"] > 15
            registers["Present_Current"]["gripper"] = 70 if pressing and case == "low_current" else 22
            registers["Present_Load"]["gripper"] = -167 if pressing else -65
        if blocked and case == "overload":
            registers["Status"]["gripper"] = 32

    bus.sync_write.side_effect = write
    monkeypatch.setattr(live, "snapshot", frame)
    if case == "drift":
        registers["Present_Position"]["wrist_roll"] += 10
    turns = WristTurns()
    if case in ("cancel", "rim_jitter", "operator"):
        reset = wrapped_bus(memory_bus, monkeypatch)
        for name in ("wrist_flex", "wrist_roll"):
            registers["Present_Position"][name] += 4096
        samples, _ = hover_trial.sample_pose(bus, hover_trial.ServoFK(bus), "mock", "mock", turns=turns)
        assert turns.planned(samples[-1]["follower_raw"]) == current
        reset.assert_not_called()

    def run() -> None:
        live.execute(
            follower,
            {},
            trial,
            planner,
            scene,
            route,
            Scripted(),
            options,
            current,
            42,
            tmp_path,
            turns=turns,
        )

    failure = {
        "drift": "被移动",
        "jam": "回读不一致",
        "empty": "确认空抓",
        "uncertain": "J6 闭合受阻",
        "overload": "Status 为 32.*负载过载",
        "unplug": "缺帧",
        "declined": "视觉证据不足",
        "rim_jitter": "投放框定位不一致",
        "validation_shift": "投放框定位不一致",
        "validation_missing": "5/6",
        "rim_too_close": "张爪空间不足",
    }
    if case == "validation_missing":
        with pytest.raises(live.validation.RimRepreviewError, match="5/6"):
            run()
    elif case in failure:
        with pytest.raises((ValueError, RuntimeError), match=failure[case]):
            run()
    else:
        run()
    assert confirm.call_count == int(case in ("operator", "declined"))
    if case in ("cancel", "rim_jitter"):
        reset.assert_not_called()
    if case in ("drift", "cancel", "rim_jitter", "rim_too_close", "validation_shift", "validation_missing"):
        bus.enable_torque.assert_not_called()
        bus.sync_write.assert_not_called()
        finished.assert_not_called()
        if case == "drift":
            report = json.loads((tmp_path / "result.json").read_text())
            assert not report["session_completed"] and "被移动" in report["stop"]["reason"]
        elif case == "cancel":
            assert not (tmp_path / "result.json").exists()
            assert not (tmp_path / "recheck.json").exists()
        else:
            recheck = json.loads((tmp_path / "recheck.json").read_text())
            assert not recheck["passed"] and failure[case] in recheck["error"]
            assert len(recheck["fresh_rims_mm"]) == 6
        return
    recheck = json.loads((tmp_path / "recheck.json").read_text())
    assert recheck["passed"] and not recheck["allowed_for_motion"]
    assert len(recheck["fresh_rims_mm"]) == 6
    if until != "place":
        assert recheck["fresh_rims_mm"][2] is None
        assert recheck["fresh_rims_mm"][0] != recheck["preview_rims_mm"][0]
    bus.enable_torque.assert_called_once()
    bus.disable_torque.assert_called()
    assert not any(registers["Torque_Enable"].values())
    rows = [json.loads(line) for line in next(tmp_path.glob("pick_*.jsonl")).read_text().splitlines()]
    frames = [row for row in rows if row["event"] == "frame"]
    report = json.loads((tmp_path / "result.json").read_text())
    if case == "operator":
        reset.assert_called_once_with([4, 5], retries=0)
        assert report["wrist_turn_verified"]["follower_raw"]["J4"] == current["wrist_flex"]
        events = [r["event"] for r in rows]
        assert events.index("wrist_turn_verified") < events.index("startup_torque")
        assert events.index("verified") < events.index("release_authorized") < events.index("placed")
    else:
        assert "wrist_turn_reset" not in report
    assert not report["allowed_for_motion"]
    assert report["session_completed"] == (case not in failure)
    placed = case in ("place", "operator", "low_current", "validation")
    if demo.validating:
        assert report["config"]["validation"] and report["unverified"] == 0
    else:
        assert "validation" not in report["config"] and "unverified" not in report
    assert report["counts"]["placed"] == int(placed)
    assert report["counts"]["grasps"] == int(placed or case == "grasp")
    assert report["operator_confirmations"] == int(case == "operator")
    assert report["config"]["until"] == until
    assert report["config"]["driver"] == "scripted"
    attempt = report["records"][0]
    if case == "overload":
        assert "Status 为 32" in report["task_error"]
        assert frames[-1]["j6_status"] == 32 and not frames[-1]["write_ok"]
        assert "j6_contact" not in attempt
    elif case in failure:
        assert failure[case] in report["task_error"]
    else:
        assert "S" in attempt and "xy_error_mm" in attempt["S"]
    if placed or case == "grasp":
        assert attempt["verified"]["source"] == ("operator_j6" if case == "operator" else "vision_j6")
        current, load = (70, -167) if case == "low_current" else (250, -350)
        assert attempt["j6_current_peak_raw"] == current and attempt["j6_load_min_raw"] == load
        assert attempt["j6_contact"]["current_raw"] == current
        assert attempt["j6_contact"]["load_raw"] == load
        assert attempt["j6_contact"]["opening"] == pytest.approx(10, abs=0.1)
        assert attempt["j6_contact"]["command"] == pytest.approx(9, abs=0.1)
        assert sum(row["event"] == "j6_contact" for row in rows) == 1
    if case == "uncertain":
        assert frames[-1]["j6_state"] == "闭合受阻" and frames[-1]["goal_verified"]
        assert frames[-1]["goal_readback_raw"]["J6"] == frames[-1]["follower_raw"]["J6"]
        assert "j6_contact" not in attempt and "handoff" not in attempt
    if placed:
        assert attempt["last_stage"] == "placed"
        assert report["config"]["speed_deg_s"] == 40
        assert report["config"]["speed_mm_s"] == 100
        assert attempt["release_authorized"]["rim_margin_mm"] >= 19
        assert attempt["release_authorized"]["above_rim_mm"] == pytest.approx(18, abs=1)
    assert rows[-1]["event"] == "stop" and rows[-1]["dropped"] == 0
    assert frames and frames[0]["phase"] == "ready"
    phases = {row["phase"] for row in frames}
    assert ("R" in phases) == placed
    if case == "declined":
        assert "verified" not in attempt and "B" not in phases
    if case not in failure:
        assert all(row.get("goal_verified") for row in frames)
        assert len(list(tmp_path.glob("*-S-*.png"))) == 2
    if placed or case == "grasp":
        assert any(r["event"] == "verified" for r in rows)
        assert any("driver_action" in r for r in frames)
    if placed:
        assert len(demo.scan().inside) == 1
        assert any(r["event"] == "placed" for r in rows)
        assert all(r["j6_state"] == "夹持保持" for r in frames if r["phase"] in ("B", "lower"))
    finished.assert_called_once()
