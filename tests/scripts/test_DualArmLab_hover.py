"""主摄悬停离线回归。用合成帧、项目 URDF 和内存寄存器，不打开真实设备。"""

import json
import sys
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from queue import Queue
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from scripts.DualArmLab import hover, hover_plan, hover_trial, pose
from scripts.DualArmLab.vision_calibration import Intrinsics, TopCalibration

START = [5, -25, 44, 72, -80, 14]
TIPS = [[4, 0, 0], [-24, -3, 4]]


def test_local_start_compares_live_feedback_without_replacing_it(tmp_path):
    ref = tmp_path / "hover_start.json"
    row = {
        "source": "follower",
        "arm_id": "test",
        "model_sha256": "model",
        "servo_calibration_sha256": "servo",
        "state": [*START[:5], 0.0],
        "outside_model": [],
    }
    hover.check_start(row, ref)
    ref.write_text(json.dumps(dict(row, purpose="hover_start_reference", allowed_for_motion=False)))
    live = dict(row, state=[START[0] + 0.1, *row["state"][1:]])
    hover.check_start(live, ref)
    with pytest.raises(ValueError, match="仅作参考"):
        hover.read_start(live, ref, execute=True)
    assert live["state"][0] == START[0] + 0.1
    with pytest.raises(ValueError, match="不匹配"):
        hover.check_start(dict(row, servo_calibration_sha256="other"), ref)
    opened = dict(row, state=START.copy())
    hover.check_start(opened, ref)
    assert opened["state"][5] == START[5] and json.loads(ref.read_text())["state"][5] == 0
    for i in range(5):
        moved = list(row["state"])
        moved[i] += 2
        with pytest.raises(ValueError, match=f"J{i + 1} "):
            hover.check_start(dict(row, state=moved), ref)


@pytest.fixture
def arm():
    pytest.importorskip("placo")
    return hover_plan.Arm(pose.FollowerFK(), TIPS)


@pytest.fixture
def camera():
    intrinsics = Intrinsics(
        "test", "top", "synthetic", np.array([[600.0, 0, 320], [0, 600, 240], [0, 0, 1]]), np.zeros(5)
    )
    transform = np.diag([1.0, -1.0, -1.0, 1.0])
    transform[:3, 3] = [0.255, -0.05, 0.5]
    return TopCalibration(intrinsics, transform, np.array([0, 0, 1]), 0, None)


def frame(shift=0):
    image = np.full((480, 640, 3), 155, dtype=np.uint8)
    image[228:253, 308 + shift : 333 + shift] = 24
    return image


def test_locate_single_cube(camera):
    cube = hover.locate(camera, [frame()] * 6)
    np.testing.assert_allclose(cube.top_mm, [255, -50, 20], atol=0.1)
    np.testing.assert_allclose(cube.pixel, [320, 240], atol=0.1)
    with pytest.raises(ValueError, match="6 帧"):
        hover.locate(camera, [frame()] * 5)
    with pytest.raises(ValueError, match="波动"):
        hover.locate(camera, [frame()] * 5 + [frame(10)])


@pytest.mark.parametrize("problem", ["empty", "two", "occluded", "hollow", "border", "wrong_size"])
def test_no_guess_when_target_invalid(camera, problem):
    image = frame()
    if problem == "empty":
        image[:] = 155
    elif problem == "two":
        image[228:253, 368:393] = 24
    elif problem == "occluded":
        image[228:239, 317:325] = 140
    elif problem == "hollow":
        image[235:246, 315:326] = 155
    elif problem == "border":
        image = frame(-307)
    else:
        image = image[:-1]
    with pytest.raises(ValueError):
        hover.locate(camera, [frame()] * 5 + [image])


def test_hover_limits_lift_then_returns(arm):
    p = arm.plan(START, [255, -50, 20])
    centres = p.tips_mm.mean(axis=1)
    assert np.max(np.abs(centres[: p.lift_end + 1, :2] - centres[0, :2])) < 0.15
    np.testing.assert_allclose(centres[-1], [255, -50, 80], atol=0.05)
    requests = p.round_trip()
    n = len(p.outbound)
    np.testing.assert_array_equal(requests[0], START)
    np.testing.assert_array_equal(requests[-1], START)
    assert np.all(requests[n : n + hover_plan.HOLD_FRAMES] == requests[n - 1])
    assert np.max(np.abs(np.diff(requests, axis=0))) * hover.FPS <= hover_plan.SPEED_DEG_S
    assert np.all(requests[:, 4:] == START[4:])
    assert all(not arm.fk.compute(q)["outside_model"] for q in p.outbound)


def test_folded_start_and_model_bias_never_mutate_raw(arm):
    q = [9, -38, 73, 71, -83, 14]
    corrected = hover_plan.Arm(arm.fk, TIPS, -6.2)
    p = corrected.plan(q, [299, -48, 17.6])
    np.testing.assert_array_equal(p.outbound[0], q)
    assert max(p.outbound[:, 3]) < 95
    np.testing.assert_allclose(p.tips_mm[-1].mean(axis=0), [299, -48, 77.6], atol=0.05)
    with pytest.raises(ValueError, match="J3"):
        corrected.plan([0, 0, -93, 40, 0, 14], [220, 15, 20])
    with pytest.raises(ValueError, match="太低"):
        arm.plan(q, [299, -48, 17.6])


@pytest.mark.parametrize("seed", [[3, 5, 37, 77, -86, 0], [5, 0, 36, 75, -84, 0], [-3, -11, 35, 80, -83, 0]])
def test_from_live_via_reference_keeps_opening_and_verifies_settle(arm, seed):
    # 关节以启动反馈为首帧，回程返回启动位置。途经点只指定前五轴。
    reference = [3, -14, 36, 80, -86, 14]
    saved = reference.copy()
    p = arm.via_start(seed, reference, [260, -65, 17.6])
    assert reference == saved
    assert p.ready_index is not None and p.lift_end < p.ready_index
    np.testing.assert_array_equal(p.outbound[0], seed)
    centres = p.tips_mm.mean(axis=1)
    assert np.linalg.norm(centres[: p.lift_end + 1, :2] - centres[0, :2], axis=1).max() < 0.2
    np.testing.assert_allclose(centres[-1], [260, -65, 77.6], atol=0.1)
    requests = p.round_trip()
    np.testing.assert_array_equal(requests[-1], seed)
    assert np.all(requests[:, 5] == seed[5])
    arrived = p.ready_index
    assert np.all(requests[arrived : arrived + hover.FPS + 1, :5] == reference[:5])
    assert abs(np.diff(requests, axis=0)).max() * hover.FPS <= hover_plan.SPEED_DEG_S
    for i in [arrived + hover.FPS, len(requests) - hover.FPS - 1 - arrived]:
        state = requests[i].copy()
        state[1] += 1.2
        with pytest.raises(RuntimeError, match="J2"):
            hover.check_tracking(i, SimpleNamespace(state=state), p, requests)


def test_closed_staging_and_obstacle_check(arm):
    reference = [3, -14, 36, 80, -86, 0]
    seed = [3, 4.8, 36.8, 77.45, -86, 0]
    probe = hover_plan.Arm(arm.fk, [[1.9, 0, 6.3]], -6.2, single_probe=True)
    p = probe.via_start(seed, reference, [299, -48, 17.6])
    assert p.tips_mm.shape == (len(p.outbound), 1, 3)
    assert p.tips_mm[p.lift_end, 0, 2] - p.tips_mm[0, 0, 2] > 18
    assert np.all(p.outbound[:, 5] == 0)
    with pytest.raises(ValueError, match="方块"):
        probe.via_start(seed, reference, [152, -20, 17.6])
    with pytest.raises(ValueError, match="开机位置"):
        probe.via_start(seed, reference, [299, -48, 25])
    with pytest.raises(ValueError, match="闭爪模型"):
        hover.run(SimpleNamespace(execute=True, closed_preview=True, diagnostic=Path("diagnostic")))


@pytest.mark.parametrize(
    ("initial", "target"),
    [
        (START, [600, -50, 20]),
        (START, [171, -14, 20]),
        (START, [255, np.nan, 20]),
        ([5, -25, 44, 96, -80, 14], [255, -50, 20]),
        (START, [360, -50, 20]),
    ],
)
def test_no_path_when_unsafe(arm, initial, target):
    with pytest.raises(ValueError):
        arm.plan(initial, target)


@pytest.mark.parametrize("option", ["offline", "diagnostic"])
def test_no_execution_on_recorded_inputs(option):
    options = {"execute": True, "offline": None, "diagnostic": None, "tips": ["one", "two"]}
    options[option] = Path("trial")
    with pytest.raises(ValueError, match="只能预演"):
        hover.run(SimpleNamespace(**options))


def test_no_motion_outside_verified_hull(arm, camera):
    hull = np.array([[10, -100], [240, -100], [240, 20], [10, 20]], np.float32)
    with pytest.raises(ValueError, match="验证区域"):
        hover.Setup(camera, arm, hull).check_area(hover.locate(camera, [frame()] * 6))


@pytest.fixture
def memory_bus(tmp_path, monkeypatch):
    pytest.importorskip("rustypot")
    from lerobot.motors import MotorCalibration
    from scripts.DualArmLab import devices, executor, motion_log, teleop_guard, vision_jog

    cfg = devices.load_config()
    follower = devices.SO101Follower(replace(cfg.robot, port="fake", calibration_dir=tmp_path, cameras={}))
    bus = follower.bus
    bus.calibration = {n: MotorCalibration(m.id, 0, 0, 500, 3500) for n, m in bus.motors.items()}
    registers = {
        k: dict.fromkeys(bus.motors, 0)
        for k in ["Status", "Torque_Enable", "Operating_Mode", "Present_Load", "Present_Current"]
    }
    ticks = bus._unnormalize(dict(enumerate(START, 1)))
    registers["Present_Position"] = {name: ticks[m.id] for name, m in bus.motors.items()}
    bus.read_calibration = Mock(return_value=bus.calibration.copy())
    bus.sync_read = Mock(side_effect=lambda k, **kw: registers[k].copy())
    bus.enable_torque = Mock(
        side_effect=lambda: registers["Torque_Enable"].update(dict.fromkeys(bus.motors, 1))
    )
    bus.disable_torque = Mock(
        side_effect=lambda **kw: registers["Torque_Enable"].update(dict.fromkeys(bus.motors, 0))
    )

    def write(k, data, **kw):
        assert k == "Goal_Position"
        registers[k] = data.copy()
        registers["Present_Position"] = data.copy()

    bus.sync_write = Mock(side_effect=write)
    # 内存总线随模拟帧推进时间，避免测试进程的暂停被计作真实串口延迟。
    now = 0.0

    def advance(seconds: float) -> None:
        nonlocal now
        now += seconds

    clock = SimpleNamespace(monotonic=lambda: now, perf_counter_ns=lambda: round(now * 1e9), sleep=advance)
    for module in (executor, teleop_guard, hover, hover_trial, vision_jog, motion_log):
        monkeypatch.setattr(module, "time", clock)
    monkeypatch.setattr(motion_log, "Queue", lambda maxsize: Queue(maxsize=4096))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda msg: "HOVER")
    monkeypatch.setattr(hover, "capture", lambda profile: [frame()] * 6)
    raw = registers["Present_Position"].copy()
    state = teleop_guard._units(bus, raw)
    return follower, registers, raw, [state[n] for n in hover.JOINTS]


def wrapped_bus(memory_bus, monkeypatch) -> Mock:
    from scripts.DualArmLab import teleop_guard as guard, wrist_turns

    follower, registers, _, _ = memory_bus
    bus = follower.bus
    monkeypatch.setattr(wrist_turns, "time", guard.time)
    registers["Phase"] = dict.fromkeys(bus.motors, 12)

    def reset(ids, *, retries):
        assert retries == 0 and not any(registers["Torque_Enable"].values())
        bus.sync_write.assert_not_called()
        bus.enable_torque.assert_not_called()
        for name, motor in bus.motors.items():
            if motor.id in ids:
                registers["Present_Position"][name] %= 4096
        return {}

    driver = SimpleNamespace(reset_turn_count=Mock(side_effect=reset), is_open=False)
    monkeypatch.setattr(bus, "_bus", driver)
    # 测试也可在锁文件对应的旧 rustypot 上运行。
    definition = bus._definition
    if not hasattr(definition("wrist_flex"), "supports_turn_count_reset"):
        monkeypatch.setattr(
            bus,
            "_definition",
            lambda n: SimpleNamespace(supports_turn_count_reset=True, register=definition(n).register),
        )
    return driver.reset_turn_count


@pytest.fixture
def servo_trial(arm, camera, memory_bus):
    from scripts.DualArmLab import teleop_guard

    follower, registers, _, _ = memory_bus
    bus = follower.bus
    for name, span in (("shoulder_lift", 2400), ("gripper", 1456)):
        bus.calibration[name] = replace(bus.calibration[name], range_min=600, range_max=600 + span)
    bus.read_calibration.return_value = bus.calibration.copy()
    fk = hover_trial.ServoFK(bus)
    robot = hover_trial.ServoArm(fk, -6.2, 1.5)
    camera.t_base_camera[:2, 3] = [0.29865, 0.01795]
    camera = replace(camera, intrinsics=replace(camera.intrinsics, source="real"), table_d_m=-0.0024)
    cube = hover.locate(camera, [frame()] * 6)
    ready = np.array([2.989, -13.934, 35.912, 80.0, -86.374, 0.0])

    def make(state):
        raw = bus._unnormalize(dict(enumerate(state, 1)))
        current = {n: raw[m.id] for n, m in bus.motors.items()}
        registers["Present_Position"] = current.copy()
        seed = np.array(list(teleop_guard._units(bus, current).values()))
        setup = hover.Setup(camera, robot, None)
        trial = hover_trial.Trial(setup, seed, ready, np.array([[300, 0]]), scene_cube=cube)
        return trial, seed, cube, current

    return make


@pytest.mark.parametrize(
    "state",
    [
        [3, -89.54, 93.41, -82.46, -86.37, 0],  # 现场朝上停放
        [3, -103, 93, -82, -86, 14],  # 超出通用 URDF，仍在本机行程内
        [3, 0, -15, 70, -86, 14],  # 低于旧的 J3 启动门槛
        [3, -89.54, 93.41, -82.46, -86.37, 100],
    ],
)
def test_servo_entry_preserves_live_opening(servo_trial, memory_bus, state):
    from scripts.DualArmLab import executor
    from scripts.DualArmLab.interface import action_request

    trial, seed, cube, raw = servo_trial(state)
    arm = trial.setup.arm
    path = trial.plan(seed, cube)
    entry = trial.plan(seed, cube, start_only=True)
    assert path.contact_z_mm is None
    np.testing.assert_array_equal(path.outbound[0], seed)
    np.testing.assert_allclose(path.outbound[: path.ready_index + 1], entry.outbound)
    np.testing.assert_allclose(entry.outbound[-1, :5], trial.ready[:5])
    assert np.all(path.one_way()[:, 5] == seed[5])
    assert trial.ready[5] == 0
    assert np.min(entry.tips_mm[:, :, 2]) >= hover_trial.TABLE_Z + 19
    assert np.min(path.tips_mm[-1, :, 2]) >= cube.top_mm[2] + 50
    assert np.max(abs(np.diff(path.outbound, axis=0))) * hover.FPS <= 30
    assert np.max(np.linalg.norm(np.diff(path.tips_mm.mean(1), axis=0), axis=1)) * hover.FPS <= 75
    np.testing.assert_allclose(path.tips_mm[-1].mean(0)[:2], cube.top_mm[:2], atol=0.1)
    if seed[5]:
        assert not np.allclose(arm.tip_offsets(seed[5])[1], arm.tip_offsets(0)[1])
        np.testing.assert_allclose(arm.tip_offsets(seed[5])[0], arm.tip_offsets(0)[0])
    bus = memory_bus[0].bus
    executor._check_sequence(
        bus,
        [action_request(q.tolist()) for q in path.one_way()],
        raw,
        tracking=executor.HoldTracking.for_trial(bus, 30),
    )
    bus.sync_write.assert_not_called()


def test_servo_range_and_clearance_still_enforced(arm, servo_trial, memory_bus):
    from scripts.DualArmLab import teleop_guard

    trial, seed, cube, _ = servo_trial([3, -103, 93, -82, -86, 14])
    assert arm.fk.compute(seed)["outside_model"] == ["J2"]
    assert trial.setup.arm.fk.compute(seed)["outside_model"] == []
    with pytest.raises(ValueError, match="J2.*校准范围"):
        trial.plan(seed - [0, 4, 0, 0, 0, 0], cube)
    with pytest.raises(ValueError, match="竖直向下"):
        trial.setup.arm.forward(seed)
    blocked = replace(cube, top_mm=trial.setup.arm.forward(trial.ready).mean(0))
    blocked.top_mm[2] = cube.top_mm[2]
    with pytest.raises(ValueError, match="方块"):
        replace(trial, scene_cube=blocked).plan(seed, blocked, start_only=True)
    follower, registers, _, _ = memory_bus
    registers["Present_Position"]["shoulder_lift"] = 599
    with pytest.raises(ValueError, match="J2 实际位置"):
        teleop_guard._positions(follower.bus, follower=True, torque=0)


def test_high_open_start_feedback_until_release(servo_trial, memory_bus, monkeypatch, tmp_path):
    termios = pytest.importorskip("termios")
    follower, registers, _, _ = memory_bus
    trial, seed, cube, raw = servo_trial([3, -89.54, 93.41, -82.46, -86.37, 14])
    path = trial.plan(seed, cube)
    monkeypatch.setattr(termios, "tcflush", lambda *args: None)
    monkeypatch.setattr(hover.select, "select", lambda *args: ([1], [], []))
    monkeypatch.setattr(sys.stdin, "readline", lambda: "RELEASE")
    hover._confirm_and_follow(
        follower, raw, trial.setup, cube, path, (), trial_check=trial.check, hold=True, log_directory=tmp_path
    )
    assert not any(registers["Torque_Enable"].values())
    goals = [c.args[1] for c in follower.bus.sync_write.call_args_list if c.args[0] == "Goal_Position"]
    assert len(goals) == 1 + 2 * len(path.one_way())
    assert all(goal["gripper"] == raw["gripper"] for goal in goals)


@pytest.mark.parametrize("opening", [0, 14, 100])
def test_raised_ready_goes_directly_to_cube_and_back(servo_trial, opening):
    trial, seed, cube, _ = servo_trial([3, -89.54, 93.41, -82.46, -86.37, opening])
    trial.ready = np.array([*seed[:5], 0.0])
    path = trial.plan(seed, cube)
    assert path.ready_index == 0 and path.turn_on_approach
    assert path.tips_mm[:, :, 2].min() >= cube.top_mm[2] + 50
    np.testing.assert_allclose(path.tips_mm[-1].mean(0)[:2], cube.top_mm[:2], atol=0.1)
    trial.setup.arm.forward(path.outbound[-1])
    requests = path.round_trip(to_start=True)
    first = len(path.outbound)
    last = first + hover_plan.HOLD_FRAMES
    assert np.all(requests[first:last] == path.outbound[-1])
    np.testing.assert_array_equal(requests[last : -hover.FPS], path.outbound[hover.FPS : -1][::-1])
    assert np.all(requests[-hover.FPS :] == seed)
    assert np.all(requests[:, 5] == seed[5])
    assert abs(np.diff(requests, axis=0)).max() * hover.FPS <= 30
    assert np.all(path.one_way()[-1] == path.outbound[-1])
    with pytest.raises(ValueError, match="完整接近"):
        trial.plan(seed, cube, start_only=True).round_trip(to_start=True)


def test_return_skips_lift_from_table_and_keeps_the_taught_start(servo_trial):
    trial, seed, cube, _ = servo_trial([7.82, -25.8, 71.52, 76.57, -86.37, 0])
    cube = replace(cube, top_mm=np.array([234.3, -5.4, 17.6]))
    trial = replace(
        trial, ready=np.array([3, -89.54, 93.41, -82.46, -86.37, 0]), scene_cube=cube, table_contact=True
    )
    path = trial.plan(seed, cube)
    assert path.contact_z_mm is not None
    assert 0 < path.lift_end < path.ready_index
    path.check_cube(cube.top_mm)
    requests = path.round_trip(to_start=True)
    back = requests[len(path.outbound) + hover_plan.HOLD_FRAMES :]
    np.testing.assert_array_equal(back[-1], trial.ready)
    assert not np.any(np.all(back == seed, axis=1))
    assert min(trial.setup.arm.forward(q, require_down=False)[:, 2].min() for q in back) > 80


def test_automatic_return_aborts_on_stale_feedback(servo_trial, memory_bus, tmp_path):
    follower, registers, _, _ = memory_bus
    trial, seed, cube, raw = servo_trial([3, -89.54, 93.41, -82.46, -86.37, 0])
    trial.ready = seed.copy()
    path = trial.plan(seed, cube)
    bus = follower.bus
    read = bus.sync_read.side_effect
    # 保持结束后，在回程开始时模拟一次 300 ms 的反馈延迟。
    failed_at = 1 + 2 * (len(path.outbound) + hover_plan.HOLD_FRAMES + 5)

    def delayed(key, **kwargs):
        if key == "Present_Position" and bus.sync_write.call_count == failed_at:
            hover.time.sleep(0.3)
        return read(key, **kwargs)

    bus.sync_read.side_effect = delayed
    with pytest.raises(RuntimeError, match="过期指令"):
        hover._confirm_and_follow(
            follower,
            raw,
            trial.setup,
            cube,
            path,
            (),
            trial_check=trial.check,
            hold=True,
            return_to_start=True,
            log_directory=tmp_path,
        )
    assert bus.sync_write.call_count == failed_at
    assert not any(registers["Torque_Enable"].values())


@pytest.mark.parametrize("mode", ["start_only", "return", "stay"])
def test_raised_ready_is_the_return_destination(servo_trial, memory_bus, monkeypatch, tmp_path, mode):
    termios = pytest.importorskip("termios")
    follower, registers, _, _ = memory_bus
    trial, seed, cube, raw = servo_trial([9, -75, 80, -75, -86.37, 14])
    trial.ready = np.array([3, -89.54, 93.41, -82.46, -86.37, 0])
    only = mode == "start_only"
    returning = mode == "return"
    path = trial.plan(seed, cube, start_only=only)
    monkeypatch.setattr("builtins.input", lambda prompt: "START" if only else "HOVER")
    monkeypatch.setattr(termios, "tcflush", lambda *args: None)
    monkeypatch.setattr(hover.select, "select", lambda *args: ([1], [], []))
    monkeypatch.setattr(sys.stdin, "readline", lambda: "RELEASE")
    hover._confirm_and_follow(
        follower,
        raw,
        trial.setup,
        cube,
        path,
        (),
        trial_check=trial.check,
        hold=True,
        start_only=only,
        return_to_start=returning,
        log_directory=tmp_path,
    )
    assert not any(registers["Torque_Enable"].values())
    goals = [c.args[1] for c in follower.bus.sync_write.call_args_list]
    assert all(goal["gripper"] == raw["gripper"] for goal in goals)
    expected = path.outbound[-1] if mode == "stay" else path.outbound[path.ready_index]
    ticks = follower.bus._unnormalize(dict(enumerate(expected, 1)))
    assert goals[-1] == {n: ticks[m.id] for n, m in follower.bus.motors.items()}
    assert goals[-1] != raw
    rows = [json.loads(line) for line in next(tmp_path.glob("replay*.jsonl")).read_text().splitlines()]
    events = [row["event"] for row in rows if row["event"] in {"hover_hold", "start_hold"}]
    assert events == (["hover_hold"] if not only else []) + (["start_hold"] if mode != "stay" else [])
    if returning:
        assert next(r for r in rows if r["event"] == "hover_hold")["horizontal_error_mm"] < 1
        assert len(goals) == 1 + 2 * len(path.round_trip(to_start=True))


def test_save_start_is_read_only_and_never_overwrites(memory_bus, tmp_path, monkeypatch):
    from scripts.DualArmLab import devices

    follower, _, _, state = memory_bus
    file = tmp_path / "new-start.jsonl"
    monkeypatch.setattr(devices, "open_follower", lambda cfg: nullcontext(follower))
    monkeypatch.setattr(devices, "calibration_path", lambda arm: Path(__file__))
    monkeypatch.setattr(hover_trial.visual, "calibration", Mock(side_effect=AssertionError("不读相机")))
    args = SimpleNamespace(save_start=file)
    hover_trial.run(args)
    rows = [json.loads(line) for line in file.read_text().splitlines()]
    assert len(rows) == hover_trial.PARK_SAMPLES
    assert all(row["purpose"] == "hover_ready" and row["state"] == state for row in rows)
    with pytest.raises(ValueError, match="文件已存在"):
        hover_trial.run(args)
    follower.bus.sync_write.assert_not_called()
    follower.bus.enable_torque.assert_not_called()


@pytest.mark.parametrize("fault", ["none", "cancel", "shift", "start", "jam", "goal"])
def test_hover_motion_on_memory_bus(arm, camera, memory_bus, fault, monkeypatch, tmp_path):
    follower, registers, raw, state = memory_bus
    bus = follower.bus
    camera = replace(camera, intrinsics=replace(camera.intrinsics, source="real"))
    setup = hover.Setup(camera, arm, np.array([[200, -100], [320, -100], [320, 0], [200, 0]], np.float32))
    cube = hover.locate(camera, [frame()] * 6)
    path = arm.plan(state, cube.top_mm)
    if fault == "cancel":
        monkeypatch.setattr("builtins.input", lambda prompt: "NO")
    if fault == "shift":
        monkeypatch.setattr(hover, "capture", lambda profile: [frame(8)] * 6)
    if fault == "start":
        registers["Present_Position"]["shoulder_lift"] += 4
    if fault in ("jam", "goal"):
        write = bus.sync_write.side_effect

        def broken(k, data, **kw):
            write(k, data, **kw)
            if fault == "jam":
                registers["Present_Position"]["elbow_flex"] = raw["elbow_flex"]
            elif data != raw:
                registers["Goal_Position"]["wrist_flex"] += 1

        bus.sync_write.side_effect = broken

    def run():
        hover.execute(follower, raw, setup, cube, path, ())

    if fault in ("shift", "start"):
        with pytest.raises(ValueError, match="位置已改变|起点变动"):
            run()
    elif fault in ("jam", "goal"):
        with pytest.raises(RuntimeError, match="没有跟上|回读不一致"):
            run()
    else:
        run()
    assert not any(registers["Torque_Enable"].values())
    if fault in ("cancel", "shift", "start"):
        bus.sync_write.assert_not_called()
        bus.enable_torque.assert_not_called()
    else:
        bus.disable_torque.assert_called()
    if fault == "none":
        assert registers["Present_Position"] == raw
        log = next((tmp_path / "dualarmlab-logs/hover").glob("*.jsonl"))
        records = [json.loads(line) for line in log.read_text().splitlines()]
        frames = [r for r in records if r["event"] == "frame"]
        assert len(frames) == 2 * len(path.round_trip())
        assert all(r["goal_verified"] for r in frames)
        assert all(r["command_raw"]["J6"] == raw["gripper"] for r in frames)


def test_trial_uses_contacts_and_rejects_inconsistent_refs():
    spans = np.array([[42.7, 143.9], [64.7, 103.5], [19.9, 181.5]])
    assert hover_trial.elbow_offset(spans) == pytest.approx(-6.2, abs=0.1)
    spans[1, 1] += 10
    with pytest.raises(ValueError, match="轴距"):
        hover_trial.elbow_offset(spans)
    xy = np.array([[0, 0], [-22, 38], [22, 38], [22, -38], [-22, -38], [0, 0]])
    touches = np.c_[340 - xy[:, 1], -60 + xy[:, 0], np.full(6, 1.6)]
    transform, errors = hover_trial.align(xy, touches)
    np.testing.assert_allclose(transform[:3, 3], [340, -60, 1.6])
    assert errors.max() < 1e-6
    touches[-1, 0] += 8
    with pytest.raises(ValueError, match="接触"):
        hover_trial.align(xy, touches)


def test_trial_pitch_selection_without_xy_prefilter(arm, camera):
    rest = np.array([3, 5, 37, 77, -86, 0.0])
    ready = np.array([3, -14, 36, 80, -86, 0.0])
    robot = hover_plan.Arm(arm.fk, hover_trial.TIPS, -6.2)
    trial = hover_trial.Trial(hover.Setup(camera, robot, None), rest, ready, np.array([[325, -77]]))
    for xyz in ([342, -86, 17.6], [300, -65, 17.6], [310, 0, 17.6]):
        cube = hover.Cube(np.array(xyz), np.array([415, 317]), 0.7)
        path = trial.plan(rest, cube)
        assert path.outbound[:, 3].max() <= 90
        assert np.all(path.one_way()[:, 5] == 0)
        np.testing.assert_allclose(path.tips_mm[-1].mean(0), cube.top_mm + [0, 0, 75], atol=0.05)
        np.testing.assert_allclose(path.one_way()[-1], path.outbound[-1])
    # 旧矩形四边外的目标都能进入规划。超出接近距离仍由轨迹规划拒绝。
    for xyz in ([249, 0, 17.6], [356, 0, 17.6], [310, -111, 17.6], [310, 111, 17.6]):
        trial.check(replace(cube, top_mm=np.array(xyz)))
    with pytest.raises(ValueError, match="接近距离"):
        trial.plan(rest, replace(cube, top_mm=np.array([500, 0, 17.6])))
    with pytest.raises(ValueError, match="方块顶心"):
        trial.check(replace(cube, top_mm=np.array([np.nan, 0, 17.6])))
    with pytest.raises(ValueError, match="离桌"):
        trial.check(replace(cube, top_mm=np.array([310, 0, 18.6])))
    opened = trial.plan([*rest[:5], 10], cube)
    assert np.all(opened.outbound[:, 5] == 10)
    resettled = rest.copy()
    resettled[3] += 1.4
    np.testing.assert_allclose(trial.plan(resettled, cube).outbound[0], resettled)
    with pytest.raises(ValueError, match="自然停放位置"):
        trial.plan(rest + [0, 0, 0, 9, 0, 0], cube)


@pytest.mark.parametrize(
    "park,xy,pixel",
    [
        ([86.505, -22.374, 62.637, 67.868], (273.65, -88.39), (404.3, 227.3)),
        ([86.505, -22.374, 62.637, 67.868], (298.39, -26.84), (482.4, 254.9)),
        ([-50.022, 3.385, 39.692, 78.242], (183.3, -98.2), (380.4, 115.5)),
    ],
)
def test_side_park_uses_model_limits_and_full_path_checks(arm, camera, park, xy, pixel):
    """实测侧向停放，覆盖旧触点半径和旧 XY 范围以外的目标。"""
    seed = np.array([*park, -86.374, 0.069])
    ready = np.array([2.989, -13.934, 35.912, 80.0, -86.374, 0])
    cube = hover.Cube(np.array([*xy, 17.6]), np.array(pixel), 0.7)
    robot = hover_plan.Arm(arm.fk, hover_trial.TIPS, -6.2, trial_speed=1.5)
    trial = hover_trial.Trial(
        hover.Setup(camera, robot, None),
        seed,
        ready,
        np.array([[291.85, -49.75]]),
        table_contact=True,
        scene_cube=cube,
    )
    entry = trial.plan(seed, cube, start_only=True)
    path = trial.plan(seed, cube)
    assert path.ready_index == len(entry.outbound) - 1
    np.testing.assert_allclose(path.outbound[: len(entry.outbound)], entry.outbound)
    np.testing.assert_allclose(path.outbound[0], seed)
    np.testing.assert_allclose(path.outbound[path.ready_index, :5], ready[:5])
    np.testing.assert_allclose(path.tips_mm[-1].mean(0), cube.top_mm + [0, 0, 75], atol=0.05)
    assert np.all(path.outbound[:, 5] == seed[5])
    assert np.max(abs(np.diff(path.outbound[:, 0]))) * hover.FPS <= robot.speed_deg_s
    for limit in (-110, 110):
        with pytest.raises(ValueError, match="J1 距模型限位"):
            trial.plan([limit, *seed[1:]], cube)


def test_hold_tracking_is_separate_from_command_step(memory_bus):
    from scripts.DualArmLab import executor, teleop_guard

    follower, _, raw, _ = memory_bus
    bus = follower.bus
    tracking = executor.HoldTracking.for_trial(bus, hover_plan.SPEED_DEG_S)
    assert set(tracking.lag_raw) == set(hover.JOINTS) - {"gripper"}
    for name, limit in tracking.lag_raw.items():
        assert limit == 170  # 15° 向下取整
        assert tracking.slew_raw[name] == 7
        for sent in (True, False):
            for sign in (-1, 1):
                tracking.check(raw, {**raw, name: raw[name] + sign * limit}, sent=sent)
                with pytest.raises(RuntimeError, match="15°"):
                    tracking.check(raw, {**raw, name: raw[name] + sign * (limit + 1)}, sent=sent)
    assert teleop_guard._step_counts(bus, follower.config.max_relative_target)["shoulder_lift"] == 22
    with pytest.raises(ValueError, match="单程"):
        executor.run_automatic(follower, Mock(), actions=[], trial_speed_deg_s=18)
    bus.enable_torque.assert_not_called()


def test_start_only_stops_at_recorded_pose(arm, camera, monkeypatch):
    rest = np.array([3, 5, 37, 77, -86, 0.0])
    ready = np.array([3, -14, 36, 80, -86, 0.0])
    seed = np.array([15.56, -2.42, 45.41, 73.32, -86, 0.0])
    robot = hover_plan.Arm(arm.fk, hover_trial.TIPS, -6.2)
    trial = hover_trial.Trial(hover.Setup(camera, robot, None), rest, ready, np.array([[325, -77]]))
    cube = hover.Cube(np.array([342, -86, 17.6]), np.array([415, 317]), 0.7)
    monkeypatch.setattr(robot, "plan", Mock(side_effect=AssertionError("不可规划后续接近")))
    entry = trial.plan(seed, cube, start_only=True)
    assert entry.ready_index == len(entry.outbound) - 1
    np.testing.assert_allclose(entry.outbound[0], seed)
    np.testing.assert_allclose(entry.one_way()[-1], ready)
    assert np.max(entry.tips_mm[:, :, 0]) < 200
    opened = trial.plan(seed + [0, 0, 0, 0, 0, 5], cube, start_only=True)
    assert np.all(opened.outbound[:, 5] == 5)
    with pytest.raises(ValueError, match="自然停放"):
        trial.plan(seed + [30, 0, 0, 0, 0, 0], cube, start_only=True)


@pytest.mark.parametrize(
    "joints", [[15.65, -2.33, 45.32, 73.32, -86, 0.0], [5.71, -22.46, 63.25, 73.05, -86.29, 0.0]]
)
def test_faster_trial_replans_from_rest_after_release(arm, camera, memory_bus, joints):
    from scripts.DualArmLab import executor

    rest = np.array([3, 5, 37, 77, -86, 0.0])
    ready = np.array([3, -14, 36, 80, -86, 0.0])
    seed = np.array(joints)
    cube = hover.Cube(np.array([346, -41, 17.6]), np.array([467, 317]), 0.7)
    plans = []
    for speed in (None, 1.0, 1.5):
        robot = hover_plan.Arm(arm.fk, hover_trial.TIPS, -6.2, trial_speed=speed)
        trial = hover_trial.Trial(hover.Setup(camera, robot, None), rest, ready, np.array([[330, -37]]))
        path = trial.plan(seed, cube)
        np.testing.assert_allclose(path.outbound[0], seed)
        np.testing.assert_allclose(path.outbound[path.ready_index], ready)
        np.testing.assert_allclose(path.tips_mm[-1].mean(0), cube.top_mm + [0, 0, 75], atol=0.05)
        assert abs(np.diff(path.one_way(), axis=0)).max() * hover.FPS <= robot.speed_deg_s
        assert (
            np.linalg.norm(np.diff(path.tips_mm.mean(1), axis=0), axis=1).max() * hover.FPS
            <= robot.speed_mm_s
        )
        plans.append(path)
    assert len(plans[2].outbound) < len(plans[1].outbound) < len(plans[0].outbound)
    np.testing.assert_allclose(plans[0].outbound[-1], plans[1].outbound[-1])
    np.testing.assert_allclose(plans[1].outbound[-1], plans[2].outbound[-1])
    assert (robot.speed_deg_s, robot.speed_mm_s) == (30, 75)
    assert np.all(plans[2].outbound[:, 5] == seed[5])
    bus = memory_bus[0].bus
    limits = executor.HoldTracking.for_trial(bus, 20)
    assert limits.lag_raw["shoulder_lift"] == 170
    assert limits.slew_raw["shoulder_lift"] == 8
    fast = executor.HoldTracking.for_trial(bus, 30)
    assert fast.lag_raw == limits.lag_raw
    assert fast.slew_raw["shoulder_lift"] == 12
    for unsupported in (21, 31, float("nan")):
        with pytest.raises(ValueError, match="速度超限"):
            executor.HoldTracking.for_trial(bus, unsupported)
    with pytest.raises(ValueError, match="倍速"):
        hover_plan.Arm(arm.fk, hover_trial.TIPS, trial_speed=2)


def test_contact_lift_requires_matching_measurement_and_preserves_target(arm, camera):
    rest = np.array([5.63, -5.14, 45.41, 57.41, -86.37, 0.0])
    ready = np.array([3, -14, 36, 80, -86.37, 0.0])
    cube = hover.Cube(np.array([346, -41, 17.6]), np.array([467, 317]), 0.7)
    robot = hover_plan.Arm(arm.fk, hover_trial.TIPS, -6.2, trial_speed=1.0)
    trial = hover_trial.Trial(hover.Setup(camera, robot, None), rest, ready, np.array([[330, -37]]))
    with pytest.raises(ValueError, match="自然停放位置"):
        trial.plan(rest, cube)
    trial.table_contact = True
    with pytest.raises(ValueError, match="触桌姿态"):
        trial.plan(rest + [0.5, 0, 0, 0, 0, 0], cube)
    with pytest.raises(ValueError, match="偏离"):
        robot.to_start(rest, ready, cube.top_mm, contact_z_mm=hover_trial.TABLE_Z - 6)
    path = trial.plan(rest, cube)
    assert path.contact_z_mm == pytest.approx(path.tips_mm[0, :, 2].min())
    assert np.min(np.diff(path.tips_mm[: path.lift_end + 1, :, 2], axis=0)) >= -0.05
    assert path.tips_mm[path.lift_end :, :, 2].min() >= hover_trial.TABLE_Z + 19
    np.testing.assert_allclose(path.outbound[path.ready_index], ready)
    np.testing.assert_allclose(path.tips_mm[-1].mean(0), cube.top_mm + [0, 0, 75], atol=0.05)


def test_session_locks_the_new_park_and_cube(arm, camera):
    seed = np.array([5.36, -27.56, 67.91, 71.03, -86.37, 0.0])
    ready = np.array([3, -14, 36, 80, -86.37, 0.0])
    cube = hover.Cube(np.array([283.45, -31.73, 17.6]), np.array([475, 236]), 0.7)
    robot = hover_plan.Arm(arm.fk, hover_trial.TIPS, -6.2, trial_speed=1.5)
    trial = hover_trial.Trial(
        hover.Setup(camera, robot, None), seed, ready, np.array([[292, -50]]), scene_cube=cube
    )
    with pytest.raises(ValueError, match="换位原图"):
        trial.plan(seed, replace(cube, top_mm=cube.top_mm + [3, 0, 0]))
    with pytest.raises(ValueError, match="换位停放记录"):
        trial.plan(seed + [0, 1, -1, 0, 0, 0], cube)
    path = trial.plan(seed, cube)
    np.testing.assert_allclose(path.tips_mm[-1].mean(0), cube.top_mm + [0, 0, 75], atol=0.05)


@pytest.mark.parametrize("mode", ["preview", "cancel", "moved", "unstable", "execute", "return", "wrapped"])
def test_new_hover_session(arm, camera, memory_bus, tmp_path, monkeypatch, mode):
    """旧目标不参与新试次。只有本轮复拍一致且现场确认才运行，保持后卸力。"""
    from scripts.DualArmLab import devices

    termios = pytest.importorskip("termios")
    follower, registers, _, _ = memory_bus
    bus = follower.bus
    rest = [5.36, -27.56, 67.91, 71.03, -86.37, 0.0]
    ticks = bus._unnormalize(dict(enumerate(rest, 1)))
    raw = {name: ticks[m.id] for name, m in bus.motors.items()}
    registers["Present_Position"] = raw.copy()
    if mode == "wrapped":
        reset = wrapped_bus(memory_bus, monkeypatch)
        registers["Present_Position"]["wrist_flex"] += 4096
    original = registers["Present_Position"].copy()
    camera.t_base_camera[:2, 3] = [0.283, -0.032]
    camera = replace(camera, intrinsics=replace(camera.intrinsics, source="real"), table_d_m=-0.0024)
    profile = (tmp_path, {"setup_id": "local"}, {}, "intrinsics")
    old = {
        "setup_id": "local",
        "purpose": "local_contact_trial",
        "intrinsics_sha256": "intrinsics",
        "board": "board.png",
        "points": [],
        "spans": [],
        "start": "start.jsonl",
        "contacts": [],
        "scene_images": ["old.png"],
        "park": "old.jsonl",
        "park_reference": "observed_table_contact",
    }
    root = tmp_path / "data"
    root.mkdir()
    file = root / "hover_trial.json"
    file.write_text(json.dumps(old))
    monkeypatch.setattr(hover_trial.visual, "ROOT", tmp_path)
    monkeypatch.setattr(hover_trial.visual, "calibration", lambda *args: profile)
    monkeypatch.setattr(devices, "open_follower", lambda cfg: nullcontext(follower))
    monkeypatch.setattr(devices, "calibration_path", lambda arm: file)
    monkeypatch.setattr(termios, "tcflush", lambda *args: None)
    monkeypatch.setattr(hover.select, "select", lambda *args: ([1], [], []))
    monkeypatch.setattr(sys.stdin, "readline", lambda: "RELEASE")
    monkeypatch.setattr("builtins.input", lambda prompt: "" if mode == "cancel" else "HOVER")

    def capture(_):
        if mode == "unstable":
            registers["Present_Position"]["wrist_flex"] += 12
        return [frame(9 if mode == "moved" and take.call_count > 1 else 0)] * 6

    take = Mock(side_effect=capture)
    monkeypatch.setattr(hover, "capture", take)

    def measured(index, profile, row, fk, *, trial_speed):
        saved = json.loads(index.read_text())
        assert saved["park_reference"] == "session_park"
        samples = Path(saved["park"]).read_text().splitlines()
        assert len(samples) == 20 and all(json.loads(s)["follower_raw"] == original for s in samples)
        if mode == "wrapped":
            reset.assert_not_called()
            assert row["preview_raw"] == raw
        cube = hover.locate(camera, [cv2.imread(file) for file in saved["scene_images"]])
        robot = hover_plan.Arm(fk, hover_trial.TIPS, -6.2, trial_speed=trial_speed)
        return hover_trial.Trial(
            hover.Setup(camera, robot, None),
            np.array(row["state"]),
            np.array([3, -14, 36, 80, -86.37, 0]),
            np.array([[292, -50]]),
            scene_cube=cube,
        )

    monkeypatch.setattr(hover_trial, "measure", measured)
    args = SimpleNamespace(
        measurements=None,
        round=1,
        resample=1.5,
        start_only=False,
        return_to_start=mode in ("return", "moved", "cancel"),
        execute=mode != "preview",
        save_start=None,
        start=None,
    )
    if mode in ("moved", "unstable"):
        with pytest.raises(ValueError, match="换位原图|保持静止"):
            hover_trial.run(args)
    else:
        hover_trial.run(args)
    assert json.loads(file.read_text()) == old
    assert not any(registers["Torque_Enable"].values())
    assert take.call_count == (2 if mode in ("execute", "return", "wrapped", "moved") else 1)
    if mode not in ("execute", "return", "wrapped"):
        bus.sync_write.assert_not_called()
        bus.enable_torque.assert_not_called()
    else:
        folder = next((tmp_path / "dualarmlab-logs/hover").iterdir())
        preview = json.loads((folder / "preview.json").read_text())
        assert (preview["speed_deg_s"], preview["speed_mm_s"]) == (30, 75)
        rows = [json.loads(line) for line in next(folder.glob("replay*.jsonl")).read_text().splitlines()]
        assert preview["return_to_start"] == (mode == "return")
        assert next(r for r in rows if r["event"] == "hover")["hold_at_target"] == (mode != "return")
        if mode == "wrapped":
            reset.assert_called_once_with([4], retries=0)
            assert preview["wrist_turn_pending"]
            assert (
                next(r for r in rows if r["event"] == "wrist_turn_verified")["follower_raw"]["J4"]
                == raw["wrist_flex"]
            )
        if mode == "return":
            assert preview["seconds_to_final_pose"] > preview["outbound_seconds"] + 3
            assert preview["hover_pause_seconds"] == 3
            np.testing.assert_allclose(preview["final_joints"][:5], [3, -14, 36, 80, -86.37])
            assert next(r for r in rows if r["event"] == "start_hold")["target"] == preview["final_joints"]
        assert next(r for r in rows if r["event"] == "hover_hold")["horizontal_error_mm"] < 1
        assert rows[-2]["torque"] == [0] * 6
        assert all(r["command_raw"]["J6"] == raw["gripper"] for r in rows if r["event"] == "frame")
        assert registers["Present_Position"] != raw


@pytest.mark.parametrize("result", ["settled", "mixed", "off", "fault", "moved"])
def test_trial_mixed_start_only_rereads_without_writing(memory_bus, result):
    from scripts.DualArmLab import executor

    follower, registers, raw, state = memory_bus
    bus = follower.bus
    write = bus.sync_write.side_effect
    read = bus.sync_read.side_effect
    count = 0

    def partial(k, data, **kw):
        write(k, data, **kw)
        if bus.sync_write.call_count == 1:
            registers["Torque_Enable"].update(dict.fromkeys(bus.motors, 1))
            registers["Torque_Enable"]["shoulder_lift"] = 0

    def check(k, **kw):
        nonlocal count
        if k == "Torque_Enable" and bus.sync_write.call_count == 1:
            count += 1
            if count == 2:
                if result == "settled":
                    registers[k]["shoulder_lift"] = 1
                if result == "off":
                    registers[k].update(dict.fromkeys(bus.motors, 0))
                if result == "fault":
                    registers["Status"]["shoulder_lift"] = 32
                if result == "moved":
                    registers["Present_Position"]["shoulder_lift"] += 50
        return read(k, **kw)

    bus.sync_write.side_effect = partial
    bus.sync_read.side_effect = check
    check_feedback = Mock()

    def run():
        executor.run_automatic(
            follower,
            Mock(),
            actions=[hover.action_request(state)],
            verify_goals=True,
            check_feedback=check_feedback,
            hold_until=lambda: True,
            trial_speed_deg_s=20,
        )

    if result == "settled":
        run()
        assert check_feedback.call_count == 2
        assert bus.sync_write.call_count == 3
    else:
        with pytest.raises((ValueError, RuntimeError), match="部分关节|未全部|Status|移动"):
            run()
        check_feedback.assert_not_called()
        assert bus.sync_write.call_count == 1
    assert bus.sync_write.call_args_list[0].args[1] == raw
    bus.enable_torque.assert_not_called()
    assert not any(registers["Torque_Enable"].values())


@pytest.mark.parametrize("word", ["HOVER", "START"])
def test_start_only_explicit_terminal_command(arm, camera, memory_bus, monkeypatch, tmp_path, word):
    termios = pytest.importorskip("termios")
    follower, registers, raw, state = memory_bus
    setup = hover.Setup(replace(camera, intrinsics=replace(camera.intrinsics, source="real")), arm, None)
    cube = hover.locate(camera, [frame()] * 6)
    path = arm.to_start(state, [3, -14, 36, 80, -86, 14], cube.top_mm)
    monkeypatch.setattr(termios, "tcflush", lambda *args: None)
    monkeypatch.setattr(hover.select, "select", lambda *args: ([1], [], []))
    monkeypatch.setattr(sys.stdin, "readline", lambda: "RELEASE")
    monkeypatch.setattr("builtins.input", lambda prompt: word)
    hover._confirm_and_follow(
        follower, raw, setup, cube, path, (), trial_check=lambda c: None, hold=True, start_only=True
    )
    if word == "HOVER":
        follower.bus.sync_write.assert_not_called()
    else:
        file = next((tmp_path / "dualarmlab-logs/hover").glob("*.jsonl"))
        rows = [json.loads(line) for line in file.read_text().splitlines()]
        assert any(r["event"] == "start_hold" for r in rows)
        assert all(r["event"] != "hover_hold" for r in rows)
        assert follower.bus.sync_write.call_count == 1 + 2 * len(path.one_way())
    assert not any(registers["Torque_Enable"].values())


@pytest.mark.parametrize("fault", ["lag", "jam", "jump", "grip", "hold"])
def test_trial_feedback(arm, camera, memory_bus, monkeypatch, tmp_path, fault):
    termios = pytest.importorskip("termios")
    follower, registers, raw, state = memory_bus
    setup = hover.Setup(replace(camera, intrinsics=replace(camera.intrinsics, source="real")), arm, None)
    cube = hover.locate(camera, [frame()] * 6)
    path = arm.via_start(state, [3, -14, 36, 80, -86, 14], cube.top_mm)
    monkeypatch.setattr(termios, "tcflush", lambda *args: None)
    monkeypatch.setattr(sys.stdin, "readline", lambda: "RELEASE")
    writes = []
    write = follower.bus.sync_write.side_effect

    def follow(k, data, **kw):
        write(k, data, **kw)
        writes.append(data.copy())
        if len(writes) <= 2:
            return
        position = registers["Present_Position"]
        if fault == "lag":
            position["shoulder_lift"] += min(42, len(writes) - 2)
        elif fault == "jam":
            position["elbow_flex"] = raw["elbow_flex"]
        elif fault == "grip":
            position["gripper"] += 50

    def supervise(*args):
        if fault == "hold":
            registers["Present_Position"]["shoulder_pan"] -= 171
            return ([], [], [])
        return ([1], [], [])

    monkeypatch.setattr(hover.select, "select", supervise)
    follower.bus.sync_write.side_effect = follow
    if fault == "jump":
        path.outbound[1, 0] += 5

    def run():
        hover._confirm_and_follow(follower, raw, setup, cube, path, (), trial_check=lambda c: None, hold=True)

    if fault == "lag":
        run()
        assert len(writes) == 1 + 2 * len(path.one_way())
        assert (
            max(abs(a[n] - b[n]) for a, b in zip(writes, writes[1:], strict=False) for n in hover.JOINTS) <= 7
        )
        assert all(q["gripper"] == raw["gripper"] for q in writes)
        assert writes[-1] != raw
    else:
        expected = {"jump": "指令跳变", "jam": "没有响应|15°", "grip": "J6", "hold": "已下发目标"}
        with pytest.raises(RuntimeError, match=expected[fault]):
            run()
    assert not any(registers["Torque_Enable"].values())


@pytest.mark.parametrize("fault", ["none", "tracking", "register"])
def test_hold_never_reverses_and_keeps_feedback(arm, camera, memory_bus, monkeypatch, tmp_path, fault):
    termios = pytest.importorskip("termios")
    follower, registers, raw, state = memory_bus
    setup = hover.Setup(replace(camera, intrinsics=replace(camera.intrinsics, source="real")), arm, None)
    cube = hover.locate(camera, [frame()] * 6)
    path = arm.via_start(state, [3, -14, 36, 80, -86, 14], cube.top_mm)
    monkeypatch.setattr(termios, "tcflush", lambda *args: None)
    commands = iter(["wait", "RELEASE"])
    monkeypatch.setattr(sys.stdin, "readline", lambda: next(commands))
    snapshots = []

    def supervised(*args):
        assert all(registers["Torque_Enable"].values())
        snapshots.append((registers["Goal_Position"].copy(), follower.bus.sync_write.call_count))
        if fault == "tracking":
            registers["Present_Position"]["wrist_flex"] += 15
        if fault == "register":
            registers["Goal_Position"]["shoulder_pan"] += 1
        return ([1], [], [])

    monkeypatch.setattr(hover.select, "select", supervised)

    def run():
        hover._confirm_and_follow(follower, raw, setup, cube, path, (), hold=True)

    if fault == "none":
        run()
        assert len(snapshots) == 2 and snapshots[0] == snapshots[1]
        assert snapshots[0][0] != raw
        records = next((tmp_path / "dualarmlab-logs/hover").glob("*.jsonl")).read_text().splitlines()
        last = [json.loads(r) for r in records if '"phase":"holding"' in r][-1]
        assert last["goal_verified"] and not last["write_attempted"]
        np.testing.assert_allclose(last["state"], path.outbound[-1], atol=0.15)
    else:
        with pytest.raises(RuntimeError, match="没有跟上|回读不一致"):
            run()
    assert not any(registers["Torque_Enable"].values())


def test_real_branch_requires_calibration_and_current_fingers(arm, camera, monkeypatch, tmp_path):
    """标定指纹、开度、留出样本验证和主摄工作区都参与实机入口的预检。"""
    k = camera.intrinsics
    config = {
        "setup_id": "mock",
        "table_z_base_mm": 0,
        "block_top_height_mm": 20,
        "camera_device": "test",
        "image_size": [640, 480],
    }
    intr = {"camera_matrix": k.matrix.tolist(), "distortion_coefficients": k.distortion.tolist()}
    matrix = camera.t_base_camera.copy()
    matrix[:3, 3] *= 1000
    ext = {"units": "mm", "T_base_from_camera": matrix.tolist()}
    report = {
        "passed": True,
        "synthetic": False,
        "validated_hulls_base_xy_mm": {"block_top": [[200, -100], [320, -100], [320, 0], [200, 0]]},
    }
    monkeypatch.setattr(hover.workflow, "models", lambda root: (config, intr, ext))
    monkeypatch.setattr(hover.workflow, "evaluate_validation", lambda root, block_only: ([], report))
    profile = (tmp_path, config, intr, "digest")
    row = arm.fk.compute(START, source="follower", arm_id="arm", servo_calibration_sha256="servo")
    files = []
    for i, pt in enumerate(TIPS):
        tip = np.eye(4)
        tip[:3, 3] = np.asarray(pt) * 0.001
        data = {key: row[key] for key in pose.IDENTITY}
        data.update(
            version=1,
            tool_frame=pose.TOOL,
            kind="probe",
            length_unit="m",
            fit={"max_mm": 2},
            T_tool_probe=tip.tolist(),
            opening_percent=START[5],
            opening_tolerance=1,
        )
        data["tool_offset_id"] = pose._offset_id(data)
        path = tmp_path / f"tip-{i}.yaml"
        path.write_text(json.dumps(data))
        files.append(path)
    args = SimpleNamespace(diagnostic=None, tips=files, save=None)
    setup, cube, plan = hover.preview(args, profile, arm.fk, row, [frame()] * 6)
    assert setup.arm.offset == 0
    np.testing.assert_allclose(plan.tips_mm[-1].mean(axis=0), cube.top_mm + [0, 0, 60], atol=0.05)
    with pytest.raises(ValueError, match="同一台"):
        hover.configure(args, profile, arm.fk, {**row, "arm_id": "another"})
    with pytest.raises(ValueError, match="开度"):
        hover.configure(args, profile, arm.fk, {**row, "state": [*START[:5], 40]})
    for fields in [{"synthetic": True}, {"passed": False}]:
        report.update(synthetic=False, passed=True)
        report.update(fields)
        with pytest.raises(ValueError, match="实测验证"):
            hover.configure(args, profile, arm.fk, row)
