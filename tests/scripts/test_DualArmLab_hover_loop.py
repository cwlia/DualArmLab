"""S 点上位机纠偏。仅使用内存反馈与本地几何，禁止连接设备。"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import numpy as np
import pytest

from scripts.DualArmLab.hover_trial import JawFK, ServoArm, TRIAL_GAP_MM
from scripts.DualArmLab.hover_vision import Cube
from scripts.DualArmLab.pick import add_commands
from scripts.DualArmLab.pick.aligned import AlignedDriver
from scripts.DualArmLab.pick.live import Live
from scripts.DualArmLab.pick.plan import Path, Planner, Route
from scripts.DualArmLab.pick.policy import Feedback, Scripted, View
from scripts.DualArmLab.pick.scene import Scene
from scripts.DualArmLab.pick.task import Options, Task

pytestmark = pytest.mark.hardware


class Memory:
    def __init__(self, command, bias, mode):
        self.command = command
        self.bias = bias
        self.mode = mode
        self.feedback = Feedback(command + bias, 1, False)
        self.events = []
        self.sent = []

    def tick(self, phase, q, raw=None):
        self.sent.append(q.copy())
        actual = q + self.bias
        stamp = self.feedback.state_ns + 33_333_333
        if self.mode == "stuck":
            actual = self.command + self.bias
        if self.mode == "reverse":
            actual = self.command + self.bias - (q - self.command)
        if phase == "S_refine" and self.mode == "stale":
            stamp = self.feedback.state_ns
        if phase == "S_refine" and self.mode == "timeout":
            stamp += 9_000_000_000
        self.feedback = Feedback(actual, stamp, self.mode == "contact")

    def event(self, name, **values):
        self.events.append(name)

    def compute(self, fn):
        return fn()


def test_option():
    parser = argparse.ArgumentParser()
    add_commands(parser)
    assert not parser.parse_args(["demo"]).refine_s
    assert parser.parse_args(["demo", "--until", "hover", "--refine-s"]).refine_s
    assert Options(until="grasp", refine_s=True).refined_grasp
    with pytest.raises(ValueError, match="单块"):
        Options(until="place", blocks=2, refine_s=True)
    for end, retries in (("place", 1), ("grasp", 1)):
        with pytest.raises(ValueError, match="悬停"):
            Options(until=end, retries=retries, refine_s=True)


@pytest.fixture
def trial():
    pytest.importorskip("placo")
    fk = JawFK()
    fk.jaw_travel_deg = 128.09
    arm = ServoArm(fk, -6.2, 1.0)
    start = np.array([25.3, -6.87, 5.44, 85.63, -86.37, 20.0])
    cube = Cube(arm.forward(start).mean(axis=0) - [0, 0, TRIAL_GAP_MM], np.zeros(2), 0.0)
    scene = Scene((cube,), (), None)
    route = Route(cube, 1.0, [Path("S", start[None])], [], [], None, arm.offset)
    return start, Planner(arm, start), scene, route


@pytest.mark.parametrize("enabled,biased", [(False, True), (True, True), (True, False)])
def test_refine(trial, enabled, biased):
    start, planner, scene, route = trial
    bias = np.array([-1.2, 0.2, 4.4, -0.4, 0, -0.6]) * biased
    io = Memory(start, bias, "normal")
    task = Task(io, planner, Scripted(), Options(until="hover", refine_s=enabled))
    task.run(scene, route)
    assert io.events[-1] == "S"
    assert ("S_refine" in io.events) == enabled
    assert np.all(np.array(io.sent)[:, 4:] == start[4:])
    error = np.linalg.norm(task.centre() - planner.arm.forward(start).mean(axis=0))
    if enabled:
        assert error <= 2
    if not enabled or not biased:
        assert np.all(np.array(io.sent) == start)


@pytest.mark.parametrize(
    "mode,message",
    [("stuck", "未收敛"), ("reverse", "偏差扩大"), ("stale", "未更新"), ("contact", "接触"), ("timeout", "超时")],
)
def test_abort(trial, mode, message):
    start, planner, scene, route = trial
    io = Memory(start, np.array([-1.2, 0.2, 4.4, -0.4, 0, -0.6]), mode)
    task = Task(io, planner, Scripted(), Options(until="hover", refine_s=True))
    with pytest.raises(ValueError, match=message):
        task.run(scene, route)
    assert "S" not in io.events
    assert np.max(abs(np.array(io.sent) - start)) <= 1.50001


@pytest.mark.parametrize("mode", ["normal", "stuck", "drift", "contact_after_start", "drift_waiting"])
@pytest.mark.parametrize("end", ["grasp", "place"])
def test_refined_transfer(trial, mode, end):
    start, planner, scene, route = trial
    bias = np.array([-1.2, 0.2, 4.4, -0.4, 0, -0.6])
    io = Memory(start, bias, mode)
    options = Options(until=end, refine_s=True)
    with pytest.raises(ValueError, match="增量 ACT"):
        Task(io, planner, Scripted(), options)
    driver = AlignedDriver(Mock(), Mock(), {"observation_table_mm": -7.83})
    with pytest.raises(ValueError, match="增量 ACT"):
        Task(io, planner, driver, options)
    driver.arm = planner.arm
    task = Task(io, planner, driver, options)
    io.view = Mock(return_value=View(None, None, 0, 0))
    logged = io.event

    def event(name, **values):
        logged(name, **values)
        if name == "S" and mode == "drift":
            io.feedback.state[2] += 2

    io.event = event

    def reset():
        if mode == "contact_after_start":
            io.feedback = Feedback(io.feedback.state, io.feedback.state_ns, True)

    driver.engine.reset.side_effect = reset
    first = []

    def step(obs, view, *, previous):
        first.append(previous)
        np.testing.assert_array_equal(previous, io.sent[-1])
        assert not np.allclose(previous, start)
        if mode == "drift_waiting" and len(first) == 1:
            io.bias[2] += 2
            return None
        raise RuntimeError("离线首帧已接管")

    driver.step = step
    if mode == "normal":
        with pytest.raises(RuntimeError, match="离线首帧"):
            task.run(scene, route)
        assert io.events[-2:] == ["S", "takeover"]
        assert len(first) == 1
    else:
        with pytest.raises(ValueError, match="未收敛" if mode == "stuck" else "偏离"):
            task.run(scene, route)
        assert len(first) == int(mode == "drift_waiting")
        if mode in ("stuck", "drift"):
            assert "takeover" not in io.events
            driver.engine.reset.assert_not_called()
    assert not driver.active


def test_failed_refine_images(tmp_path):
    station = Live.__new__(Live)
    station.folder = tmp_path
    image = np.zeros((480, 640, 3), np.uint8)
    with ThreadPoolExecutor(max_workers=1) as worker:
        station.worker = worker
        station.refine_view = None
        station.save_failed_refine()
        assert not list(tmp_path.iterdir())
        station.refine_view = View(image, image, 123, 456)
        station.save_failed_refine()
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "S_refine_failed-top-123.png", "S_refine_failed-wrist-456.png"
    ]


@pytest.mark.parametrize("args", [
    ["demo"],
    ["preview", "--speed", "2"],
    ["preview", "--opening", "22"],
    ["run", "--execute", "--scripted"],
    ["run", "--execute", "--policy", "missing-policy"],
])
def test_refined_cli_rejects_before_device_access(args, monkeypatch):
    from scripts.DualArmLab.pick import cli

    parser = argparse.ArgumentParser()
    add_commands(parser)
    monkeypatch.setattr(cli.sys, "stdin", Mock(isatty=lambda: True))
    monkeypatch.setattr(cli, "_output", lambda _: pytest.fail("参数应在预检前被拒绝"))
    with pytest.raises(ValueError, match="闭环抓取"):
        cli.run(parser.parse_args([*args, "--refine-s", "--until", "grasp"]))
