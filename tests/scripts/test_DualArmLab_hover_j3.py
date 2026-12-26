"""S 点末段的小步响应测试。只用离线几何和内存反馈。"""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts.DualArmLab.hover_trial import TRIAL_GAP_MM, JawFK, ServoArm
from scripts.DualArmLab.hover_vision import Cube
from scripts.DualArmLab.pick import hover_loop as loop
from scripts.DualArmLab.pick.plan import Planner
from scripts.DualArmLab.pick.policy import Feedback
from scripts.DualArmLab.pick.scene import Scene

pytestmark = pytest.mark.hardware


@pytest.fixture
def trial():
    pytest.importorskip("placo")
    fk = JawFK()
    fk.jaw_travel_deg = 128.09
    arm = ServoArm(fk, -6.2, 1.0)
    start = np.array([-3.907218, -18.443667, 17.247477, 85.396190, -86.373626, 20.0])
    goal = np.array([228.034043, 1.610625, 92.6])
    target = Cube(goal - [0, 0, TRIAL_GAP_MM], np.zeros(2), 0.0)
    states = np.array([
        [-3.25275, -18.32967, 22.02198, 84.74725, -85.84615, 19.2862],
        [-3.25275, -18.32967, 20.00000, 85.09890, -85.84615, 19.2862],
        [-3.25275, -18.32967, 18.41758, 85.45055, -85.84615, 19.2862],
        [-4.13187, -18.32967, 17.89011, 85.45055, -85.84615, 19.2862],
    ])
    return Planner(arm, start), Scene((target,), (), None), target, start, states


@pytest.mark.parametrize("response", [0.0, 0.25, 0.5, 1.0, 1.5, -1.0, "contact", "stale", "timeout"])
def test_last_step_checks_feedback_and_stops_on_failure(trial, response):
    planner, scene, target, start, states = trial
    io = SimpleNamespace(feedback=Feedback(states[0], 1, False))
    task = SimpleNamespace(
        planner=planner, command=start.copy(), io=io, options=SimpleNamespace(refined_grasp=True)
    )
    task.centre = lambda: planner.arm.forward(io.feedback.state).mean(0)
    events, plans, feedback_path = [], [], []
    io.event = lambda name, **data: events.append((name, data))

    def compute(fn):
        path = fn()
        plans.append(path.copy())
        if len(plans) < len(states):
            feedback_path.extend(np.linspace(io.feedback.state, states[len(plans)], len(path) + 1)[1:])
        else:
            factor = response if isinstance(response, float) else 0.0
            feedback_path.extend(io.feedback.state + factor * (path - task.command))
        return path

    def tick(phase, q):
        assert phase == "S_refine"
        assert np.max(abs(q[:4] - task.command[:4])) <= 8.0 / 30 + 1e-6
        assert np.all(abs(q[:4] - start[:4]) <= loop.MAX_TOTAL_DEG)
        task.command = q.copy()
        state = feedback_path.pop(0) if feedback_path else io.feedback.state
        finishing = len(plans) == 4
        step = 33_333_333
        if finishing and response == "stale":
            step = 0
        if finishing and response == "timeout":
            step = 9_000_000_000
        io.feedback = Feedback(state, io.feedback.state_ns + step, finishing and response == "contact")

    io.compute, task._tick = compute, tick
    failures = {0.0: "未收敛", -1.0: "扩大", "contact": "接触", "stale": "未更新", "timeout": "超时"}
    if response in failures:
        with pytest.raises(ValueError, match=failures[response]):
            loop.refine(task, scene, target)
    else:
        loop.refine(task, scene, target)
        assert events[-1][1]["worst_mm"] <= 3.0
    assert len(plans) == 4
    assert sum(name == "S_j3_step" for name, _ in events) == 1
    delta = plans[-1] - plans[-2][-1]
    assert np.all(delta[:, [0, 1, 3, 4, 5]] == 0)
    assert -1.5 <= delta[-1, 2] < -0.45
    assert np.all(np.diff(delta[:, 2]) <= 0)


@pytest.mark.parametrize("case", ["above", "lateral", "no_load", "reverse", "large_step", "budget"])
def test_j3_step_only_for_matching_geometry(trial, case):
    planner, _, target, start, states = trial
    actual = states[-1].copy()
    command = start.copy()
    command[2] -= 3.82
    goal = target.top_mm + [0, 0, TRIAL_GAP_MM]
    nominal = -0.45
    if case == "above":
        goal = planner.arm.forward(actual).mean(0) - [0, 0, 3.2]
    if case == "lateral":
        goal = planner.arm.forward(actual).mean(0) + [0, 3.5, 0.1]
    if case == "no_load":
        command[2] = actual[2]
    if case == "reverse":
        nominal = 0.4
    if case == "large_step":
        nominal = -1.2
    if case == "budget":
        command[2] = start[2] - 5.5
    assert loop._finish_j3(planner, goal, actual, command, start, nominal, 3.0) is None


def test_cumulative_limit_cannot_be_bypassed(trial):
    planner, scene, target, start, states = trial
    command = start.copy()
    command[2] -= 5.9
    with pytest.raises(ValueError, match="累计量超限"):
        loop._plan(planner, scene, target, start, command, states[-1], finish_mm=3.0)
