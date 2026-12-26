"""仅内存反馈和本地运动学。验证 S 后 J3 纠偏的范围与原抓取保护。"""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from scripts.DualArmLab.hover_trial import JawFK, ServoArm
from scripts.DualArmLab.hover_vision import Cube
from scripts.DualArmLab.pick.aligned import AlignedDriver
from scripts.DualArmLab.pick.policy import Feedback, View
from scripts.DualArmLab.pick.scene import Scene
from scripts.DualArmLab.pick.task import Options, Task, _J3Tracking

pytestmark = pytest.mark.hardware


@pytest.fixture
def trial():
    pytest.importorskip("placo")
    fk = JawFK()
    fk.jaw_travel_deg = 128.09
    arm = ServoArm(fk, -6.2, 1.0)
    raw = np.array([0.92, 15.4, 13.0, 61.0, -85.3, 12.0])
    actual = raw.copy()
    actual[2] += 1.0
    target = Cube(arm.forward(raw).mean(0), np.zeros(2), 0.0)
    io = Mock(feedback=Feedback(actual, 1, False))
    driver = AlignedDriver(Mock(), Mock(), {"observation_table_mm": -7.83})
    driver.arm = arm
    task = Task(io, SimpleNamespace(arm=arm), driver, Options(refine_s=True))
    task.command = raw.copy()
    return task, raw, Scene((target,), (), None), target


def test_only_j3_and_no_windup(trial):
    task, raw, scene, target = trial
    tracker = _J3Tracking()
    actual = task.io.feedback.state.copy()
    for i in range(32):
        task.io.feedback = Feedback(actual.copy(), i + 1, False)
        before = task.command.copy()
        task.command = tracker.correct(task, raw, scene, target)
        np.testing.assert_allclose(tracker.reference(task.command), raw, atol=1e-9)
        np.testing.assert_array_equal(task.command[[0, 1, 3, 4, 5]], raw[[0, 1, 3, 4, 5]])
        assert -0.150001 <= task.command[2] - before[2] <= 1e-9
        if i == 0:
            assert tracker.applied_deg == 0
    assert tracker.applied_deg == pytest.approx(3)
    np.testing.assert_array_equal(task.io.feedback.state, actual)
    assert task.planner.arm.offset == -6.2
    assert task.io.event.call_args.args == ("J3_refine",)


@pytest.mark.parametrize("angle", [9.0, 12.5, 13.15, 14.0])
def test_no_correction_for_high_reversed_small_or_increasing_command(trial, angle):
    task, raw, scene, target = trial
    tracker = _J3Tracking()
    if angle == 9.0:
        raw[2] = task.command[2] = 8.0
    for i in range(5):
        q = raw.copy()
        q[2] = angle
        task.io.feedback = Feedback(q, i + 1, False)
        action = raw.copy()
        if angle == 14.0:
            action[2] += 0.1
        np.testing.assert_allclose(tracker.correct(task, action, scene, target), action)
    task.io.event.assert_not_called()


def test_contact_keeps_grip_and_stops_adding_when_j3_catches_up(trial):
    task, raw, scene, target = trial
    tracker = _J3Tracking()
    raw[5] = task.command[5] = 0.0
    for i, angle in enumerate([14, 14, 14, 13, 13]):
        actual = task.io.feedback.state.copy()
        actual[2] = angle
        task.io.feedback = Feedback(actual, i + 1, True)
        task.command = tracker.correct(task, raw, scene, target)
        assert task.command[5] == 0 and task.io.feedback.state[5] == 12
    assert tracker.applied_deg == pytest.approx(0.3)
    with pytest.raises(ValueError, match="松爪"):
        tracker.correct(task, raw + [0, 0, 0, 0, 0, 15], scene, target)


def test_correction_cannot_consume_unavailable_speed_budget(trial):
    task, raw, scene, target = trial
    tracker = _J3Tracking(consecutive=1)
    raw[2] -= task.planner.arm.speed_deg_s / 30
    limited = task._request(raw, scene, target)
    np.testing.assert_allclose(tracker.correct(task, raw, scene, target), limited)
    assert tracker.applied_deg == 0


def test_stalled_joint_cannot_keep_chasing_after_cap(trial):
    task, raw, scene, target = trial
    tracker = _J3Tracking(applied_deg=3.0, consecutive=2)
    raw[2] = 10.9
    task.command = raw.copy()
    task.command[2] -= tracker.applied_deg
    with pytest.raises(ValueError, match="跟随差"):
        tracker.correct(task, raw, scene, target)
    task.io.event.assert_not_called()


def test_check_before_and_after_trim(trial):
    task, raw, scene, target = trial
    tracker = _J3Tracking()
    tracker.correct(task, raw, scene, target)
    with pytest.raises(ValueError, match="未更新"):
        tracker.correct(task, raw, scene, target)
    task.io.feedback = Feedback(task.io.feedback.state, 2, False)
    task.planner.arm.limits[2, 0] = raw[2] - 0.1
    with pytest.raises(ValueError, match="J3"):
        tracker.correct(task, raw, scene, target)
    assert tracker.applied_deg == 0
    task.io.event.assert_not_called()


@pytest.mark.parametrize("on_feedback", [True, False])
def test_correction_cannot_mask_table_violation(trial, on_feedback):
    task, raw, scene, target = trial
    tracker = _J3Tracking(applied_deg=2.0, consecutive=3)
    task.command[2] -= 2.0
    if on_feedback:
        task.io.feedback.state[2] = 16.0
    else:
        raw[2] = 16.0
    with pytest.raises(ValueError, match="桌面净空"):
        tracker.correct(task, raw, scene, target)
    task.io.event.assert_not_called()


@pytest.mark.parametrize("enabled", [False, True])
def test_act_uses_nominal_reference_and_waits_for_new_prediction(trial, enabled):
    task, raw, scene, target = trial
    task.options = Options(refine_s=enabled)
    task._check_refined_start = Mock()
    task.io.compute.side_effect = lambda fn: fn()
    task.io.view.return_value = View(None, None, 1, 1)
    sent = []

    def tick(phase, q, action):
        assert phase == "pick"
        sent.append(q.copy())
        task.io.feedback = Feedback(task.io.feedback.state, len(sent) + 1, False)

    def step(obs, view, *, previous):
        np.testing.assert_allclose(previous, raw)
        if len(sent) == 4:
            raise RuntimeError("end of offline test")
        return None if len(sent) == 2 else raw.copy()

    task.io.tick.side_effect = tick
    task.driver.step = step
    with pytest.raises(RuntimeError, match="offline test"):
        task._grasp(scene, SimpleNamespace(target=target, j3_offset_deg=-6.2))
    expected = [13, 12.85, 12.85, 12.7] if enabled else [13] * 4
    np.testing.assert_allclose(np.array(sent)[:, 2], expected)
    assert not task.driver.active
