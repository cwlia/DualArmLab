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


@pytest.mark.parametrize("blocks", [1, 2, 3, 4])
def test_act_uses_nominal_reference_and_waits_for_new_prediction(trial, blocks):
    task, raw, scene, target = trial
    task.options = Options(refine_s=True, act_slots=True, blocks=blocks)
    task.options.check_driver(task.driver, task.planner)
    task._check_refined_start = Mock()
    task.io.compute.side_effect = lambda fn: fn()
    task.io.view.return_value = View(None, None, 1, 1)
    sent = []

    def tick(phase, q, action):
        assert phase == "pick"
        sent.append(q.copy())
        task.io.feedback = Feedback(task.io.feedback.state, task.io.feedback.state_ns + 33_333_333, False)

    def step(obs, view, *, previous):
        np.testing.assert_allclose(previous, raw)
        if len(sent) == 4:
            raise RuntimeError("end of offline test")
        return None if len(sent) == 2 else raw.copy()

    task.io.tick.side_effect = tick
    task.driver.step = step
    for i in range(blocks):
        task.command = raw.copy()
        sent.clear()
        with pytest.raises(RuntimeError, match="offline test"):
            task._grasp(scene, SimpleNamespace(target=target, j3_offset_deg=-6.2))
        np.testing.assert_allclose(np.array(sent)[:, 2], [13, 12.85, 12.85, 12.7])
        assert not task.driver.active
        assert task.counts.attempts == i + 1
