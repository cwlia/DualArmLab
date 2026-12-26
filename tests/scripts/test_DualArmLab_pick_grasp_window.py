"""用显式双指几何隔离 ACT 对边、时机、制动和接触保护。"""

import numpy as np
import pytest

from scripts.DualArmLab.hover_vision import Cube
from scripts.DualArmLab.pick.orientation import GraspWindow, check_yaws, edge_error, turn_at_s
from scripts.DualArmLab.pick.policy import Feedback

pytestmark = pytest.mark.hardware
TABLE = -2.4


class Arm:
    """q 的前三维是中点，第 4 维表示两指高度差，第 5 维是闭合轴方位。"""

    @staticmethod
    def forward(q):
        angle = np.deg2rad(q[4])
        delta = np.array([15 * np.cos(angle), 15 * np.sin(angle), q[3] / 2])
        return np.stack([q[:3] - delta, q[:3] + delta])

    @staticmethod
    def solve(q, centre, pitch):
        return np.r_[centre, pitch - sum(centre[1:]), q[4:]]

    @staticmethod
    def segment(q, centre, pitch, roll):
        return np.linspace(q, Arm.solve(np.r_[q[:4], roll, q[5]], centre, pitch), 50)


def block(yaw=0.0):
    return Cube(np.array([210.0, 0, TABLE + 20]), np.zeros(2), 0.5, yaw)


def apply(window, low=12.0, gap=0.0, x=0.0, yaw=0.0, planned=None, contact=False, dz=-1.0, grip=2.0):
    q = np.array([210 + x, 0, TABLE + low + gap / 2, gap, yaw, 10.0 if contact else 20.0])
    previous = q.copy()
    if planned is not None:
        previous[2] = TABLE + planned
    move = np.array([0.0, 0.0, dz, 0.0, 0.0, grip])
    window.constrain(Arm(), Feedback(q, 1, contact), previous, previous[:3], move)
    return move


@pytest.mark.parametrize("yaw", [-39, 0, 12, 45])
def test_nearest_edge_and_centre(yaw):
    start = np.array([210.0, 0.0, TABLE + 95, 0.0, -43.0, 20.0])
    path = turn_at_s(Arm(), start, block(yaw))
    assert abs(path[-1, 4] - start[4]) <= 45.00001
    np.testing.assert_allclose(path[:, :3], np.tile(start[:3], (len(path), 1)))
    assert abs(edge_error(Arm.forward(path[-1]), block(yaw))) < 0.1


@pytest.mark.parametrize("other", [None, np.inf, np.nan, 17.0])
def test_recheck_wrap_and_stale_yaw(other):
    check_yaws(44, -44)
    with pytest.raises(ValueError):
        check_yaws(44, other)


@pytest.mark.parametrize("extra", [dict(low=89.5), dict(gap=7.0), dict(x=6.1), dict(low=5.9), dict(planned=5.0)])
def test_no_air_close_or_unaligned_close(extra):
    window = GraspWindow(block(), TABLE)
    v = apply(window, dz=1.0, **extra)
    assert v[5] == 20 and v[2] == 0 and not window.closing and window.blocked == 1


def test_original_close_and_lift_remain_model_requests():
    gate = GraspWindow(block(), TABLE)
    assert apply(gate, grip=20)[5] == 20 and not gate.closing
    assert apply(gate, grip=17)[5] == 17 and gate.closing
    assert apply(gate, contact=True, dz=-1.0)[2] == 0.0
    assert apply(gate, contact=True, low=35, dz=1.4)[2] == 1.4


@pytest.mark.parametrize("reopen", [19.8, 20.0])
def test_reopening_before_contact_requires_a_new_window(reopen):
    gate = GraspWindow(block(), TABLE)
    assert apply(gate, low=17, grip=19.7, dz=1)[5] == 19.7 and gate.closing
    assert apply(gate, low=18, grip=reopen, dz=1)[5] == 20 and not gate.closing
    assert apply(gate, low=19, grip=20, dz=1)[5] == 20
    move = apply(gate, low=20, grip=18, dz=1)
    assert move[5] == 20 and move[2] == 0 and gate.blocked == 1 and not gate.closing
    assert apply(gate, low=17, grip=18)[5] == 18 and gate.closing


@pytest.mark.parametrize("extra", [dict(low=18.1), dict(low=5.9), dict(planned=5.9), dict(x=6.1)])
def test_leaving_window_while_still_closing_stops_before_contact(extra):
    gate = GraspWindow(block(), TABLE)
    apply(gate, grip=17)
    with pytest.raises(ValueError, match="离开闭爪窗口"):
        apply(gate, grip=15, **extra)


def test_single_moving_finger_only_shifts_the_centre_during_closure():
    class OneMovingFinger(Arm):
        @staticmethod
        def forward(q):
            tips = Arm.forward(q)
            tips[1, 0] -= (20.0 - q[5]) * 2
            return tips

    gate = GraspWindow(block(), TABLE)
    apply(gate, grip=17)
    # 手腕没动，单指内收 14 mm。连续闭合时允许中点随指移动 7 mm。
    q = np.array([210.0, 0, TABLE + 12, 0, 0, 13.0])
    arm = OneMovingFinger()
    move = np.array([0.0, 0, 0, 0, 0, 12])
    gate.constrain(arm, Feedback(q, 1, False), q, q[:3], move)
    assert move[5] == 12 and gate.closing
    # 再次张开后，实测开度尚未跟上，不能用虚拟中点允许重新闭合。
    move[5] = 20
    gate.constrain(arm, Feedback(q, 2, False), q, q[:3], move)
    move[5] = 12
    gate.constrain(arm, Feedback(q, 3, False), q, q[:3], move)
    assert move[5] == 20 and not gate.closing


@pytest.mark.parametrize("low,planned,expected", [(8.4, 12, -0.1), (12, 8.4, -0.1), (7, 10, 0)])
def test_lower_of_both_fingers_and_requested_position(low, planned, expected):
    window = GraspWindow(block(), TABLE)
    assert apply(window, low, planned=planned)[2] == pytest.approx(expected)
    assert window.braking == 1


@pytest.mark.parametrize("extra", [dict(low=2.94), dict(contact=True), dict(yaw=6.1)])
def test_protection_remains_fail_closed(extra):
    with pytest.raises(ValueError):
        apply(GraspWindow(block(), TABLE), **extra)


def test_no_lift_stops_before_continuing_to_push():
    from scripts.DualArmLab.interface import FPS

    gate = GraspWindow(block(), TABLE)
    apply(gate, grip=18.0)
    for _ in range(FPS - 1):
        assert apply(gate, contact=True)[2] == 0
    with pytest.raises(ValueError, match="下压"):
        apply(gate, contact=True)


def test_slot_ranking_prefers_spread_without_relaxing_free_space():
    from dataclasses import replace

    from scripts.DualArmLab.pick.free_area import FreeArea, rank_points
    from scripts.DualArmLab.pick.scene import Rim
    from scripts.DualArmLab.pick.validation import SlotScene

    corners = np.array([[0, 0], [104, 0], [104, 82], [0, 82]], dtype=float)
    rim = Rim(corners.copy(), corners, 42, blue=True)
    dist = np.full((83, 105), 25.0)
    area = FreeArea(np.zeros(2, dtype=int), dist, dist.copy())
    view = SlotScene((block(),), (), rim, areas=(area,))
    middle = corners.mean(0)
    candidates, scores = rank_points(view.areas, view.rims, (), None)
    np.testing.assert_allclose(view.slots()[0], candidates[scores.argmax()])
    multiple = replace(view, outside=(block(), block(10)))
    point = multiple.slots()[0]
    assert np.linalg.norm(point - middle) > 22
    assert multiple.safe_slot(point)
    occupied = replace(block(), top_mm=np.r_[point, 20])
    changed = replace(multiple, inside=(occupied,))
    assert np.linalg.norm(changed.slots()[0] - point) >= 31
    assert not changed.safe_slot(point, release=True)
    assert replace(multiple, areas=(replace(area, distance=dist * 0),)).slots() == []
