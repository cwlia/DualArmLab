"""只通过内存寄存器复现腕部跨圈，不连接真机。"""

from dataclasses import replace
from unittest.mock import Mock

import pytest

from scripts.DualArmLab import hover_trial, teleop_guard as guard, wrist_turns
from tests.scripts.test_DualArmLab_hover import memory_bus as memory_bus, wrapped_bus

pytestmark = pytest.mark.hardware


@pytest.fixture
def wrist(memory_bus, monkeypatch):
    reset = wrapped_bus(memory_bus, monkeypatch)
    follower, registers, _, _ = memory_bus
    bus = follower.bus
    for name, low, high, offset in (("wrist_flex", 1374, 3736, -1592), ("wrist_roll", 0, 4095, -1110)):
        bus.calibration[name] = replace(
            bus.calibration[name], range_min=low, range_max=high, homing_offset=offset
        )
    bus.read_calibration.return_value = bus.calibration.copy()
    registers["Present_Position"].update(wrist_flex=5656, wrist_roll=5161)
    return bus, registers, reset


def sample(bus, turns):
    rows, _ = hover_trial.sample_pose(bus, hover_trial.ServoFK(bus), "mock", "mock", turns=turns)
    return rows[-1]


@pytest.mark.parametrize(
    "j4,j5,ids", [(5656, 5161, [4, 5]), (5641, 1064, [4]), (2586, 5159, [5]), (-1586, 1977, [4])]
)
def test_only_reset_verified_wrist_after_preview(wrist, j4, j5, ids):
    bus, registers, reset = wrist
    registers["Present_Position"].update(wrist_flex=j4, wrist_roll=j5)
    turns = wrist_turns.WristTurns()
    row = sample(bus, turns)
    assert row["wrist_turn_pending"] and not row["allowed_for_motion"]
    assert row["follower_raw"]["wrist_flex"] == j4 and row["follower_raw"]["wrist_roll"] == j5
    assert row["preview_raw"]["wrist_flex"] == j4 % 4096
    assert row["preview_raw"]["wrist_roll"] == j5 % 4096
    reset.assert_not_called()
    with pytest.raises(guard.PositionRangeError):
        guard._positions(bus, follower=True, torque=0)
    turns.recover(bus, row["preview_raw"], Mock())
    reset.assert_called_once_with(ids, retries=0)
    assert not turns.offsets
    assert guard._positions(bus, follower=True, torque=0) == row["preview_raw"]
    bus.sync_write.assert_not_called()
    bus.enable_torque.assert_not_called()


@pytest.mark.parametrize(
    "key,joint,value",
    [
        ("Present_Position", "wrist_flex", 1373),
        ("Present_Position", "wrist_flex", 4096 + 1373),
        ("Present_Position", "wrist_flex", 5656 + 4096),
        ("Present_Position", "shoulder_lift", 5656),
        ("Present_Position", "gripper", 4600),
        ("Status", "gripper", 32),
        ("Operating_Mode", "wrist_roll", 1),
        ("Torque_Enable", "shoulder_pan", 1),
        ("Phase", "wrist_roll", 28),
    ],
)
def test_not_a_supported_startup_wrap(wrist, key, joint, value):
    bus, registers, reset = wrist
    registers[key][joint] = value
    with pytest.raises(ValueError):
        sample(bus, wrist_turns.WristTurns())
    reset.assert_not_called()
    bus.sync_write.assert_not_called()


@pytest.mark.parametrize(
    "case", ["moved", "calibration", "powered", "missing", "partial", "unchanged", "wrong", "drift"]
)
def test_refuse_to_arm_if_reset_cannot_be_verified(wrist, case):
    bus, registers, reset = wrist
    turns = wrist_turns.WristTurns()
    row = sample(bus, turns)
    if case == "moved":
        registers["Present_Position"]["wrist_flex"] += 4
    elif case == "powered":
        registers["Torque_Enable"]["elbow_flex"] = 1
    elif case == "calibration":
        bus.read_calibration.return_value["wrist_flex"] = replace(
            bus.calibration["wrist_flex"], homing_offset=0
        )
    elif case == "missing":
        bus._bus.reset_turn_count = None
    elif case == "partial":
        reset.side_effect = lambda ids, retries: {5: "timeout"}
    elif case == "unchanged":
        reset.side_effect = lambda ids, retries: {}
    else:

        def wrong_position(ids, retries):
            registers["Present_Position"].update(wrist_flex=1560, wrist_roll=1065)
            registers["Present_Position"]["wrist_flex" if case == "wrong" else "elbow_flex"] += 10
            return {}

        reset.side_effect = wrong_position
    with pytest.raises((RuntimeError, ValueError)):
        turns.recover(bus, row["preview_raw"], Mock())
    assert reset.call_count == int(case in ("partial", "unchanged", "wrong", "drift"))
    bus.sync_write.assert_not_called()
    bus.enable_torque.assert_not_called()


def test_never_fold_feedback_during_motion_or_recording(wrist):
    bus, registers, reset = wrist
    with pytest.raises(guard.PositionRangeError):
        sample(bus, None)
    registers["Torque_Enable"] = dict.fromkeys(bus.motors, 1)
    with pytest.raises(guard.PositionRangeError):
        guard._positions(bus, follower=True, torque=1)
    reset.assert_not_called()
