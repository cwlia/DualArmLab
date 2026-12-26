"""只通过内存寄存器复现腕部跨圈，不连接真机。"""

from dataclasses import replace
from unittest.mock import Mock

import pytest

from scripts.DualArmLab import hover_trial, teleop_guard as guard, wrist_turns
from tests.scripts.test_DualArmLab_hover import memory_bus as memory_bus, wrapped_bus
from tests.scripts.test_DualArmLab_so101 import pair as pair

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


@pytest.fixture
def leader_pair(pair, monkeypatch):
    from types import SimpleNamespace

    from tests.scripts.test_DualArmLab_so101 import _wait_for_alignment

    monkeypatch.setattr(guard, "_wait_for_alignment", _wait_for_alignment)
    monkeypatch.setattr(guard.time, "sleep", lambda _: None)
    for arm in pair:
        bus = arm.bus
        bus.calibration["wrist_roll"] = replace(bus.calibration["wrist_roll"], range_min=0, range_max=4095)
        bus.read_calibration.return_value = bus.calibration.copy()
        bus.registers["Phase"] = dict.fromkeys(bus.motors, 12)
        bus.registers["Present_Position"]["wrist_roll"] = 3942
    leader, follower = (arm.bus for arm in pair)
    leader.registers["Present_Position"]["wrist_roll"] = 8038
    confirm = Mock()
    monkeypatch.setattr(guard, "_confirm_wrist_turns", confirm)
    follow = Mock()
    monkeypatch.setattr(guard, "_follow", follow)

    def install(bus):
        def clear(ids, *, retries):
            confirm.assert_called_once()
            assert ids == [5] and retries == 0
            for arm in (leader, follower):
                arm.sync_write.assert_not_called()
                arm.enable_torque.assert_not_called()
            bus.registers["Present_Position"]["wrist_roll"] %= 4096
            return {}

        reset = Mock(side_effect=clear)
        monkeypatch.setattr(bus, "_bus", SimpleNamespace(reset_turn_count=reset, is_open=False))
        definition = bus._definition
        if not hasattr(definition("wrist_roll"), "supports_turn_count_reset"):
            monkeypatch.setattr(
                bus,
                "_definition",
                lambda n: SimpleNamespace(supports_turn_count_reset=True, register=definition(n).register),
            )
        return reset

    install(follower)
    return pair, confirm, install(leader), follow


@pytest.mark.parametrize("leader_raw", [975, 5071])
@pytest.mark.parametrize("follower_raw", [5181, -3011])
def test_follower_and_simultaneous_turns(leader_pair, leader_raw, follower_raw):
    pair, confirm, reset, follow = leader_pair
    leader, follower = (arm.bus for arm in pair)
    leader.registers["Present_Position"]["wrist_roll"] = leader_raw
    follower.registers["Present_Position"]["wrist_roll"] = follower_raw
    log = Mock()
    guard.run_pair(*pair, 60, move=True, log=log, video_ready=lambda: True)
    prefix = "主臂 J5 实测 5071，单圈试算 975、" if leader_raw == 5071 else ""
    confirm.assert_called_once_with(prefix + f"从臂 J5 实测 {follower_raw}，单圈试算 1085")
    assert reset.call_count == int(leader_raw == 5071)
    follower._bus.reset_turn_count.assert_called_once_with([5], retries=0)
    verified = [c.kwargs for c in log.event.call_args_list if c.args[0] == "wrist_turn_verified"]
    assert len(verified) == 1 + reset.call_count
    assert verified[-1]["follower_raw"]["wrist_roll"] == 1085
    follow.assert_called_once()


@pytest.mark.parametrize("reason", [
    "cancel", "j3", "j4", "phase", "phase_changed", "drift", "first_failed", "second_failed", "lost_between", "readonly",
])
def test_pair_turns_stop_on_uncertainty(leader_pair, reason):
    pair, confirm, reset, follow = leader_pair
    leader, follower = (arm.bus for arm in pair)
    leader.registers["Present_Position"]["wrist_roll"] = 5071
    pos = follower.registers["Present_Position"]
    pos["wrist_roll"] = 5181
    other_reset = follower._bus.reset_turn_count
    if reason == "cancel":
        confirm.side_effect = ValueError("cancel")
    elif reason == "j3":
        pos["elbow_flex"] = 3005
    elif reason == "j4":
        pos["wrist_flex"] = 5596
    elif reason == "phase":
        follower.registers["Phase"]["wrist_roll"] |= 0x10
    elif reason == "phase_changed":
        confirm.side_effect = lambda _: follower.registers["Phase"].update(wrist_roll=28)
    elif reason == "drift":
        confirm.side_effect = lambda _: pos.update(wrist_roll=5200)
    elif reason == "first_failed":
        reset.side_effect = lambda *a, **kw: {5: "timeout"}
    elif reason == "second_failed":
        other_reset.side_effect = lambda *a, **kw: {5: "timeout"}

    def ready():
        return reason != "lost_between" or not reset.called

    log = Mock()
    with pytest.raises((ValueError, RuntimeError)):
        guard.run_pair(*pair, 60, move=reason != "readonly", log=log, video_ready=ready)
    assert reset.call_count == int(reason in ("first_failed", "second_failed", "lost_between"))
    assert other_reset.call_count == int(reason == "second_failed")
    if reason in ("j3", "j4", "phase", "readonly"):
        confirm.assert_not_called()
    if reason in ("second_failed", "lost_between"):
        verified = [c.kwargs for c in log.event.call_args_list if c.args[0] == "wrist_turn_verified"]
        assert len(verified) == 1 and verified[0]["leader_raw"]["wrist_roll"] == 975
    follow.assert_not_called()
    for arm in (leader, follower):
        arm.sync_write.assert_not_called()
        arm.enable_torque.assert_not_called()


def test_leader_turn_verified_before_alignment(leader_pair):
    pair, confirm, reset, follow = leader_pair
    log = Mock()
    guard.run_pair(*pair, 60, move=True, log=log, video_ready=lambda: True)
    confirm.assert_called_once_with("主臂 J5 实测 8038，单圈试算 3942")
    reset.assert_called_once_with([5], retries=0)
    follow.assert_called_once()
    events = {call.args[0]: call.kwargs for call in log.event.call_args_list}
    assert events["wrist_turn_pending"]["before_raw"]["wrist_roll"] == 8038
    assert events["wrist_turn_verified"]["leader_raw"]["wrist_roll"] == 3942
    assert "follower_raw" not in events["wrist_turn_verified"]


@pytest.mark.parametrize("reason", [
    "cancel", "moving", "bad_phase", "j4", "other_axis", "other_arm", "multiple", "fault", "power",
    "missing_log", "recording_lost", "unchanged", "timeout", "wrong", "misaligned",
])
def test_leader_turn_stops_on_uncertainty(leader_pair, reason):
    pair, confirm, reset, follow = leader_pair
    leader, follower = (arm.bus.registers for arm in pair)
    if reason == "cancel":
        confirm.side_effect = ValueError("cancel")
    elif reason == "moving":
        confirm.side_effect = lambda _: leader["Present_Position"].update(wrist_roll=7900)
    elif reason == "bad_phase":
        leader["Phase"]["wrist_roll"] |= 0x10
    elif reason == "j4":
        leader["Present_Position"].update(wrist_flex=5596)
    elif reason == "other_axis":
        leader["Present_Position"].update(elbow_flex=999)
    elif reason == "other_arm":
        follower["Present_Position"].update(wrist_roll=8040 + 4096)
    elif reason == "multiple":
        leader["Present_Position"].update(wrist_roll=8038 + 4096)
    elif reason == "fault":
        leader["Status"]["wrist_roll"] = 32
    elif reason == "power":
        confirm.side_effect = lambda _: follower["Torque_Enable"].update(wrist_roll=1)
    elif reason == "unchanged":
        reset.side_effect = lambda *a, **kw: {}
    elif reason == "timeout":
        reset.side_effect = lambda *a, **kw: {5: "timeout"}
    elif reason == "wrong":
        reset.side_effect = lambda *a, **kw: leader["Present_Position"].update(wrist_roll=3900) or {}
    elif reason == "misaligned":
        follower["Present_Position"].update(wrist_roll=1000)
    ready = Mock(side_effect=[True, False]) if reason == "recording_lost" else None
    with pytest.raises((ValueError, RuntimeError)):
        guard.run_pair(*pair, 60, move=True, log=None if reason == "missing_log" else Mock(), video_ready=ready)
    assert reset.call_count == int(reason in ("unchanged", "timeout", "wrong", "misaligned"))
    follow.assert_not_called()
    for arm in pair:
        arm.bus.sync_write.assert_not_called()
        arm.bus.enable_torque.assert_not_called()


def test_leader_read_only_and_running_checks_never_reset(leader_pair):
    pair, confirm, reset, follow = leader_pair
    with pytest.raises(guard.PositionRangeError):
        guard.run_pair(*pair, 60, move=False)
    with pytest.raises(guard.PositionRangeError):
        guard._positions(pair[0].bus, follower=False, torque=0, previous_leader=dict.fromkeys(guard.JOINTS, 2000))
    confirm.assert_not_called()
    reset.assert_not_called()
    follow.assert_not_called()


@pytest.mark.parametrize(
    "line,elapsed,confirmed",
    [
        (b"y\n", 1, False),
        (b"turn5\n", 1, False),
        (b"", 1, False),
        (b"TURN5", 1, False),
        (None, 30, False),
        (b"TURN5\n", 29.9, True),
        (b"TURN5\n", 30, False),
        (b"TURN5\n", 31, False),
    ],
)
def test_turn_confirmation_is_not_the_recording_confirmation(monkeypatch, line, elapsed, confirmed):
    tty = Mock()
    tty.isatty.return_value = True
    tty.fileno.return_value = 7
    monkeypatch.setattr(guard.sys, "stdin", tty)
    monkeypatch.setattr(guard.termios, "tcflush", Mock())
    ready = [7] if line is not None else []
    monkeypatch.setattr(guard, "select", Mock(select=Mock(return_value=(ready, [], []))))
    monkeypatch.setattr(guard, "os", Mock(read=Mock(return_value=line)))
    monkeypatch.setattr(guard, "time", Mock(monotonic=Mock(side_effect=[10, 10 + elapsed])))
    if confirmed:
        guard._confirm_wrist_turns("从臂 J5 实测 5181，单圈试算 1085")
    else:
        with pytest.raises(ValueError, match="未确认"):
            guard._confirm_wrist_turns("从臂 J5 实测 5181，单圈试算 1085")
    if line is None:
        guard.os.read.assert_not_called()
    else:
        guard.os.read.assert_called_once_with(7, 4096)


def test_crossing_after_first_sample_is_strict(leader_pair, monkeypatch):
    pair, confirm, reset, follow = leader_pair
    wrist = pair[0].bus.registers["Present_Position"]
    wrist["wrist_roll"] = 3942
    monkeypatch.setattr(guard.time, "sleep", lambda _: wrist.update(wrist_roll=8038))
    with pytest.raises(guard.PositionRangeError):
        guard.run_pair(*pair, 60, move=True, log=Mock())
    confirm.assert_not_called()
    reset.assert_not_called()
    follow.assert_not_called()
