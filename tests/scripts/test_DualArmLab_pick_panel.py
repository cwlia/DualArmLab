"""自动抓取面板的离线口令、取消与受控停止验证。仅用内存总线与模拟输入。"""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from scripts.DualArmLab import teleop_guard as guard
from scripts.DualArmLab.pick import live
from scripts.DualArmLab.pick.policy import Scripted, View
from scripts.DualArmLab.pick.task import Options
from tests.scripts.test_DualArmLab_hover import memory_bus as memory_bus

pytestmark = pytest.mark.hardware


@pytest.mark.parametrize("word", ["HOVER", "PLACE"])
def test_physical_start(monkeypatch, word):
    flush = Mock()
    panel = Mock()
    monkeypatch.setattr(live.termios, "tcflush", flush)
    monkeypatch.setattr(live, "select", Mock(select=Mock(return_value=([1], [], []))))
    monkeypatch.setattr(live, "_terminal_line", Mock(side_effect=["", "PICK", word]))
    assert not live._confirm_start(word, panel)
    assert not live._confirm_start(word, panel)
    assert live._confirm_start(word, panel)
    assert flush.call_count == 3
    assert panel.notify.call_args.args[0] == "confirm"
    assert panel.notify.call_args.args[-1] == word


def test_start_timeout_and_stop(monkeypatch):
    panel = Mock()
    monkeypatch.setattr(live.termios, "tcflush", Mock())
    monkeypatch.setattr(live, "time", Mock(monotonic=Mock(side_effect=[0, 0, 46, 50, 50])))
    monkeypatch.setattr(live, "select", Mock(select=Mock(return_value=([], [], []))))
    assert not live._confirm_start("PLACE", panel)
    panel.check.side_effect = ValueError("心跳超时")
    with pytest.raises(ValueError, match="心跳"):
        live._confirm_start("HOVER", panel)


@pytest.fixture
def station(tmp_path):
    planner = Mock()
    planner.arm.forward.return_value = np.array([[0.0, 0.0, 95.0]])
    io = live.Live(
        Mock(), planner, Mock(), {}, np.zeros(6), Mock(), 42, tmp_path, panel=Mock(), confirm_pick=True
    )
    frame = np.zeros((480, 640, 3), np.uint8)
    io.view = Mock(return_value=View(frame, frame, 1, 2))
    io.compute = lambda job: job()
    return io


@pytest.mark.parametrize("mode", ["confirm", "cancel", "stale"])
def test_pick_after_save(station, mode):
    def answer(prompt, word):
        assert word == "PICK"
        assert (station.folder / "01-S-wrist.png").exists()
        assert (station.folder / "01-S-top.png").exists()
        if mode == "stale":
            station.view.side_effect = ValueError("数据过期")
        return mode != "cancel"

    station._ask = answer
    if mode == "confirm":
        station.event("S")
        assert station.view.call_count == 2
    else:
        with pytest.raises(ValueError, match="未确认" if mode == "cancel" else "过期"):
            station.event("S")
    station.arm.send_action.assert_not_called()


@pytest.mark.parametrize("word", ["HELD", "PICK", "waiting"])
def test_stop_blocks_waiting_but_never_blocks_release(station, monkeypatch, word):
    panel = station.panel
    panel.check.side_effect = ValueError("停止")
    monkeypatch.setattr(live.termios, "tcflush", Mock())
    with pytest.raises(ValueError, match="停止"):
        if word == "waiting":
            station.tick("waiting", None)
        else:
            station._ask("等待现场确认", word)
    panel.notify.side_effect = OSError("无法写入状态")
    monkeypatch.setattr(live, "select", Mock(select=Mock(return_value=([1], [], []))))
    terminal = Mock(readline=Mock(side_effect=["PICK\n", "RELEASE\n"]))
    monkeypatch.setattr(live.sys, "stdin", terminal)
    station.tick = Mock()
    station.finish()
    assert terminal.readline.call_count == 2
    assert panel.check.call_count == 1
    assert all(c.args == ("holding", None) for c in station.tick.call_args_list)
    station.arm.send_action.assert_not_called()


@pytest.mark.parametrize("case", ["turn", "recheck", "powered"])
def test_no_reset_and_controlled_stop(case, memory_bus, tmp_path, monkeypatch):
    follower, registers, raw, state = memory_bus
    bus = follower.bus
    panel = Mock()
    camera = SimpleNamespace(intrinsics=SimpleNamespace(source="real", calibration_id="memory"))
    planner = Mock(opening=20)
    planner.arm.speed_deg_s = 20
    planner.arm.speed_mm_s = 50
    planner.arm.offset = 0
    planner.arm.forward.return_value = np.array([[0., 0., 95.]])
    scene = SimpleNamespace(rims=[], outside=[], inside=[])
    route = SimpleNamespace(paths=[SimpleNamespace(q=[np.array(state)])], target=SimpleNamespace(top_mm=np.array([200., 0., 17.6])))
    turns = Mock(offsets={"wrist_roll": 4096} if case == "turn" else {})
    monkeypatch.setattr(live, "time", guard.time)
    monkeypatch.setattr(live, "_confirm_start", lambda *_: True)

    def camera_check(*args, **kwargs):
        if case == "recheck":
            panel.check.side_effect = ValueError("停止")
        return scene

    def check():
        if any(registers["Torque_Enable"].values()):
            raise ValueError("停止")

    def ask(self, prompt, word):
        assert word == "RELEASE" and self.panel is None
        assert all(registers["Torque_Enable"].values())
        return True

    panel.check.side_effect = check
    monkeypatch.setattr(live, "check_camera", camera_check)
    monkeypatch.setattr(live.Live, "_ask", ask)
    with pytest.raises(ValueError, match="跨圈" if case == "turn" else "停止"):
        live.execute(
            follower, {}, SimpleNamespace(setup=SimpleNamespace(camera=camera)), planner, scene, route,
            Scripted(), Options(until="hover", refine_s=True), raw, 42, tmp_path, turns=turns, panel=panel,
        )
    turns.recover.assert_not_called()
    if case == "powered":
        assert panel.notify.call_args.args[0] == "holding"
        bus.enable_torque.assert_called_once()
        assert bus.sync_write.call_count == 1
        assert not any(registers["Torque_Enable"].values())
        result = json.loads((tmp_path / "result.json").read_text())
        assert result["stop"]["torque_release_verified"] is True
        assert result["session_completed"] is False
    else:
        bus.enable_torque.assert_not_called()
        bus.sync_write.assert_not_called()
