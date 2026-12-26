"""用合成帧核对采集浮窗，不打开设备。"""

import threading
from unittest.mock import Mock

import numpy as np
import pytest

from scripts.DualArmLab import record_video, wrist_preview

pytestmark = [pytest.mark.dataset, pytest.mark.hardware]


def test_fit_keeps_all_four_edges():
    assert wrist_preview.fit_size(640, 480, (960, 720)) == (960, 720)
    assert wrist_preview.fit_size(640, 480, (960, 600)) == (800, 600)


def test_slow_preview_only_gets_latest(monkeypatch, tmp_path):
    drawing, finished = threading.Event(), threading.Event()
    seen = []
    show = Mock()

    def writer(cameras, folder, stop, heartbeat, latest, measure_only, seconds):
        for i in range(10):
            latest.append(({"wrist": i}, i, {}, {"wrist": i}))
            if i == 0:
                assert drawing.wait(2)
        finished.set()

    def display(images, seconds, rates, *, stamps):
        assert threading.current_thread() is threading.main_thread()
        seen.append(images["wrist"])
        drawing.set()
        assert finished.wait(2)

    show.side_effect = display
    monkeypatch.setattr(record_video, "preview_window", lambda **kw: show)
    monkeypatch.setattr(record_video, "_record", writer)
    record_video.record({}, tmp_path, threading.Event(), Mock(), True)
    assert seen == [0, 9]
    show.close.assert_called_once()


def test_recording_error_propagates_and_closes(monkeypatch, tmp_path):
    show = Mock()
    monkeypatch.setattr(record_video, "preview_window", lambda **kw: show)
    monkeypatch.setattr(record_video, "_record", Mock(side_effect=RuntimeError("摄像头断开")))
    with pytest.raises(RuntimeError, match="摄像头断开"):
        record_video.record({}, tmp_path, threading.Event(), Mock(), True)
    show.close.assert_called_once()


def test_stale_preview_clears_then_recovers(monkeypatch):
    view = object.__new__(wrist_preview.WristPreview)
    view.root = Mock()
    view.root.state.return_value = "normal"
    view.mode, view.minimum, view.rate_text = "录像", 28.5, str
    view.dual = False
    view.limits = {"wrist": (8, 6)}
    view.photos, view.shown = {}, {}
    view.headers, view.tiles = {"wrist": Mock()}, {"wrist": Mock()}
    image = np.zeros((6, 8, 3), dtype=np.uint8)
    image.flags.writeable = False
    monkeypatch.setattr(wrist_preview.ImageTk, "PhotoImage", lambda *a, **kw: "rgb")
    clock = Mock(return_value=2.0)
    monkeypatch.setattr(wrist_preview, "time", Mock(perf_counter=clock))
    view({"wrist": image}, 1, {"wrist": 30}, stamps={"wrist": 1.98})
    assert view.shown["wrist"] == 1.98
    clock.return_value = 2.5
    view.pump()
    assert view.tiles["wrist"].configure.call_args.kwargs["image"] == ""
    view({"wrist": image}, 1.5, {"wrist": 27}, stamps={"wrist": 2.49})
    assert view.tiles["wrist"].configure.call_args.kwargs["image"] == "rgb"
    assert "27" in view.headers["wrist"].configure.call_args.kwargs["text"]
