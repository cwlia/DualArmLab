"""只用内存中的 RGB 图和假的主摄，不创建 Tk 窗口或打开设备。"""

import threading
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.DualArmLab import so101
from scripts.DualArmLab.interface import IMAGE_SHAPE
from scripts.DualArmLab.pick import box_review, top_view, validation
from scripts.DualArmLab.pick.demo import demo_camera

pytestmark = pytest.mark.hardware


@pytest.mark.parametrize("mode", [["preview"], ["run", "--scripted", "--execute"]])
def test_show_top_is_optional_for_hardware_modes(mode):
    parser = so101.build_parser()
    assert not parser.parse_args(["pick", *mode]).show_top
    assert parser.parse_args(["pick", *mode, "--show-top", "--validation"]).show_top


def test_display_skips_busy_and_old_frames_without_consuming_camera_event():
    event = threading.Event()
    event.set()
    frame = np.zeros(IMAGE_SHAPE, np.uint8)
    top = SimpleNamespace(
        latest_frame=frame, latest_timestamp=4.0, frame_lock=threading.Lock(), new_frame_event=event
    )
    with top.frame_lock:
        assert top_view._latest(top, 0.0) is None
    assert top_view._latest(top, 4.0) is None
    stamp, rgb = top_view._latest(top, 2.0)
    assert stamp == 4.0 and rgb is frame
    assert event.is_set() and not top.frame_lock.locked()


def test_review_preserves_rgb_and_never_draws_into_capture():
    pytest.importorskip("PIL")
    rgb = np.empty(IMAGE_SHAPE, np.uint8)
    rgb[:] = (170, 85, 28)
    original = rgb.copy()
    image = top_view._panel(rgb, demo_camera(), 42, box_review.Tracker(), "3/6", False)
    assert image.size == (960, 480)
    assert image.getpixel((0, 0)) == (170, 85, 28)
    np.testing.assert_array_equal(rgb, original)


def test_display_reports_actual_batch_result_without_changing_retry(monkeypatch):
    monkeypatch.setattr(validation.time, "sleep", lambda _: None)
    messages = []
    batches = iter(["2/6", "5/6", "6/6"])

    def check() -> str:
        result = next(batches)
        if result != "6/6":
            raise validation.RimNotReadyError(result)
        return result

    assert validation.retry(check, wait_for_rim=True, progress=messages.append) == "6/6"
    assert messages == ["第 1 批 · 2/6", "第 2 批 · 5/6"]
