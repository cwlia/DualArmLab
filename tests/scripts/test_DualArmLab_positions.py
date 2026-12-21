"""C01 relative-distance diagnostics with synthetic measurements only."""

from pathlib import Path
from types import SimpleNamespace

import cv2 as cv
import numpy as np
import pytest

from scripts.DualArmLab.calibration import positions as pos


def test_resizing_between_clicks_keeps_original_rim_coordinates() -> None:
    monitor = SimpleNamespace(guide=None, frozen=True, clicked=[])
    corners = [(160, 120), (480, 120), (480, 360), (160, 360)]
    viewports = [(640, 480), (1601, 720), (800, 1200), (1119, 670)]
    for (width, height), (x, y) in zip(viewports, corners, strict=True):
        monitor.w, monitor.h = pos.preview_size(width, height)
        assert monitor.w * 3 == monitor.h * 4
        assert monitor.w <= width and monitor.h <= height
        assert width - monitor.w < 4 or height - monitor.h < 3
        monitor.scale = monitor.w / 640
        pos.Monitor.click(monitor, SimpleNamespace(x=monitor.w, y=0))
        pos.Monitor.click(monitor, SimpleNamespace(x=-1, y=0))
        pos.Monitor.click(monitor, SimpleNamespace(x=round(x * monitor.scale), y=round(y * monitor.scale)))
    np.testing.assert_allclose(monitor.guide, corners, atol=0.5)


def test_tk_preview_fits_window_and_keeps_frozen_image(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tk = pytest.importorskip("tkinter")
    from tkinter import font

    from scripts.DualArmLab.calibration.preview_text import _cjk_font

    try:
        win = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"Tk display unavailable: {exc}")
    try:
        win.withdraw()
        win.overrideredirect(True)
        win.attributes("-alpha", 0.0)
        monkeypatch.setattr(font, "families", lambda _: ())
        (tmp_path / "top_to_board.yaml").write_text("test", encoding="utf-8")
        pose = {"setup_id": "test", "K_sha256": "test"}
        frame = np.zeros((480, 640, 3), np.uint8)
        monitor = pos.Monitor(win, lambda: frame, tmp_path, {}, pose, None)
        monitor.step(frame)
        win.deiconify()
        for size in ("840x530", "1600x650", "900x1200"):
            win.geometry(size)
            win.update()
            monitor.step(255 - frame)
            win.update()
            canvas = monitor.canvas
            viewport = monitor.viewport
            assert (canvas.winfo_width(), canvas.winfo_height()) == pos.preview_size(
                viewport.winfo_width(), viewport.winfo_height()
            )
            assert abs(2 * canvas.winfo_x() + monitor.w - viewport.winfo_width()) <= 1
            assert abs(2 * canvas.winfo_y() + monitor.h - viewport.winfo_height()) <= 1
            assert monitor.photo.get(1, 1) == (0, 0, 0)
            assert "顺时针" in monitor.hint.cget("text")
            assert monitor.inactive.winfo_ismapped()
            assert monitor.save_button.cget("state") == "disabled"
            if _cjk_font(14, False) is not None:
                assert monitor.hint.cget("image")
                assert monitor.hint.winfo_reqwidth() <= win.winfo_width() - 32
                assert monitor.result.winfo_ismapped()
        monitor._set_ready(True)
        win.update()
        assert not monitor.inactive.winfo_ismapped()
        assert monitor.save_button.cget("state") == "normal"
    finally:
        win.destroy()


def test_height_is_not_part_of_horizontal_distance():
    data = np.array([[100, 150, 10, -20, 20], [200, 300, 40, 20, 42]], float)
    assert pos.distances(data) == pytest.approx((50, np.hypot(50, 22)))
    data[:, 2:4] += [60, -45]
    assert pos.distances(data)[0] == pytest.approx(50)


def test_spread_detects_motion_of_either_target_without_pixel_units():
    samples = np.zeros((12, 2, 5))
    samples[-1, 0, :2] = [100, 200]
    assert pos.spread(samples) == 0
    samples[-1, 1, 2:4] = [3, 4]
    assert pos.spread(samples) == 5


@pytest.mark.parametrize("target", pos.TARGETS)
def test_exclude_inside_tray_and_find_outside_cube(target):
    gray = np.full((480, 640), 220, np.uint8)
    rim = np.float32([[245, 175], [390, 175], [390, 300], [245, 300]])
    gray[204:229, 308:333] = 20
    assert not pos.blocks(gray, rim)
    _, x, y = target
    gray[y - 12 : y + 13, x - 12 : x + 13] = 20
    found = pos.blocks(gray, rim)
    assert len(found) == 1
    np.testing.assert_allclose(found[0].mean(axis=0), [x, y], atol=1)
    gray[302:327, 70:95] = 20
    assert len(pos.blocks(gray, rim)) == 2


def test_missing_rim_must_not_reuse_guide():
    guide = np.float32([[245, 175], [390, 175], [390, 300], [245, 300]])
    blank = np.zeros((480, 640), np.uint8)
    assert pos.find_rim(blank, guide, cv.createLineSegmentDetector()) is None


def test_height_projection_with_downward_camera():
    intr = {
        "image_size": [640, 480],
        "camera_matrix": [[500, 0, 320], [0, 500, 240], [0, 0, 1]],
        "distortion_coefficients": [0.0] * 5,
    }
    pose = {"T_board_from_camera": [[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 420], [0, 0, 0, 1]]}
    quad = np.float32([[360, 230], [380, 230], [380, 250], [360, 250]])
    np.testing.assert_allclose(pos.measure(quad, intr, pose, 20), [370, 240, 40, 0, 20], atol=1e-6)
    np.testing.assert_allclose(pos.measure(quad, intr, pose, 42), [370, 240, 37.8, 0, 42], atol=1e-6)
