"""复核界面只依赖图像，测试不打开摄像头、显示器或串口。"""

import json
from contextlib import nullcontext

import cv2
import pytest

from scripts.DualArmLab import box_check as gui


def no_device(*args, **kwargs):
    pytest.fail("离线模式不应访问设备或个人标定文件")


def test_demo_without_profile_or_font(tmp_path, monkeypatch):
    monkeypatch.setattr(gui, "profile", no_device)
    monkeypatch.setattr(gui.visual, "stream", no_device)
    monkeypatch.setattr(gui, "_cjk_font", lambda *args: None)
    monkeypatch.setattr(cv2, "namedWindow", no_device)
    path = tmp_path / "outputs/demo.png"
    gui.main(["--check", "--snapshot", str(path)])
    assert cv2.imread(str(path)).shape == (480, 1000, 3)


def test_live_save_and_replay_without_profile(tmp_path, monkeypatch):
    cam, frame = gui.sample()
    keys = iter([ord("s"), ord("q")])
    displays = []
    monkeypatch.setattr(gui.visual, "stream", lambda *_: nullcontext((lambda: frame.copy(), {})))
    monkeypatch.setattr(cv2, "waitKey", lambda _: next(keys))
    monkeypatch.setattr(cv2, "imshow", lambda _, view: displays.append(view.shape))
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *_: 1)
    for key in ("namedWindow", "resizeWindow", "destroyAllWindows"):
        monkeypatch.setattr(cv2, key, lambda *_: None)
    gui.live(cam, {}, {}, 42.0, tmp_path)
    assert displays == [(480, 1000, 3)] * 2
    group = tmp_path / "P01"
    assert len(list(group.glob("top_*.png"))) == 6
    assert (group / "review.png").is_file()
    original = (group / "result.json").read_bytes()
    monkeypatch.setattr(gui.visual, "calibration", no_device)
    monkeypatch.setattr(gui.visual, "stream", no_device)
    target = gui.replay(tmp_path, output=tmp_path / "new")
    assert (group / "result.json").read_bytes() == original
    result = json.loads((target / "P01.json").read_text())
    assert result["estimated_inside"] == result["outside"] == 2
    assert len(result["near_rim_px"]) == 1
    assert result["allowed_for_motion"] is result["aruco_enabled"] is False


def test_profile_check_never_streams(tmp_path, monkeypatch):
    cam, _ = gui.sample()
    monkeypatch.setattr(gui.visual, "stream", no_device)
    monkeypatch.setattr(gui.visual, "calibration", lambda *_: (tmp_path, {"round_number": 4}, {}, "digest"))
    setup = {"image_size": [640, 480], "box_rim_height_mm": 42, "round_number": 4}
    monkeypatch.setattr(gui.rim_check, "board_camera", lambda *_: (cam, setup, {}))
    gui.main(["--live", "--round", "4", "--check"])
    assert gui.profile(4, 4)[1].table_d_m == -0.004
    setup["image_size"] = [1920, 1080]
    with pytest.raises(ValueError, match="640"):
        gui.profile(4, 4)
