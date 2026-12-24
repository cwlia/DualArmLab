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
    gui.live(cam, {}, {}, 42.0, tmp_path, strict=True)
    assert displays == [(480, 1000, 3)] * 2
    group = tmp_path / "P01"
    assert len(list(group.glob("top_*.png"))) == 6
    assert (group / "review.png").is_file()
    original = (group / "result.json").read_bytes()
    strict = json.loads(original)["selection"]
    assert not strict["passed"] and not strict["allowed_for_motion"]
    assert "框边过近" in strict["message"]
    monkeypatch.setattr(gui.visual, "calibration", no_device)
    monkeypatch.setattr(gui.visual, "stream", no_device)
    target = gui.replay(tmp_path, output=tmp_path / "new", strict=True)
    assert (group / "result.json").read_bytes() == original
    result = json.loads((target / "P01.json").read_text())
    assert result["selection"] == strict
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


def test_strict_six_frames_only():
    cam, frame = gui.sample()
    frame[220:260, 380:430] = 170
    result = gui.check_selection(cam, [frame] * 6, 42.0)
    assert result["passed"] and result["inside"] == 2 and result["outside"] == 1
    assert not result["allowed_for_motion"]
    assert not gui.check_selection(cam, [frame], 42.0)["passed"]


@pytest.mark.parametrize(
    ("count", "passed", "near", "word"),
    [
        (2, True, False, "评估分离"),
        (3, True, False, "独立方块"),
        (2, False, False, "不拨动"),
        (2, True, True, "不拨动"),
    ],
)
def test_separation_suggestion_is_never_motion(count, passed, near, word):
    info = {
        "outside": count,
        "estimated_inside": 0,
        "outside_pairs": 1,
        "near_rim_px": [[2, 3]] if near else [],
        "selection": {"passed": passed, "inside": 0, "outside": count},
    }
    assert word in gui.separation_advice(info)
    assert info["separation"]["allowed_for_motion"] is False


def test_packed_estimate_rejects_single_solid_objects():
    import numpy as np

    cam, _ = gui.sample()
    gray = np.full((480, 640), 170, np.uint8)
    for w, h in [(78, 26), (52, 52)]:
        c = np.array(
            [[[390, 210]], [[390 + w, 210]], [[390 + w, 210 + h]], [[390, 210 + h]]],
            np.int32,
        )
        cv2.fillConvexPoly(gray, c, 20)
        assert not gui.box_review._packed_estimate(cam, gray, c)


def test_grasp_ignores_unknown_inside_but_never_authorizes_place():
    cam, frame = gui.sample()
    frame[220:260, 380:430] = 170
    frame[212:269, 290:351] = 20
    result = gui.check_selection(cam, [frame] * 6, 42.0)
    assert result["rim_stable"] and result["grasp"]["passed"]
    assert not result["place"]["passed"] and not result["passed"]
    assert not result["allowed_for_motion"]


def test_place_does_not_need_an_outside_target():
    cam, frame = gui.sample()
    frame[:, 395:] = 170
    result = gui.check_selection(cam, [frame] * 6, 42.0)
    assert result["place"]["passed"] and result["place"]["inside"] == 2
    assert not result["grasp"]["passed"] and not result["passed"]


def test_one_lost_rim_cannot_count_as_six_or_hide_stable_target(monkeypatch):
    cam, frame = gui.sample()
    frame[220:260, 380:430] = 170
    rim = gui.scene.detect_rim(cam, frame, 42.0)
    monkeypatch.setattr(gui.scene, "rim_series", lambda *_: [rim] * 5 + [None])
    result = gui.check_selection(cam, [frame] * 6, 42.0)
    assert result["rim_hits"] == 5 and result["grasp"]["passed"]
    assert not result["rim_stable"] and not result["place"]["passed"] and not result["passed"]
    missing = frame.copy()
    missing[:, 400:] = 170
    assert not gui.check_selection(cam, [frame] * 5 + [missing], 42.0)["grasp"]["passed"]
    monkeypatch.setattr(gui.scene, "rim_series", lambda *_: [None] * 6)
    assert not gui.check_selection(cam, [frame] * 6, 42.0)["grasp"]["passed"]
