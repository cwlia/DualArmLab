"""白框内部补检与占用保护。使用合成图像，不需要接通设备。"""

import json
import sys
from dataclasses import replace

import cv2
import numpy as np
import pytest

from scripts.DualArmLab.hover_trial import TABLE_Z
from scripts.DualArmLab.hover_vision import candidates
from scripts.DualArmLab.pick import box_review, cli, rim_check
from scripts.DualArmLab.pick.demo import Demo, demo_camera, render
from scripts.DualArmLab.pick.scene import annotate, observe


def sample():
    camera = demo_camera()
    box = np.array([245.0, -44.0])
    frame = render(camera, [np.r_[box + [100, 0], TABLE_Z]], box)
    return camera, box, frame


def test_dark_shadow_does_not_hide_the_isolated_cube():
    camera, box, frame = sample()
    frame[215:265, 294:346] = 99
    cv2.rectangle(frame, (307, 227), (333, 253), (21, 21, 21), -1)
    assert len(candidates(camera, frame)) == 1
    scene = observe(camera, [frame] * 6, 42)
    assert len(scene.inside) == len(scene.outside) == 1 and not scene.unresolved
    np.testing.assert_allclose(scene.inside[0].top_mm[:2], box, atol=1)
    assert scene.inside[0].fit_px < 1.25
    clean = render(camera, [np.r_[box, TABLE_Z]], box)
    single = observe(camera, [clean] * 6, 42)
    assert len(single.inside) == 1 and not single.unresolved


def test_unexplained_occupancy_never_becomes_free_space_or_success():
    camera, _, frame = sample()
    pytest.importorskip("placo")
    demo = Demo(1)
    clean = observe(camera, [frame] * 6, 42)
    joined = frame.copy()
    joined[226:254, 293:347] = 14
    for frames in ([joined] * 6, [frame] * 5 + [joined]):
        scene = observe(camera, frames, 42)
        assert not scene.inside and len(scene.outside) == 1
        assert len(scene.unresolved) == 1 and not scene.unresolved[0].pair_px
        with pytest.raises(ValueError, match="暂停投放"):
            demo.planner.choose(demo.feedback.state, scene, "place")
        with pytest.raises(ValueError, match="暂停投放"):
            clean.check(scene)
        with pytest.raises(ValueError, match="暂停投放"):
            clean.after_place(replace(scene, outside=(), inside=clean.outside), clean.outside[0])


def test_estimate_requires_two_necks_and_all_frames():
    camera, _, frame = sample()
    pair = frame.copy()
    outline = np.int32(
        [
            [294, 227],
            [317, 227],
            [320, 231],
            [323, 227],
            [346, 227],
            [346, 253],
            [323, 253],
            [320, 249],
            [317, 253],
            [294, 253],
        ]
    )
    cv2.fillPoly(pair, [outline], (21, 21, 21))
    scene = observe(camera, [pair] * 6, 42)
    assert not scene.inside and len(scene.unresolved[0].pair_px) == 2
    assert "约 2 块" in scene.inside_label
    transient = observe(camera, [pair] * 5 + [frame], 42)
    assert transient.unresolved and not transient.unresolved[0].pair_px
    with pytest.raises(ValueError, match="暂停投放"):
        scene.require_resolved()


def test_rim_clipping_and_near_edge_rejection():
    camera, _, frame = sample()
    frame[227:254, 249:276] = 18
    with pytest.raises(ValueError, match="框边过近"):
        observe(camera, [frame] * 6, 42)
    # 再加宽为不符合单块模型的局部遮挡，此时仍须阻止空框判定。
    frame[227:254, 249:289] = 18
    scene = observe(camera, [frame] * 6, 42)
    assert scene.unresolved and not scene.unresolved[0].pair_px
    assert len(scene.outside) == 1


@pytest.mark.parametrize("n", [1, 6])
def test_read_only_overlay_needs_no_route_or_scores(n):
    camera, _, frame = sample()
    scene = observe(camera, [frame] * n, 42, snapshot=n == 1)
    assert len(scene.outside) == 1
    original = frame.copy()
    view = annotate(frame, scene)
    assert view.shape == frame.shape and np.any(view != original)
    np.testing.assert_array_equal(frame, original)


def test_lighter_joined_blocks_are_not_free_space_or_a_valid_drop():
    camera, _, frame = sample()
    clean = observe(camera, [frame] * 6, 42)
    joined = frame.copy()
    joined[227:254, 293:347] = 85
    joined[231:234, 311:314] = 12  # 小片深色像素不能掩盖整片未解释占用
    for frames in ([joined] * 6, [frame] * 5 + [joined]):
        blocked = observe(camera, frames, 42)
        assert blocked.unresolved and not blocked.inside
        assert blocked.share_obstacle(clean)[0].unresolved
        with pytest.raises(ValueError, match="暂停投放"):
            blocked.after_place(replace(clean, outside=(), inside=clean.outside), clean.outside[0])
    row = box_review.measure(camera, joined, 42)
    assert row.unknown and not len(row.inside)


def test_mask_clipping_cannot_create_a_complete_cube():
    camera, _, frame = sample()
    frame[180:211, 306:333] = 20
    row = box_review.measure(camera, frame, 42)
    assert row.unknown and not len(row.inside)
    assert any(row.cutoff)


def test_failed_selection_only_exports_diagnostics(tmp_path):
    camera, _, frame = sample()
    frame[227:254, 293:347] = 85
    with pytest.raises(ValueError, match="暂停投放"):
        cli._selection(camera, [frame] * 6, 42, cli.Options(), tmp_path)
    data = json.loads((tmp_path / "selection_review.json").read_text())
    assert not data["allowed_for_motion"] and data["estimated_inside"] is None
    assert data["unresolved"] and data["frame"] == "base"
    assert (tmp_path / "selection.png").is_file()


def test_joint_cli_does_not_need_local_dual_module(tmp_path, monkeypatch):
    camera, _, frame = sample()
    top = tmp_path / "top"
    top.mkdir()
    result = tmp_path / "手眼标定" / "session" / "result"
    result.mkdir(parents=True)
    target = result / "top_to_base.candidate.yaml"
    target.write_text("test")
    pointer = {
        "status": "ready",
        "batch": "a",
        "top_sha256": "sha",
        "wrist_round": 3,
        "wrist_sha256": "ws",
        "session": "session",
        "result": "result",
        "sha256": rim_check.core.digest(target),
    }
    rim_check.core.write_yaml(top / "joint_capture.yaml", pointer)
    setup = {"setup_id": "a", "round_number": 8, "box_rim_height_mm": 42}
    monkeypatch.setattr(rim_check.visual, "ROOT", tmp_path)
    monkeypatch.setattr(
        rim_check.visual,
        "calibration",
        lambda role, _: (top, setup, {}, "sha") if role == "top" else (tmp_path, {}, {}, "ws"),
    )

    def load_camera(number, folder):
        assert number == 8 and folder == result
        return camera, setup, {}

    monkeypatch.setattr(rim_check, "board_camera", load_camera)
    image = tmp_path / "frame.png"
    assert cv2.imwrite(str(image), frame)
    monkeypatch.setattr(sys, "argv", ["rim_check", "--joint", "--top", "8", "--images", str(image)])
    rim_check.main()
    assert list(tmp_path.rglob("observations.yaml"))
    target.write_text("changed")
    with pytest.raises(ValueError, match="摘要"):
        rim_check.main()
