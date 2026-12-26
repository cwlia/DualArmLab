"""蓝色引导仍需每帧几何证据，机械臂自身的投影仍参与净空计算。"""

import numpy as np
import pytest

from scripts.DualArmLab import box_check
from scripts.DualArmLab.pick import box_review, cluster_fit, scene
from scripts.DualArmLab.pick.demo import demo_camera

pytestmark = pytest.mark.dataset


def tray():
    frame = np.full((480, 640, 3), 180, np.uint8)
    frame[165:315, 264:376] = (53, 12, 12)
    frame[183:297, 281:359] = (86, 34, 26)
    return frame


def test_blue_lock_rechecks_geometry_and_replay():
    cam = demo_camera()
    frames = [tray() for _ in range(6)]
    lock = box_review.confirm_lock(cam, frames, 42)
    assert lock and lock.lock.rim.blue
    _, meta = box_check.review(cam, frames, 42, locked=lock)
    assert box_check._restore_lock(cam, frames, 42, meta) is not None
    check = box_check.check_selection(cam, frames, 42, locked=lock)
    assert check["place"]["passed"] and not check["allowed_for_motion"]
    frames[3][:] = 180
    assert box_review.confirm_lock(cam, frames, 42, lock.lock) is None
    with pytest.raises(ValueError, match="5/6"):
        scene.observe(cam, frames, 42)


@pytest.mark.parametrize("mode", ["flat", "partial", "two", "occluded"])
def test_ambiguous_blue_never_uses_grey_fallback(mode):
    frame = tray()
    if mode == "flat":
        frame[165:315, 264:376] = (70, 30, 24)
    elif mode == "partial":
        frame = np.roll(frame, 300, axis=1)
    elif mode == "two":
        frame = np.minimum(frame, np.roll(frame, 200, axis=1))
    else:
        frame[140:210, 295:345] = 15
    assert scene.blue_rim(demo_camera(), frame, 42) == (True, None)
    assert scene.detect_rim(demo_camera(), frame, 42) is None


def test_self_occlusion_keeps_clearance_and_requires_all_frames(monkeypatch):
    cam, frame = demo_camera(), tray()
    rim = scene.detect_rim(cam, frame, 42)
    parts = {(120, 120, 30, 50), (170, 215, 44, 44)}
    boxes = parts.copy()
    monkeypatch.setattr(cluster_fit, "recover", lambda *a, **kw: ([], boxes))
    monkeypatch.setattr(scene, "self_boxes", lambda img, _: parts if img is frame else set())

    def observe(last):
        return scene.assemble(cam, [frame] * 5 + [last], [[]] * 6, [rim] * 6, "place")

    verified = observe(frame)
    verified.require_resolved()
    assert len(verified.self_occlusions) == 2
    point = verified.self_occlusions[0].reshape(-1, 2).mean(0)
    assert verified.obstacle_gap(point) < 0
    _, fresh = verified.share_obstacle(scene.Scene((), (), rim))
    assert fresh.obstacle_gap(point) < 0
    uncertain = observe(frame.copy())
    assert len(uncertain.obstacles) == 2
    with pytest.raises(ValueError, match="框外"):
        uncertain.require_resolved()
    boxes.add((440, 120, 35, 35))
    with pytest.raises(ValueError, match="框外"):
        observe(frame).require_resolved()
