"""白框内部补检与占用保护。使用合成图像，不需要接通设备。"""

from dataclasses import replace

import cv2
import numpy as np
import pytest

from scripts.DualArmLab.hover_trial import TABLE_Z
from scripts.DualArmLab.hover_vision import candidates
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
        [[294, 227], [317, 227], [320, 231], [323, 227], [346, 227],
         [346, 253], [323, 253], [320, 249], [317, 253], [294, 253]]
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
