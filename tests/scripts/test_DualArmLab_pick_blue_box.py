"""深蓝周转盒的离线回归，只使用模拟相机。"""

from dataclasses import replace

import cv2
import numpy as np
import pytest

from scripts.DualArmLab.hover_trial import TABLE_Z
from scripts.DualArmLab.pick import free_area, top_view, validation, validation_rim
from scripts.DualArmLab.pick.demo import demo_camera, projection, render
from scripts.DualArmLab.pick.scene import _align, observe

pytestmark = pytest.mark.hardware


def _scene(angle=0, size=(103, 82), offset=(0, 0), *, flat=False, blocks=()):
    cam = demo_camera()
    centre = np.array([245, -44]) + offset
    axes = cv2.getRotationMatrix2D((0, 0), angle, 1)[:, :2]
    signs = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    xy = centre + (signs * np.array(size) / 2) @ axes
    frame = np.full((480, 640, 3), 155, np.uint8)
    for scale, bgr in [(1.0, (51, 17, 15)), (0.76, (82, 33, 26))]:
        corners = centre + scale * (xy - centre)
        px = projection(cam, np.column_stack([corners, np.full(4, TABLE_Z + 42)]))
        cv2.fillConvexPoly(frame, np.rint(px).astype(np.int32), bgr)
        if flat:
            break
    if blocks:
        image = render(cam, [np.array([x, y, TABLE_Z]) for x, y in blocks], centre)
        frame[image[..., 0] == 21] = (25, 18, 18)
    return cam, frame, xy


@pytest.mark.parametrize("angle", [0, 15, 45, 85])
def test_blue_opening_and_external_block(angle):
    cam, image, truth = _scene(angle, blocks=[(362, -14)])
    before = image.copy()
    scene = observe(cam, [image] * 6, 42, validation=True)
    scene.require_resolved()
    assert scene.rim.blue and scene.rim.height_mm == 42 and len(scene.outside) == 1
    assert not scene.inside and scene.count_reliable
    assert np.max(np.linalg.norm(_align(scene.rim.xy, truth) - truth, axis=1)) < 2
    assert scene.slots() and all(scene.safe_slot(p) for p in scene.slots())
    view, info = top_view._validation_view(image, cam, 42)
    assert "深蓝盒" in info["inside_label"] and info["outside"] == 1
    assert np.any(image != view)
    np.testing.assert_array_equal(before, image)


@pytest.mark.parametrize("size", [(99, 76), (120, 84), (103, 70)])
def test_wrong_blue_rectangle_cannot_be_resized_to_match(size):
    cam, image, _ = _scene(size=size)
    assert validation_rim.detect(cam, image, 42) is None


def test_flat_blue_surface_and_masked_edge_are_not_validated():
    cam, flat, _ = _scene(flat=True)
    assert validation_rim.detect(cam, flat, 42) is None
    _, image, _ = _scene()
    rim = validation_rim.detect(cam, image, 42)
    broken = image.copy()
    broken[176:198, 275:365] = 155
    assert validation_rim.detect(cam, broken, 42, rim) is None
    with pytest.raises(validation.RimNotReadyError, match="5/6"):
        observe(cam, [image, broken] + [image] * 4, 42, validation=True)


def test_black_block_and_occlusion_do_not_supply_a_drop_point():
    cam, plain, _ = _scene()
    _, single, _ = _scene(blocks=[(245, -44)])
    _, pair, _ = _scene(blocks=[(235, -44), (255, -44)])
    seen = observe(cam, [single] * 6, 42, validation=True)
    assert len(seen.inside) == 1 and seen.count_reliable
    crowded = observe(cam, [pair] * 6, 42, validation=True)
    assert crowded.slots() and not crowded.safe_slot(np.array([245, -44]))
    for bgr in [(25, 18, 18), (8, 6, 3), (160, 160, 160), (25, 20, 190), (255, 255, 255)]:
        obscured = plain.copy()
        obscured[225:255, 305:335] = bgr
        area = free_area.measure(cam, [plain, obscured], [seen.rim] * 2)
        assert area.clearance(np.array([245, -44])) == 0


def test_recheck_rejects_moved_or_replaced_blue_box():
    cam, first, _ = _scene()
    _, later, _ = _scene(offset=(8, 0))
    guide = validation_rim.detect(cam, first, 42)
    with pytest.raises(ValueError, match="投放框定位不一致"):
        guide.check(validation_rim.detect(cam, later, 42, guide))
    with pytest.raises(ValueError, match="颜色识别不一致"):
        guide.check(replace(guide, blue=False))
    assert validation_rim.detect(cam, first, 42, replace(guide, blue=False)) is None
    assert validation_rim.detect(cam, render(cam, [], np.array([245, -44])), 42, guide) is None


def test_ambiguous_blue_boxes_do_not_select_one():
    cam, first, _ = _scene(offset=(-75, 0))
    _, second, _ = _scene(offset=(75, 0))
    assert validation_rim.detect(cam, np.minimum(first, second), 42) is None


def test_diagnostic_shows_same_blue_rim_without_authorizing_motion(tmp_path):
    import json

    from scripts.DualArmLab.pick import cli

    cam, image, _ = _scene()
    cli._diagnostic(cam, [image] * 6, 42, tmp_path, ValueError("无目标"), validating=True)
    info = json.loads((tmp_path / "selection_review.json").read_text())
    assert info["rim_colour"] == "blue" and info["outside"] == 0
    assert not info["allowed_for_motion"] and info["selection_error"] == "无目标"


def test_scripted_blue_validation_with_rgb_grip_recheck():
    pytest.importorskip("placo")
    from scripts.DualArmLab.pick.demo import Demo
    from scripts.DualArmLab.pick.policy import Scripted
    from scripts.DualArmLab.pick.task import Options, Task

    class BlueDemo(Demo):
        def view(self):
            view = super().view()
            _, bgr, _ = _scene(offset=self.box - [245, -44])
            bgr[view.top[..., 0] == 21] = (25, 18, 18)
            return replace(view, top=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

        def scan(self, until="place"):
            return observe(
                self.camera, [self.view().top[:, :, ::-1] for _ in range(6)], 42,
                until=until, validation=True,
            )

    demo = BlueDemo(1, speed=2)
    demo.validating = True
    initial = demo.scan()
    task = Task(demo, demo.planner, Scripted(), Options())
    counts = task.run(initial, demo.planner.choose(task.command, initial, "place"))
    assert counts.grasps == counts.placed == 1 and not demo.scan().outside
