"""PR 19 的合成反例。只运行离线图像处理和规划，不接设备。"""

import json
from contextlib import nullcontext

import cv2
import numpy as np
import pytest

from scripts.DualArmLab import box_check as gui
from scripts.DualArmLab.hover_trial import TABLE_Z
from scripts.DualArmLab.pick import plan, scene
from scripts.DualArmLab.pick.demo import Demo, projection, render


@pytest.fixture
def demo():
    pytest.importorskip("placo")
    return Demo(1)


def _shadow(demo):
    origin = demo.blocks[0]
    pair = [origin + [30, 0, 0], origin + [50, 0, 0]]
    image = render(demo.camera, [origin, *pair], demo.box)
    x, y = np.rint(projection(demo.camera, np.array([origin + [0, 0, 20]]))[0]).astype(int)
    tile = image[y - 23 : y + 24, x - 21 : x + 21]
    tile[tile == 170] = 99
    return image


def _covered(demo, speckles):
    frame = render(demo.camera, demo.blocks, demo.box)
    x, y = np.rint(projection(demo.camera, np.array([np.r_[demo.box, TABLE_Z + 42]]))[0]).astype(int)
    frame[y - 13 : y + 14, x - 27 : x + 27] = 85
    if speckles:
        frame[y - 5 : y + 5, x - 18 : x - 9] = 12
        frame[y - 5 : y + 5, x + 9 : x + 18] = 12
    return frame


def test_unsegmented_neighbours_block_selection_and_recheck(demo):
    cam = demo.camera
    clean = scene.observe(cam, [render(cam, demo.blocks, demo.box)] * 6, 42)
    route = demo.planner.choose(demo.feedback.state, clean, "place")
    frames = [_shadow(demo)] * 6
    blocked = scene.observe(cam, frames, 42)
    assert len(blocked.outside) == 1
    assert plan.rank(blocked, demo.box)[0][2] < plan.MIN_GAP
    with pytest.raises(ValueError, match="框外"):
        demo.planner.choose(demo.feedback.state, blocked, "place")
    with pytest.raises(ValueError, match="框外"):
        demo.planner.recheck(clean, blocked, route, "place")
    result = gui.check_selection(cam, frames, 42)
    assert not result["grasp"]["passed"] and not result["passed"]


@pytest.mark.parametrize("mode", ["hover", "grasp"])
@pytest.mark.parametrize("with_rim", [True, False])
def test_single_frame_new_obstacle_blocks_nonplace(demo, mode, with_rim):
    cam = demo.camera
    frame = render(cam, demo.blocks, demo.box)
    new = render(cam, [demo.blocks[0] + [d, 0, 0] for d in (0, 30, 50)], demo.box)
    if not with_rim:
        frame[frame == 234] = 170
        new[new == 234] = 170
    clean = scene.observe(cam, [frame] * 6, 42, until=mode)
    route = demo.planner.choose(demo.feedback.state, clean, mode)
    blocked = scene.observe(cam, [frame] * 5 + [new], 42, until=mode)
    with pytest.raises(ValueError, match="张爪空间"):
        demo.planner.choose(demo.feedback.state, blocked, mode)
    with pytest.raises(ValueError, match="张爪空间"):
        demo.planner.recheck(clean, blocked, route, mode)


@pytest.mark.parametrize("speckles", [True, False])
def test_weak_occupancy_is_not_explained_by_dark_speckles(demo, speckles):
    covered = _covered(demo, speckles)
    cam = demo.camera
    clean = scene.observe(cam, [render(cam, demo.blocks, demo.box)] * 6, 42)
    route = demo.planner.choose(demo.feedback.state, clean, "place")
    blocked = scene.observe(cam, [covered] * 6, 42)
    assert blocked.unresolved and not blocked.inside
    assert gui.box_review.measure(cam, covered, 42).unknown
    with pytest.raises(ValueError, match="暂停投放"):
        demo.planner.choose(demo.feedback.state, blocked, "place")
    with pytest.raises(ValueError, match="暂停投放"):
        demo.planner.recheck(clean, blocked, route, "place")


@pytest.mark.parametrize("mode", ["hover", "grasp"])
def test_unknown_inside_does_not_invalidate_safe_external_recheck(demo, mode):
    frames = [_covered(demo, False)] * 6
    initial = scene.observe(demo.camera, frames, 42, until=mode)
    assert initial.unresolved
    route = demo.planner.choose(demo.feedback.state, initial, mode)
    fresh = scene.observe(demo.camera, frames, 42, until=mode)
    checked = demo.planner.recheck(initial, fresh, route, mode)
    assert checked.unresolved and checked.rims
    with pytest.raises(ValueError, match="暂停投放"):
        checked.require_resolved()


def test_replay_recovers_preview_template_and_rechecks_raw_frames(demo, tmp_path, monkeypatch):
    cam = demo.camera
    bright = render(cam, demo.blocks, demo.box)
    dim = bright.copy()
    dim[dim == 234] = 176
    frames = iter([bright, bright] + [dim] * 6 + [dim])
    keys = iter([0, ord("s"), ord("q")])
    monkeypatch.setattr(gui.visual, "stream", lambda *_: nullcontext((lambda: next(frames).copy(), {})))
    monkeypatch.setattr(cv2, "waitKey", lambda _: next(keys))
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *_: 1)
    for key in ("namedWindow", "resizeWindow", "destroyAllWindows", "imshow"):
        monkeypatch.setattr(cv2, key, lambda *_: None)
    gui.live(cam, {}, {}, 42.0, tmp_path, strict=True)
    group = tmp_path / "P01"
    meta = json.loads((group / "result.json").read_text())
    assert meta["rim_lock"]["reused"] and meta["selection"]["passed"]

    def replay(**kwargs):
        folder = gui.replay(tmp_path, output=tmp_path / "results", strict=True, **kwargs)
        return json.loads((folder / "P01.json").read_text())["selection"]

    assert replay() == meta["selection"]
    assert not replay(enable_lock=False)["passed"]
    assert cv2.imwrite(str(group / "top_06.png"), np.full_like(dim, 170))
    assert not replay()["passed"]
    meta["rim_lock"]["template"]["profiles"][0][0][0] += 1
    with pytest.raises(ValueError, match="模板"):
        gui._restore_lock(cam, [dim] * 6, 42, meta)
