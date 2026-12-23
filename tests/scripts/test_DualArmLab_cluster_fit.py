"""正式选块使用合成图测试分割、遮挡、帧一致性和不可抓间距。"""

import numpy as np
import pytest

from scripts.DualArmLab.hover_trial import TABLE_Z
from scripts.DualArmLab.pick import box_review, plan, scene
from scripts.DualArmLab.pick.demo import demo_camera, render


def sample(offsets):
    cam = demo_camera()
    box = np.array([245.0, -44.0])
    frame = render(cam, [np.r_[box + off, TABLE_Z] for off in offsets], box)
    return cam, box, frame


@pytest.mark.parametrize("offsets", [[[-10, 0], [10, 12]], [[-10, 0], [10, 12], [10, -9]]])
def test_merged_silhouette_must_fit_each_cube_in_six_frames(offsets):
    cam, box, frame = sample(offsets)
    observed = scene.observe(cam, [frame] * 6, 42)
    observed.require_resolved()
    assert len(observed.inside) == len(offsets) and not observed.outside
    for offset in offsets:
        assert min(np.linalg.norm(c.top_mm[:2] - box - offset) for c in observed.inside) < 1
    # 不接受单帧消失后用其余帧补齐数量。
    empty = render(cam, [], box)
    with pytest.raises(ValueError, match="方块数"):
        scene.observe(cam, [frame] * 5 + [empty], 42)


def test_no_promotion_from_preview_or_overlapping_blocks(monkeypatch):
    cam, _, frame = sample([[0, 0], [10, 0]])
    monkeypatch.setattr(box_review, "_cluster", lambda *_: [[310.0, 240.0], [320.0, 240.0]])
    observed = scene.observe(cam, [frame] * 6, 42)
    assert not observed.inside
    with pytest.raises(ValueError, match="暂停投放"):
        observed.require_resolved()


def test_close_neighbours_do_not_become_graspable_by_splitting():
    cam, box, frame = sample([[90, 0], [110, 15]])
    observed = scene.observe(cam, [frame] * 6, 42)
    assert len(observed.outside) == 2 and not observed.inside
    assert all(gap < plan.MIN_GAP for _, _, gap in plan.rank(observed, box))


def test_near_rim_stays_rejected():
    cam, _, frame = sample([[68, 0]])
    with pytest.raises(ValueError, match="框边过近"):
        scene.observe(cam, [frame] * 6, 42)


def test_lost_colour_rim_cannot_borrow_previous_frame(monkeypatch):
    cam, _, frame = sample([[100, 0]])
    rim = scene.detect_rim(cam, frame, 42)
    fits = iter([rim] * 5 + [None])
    monkeypatch.setattr(scene, "_top_rim", lambda *_: next(fits))
    with pytest.raises(ValueError, match="5/6"):
        scene.observe(cam, [frame] * 6, 42)


def test_external_silhouette_ignores_pinhole_but_rejects_hollow_object():
    from scripts.DualArmLab.pick.cluster_fit import _quality

    models = np.zeros((2, 45, 70), np.uint8)
    models[0, 10:35, 10:35] = 1
    models[1, 10:35, 35:60] = 1
    observed = models.max(0)
    observed[22, 21] = 0
    iou, metrics = _quality(observed, models)
    assert 0.99 < iou < 1 and max(row[0] for row in metrics) == 0
    observed[17:27, 16:26] = 0
    assert _quality(observed, models) == (0, [])


def test_alternate_rim_guide_cannot_replace_missing_frame(monkeypatch):
    cam, _, frame = sample([[100, 0]])
    rim = scene.detect_rim(cam, frame, 42)
    frames = [frame.copy() for _ in range(6)]
    frames[3][:] = 0

    def find(camera, image, height, guide):
        return rim if image.any() else None

    monkeypatch.setattr(scene, "_top_rim", find)
    with pytest.raises(ValueError, match="5/6"):
        scene.observe(cam, frames, 42)


def test_late_rim_seed_still_checks_first_image(monkeypatch):
    cam, _, frame = sample([[100, 0]])
    rim = scene.detect_rim(cam, frame, 42)
    frames = [frame.copy() for _ in range(6)]
    frames[0][0, 0, 0] = 0

    def find(camera, image, height, guide):
        return None if image is frames[0] else rim

    monkeypatch.setattr(scene, "_top_rim", find)
    with pytest.raises(ValueError, match="5/6"):
        scene.observe(cam, frames, 42)
