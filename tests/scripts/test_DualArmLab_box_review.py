"""只读白框预览，丢框、粘连和重采用合成画面测试。"""

import cv2
import numpy as np
import pytest

from scripts.DualArmLab.hover_trial import TABLE_Z
from scripts.DualArmLab.pick import box_review as review
from scripts.DualArmLab.pick.demo import demo_camera, render


def sample():
    cam = demo_camera()
    box = np.array([245.0, -44.0])
    frame = render(cam, [np.r_[box, TABLE_Z]], box)
    return cam, frame


def test_tracker_expires_and_reacquires_without_stale_count():
    cam, image = sample()
    row = review.measure(cam, image, 42)
    assert len(row.inside) == 1
    tracker = review.Tracker()
    assert tracker.accept(row, 0) == (None, False)
    assert tracker.accept(row, 0.08)[1]
    ghost, valid = tracker.accept(None, 0.16)
    assert not valid and ghost is not None
    blank = np.full_like(image, 155)
    # 虚线只标旧边，不能在当前帧中央绘制旧的黑块编号。
    view = review.overlay(blank, ghost, valid)
    assert np.all(view[225:255, 305:335] == 155)
    assert tracker.accept(None, 0.58) == (None, False)
    assert tracker.accept(row, 0.6) == (None, False)
    assert tracker.accept(row, 1.2) == (None, False)
    assert tracker.accept(row, 1.3)[1]


def test_burst_rejects_one_missing_frame_or_cube():
    cam, frame = sample()
    empty = render(cam, [], np.array([245.0, -44.0]))
    row, spread = review.burst(cam, [empty] * 6, 42)
    assert spread < 1 and not len(row.inside) and not row.unknown
    for missing in (np.full_like(frame, 155), empty):
        with pytest.raises(ValueError):
            review.burst(cam, [frame] * 5 + [missing], 42)


def test_split_needs_evidence_and_keeps_single_cube():
    cam, frame = sample()
    frame[227:254, 294:347] = 20
    row = review.measure(cam, frame, 42)
    assert row.unknown and not len(row.inside)
    frame[227:254, 320:347] = 31
    frame[191:217, 270:296] = 21
    row = review.measure(cam, frame, 42)
    assert len(row.inside) == 3 and not row.unknown
    np.testing.assert_allclose(sorted(row.inside[:, 0]), [282.5, 307, 333], atol=2)


def test_occlusion_needs_support_from_surrounding_rim():
    strip = np.full((161, 161), 150, np.uint8)
    strip[:29] = 128
    strip[132:] = 166
    strip[108:132, 71:89] = 20
    _, _, _, flags = review._edges(strip, 104, 82)
    assert flags == (False, True)
    strip[132:] = 150
    score, *_ = review._edges(strip, 104, 82)
    assert not np.isfinite(score)


def test_outside_drop_does_not_erase_the_rim_or_inside():
    cam, frame = sample()
    box = np.array([245.0, -44.0])
    more = render(cam, [np.r_[box, TABLE_Z], np.r_[box + [100, 0], TABLE_Z]], box)
    tracker = review.Tracker()
    hit = review.measure(cam, more, 42)
    assert len(hit.outside) == 1
    tracker.accept(hit, 0)
    tracker.accept(hit, 0.05)
    fresh, valid = tracker.accept(review.measure(cam, frame, 42), 0.1)
    assert valid and not fresh.outside_stable and len(fresh.inside) == 1
    saved, _ = review.burst(cam, [more] * 5 + [frame], 42)
    assert not saved.outside_stable and len(saved.inside) == 1


def test_failed_first_proposal_still_searches_pale_edges(monkeypatch):
    cam, frame = sample()
    frame[:] = 170
    cv2.rectangle(frame, (250, 184), (390, 296), (145, 145, 145), -1)
    # 模拟支架干扰，原图和模糊图都只返回同一错误位置。
    monkeypatch.setattr(review.rc, "guide", lambda *args: (np.array([160.0, -122.0]), np.array([1.0, 0.0])))
    row = review.measure(cam, frame, 42)
    assert row is not None
    np.testing.assert_allclose(row.rim.pixels.mean(axis=0), [320, 240], atol=3)
    frame[:] = 170
    assert review.measure(cam, frame, 42) is None


def test_pair_with_opposing_notches_without_brightness_seam():
    cam, frame = sample()
    frame[:] = 170
    contour = np.int32(
        [
            [294, 227],
            [315, 227],
            [320, 233],
            [325, 227],
            [346, 227],
            [346, 253],
            [325, 253],
            [320, 247],
            [315, 253],
            [294, 253],
        ]
    )
    cv2.fillPoly(frame, [contour], (22, 22, 22))
    gray = frame[:, :, 0].copy()
    points = cv2.findNonZero((gray < 60).astype(np.uint8))
    assert len(review._split(cam, gray, points)) == 2
    gray[227:254, 294:347] = 22
    assert not review._split(cam, gray, cv2.findNonZero((gray < 60).astype(np.uint8)))


def marked_frame(angle: float = 0, ids: tuple[int, ...] = (21, 22), visible: bool = True):
    cam, frame = sample()
    if not visible:
        frame[:] = 170
    dictionary = cv2.aruco.getPredefinedDictionary(review.rc.DICTS["aruco"])
    for x, code in zip((221, 419, 528), ids, strict=False):
        tag = cv2.aruco.generateImageMarker(dictionary, code, 33)
        frame[224:257, x - 16 : x + 17] = tag[:, :, None]
    if angle:
        frame = cv2.warpAffine(
            frame, cv2.getRotationMatrix2D((320, 240), angle, 1), (640, 480), borderValue=(170, 170, 170)
        )
    return cam, frame


@pytest.mark.parametrize("angle", [0, 30, 90, 158])
def test_tag_pair_with_rotation(angle):
    cam, frame = marked_frame(angle)
    raw = frame.copy()
    row = review.measure(cam, frame, 42, use_aruco=True)
    assert row.markers.mode == "aruco_edges"
    assert len(row.inside) == 1 and not len(row.outside)
    assert abs(row.markers.gap_mm - 144) < 3
    np.testing.assert_allclose(row.markers.predicted.pixels.mean(0), [320, 240], atol=1.5)
    np.testing.assert_array_equal(frame, raw)


def test_tags_only_estimate_and_dropouts():
    cam, frame = marked_frame(visible=False)
    row, _ = review.burst(cam, [frame] * 6, 42, use_aruco=True)
    assert row.frame_modes == ("aruco_estimate",) * 6
    assert len(row.inside) == len(row.outside) == 0
    _, valid = marked_frame()
    _, partial = marked_frame(ids=(21,))
    row, _ = review.burst(cam, [valid] * 5 + [partial], 42, use_aruco=True)
    assert row.frame_modes.count("aruco_edges") == 5 and row.frame_modes[-1] == "edges"
    assert row.markers.warning
    _, blank = marked_frame(ids=(21,), visible=False)
    assert review.measure(cam, blank, 42, use_aruco=True) is None


@pytest.mark.parametrize("ids", [(21,), (21, 22, 21), (7,), (21, 21), ()])
def test_unusable_pair_does_not_supply_geometry(ids):
    cam, frame = marked_frame(ids=ids)
    row = review.measure(cam, frame, 42, use_aruco=True)
    assert row.markers.mode == "edges" and row.markers.predicted is None
    assert len(row.inside) == 1


def test_bad_spacing_uses_visible_edges():
    cam, frame = marked_frame(ids=(21,))
    dictionary = cv2.aruco.getPredefinedDictionary(review.rc.DICTS["aruco"])
    frame[224:257, 500:533] = cv2.aruco.generateImageMarker(dictionary, 22, 33)[:, :, None]
    row = review.measure(cam, frame, 42, use_aruco=True)
    assert row.markers.warning and row.markers.mode == "edges" and row.markers.predicted is None


def test_default_preview_and_capture_never_decode_markers(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("默认模式不应检测白框方向码")

    monkeypatch.setattr(review.rc, "marker_groups", forbidden)
    cam, frame = marked_frame()
    tracker = review.Tracker()
    tracker.update(cam, frame, 42)
    row, valid = tracker.update(cam, frame, 42)
    assert valid and row.markers.mode == "edges" and not row.markers.quads
    saved, _ = review.burst(cam, [frame] * 6, 42)
    assert saved.frame_modes == ("edges",) * 6
    _, blank = marked_frame(visible=False)
    assert review.measure(cam, blank, 42) is None


def test_gripper_plate_rejected_even_with_a_good_rectangular_outline():
    cam, frame = sample()
    frame[:] = 170
    cv2.rectangle(frame, (250, 184), (390, 296), (145, 145, 145), -1)
    rim = review.measure(cam, frame, 42).rim
    for x in range(298, 345, 14):
        for y in (230, 246):
            cv2.circle(frame, (x, y), 3, (20, 20, 20), -1)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    assert review._gripper_plate(gray, rim.pixels)
    assert review.measure(cam, frame, 42, rim) is None
    assert review.measure(cam, frame, 42) is None


def test_visible_block_does_not_move_rim_or_trigger_cutoff():
    strip = np.full((161, 161), 150, np.uint8)
    strip[:29] = 128
    strip[132:] = 166
    baseline = review._edges(strip, 104, 82)
    strip[104:127, 71:89] = 20
    result = review._edges(strip, 104, 82)
    assert result[1:3] == baseline[1:3]
    assert result[3] == (False, False)


def test_touching_outside_pair_keeps_two_distinct_model_fits():
    cam = demo_camera()
    box = np.array([245.0, -44.0])
    points = [np.r_[box + [90, 0], TABLE_Z], np.r_[box + [110, 15], TABLE_Z]]
    frame = render(cam, points, box)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    contours = cv2.findContours((gray < 60).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    assert len(contours) == 1
    row, _ = review.burst(cam, [frame] * 6, 42)
    assert row.outside_stable and row.outside_pairs == 1 and len(row.outside) == 2
    assert not len(row.inside)
    assert np.linalg.norm(row.outside[0] - row.outside[1]) > 15


def test_long_dark_object_without_two_cores_is_not_a_pair():
    cam, frame = sample()
    gray = np.full(frame.shape[:2], 165, np.uint8)
    gray[210:236, 415:469] = 20
    contour = cv2.findContours((gray < 60).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0][0]
    assert not review._outside_pair(cam, gray, contour)
    assert not review._paired_tops(cam, gray, contour)


def test_shallow_seam_requires_projected_pair():
    cam = demo_camera()
    box = np.array([245.0, -44.0])
    frame = render(cam, [np.r_[box + [90, 0], TABLE_Z], np.r_[box + [110, 10], TABLE_Z]], box)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    contour = cv2.findContours((gray < 60).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0][0]
    assert not review._outside_pair(cam, gray, contour)
    assert len(review._paired_tops(cam, gray, contour)) == 2
    row = review.measure(cam, frame, 42)
    assert row.outside_pairs == 1 and len(row.outside) == 2
    # 保留外轮廓但挖掉中心，不得把空心零件识别为两个方块。
    x, y, w, h = cv2.boundingRect(contour)
    gray[y + h // 4 : y + 3 * h // 4, x + w // 4 : x + 3 * w // 4] = 180
    assert not review._paired_tops(cam, gray, contour)


def test_partial_edge_does_not_create_an_inside_coordinate():
    cam = demo_camera()
    frame = render(cam, [], np.array([245.0, -44.0]))
    row = review.measure(cam, frame, 42)
    gray = np.full(frame.shape[:2], 160, np.uint8)
    gray[188:204, 306:333] = 18
    assert review._partial_edge(cam, gray, row.rim, (306, 188, 27, 16)) is not None
    gray[220:236, 306:333] = 18
    assert review._partial_edge(cam, gray, row.rim, (306, 220, 27, 16)) is None
    frame[188:204, 306:333] = 18
    row = review.measure(cam, frame, 42)
    assert row.partial_count == 1 and row.unknown and not len(row.inside)


def test_first_valid_rim_can_still_be_a_lower_edge(monkeypatch):
    cam, frame = sample()
    rim = review.measure(cam, frame, 42).rim
    lower = review.Rim(rim.pixels + [18, 0], rim.xy + [15, 0], 42)
    monkeypatch.setattr(review.rc, "guide", lambda *args: (np.zeros(2), np.array([1.0, 0.0])))
    monkeypatch.setattr(review, "_pale_pairs", lambda *args: ())
    hits = iter([(lower, (False,) * 4, 81.0), (rim, (False,) * 4, 80.0)])
    monkeypatch.setattr(review, "_search", lambda *args, **kwargs: next(hits))
    monkeypatch.setattr(review, "_wall_score", lambda camera, image, r: 20 if r is lower else 25)
    assert review.refine(cam, frame, 42)[0] is rim


def test_motion_drops_stale_labels_and_requires_stable_frames():
    cam, frame = sample()
    moving = frame.copy()
    moving[90:300, 165:350] = [60, 80, 110]
    tracker = review.Tracker()
    tracker.update(cam, frame, 42)
    assert tracker.update(cam, frame, 42)[1]
    assert tracker.update(cam, moving, 42) == (None, False) and tracker.moving
    assert tracker.update(cam, frame, 42) == (None, False)
    assert not tracker.update(cam, frame, 42)[1]
    assert tracker.update(cam, frame, 42)[1]
    with pytest.raises(ValueError, match="画面变化"):
        review.burst(cam, [frame, moving, frame, frame, frame, frame], 42)


@pytest.mark.parametrize("offsets", [[[-10, 0], [10, 12]], [[-10, 0], [10, 12], [10, -9]]])
def test_diagonal_clusters_are_counted_before_erosion(offsets):
    cam = demo_camera()
    box = np.array([245.0, -44.0])
    frame = render(cam, [np.r_[box + offset, TABLE_Z] for offset in offsets], box)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    contours = cv2.findContours((gray < 60).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    assert len(contours) == 1
    assert len(review._cluster(cam, gray, contours[0])) == len(offsets)
    row, _ = review.burst(cam, [frame] * 6, 42)
    assert len(row.inside) == len(offsets)
    assert not row.unknown and not len(row.outside)


def test_complete_near_rim_block_gets_separate_preview_flag():
    cam = demo_camera()
    box = np.array([245.0, -44.0])
    frame = render(cam, [np.r_[box + [68, 0], TABLE_Z]], box)
    row, _ = review.burst(cam, [frame] * 6, 42)
    assert row.outside_stable and len(row.outside) == len(row.near_rim) == 1
    assert not len(row.inside) and not row.unknown
    np.testing.assert_allclose(row.outside, row.near_rim)
    crossing = render(cam, [np.r_[box + [61, 0], TABLE_Z]], box)
    ambiguous = review.measure(cam, crossing, 42)
    assert not ambiguous.near_rim and not len(ambiguous.outside)


@pytest.mark.parametrize("angle", [0, 15, 35, 60, 90, 135])
def test_rotated_solid_bar_without_seam_is_not_a_cluster(angle):
    cam = demo_camera()
    gray = np.full((480, 640), 160, np.uint8)
    poly = np.int32(cv2.boxPoints(((320, 240), (53, 26), angle)))
    cv2.fillConvexPoly(gray, poly, 20)
    contour = cv2.findContours((gray < 60).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0][0]
    assert not review._cluster(cam, gray, contour)


def test_unlocked_preview_reuses_search_seed_but_measures_every_frame(monkeypatch):
    cam, frame = sample()
    row = review.measure(cam, frame, 42)
    guides = []

    def measure(camera, image, height, guide=None, *, use_aruco=False):
        guides.append(guide)
        return review.replace(row, rim=review.replace(row.rim, pixels=row.rim.pixels + len(guides)))

    monkeypatch.setattr(review, "measure", measure)
    tracker = review.Tracker(enable_lock=False)
    for _ in range(3):
        tracker.update(cam, frame, 42)
    assert len(guides) == 3 and guides[0] is None
    assert guides[1] is not None and guides[2] is guides[1]


def test_inside_flicker_does_not_clear_confirmed_rim_or_outside():
    cam, frame = sample()
    hit = review.measure(cam, frame, 42)
    full = review.replace(hit, outside=np.array([[420.0, 245.0]]))
    missing = review.replace(full, inside=np.empty((0, 2)), unknown=[(290, 210, 40, 40)])
    tracker = review.Tracker()
    tracker.accept(full, 0)
    assert tracker.accept(full, 0.05)[1]
    for i, entry in enumerate((missing, full, missing, full), 2):
        row, valid = tracker.accept(entry, i * 0.05)
        assert valid and row.outside_stable and len(row.outside) == 1
        assert not row.inside_stable and not len(row.inside)
    row, valid = tracker.accept(full, 0.35)
    assert valid and row.inside_stable and len(row.inside) == 1


def test_preview_ignores_unmarked_bar_and_tracks_confirmed_pairs():
    cam, _ = sample()
    gray = np.full((480, 640), 175, np.uint8)
    gray[220:246, 325:377] = 18
    contour = cv2.findContours(np.uint8(gray < 60), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0][0]
    assert not review._preview_pair(cam, gray, contour)
    old = np.array([[100.0, 101.0], [130.0, 100.0]])
    new = np.array([[131.0, 102.0], [100.0, 99.0]])
    np.testing.assert_allclose(review._smooth_confirmed(old, new), [[100.0, 100.0], [130.5, 101.0]])


def test_refit_checks_every_image_and_never_fills_a_missing_rim(monkeypatch):
    cam, frame = sample()
    rim = review.measure(cam, frame, 42).rim
    frames = [frame.copy() for _ in range(6)]
    frames[2][0, 0] = 1

    def refit(camera, image, height, guide=None, **kwargs):
        assert kwargs["strict"]
        return None if image is frames[2] else (rim, (), 60.0)

    monkeypatch.setattr(review, "refine", refit)
    rows = review.refit_series(cam, frames, 42)
    assert [r is not None for r in rows] == [True, True, False, True, True, True]
    frames[2][:] = 0
    assert not review.refit_series(cam, frames, 42)


def test_lock_only_reuses_edges_and_rechecks_contents(monkeypatch):
    cam, frame = sample()
    tracker = review.Tracker()
    tracker.update(cam, frame, 42)
    assert tracker.update(cam, frame, 42)[1] and tracker.lock is not None
    first = tracker.lock

    def unexpected(*args, **kwargs):
        pytest.fail("静止时不应重新拟合框沿")

    monkeypatch.setattr(review, "refine", unexpected)
    assert review.confirm_lock(cam, [frame] * 6, 42, first).reused
    empty = render(cam, [], np.array([245.0, -44.0]))
    for _ in range(4):
        row, valid = tracker.update(cam, empty, 42)
    assert valid and tracker.lock is first and len(row.inside) == 0 and row.inside_stable
    assert tracker.fit_calls == 2


def test_lock_measures_from_fixed_anchor_and_rejects_drift_rotation_or_lost_edge():
    cam, frame = sample()
    first = review.confirm_lock(cam, [frame] * 6, 42)
    assert first is not None
    lock = first.lock

    def shift(px):
        return cv2.warpAffine(frame, np.float32([[1, 0, px], [0, 1, 0]]), (640, 480))

    for x in (1, 2, 4):
        assert lock.track(cam, shift(x), 42) is not None
    assert lock.track(cam, shift(12), 42) is None
    rotated = cv2.warpAffine(frame, cv2.getRotationMatrix2D((320, 240), 10, 1), (640, 480))
    assert lock.track(cam, rotated, 42) is None
    assert lock.track(cam, frame, 40) is None
    blank = np.full_like(frame, 155)
    assert review.confirm_lock(cam, [frame] * 5 + [blank], 42, lock) is None
    missing = frame.copy()
    missing[150:214] = 155
    assert lock.track(cam, missing, 42) is None
    assert review.confirm_lock(cam, [frame] * 4 + [shift(12), frame], 42, lock) is None
