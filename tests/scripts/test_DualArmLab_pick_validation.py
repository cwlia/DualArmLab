"""仅使用合成图、模拟舵机反馈和离线命令。"""

from dataclasses import replace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from scripts.DualArmLab import so101
from scripts.DualArmLab.hover_trial import TABLE_Z
from scripts.DualArmLab.pick import cli, free_area, validation, validation_rim
from scripts.DualArmLab.pick.demo import Demo, demo_camera, projection, render
from scripts.DualArmLab.pick.plan import Path, check_drop_height
from scripts.DualArmLab.pick.policy import Feedback, Scripted
from scripts.DualArmLab.pick.scene import Rim, _align, observe
from scripts.DualArmLab.pick.task import Options, Task

pytestmark = pytest.mark.hardware


@pytest.fixture
def table() -> Demo:
    pytest.importorskip("placo")
    demo = Demo(1, speed=2)
    demo.validating = True
    return demo


def test_touching_blocks_use_space_not_count(table):
    table.blocks.extend(np.array([x, -149.0, TABLE_Z]) for x in (200, 220))
    scene = table.scan()
    assert len(scene.outside) == 1
    slots = scene.slots()
    assert slots and not scene.safe_slot(table.blocks[1])
    for point in slots:
        assert scene.safe_slot(point)
        assert scene.areas[0].clearance(point) >= free_area.CORE_MM
        assert scene.rim.clearance(point) >= 20
    # 清空计数记录不改变任何投放坐标。
    np.testing.assert_allclose(replace(scene, inside=(), count_reliable=False).slots(), slots)
    route = table.planner.choose(table.planner.ready, scene, "place")
    assert scene.safe_slot(route.slot)


def test_single_bad_frame_excludes_its_footprint(table):
    scene = table.scan()
    frames = [table.view().top for _ in range(6)]
    frames[2] = render(table.camera, table.blocks + [np.r_[table.box, TABLE_Z]], table.box)
    changed = observe(table.camera, frames, 42, validation=True)
    assert not changed.safe_slot(table.box) and not changed.count_reliable
    assert scene.safe_slot(table.box)
    route = table.planner.choose(table.planner.ready, scene, "place")
    with pytest.raises(ValueError, match="净空不足"):
        table.planner.recheck(scene, changed, route, "place")


@pytest.mark.parametrize("colour", [(20, 20, 20), (252, 252, 252), (170, 160, 90), (90, 90, 90)])
def test_never_drop_into_shadow_glare_or_occlusion(table, colour):
    scene = table.scan()
    frame = table.view().top.copy()
    cv2.fillConvexPoly(frame, np.int32(scene.rim.pixels), colour)
    area = free_area.measure(table.camera, [frame], [scene.rim])
    bad = replace(scene, areas=(area,))
    assert not bad.slots()
    assert not bad.safe_slot(table.box, release=True)
    with pytest.raises(ValueError, match="没有可用投放位置"):
        table.planner.choose(table.planner.ready, bad, "place")


def test_corner_limit_is_local_to_validation_burst(table):
    rim = table.scan().rim
    xy = rim.xy.copy()
    xy[0, 0] += 6.84
    noisy = replace(rim, xy=xy)
    validation.check_burst([rim, noisy])
    with pytest.raises(ValueError, match="允许 5"):
        rim.check(noisy)
    with pytest.raises(ValueError, match="中心"):
        validation.check_burst([rim, replace(rim, xy=rim.xy + [5.5, 0])])
    xy[0, 0] += 0.2
    with pytest.raises(ValueError, match="允许 7"):
        validation.check_burst([rim, noisy])


def test_vision_retries_only_new_complete_batches(table, monkeypatch):
    monkeypatch.setattr(validation.time, "sleep", lambda _: None)
    good = [table.view().top for _ in range(6)]
    missing = [np.full_like(good[0], 165)] * 6
    read = Mock(side_effect=[missing, missing, good])
    scene, frames = validation.capture(read, table.camera, 42, minimum=1)
    assert len(scene.outside) == 1 and frames is good and read.call_count == 3
    read = Mock(return_value=missing)
    with pytest.raises(validation.RecaptureError):
        validation.capture(read, table.camera, 42)
    assert read.call_count == 3
    broken = Mock(side_effect=OSError("断线"))
    with pytest.raises(OSError):
        validation.capture(broken, table.camera, 42)
    broken.assert_called_once()
    photo = Mock(return_value=missing[:1])
    with pytest.raises(validation.RecaptureError):
        validation.capture(photo, table.camera, 42, snapshot=True)
    photo.assert_called_once()


def test_wait_for_rim_uses_first_stable_complete_batch(table, monkeypatch):
    monkeypatch.setattr(validation.time, "sleep", lambda _: None)
    rim = table.scan().rim
    moved = replace(rim, xy=rim.xy + [5.5, 0])
    partial = [[rim] * i + [None] * (6 - i) for i in (0, 5, 1, 4, 2, 5)]
    batches = [*partial, [rim] * 5 + [moved], [rim] * 6]
    monkeypatch.setattr(validation_rim, "series", Mock(side_effect=batches))
    images = [[table.view().top for _ in range(6)] for _ in batches]
    read = Mock(side_effect=images)
    samples = []
    scene, frames = validation.capture(read, table.camera, 42, minimum=1, wait_for_rim=True, samples=samples)
    assert len(scene.outside) == 1 and frames is images[-1]
    assert read.call_count == len(batches) and len(samples) == 6
    assert all(x is not None for x in samples)


def test_wait_for_rim_does_not_extend_other_retries(table, monkeypatch):
    monkeypatch.setattr(validation.time, "sleep", lambda _: None)
    good = [table.view().top for _ in range(6)]
    missing = [np.full_like(good[0], 165)] * 6
    read = Mock(side_effect=[missing, good] * 3)
    with pytest.raises(validation.RecaptureError, match="少于请求数量"):
        validation.capture(read, table.camera, 42, minimum=2, wait_for_rim=True)
    assert read.call_count == 6
    for error in (KeyboardInterrupt(), OSError("断线"), ValueError("从臂已移动")):
        read = Mock(side_effect=[missing, error])
        with pytest.raises(type(error)):
            validation.capture(read, table.camera, 42, wait_for_rim=True)
        assert read.call_count == 2
    for options in ({"snapshot": True}, {"guide": table.scan().rim}):
        read = Mock()
        with pytest.raises(ValueError, match="口令前"):
            validation.capture(read, table.camera, 42, wait_for_rim=True, **options)
        read.assert_not_called()


def test_review_only_compares_and_rejects_wrong_camera(table, tmp_path):
    import json

    from scripts.DualArmLab.pick.calibration_review import compare

    scene = table.scan()
    camera = table.camera
    original = camera.t_base_camera.copy()
    candidate = original.copy()
    candidate[0, 3] += 0.01
    data = {
        "status": "diagnostic_only",
        "allowed_for_motion": False,
        "calibration_id": "review",
        "base_frame": "base_link",
        "image_wh": [640, 480],
        "pixel_space": "raw",
        "length_unit": "m",
        "source_sha256": {"top_C01": "abc"},
        "top": {
            "K": camera.intrinsics.matrix.tolist(),
            "D": camera.intrinsics.distortion.tolist(),
            "T_camera_board": np.eye(4).tolist(),
        },
        "alternatives": {"A": {"T_base_camera": candidate.tolist(), "T_base_board": candidate.tolist()}},
    }
    path = tmp_path / "review.json"
    path.write_text(json.dumps(data))
    report = compare(camera, scene, path, "abc")
    assert not report["allowed_for_motion"]
    assert report["alternatives"]["A"]["block_1"]["distance_mm"] == pytest.approx(10)
    np.testing.assert_array_equal(camera.t_base_camera, original)
    with pytest.raises(ValueError, match="主摄内参"):
        compare(camera, scene, path, "another")
    data["alternatives"]["A"]["T_base_board"] = original.tolist()
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="变换不一致"):
        compare(camera, scene, path, "abc")


def test_park_wait_does_not_retry_fault(monkeypatch):
    monkeypatch.setattr(validation.time, "sleep", lambda _: None)
    read = Mock(side_effect=[ValueError("从臂未停稳，请检查支撑"), "ready"])
    assert validation.wait_park(read) == "ready"
    read = Mock(side_effect=ValueError("J3 超限"))
    with pytest.raises(ValueError, match="超限"):
        validation.wait_park(read)
    read.assert_called_once()


def test_four_releases_even_when_no_interior_count(monkeypatch, table):
    demo = Demo(4, speed=2)
    demo.validating = True
    scan = demo.scan

    def no_count(until="place"):
        return replace(scan(until), inside=(), count_reliable=False)

    monkeypatch.setattr(demo, "scan", no_count)
    scene = demo.scan()
    task = Task(demo, demo.planner, Scripted(), Options(blocks=4))
    counts = task.run(scene, demo.planner.choose(task.command, scene, "place"))
    assert (counts.grasps, counts.placed) == (4, 0)
    assert sum(e["event"] == "placement_unverified" for e in demo.events) == 4
    assert not scan().outside
    assert all(
        np.linalg.norm(x[:2] - y[:2]) >= 28 for i, x in enumerate(demo.blocks) for y in demo.blocks[i + 1 :]
    )


def test_table_changes_and_missed_drop_still_block(table):
    table.scenario = "miss"
    scene = table.scan()
    task = Task(table, table.planner, Scripted(), Options())
    with pytest.raises(ValueError, match="方块数"):
        task.run(scene, table.planner.choose(task.command, scene, "place"))
    assert not task.counts.placed


def test_history_reduces_score_but_does_not_veto_white(table):
    scene = table.scan()
    empty = replace(scene, outside=())
    after, block = scene.after_release(empty, scene.outside[0], table.box)
    assert block is None and after.safe_slot(table.box)
    assert after.released == (tuple(table.box),)
    grid, scores = free_area.rank_points(after.areas, after.rims, after.released, None)
    _, empty_scores = free_area.rank_points(after.areas, after.rims, (), None)
    index = np.flatnonzero((grid == table.box).all(axis=1))[0]
    assert scores[index] == pytest.approx(empty_scores[index] - 0.1)
    assert np.linalg.norm(after.slots()[0] - table.box) > 0
    with pytest.raises(ValueError, match="框外"):
        replace(after, obstacles=(np.zeros((3, 2)),)).require_resolved()


@pytest.mark.parametrize(
    "args",
    [
        ["run", "--execute", "--policy", "never"],
        ["demo", "--until", "hover"],
        ["preview", "--refine-s"],
        ["run", "--execute", "--scripted", "--refine-s"],
    ],
)
def test_validation_never_loads_policy_or_devices(args, monkeypatch):
    monkeypatch.setattr(cli.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(cli.visual, "calibration", Mock(side_effect=AssertionError("device access")))
    with pytest.raises(SystemExit) as exc:
        so101.main(["pick", *args, "--validation"])
    assert exc.value.code


def test_inside_detection_failure_cannot_choose_or_block_slot(table, monkeypatch):
    normal = table.scan()
    monkeypatch.setattr(validation.interior, "inspect", Mock(side_effect=ValueError("无法计数")))
    uncertain = table.scan()
    assert not uncertain.count_reliable
    np.testing.assert_allclose(uncertain.slots(), normal.slots())
    assert uncertain.safe_slot(uncertain.slots()[0])


def test_replan_after_place_requires_another_preflight_and_is_bounded(tmp_path, monkeypatch):
    monkeypatch.setattr(cli.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(cli.visual, "calibration", lambda *args: (None, {"box_rim_height_mm": 42}))
    monkeypatch.setattr(cli.hover_trial, "fixed_reference", lambda *args: {})
    hardware = Mock(side_effect=validation.RepreviewError("框位置改变"))
    monkeypatch.setattr(cli, "_hardware", hardware)
    dest = tmp_path / "run"
    with pytest.raises(SystemExit):
        so101.main(["pick", "run", "--scripted", "--execute", "--validation", "--output", str(dest)])
    assert [call.args[2] for call in hardware.call_args_list] == [dest, dest / "replan"]


def test_only_pre_power_rim_failure_can_return_to_wait_repeatedly(tmp_path, monkeypatch):
    monkeypatch.setattr(cli.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(cli.visual, "calibration", lambda *args: (None, {"box_rim_height_mm": 42}))
    monkeypatch.setattr(cli.hover_trial, "fixed_reference", lambda *args: {})
    # 运动阶段的普通缺框异常必须直接退出，不得隐式发起下一轮运动。
    hardware = Mock(
        side_effect=[validation.RimRepreviewError("复拍失败")] * 4
        + [validation.RimNotReadyError("运动中缺框")]
    )
    monkeypatch.setattr(cli, "_hardware", hardware)
    dest = tmp_path / "run"
    with pytest.raises(SystemExit):
        so101.main(["pick", "run", "--scripted", "--execute", "--validation", "--output", str(dest)])
    assert [call.args[2] for call in hardware.call_args_list] == [
        dest,
        dest / "replan",
        dest / "replan-2",
        dest / "replan-3",
        dest / "replan-4",
    ]


def test_validation_counts_unconfirmed_separately(tmp_path):
    import json

    from scripts.DualArmLab.pick.report import summarize

    path = tmp_path / "pick_test.jsonl"
    events = [
        {"event": "pick_config", "validation": True},
        {"event": "target"},
        {"event": "placed"},
        {"event": "target"},
        {"event": "placement_unverified"},
        {"event": "counts", "placed": 1},
        {"event": "stop", "dropped": 0, "reason": "正常退出"},
    ]
    path.write_text("".join(json.dumps(e) + "\n" for e in events))
    report = summarize(path)
    assert report["session_completed"]
    assert (report["unverified"], report["reviewed_releases"], report["confirmed_fraction"]) == (1, 2, 0.5)


def test_partial_white_patch_allows_overlap_and_checks_all_observations(table):
    scene = table.scan()
    # 只有半径 7 mm 的中心白区，旧外接圆和 31 mm 间隔都不满足。
    origin = table.box.astype(int) - 8
    y, x = np.indices((17, 17))
    radius = np.maximum(0, 7 - np.hypot(x - 8, y - 8))
    patch = free_area.FreeArea(origin, radius, np.full_like(radius, 18))
    partial = replace(scene, areas=(patch,), released=(tuple(table.box + [0, 15]),))
    route = table.planner.choose(table.planner.ready, partial, "place")
    np.testing.assert_allclose(route.slot, table.box)
    assert partial.safe_slot(route.slot, release=True)
    assert not partial.safe_slot(route.slot + [0, 3], release=True)
    hidden = replace(patch, origin=origin + [3, 0])
    combined = replace(partial, areas=(patch, hidden))
    assert not combined.safe_slot(route.slot)
    assert all(combined.safe_slot(p) for p in combined.slots())
    with pytest.raises(ValueError, match="净空不足"):
        partial.recheck(replace(scene, areas=(hidden,)), route)


def test_border_margin_and_source_ranking(table):
    scene = table.scan()
    grid = np.full((121, 121), 24.0)
    area = free_area.FreeArea(table.box.astype(int) - 60, grid, grid * 2)
    rim = replace(scene.rim, xy=table.box + np.array([[-50, -40], [-50, 40], [50, 40], [50, -40]]))
    scene = replace(scene, areas=(area,), rim=rim, extra_rims=(replace(rim, xy=rim.xy[::-1]),))
    assert scene.safe_slot(table.box + [30, 0])
    assert not scene.safe_slot(table.box + [31, 0])
    assert scene.safe_slot(table.box + [31, 0], release=True)
    assert not scene.safe_slot(table.box + [32, 0], release=True)
    points, scores = free_area.rank_points(scene.areas, scene.rims, (), table.box + [100, 0])
    expected = np.array([rim.clearance(p) for p in points])
    assert np.all(expected >= 20)
    close = points[scores.argmax()]
    assert close[0] > table.box[0]
    assert scene.slots(table.box - [100, 0])[0][0] < table.box[0]


def test_validation_clearance_uses_lower_finger_and_holds_before_release(table, monkeypatch):
    scene = table.scan()
    tips = np.tile(np.r_[table.box, TABLE_Z + 60], (2, 1))
    check_drop_height(tips, scene)
    low = tips.copy()
    low[0, 2] -= 4
    with pytest.raises(ValueError, match="下降净空不足"):
        check_drop_height(np.stack((tips, low, tips)), scene)
    task = Task(table, table.planner, Scripted(), Options())
    table.feedback = Feedback(np.array([0.0, 0, 0, 0, 0, 10]), 1, True)
    task.held = 10
    monkeypatch.setattr(table.arm, "forward", Mock(return_value=low))
    with pytest.raises(ValueError, match="下降净空不足"):
        task._allow_release(scene, table.box)
    assert task.held == 10 and table.events[-1]["event"] == "release_blocked"
    monkeypatch.setattr(table.arm, "forward", Mock(side_effect=[tips, low]))
    tick = Mock()
    monkeypatch.setattr(task, "_tick", tick)
    with pytest.raises(ValueError, match="下降净空不足"):
        task._follow([Path("lower", np.zeros((4, 6)), True)], scene)
    tick.assert_called_once()


def test_no_fallback_if_frame_hides_centre_or_rim_is_invalid(table):
    scene = table.scan()
    area = scene.areas[0]
    dim = replace(area, distance=np.full_like(area.distance, free_area.CORE_MM - 0.1))
    assert not replace(scene, areas=(area, dim)).slots()
    broken = replace(scene.rim, xy=np.zeros((4, 2)))
    with pytest.raises(ValueError, match="凸四边形"):
        replace(scene, rim=broken).slots()


def test_second_layer_obstruction_is_not_white(table, monkeypatch):
    scene = table.scan()
    original = free_area.project

    def obscured_above_first_layer(camera, xy, z):
        uv = original(camera, xy, z)
        if z > TABLE_Z + 21:
            uv[:] = -1
        return uv

    monkeypatch.setattr(free_area, "project", obscured_above_first_layer)
    area = free_area.measure(table.camera, [table.view().top], [scene.rim])
    assert scene.slots() and not replace(scene, areas=(area,)).slots()


def _coloured_rim(camera, size=(103, 82), angle=15, shift=0, height=42):
    # 独立构造有色差的桌面与开口，走实拍帧相同的彩色分支。
    rotate = cv2.getRotationMatrix2D((0, 0), angle, 1)[:, :2]
    corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    xy = np.array([245 + shift, -44]) + (corners * np.array(size) / 2) @ rotate
    pixels = projection(camera, np.column_stack((xy, np.full(4, TABLE_Z + height))))
    frame = np.full((480, 640, 3), (124, 126, 129), np.uint8)
    cv2.fillConvexPoly(frame, np.rint(pixels).astype(np.int32), (172, 164, 157))
    return frame, Rim(pixels, xy, height)


@pytest.mark.parametrize("angle", [0, 15, 35, 78])
def test_measured_opening_is_free_to_rotate_and_translate(angle):
    camera = demo_camera()
    frame, truth = _coloured_rim(camera, angle=angle, shift=2)
    detected = validation_rim.detect(camera, frame, 42)
    assert detected is not None
    np.testing.assert_allclose(validation_rim.dimensions(detected.xy), [103, 82], atol=1e-6)
    assert np.max(np.linalg.norm(_align(detected.xy, truth.xy) - truth.xy, axis=1)) < 4
    assert detected.height_mm == 42


@pytest.mark.parametrize(("size", "z"), [((113, 85), 42), ((99, 76), 42), ((99, 76), 0)])
def test_validation_does_not_force_a_wrong_rectangle_onto_model(size, z):
    camera = demo_camera()
    frame, wrong = _coloured_rim(camera, size=size, height=z)
    _, guide = _coloured_rim(camera)
    assert not validation_rim.plausible(wrong.xy)
    assert validation_rim.detect(camera, frame, 42) is None
    assert validation_rim.detect(camera, frame, 42, guide) is None


def test_outer_edges_yield_inner_opening_and_guide_cannot_hide_motion():
    camera = demo_camera()
    frame, outer = _coloured_rim(camera, size=(105, 84))
    inner = validation_rim.detect(camera, frame, 42, outer)
    assert inner is not None
    np.testing.assert_allclose(validation_rim.dimensions(inner.xy), [103, 82])
    moved, _ = _coloured_rim(camera, shift=10)
    fresh = validation_rim.detect(camera, moved, 42, inner)
    assert fresh is not None
    with pytest.raises(ValueError, match="投放框定位不一致"):
        inner.check(fresh)
    with pytest.raises(ValueError, match="42 mm"):
        validation_rim.detect(camera, frame, 39, outer)


def test_missing_edge_cannot_borrow_evidence_from_other_frames():
    camera = demo_camera()
    frame, guide = _coloured_rim(camera)
    partial = frame.copy()
    partial[:210] = (124, 126, 129)
    results = validation_rim.series(camera, [frame, partial, frame], 42, guide)
    assert results[0] is not None and results[1] is None and results[2] is not None


def test_camera_board_pattern_is_distinct_from_stacked_dark_blocks():
    corners = np.array([[2, 2], [130, 2], [130, 130], [2, 130]], dtype=float)
    patch = np.full((136, 136), 163, np.uint8)
    patch[25:96, 37:108] = 22
    assert not validation_rim._board_pattern(patch, corners)
    for x in range(42, 103, 13):
        for y in range(30, 92, 13):
            patch[y : y + 3, x : x + 3] = 156
    assert validation_rim._board_pattern(patch, corners)


def test_default_mode_does_not_call_measured_model(table, monkeypatch):
    monkeypatch.setattr(validation_rim, "series", Mock(side_effect=AssertionError("验证逻辑泄漏")))
    frame = table.view().top
    assert observe(table.camera, [frame] * 6, 42).rim is not None


def test_rim_seed_boundary_is_independent_of_rotation_roundoff():
    base = validation_rim.CORNERS
    size = np.array([104.0, np.nextafter(77.0, 0.0)])
    assert validation_rim.plausible(base * (size / 2))
    assert not validation_rim.plausible(base * [52.0, 76.9 / 2])


@pytest.mark.parametrize(("w", "h", "primary"), [(28, 31, True), (27, 28, False)])
def test_validation_outside_fit_does_not_change_normal_picking(w, h, primary):
    from scripts.DualArmLab.hover_vision import candidates

    camera = demo_camera()
    frame = render(camera, [], np.array([245, -44]))
    # 第一种轮廓在常规分割下约 1.41 px，第二种仅在弱光补检下达到约 1.43 px。
    frame[225 : 225 + h, 445 : 445 + w] = 20
    assert not candidates(camera, frame)
    assert bool(candidates(camera, frame, max_fit_px=1.5)) == primary
    normal = observe(camera, [frame] * 6, 42)
    assert not normal.outside and normal.obstacles
    check = observe(camera, [frame] * 6, 42, validation=True)
    check.require_resolved()
    assert len(check.outside) == 1 and 1.25 <= check.outside[0].fit_px < 1.5


def test_validation_still_rejects_poor_fit_and_inconsistent_frames():
    camera = demo_camera()
    frame = render(camera, [], np.array([245, -44]))
    frame[225:253, 445:471] = 20
    bad = observe(camera, [frame] * 6, 42, validation=True)
    assert not bad.outside and bad.obstacles
    with pytest.raises(ValueError, match="未确认"):
        bad.require_resolved()
    good = frame.copy()
    good[225:253, 471] = 20
    with pytest.raises(ValueError):
        observe(camera, [good] * 5 + [frame], 42, validation=True)


def test_validation_inside_count_keeps_original_fit_limit():
    from scripts.DualArmLab.hover_vision import candidates

    camera = demo_camera()
    frame = render(camera, [], np.array([245, -44]))
    frame[240:262, 320:351] = 20
    assert not candidates(camera, frame) and candidates(camera, frame, max_fit_px=1.5)
    check = observe(camera, [frame] * 6, 42, validation=True)
    assert not check.inside and not check.outside and not check.count_reliable
