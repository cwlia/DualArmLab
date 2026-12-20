"""离线检测、调度、验抓、ACT 生命周期与无设备命令行回归。"""

import json
import sys
from concurrent.futures import Future
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from scripts.DualArmLab import hover_plan, hover_vision, so101
from scripts.DualArmLab.hover_trial import TABLE_Z
from scripts.DualArmLab.interface import IMAGE_KEYS, IMAGE_SHAPE
from scripts.DualArmLab.pick import cli, policy
from scripts.DualArmLab.pick.demo import Demo, render
from scripts.DualArmLab.pick.plan import rank
from scripts.DualArmLab.pick.policy import ACT, Feedback, Scripted, View
from scripts.DualArmLab.pick.scene import Scene, match, observe
from scripts.DualArmLab.pick.task import Counts, Options, Task, retry_target
from scripts.DualArmLab.pick.verify import GripJudge, check_hold, visual_lift

pytestmark = pytest.mark.hardware


@pytest.fixture
def demo() -> Demo:
    pytest.importorskip("placo")
    return Demo(1, speed=1.5)


def run(demo: Demo, options: Options, driver=None) -> Counts:
    state = demo.scan(options.until)
    task = Task(demo, demo.planner, driver or Scripted(), options)
    route = demo.planner.choose(task.command, state, options.until)
    return task.run(state, route)


@pytest.mark.parametrize("speed", [1.5, 2.0])
def test_four_blocks_in_fresh_images(demo: Demo, speed: float) -> None:
    demo = Demo(4, speed=speed)
    with pytest.raises(ValueError):
        hover_vision.detect(demo.camera, demo.view().top)
    assert run(demo, Options(blocks=4)) == Counts(4, 4, 4, 4, 0)
    fresh = demo.scan()
    assert not fresh.outside and len(fresh.inside) == 4
    assert not fresh.rim.slots(fresh.inside, True)
    assert len({tuple(row["cube_mm"]) for row in demo.events if row["event"] == "target"}) == 4
    assert [r["event"] for r in demo.events if r["event"] != "phase"] == [
        "target",
        "S",
        "takeover",
        "G",
        "handoff",
        "verified",
        "drop_plan",
        "aligned",
        "release_authorized",
        "placed",
    ] * 4


def test_empty_once_reacquires_and_resets(demo: Demo) -> None:
    demo.scenario = "empty-once"
    driver = Mock(wraps=Scripted())
    driver.name = "scripted"
    counts = run(demo, Options(retries=1), driver)
    assert counts == Counts(2, 0, 1, 1, 1)
    assert driver.start.call_count == driver.stop.call_count == 2
    targets = [c.args[0].target for c in driver.start.call_args_list]
    assert targets[0] is not targets[1]
    np.testing.assert_allclose(targets[0].top_mm, targets[1].top_mm)
    assert [e["result"] for e in demo.events if e["event"] == "handoff"] == ["empty", "held"]


def test_held_pose_replans_to_another_slot_before_moving(demo: Demo, monkeypatch: pytest.MonkeyPatch) -> None:
    direct = demo.planner.place

    def block_first(pose, scene, target, slot):
        if demo.held is not None and np.linalg.norm(slot - scene.rim.xy.mean(axis=0)) < 5:
            assert all(e.get("phase") != "B" for e in demo.events)
            raise ValueError("投放点不可达")
        return direct(pose, scene, target, slot)

    monkeypatch.setattr(demo.planner, "place", block_first)
    assert run(demo, Options()).placed == 1
    plan = next(e for e in demo.events if e["event"] == "drop_plan")
    assert plan["alternate"]
    placed = next(e for e in demo.events if e["event"] == "placed")
    np.testing.assert_allclose(plan["slot_xy_mm"], placed["cube_mm"][:2], atol=2)


def test_static_joint_error_is_corrected_before_closing_and_before_drop(demo: Demo) -> None:
    class OffsetStation(Demo):
        def tick(self, phase: str, q: np.ndarray, raw: np.ndarray | None = None) -> None:
            if phase in ("S", "pick", "B", "lower", "R", "E"):
                q = q + [-1.0, 0.6, 6.5, 1.9, 0.1, 0.0]
            super().tick(phase, q, raw)

    station = OffsetStation(1, speed=1.5)
    assert run(station, Options()) == Counts(1, 1, 1, 1, 0)
    close, aligned = (e for e in station.events if e["event"] in ("G", "aligned"))
    assert close["xy_error_mm"] <= 6 and abs(close["z_error_mm"]) <= 5
    assert 4 < np.max(np.abs(aligned["offset"])) <= 6


def test_far_pick_keeps_pitch_headroom_during_feedback_correction(demo: Demo) -> None:
    class Loaded(Demo):
        def tick(self, phase: str, q: np.ndarray, raw: np.ndarray | None = None) -> None:
            if phase == "pick":
                self.arm.forward(q)
                self.peak = max(self.peak, abs(sum(q[1:4]) + self.arm.offset - 90))
            if phase in ("S", "pick"):
                q = q + [-1.13, 0.50, 5.70, -0.52, -0.09, 0.0]
            super().tick(phase, q, raw)

    station = Loaded(1)
    station.peak = 0.0
    station.arm.offset = -6.2
    station.blocks[0][:2] = [343.5, -59.5]
    scene = station.scan("grasp")
    task = Task(station, station.planner, Scripted(), Options("grasp"))
    route = station.planner.choose(task.command, scene, "grasp")
    assert sum(route.approach[-1].end[1:4]) + station.arm.offset == pytest.approx(63)
    assert task.run(scene, route) == Counts(1, 1, 1, 0, 0)
    assert 31 < station.peak <= hover_plan.MAX_DOWN_TILT_DEG - 3 * 360 / 4095
    close = next(e for e in station.events if e["event"] == "G")
    assert close["xy_error_mm"] <= 6 and abs(close["z_error_mm"]) <= 5


def test_pick_reports_tilt_source_and_preserves_feedback_check(demo: Demo) -> None:
    demo.arm.offset = -6.2
    demo.blocks[0][:2] = [343.5, -59.5]
    scene = demo.scan("grasp")
    target = scene.outside[0]
    task = Task(demo, demo.planner, Scripted(), Options("grasp"))
    task.command = np.array([9.0, 21.35, -24.21, 70.06, -86.37, 20.0])
    tilted = task.command - [0, 0, 2.809, 0, 0, 0]
    demo.feedback = Feedback(task.command.copy(), 1, False)
    with pytest.raises(ValueError, match=r"待发指令.*31\.809°.*31\.788°.*0\.021"):
        task._request(tilted, scene, target)
    demo.feedback = Feedback(tilted, 2, False)
    with pytest.raises(ValueError, match=r"关节反馈.*31\.809°"):
        task._request(task.command, scene, target)
    np.testing.assert_array_equal(demo.feedback.state, tilted)
    demo.feedback = Feedback(task.command.copy(), 3, False)
    with pytest.raises(ValueError, match="闭爪前反馈未对中"):
        task._check_alignment(target, task.command - [0, 0, 0, 0, 0, 1])


@pytest.mark.parametrize(("opening", "contact"), [(10.7, False), (17.0, True), (1.0, True)])
def test_scripted_ambiguous_grip_cannot_start_lift(demo: Demo, opening: float, contact: bool) -> None:
    driver = Scripted()
    driver.start(demo.planner.choose(demo.feedback.state, demo.scan("grasp"), "grasp"))
    driver.frames = iter(())  # 模拟闭合段刚结束，下一帧准备抬升。
    obs = Feedback(np.r_[demo.feedback.state[:5], opening], 1, contact)
    with pytest.raises(ValueError, match="取消抬升"):
        driver.step(obs, demo.view())


def test_scripted_reduces_carried_offset_on_lift_without_touching_other_axes(demo: Demo) -> None:
    driver = Scripted()
    driver.start(demo.planner.choose(demo.feedback.state, demo.scan("grasp"), "grasp"))
    # 由接近竖直的夹取姿态过渡到更倾斜的抬升姿态，反馈补偿仍来自上一段。
    driver.offset = np.array([1.0, -1.0, -5.0, 0.0, 0.5, 0.0])
    lifted = np.array([9.0, 21.0, -24.0, 64.0, -86.0, 0.0])
    driver.frames = iter([(lifted, False), (lifted, False)])
    with pytest.raises(ValueError, match="偏离竖直向下"):
        demo.arm.forward(lifted + driver.offset)
    q = driver.step(demo.feedback, demo.view())
    demo.arm.forward(q)
    assert 0 < -driver.offset[2] < 5
    np.testing.assert_allclose(q[[0, 4, 5]], [10.0, -85.5, 0.0])
    np.testing.assert_allclose(driver.step(demo.feedback, demo.view()), q)


@pytest.mark.parametrize("until", ["grasp", "place"])
def test_act_drives_only_s_to_h_in_closed_loop(
    demo: Demo, monkeypatch: pytest.MonkeyPatch, until: str
) -> None:
    """Feed the normal ACT adapter a deterministic series of absolute actions, including a retry."""
    demo.scenario = "empty-once"
    monkeypatch.setattr(policy, "time", SimpleNamespace(perf_counter_ns=lambda: demo.feedback.state_ns))
    model = Scripted()

    class Engine:
        resets = 0

        def reset(self) -> None:
            self.resets += 1

        def get_action(self, frame: dict) -> np.ndarray:
            assert self.resets % 2
            np.testing.assert_allclose(frame["observation.state"], demo.feedback.state, atol=1e-4)
            q = model.step(demo.feedback, demo.view())
            assert q is not None
            return q

    class Immediate:
        def submit(self, fn, *args) -> Future:
            result = Future()
            result.set_result(fn(*args))
            return result

    class Adapter(ACT):
        def start(self, route) -> None:
            model.start(route)
            super().start(route)

    engine = Engine()
    adapter = Adapter(engine, Immediate())
    result = run(demo, Options(until=until, retries=1), adapter)
    assert result == Counts(2, 0, 1, int(until == "place"), 1)
    assert engine.resets == 4 and not adapter.active and adapter.pending is None
    assert (demo.held is not None) == (until == "grasp")
    names = [e["event"] for e in demo.events]
    assert names.count("takeover") == names.count("handoff") == 2
    assert names.count("prediction") > 10
    assert "prediction" not in names[names.index("verified") :]
    assert names.count("release_authorized") == int(until == "place")


@pytest.mark.parametrize(
    ("case", "text"),
    [
        ("slip", "失去持物|夹持状态异常"),
        ("occluded", "视觉证据不足"),
        ("miss", "方块数|新增方块"),
        ("empty-once", "空抓"),
    ],
)
def test_faults_do_not_count_as_placed(demo: Demo, case: str, text: str) -> None:
    demo.scenario = case
    with pytest.raises(ValueError, match=text):
        run(demo, Options(retries=int(case != "empty-once")))
    assert not any(e["event"] == "placed" for e in demo.events)
    assert any(e["event"] == "release_authorized" for e in demo.events) == (case == "miss")
    assert demo.items == 1


def test_last_lift_sample_cannot_stand_in_for_wrist_at_h(demo: Demo, monkeypatch: pytest.MonkeyPatch) -> None:
    # Prior lift frames all show the object. Only the live view at H is missing it.
    record = demo.event

    def event(name, **values):
        record(name, **values)
        if name == "handoff":
            demo.scenario = "occluded"

    confirm = Mock(return_value=False)
    monkeypatch.setattr(demo, "event", event)
    monkeypatch.setattr(demo, "confirm_grip", confirm)
    with pytest.raises(ValueError, match="视觉证据不足"):
        run(demo, Options(until="grasp"))
    confirm.assert_called_once()
    assert not any(e["event"] == "verified" for e in demo.events)


def test_reacquire_disallows_ambiguous_or_unrelated_motion(demo: Demo) -> None:
    old = demo.scan()
    block = old.outside[0]
    near = replace(block, top_mm=block.top_mm + [19, 0, 0])
    fresh = replace(old, outside=(near,))
    assert retry_target(old, fresh, block) is near
    for items in [(), (near, block), (replace(near, top_mm=near.top_mm + [4, 0, 0]),)]:
        with pytest.raises(ValueError, match="补抓目标"):
            retry_target(old, replace(fresh, outside=items), block)
    with pytest.raises(ValueError, match="关联"):
        old.check(fresh)
    with pytest.raises(ValueError, match="关联"):
        match([block, block], [block, block])
    with pytest.raises(ValueError, match="方块数"):
        old.after_place(old, block)
    with pytest.raises(ValueError, match="新增方块"):
        old.after_place(replace(old, outside=()), block)
    with pytest.raises(ValueError, match="白框"):
        old.check(replace(old, rim=None))


def test_frame_sampling_and_tray(demo: Demo) -> None:
    frame = demo.view().top
    assert observe(demo.camera, [frame], 42, snapshot=True).rim is not None
    with pytest.raises(ValueError, match="6 帧"):
        observe(demo.camera, [frame], 42)
    demo.blocks[0][0] += 6
    with pytest.raises(ValueError, match="位移"):
        observe(demo.camera, [frame] * 5 + [demo.view().top], 42)
    demo.blocks[0][:2] = demo.box
    scene = demo.scan()
    assert len(scene.inside) == 1 and not scene.outside
    with pytest.raises(ValueError, match="没有确认"):
        demo.planner.choose(demo.feedback.state, scene, "place")
    demo.blocks[0][:2] = demo.box + [52, 0]
    with pytest.raises(ValueError, match="框边"):
        demo.scan()


@pytest.mark.parametrize("until", ["hover", "grasp"])
def test_only_placement_needs_six_rim_detections(demo: Demo, until: str) -> None:
    visible = demo.view().top
    missing = render(demo.camera, demo.blocks, demo.box + 1000)
    for index in (0, 3, 5):
        frames = [visible] * 6
        frames[index] = missing
        partial = observe(demo.camera, frames, 42, until=until)
        assert partial.rim is not None and len(partial.outside) == 1
        with pytest.raises(ValueError, match="投放.*5/6"):
            observe(demo.camera, frames, 42, until="place")
    absent = observe(demo.camera, [missing] * 6, 42, until=until)
    assert absent.rim is None
    for old, fresh in ((partial, absent), (absent, partial)):
        route = demo.planner.choose(demo.feedback.state, old, until)
        checked = demo.planner.recheck(old, fresh, route, until)
        assert checked.rim is not None and checked.outside[0] is route.target
        with pytest.raises(ValueError, match="白框"):
            demo.planner.recheck(old, fresh, route, "place")
    demo.blocks[0][0] += 6
    with pytest.raises(ValueError, match="位移"):
        observe(demo.camera, [visible] * 4 + [missing, demo.view().top], 42, until=until)


def test_new_rim_cannot_hide_selected_target_or_remove_clearance(demo: Demo) -> None:
    missing = render(demo.camera, demo.blocks, demo.box + 1000)
    absent = observe(demo.camera, [missing] * 6, 42, until="hover")
    route = demo.planner.choose(demo.feedback.state, absent, "hover")
    for offset in (0, 72):
        demo.box = demo.blocks[0][:2] + [0, -offset]
        fresh = observe(demo.camera, [missing] * 5 + [demo.view().top], 42, until="hover")
        assert fresh.rim is not None
        with pytest.raises(ValueError, match="张爪空间不足"):
            demo.planner.recheck(absent, fresh, route, "hover")


@pytest.mark.parametrize("until", ["hover", "grasp"])
def test_rim_jitter_within_and_between_bursts_only_blocks_placement(demo: Demo, until: str) -> None:
    initial = demo.scan(until)
    original = demo.view().top
    shifted = render(demo.camera, demo.blocks, demo.box + [0, 10])
    frames = [original, shifted] * 3
    with pytest.raises(ValueError, match="投放框定位不一致.*角点最大差"):
        observe(demo.camera, frames, 42, until="place")
    route = demo.planner.choose(demo.feedback.state, initial, until)
    for burst in (frames, [shifted] * 6):
        fresh = observe(demo.camera, burst, 42, until=until)
        checked = demo.planner.recheck(initial, fresh, route, until)
        assert checked.outside[0] is route.target
        assert checked.rim_clearance(route.target.top_mm) > initial.rim_clearance(route.target.top_mm) + 5
    with pytest.raises(ValueError, match="投放框定位不一致"):
        demo.planner.recheck(initial, fresh, route, "place")
    # 首次识别留有空间，复拍有一帧框沿过近，不能因其余帧较远而忽略。
    close = render(demo.camera, demo.blocks, demo.box + [0, 36])
    fresh = observe(demo.camera, [original] * 5 + [close], 42, until=until)
    with pytest.raises(ValueError, match="张爪空间不足"):
        demo.planner.recheck(initial, fresh, route, until)


def test_grasp_retry_checks_clearance_instead_of_rim_registration(
    demo: Demo, monkeypatch: pytest.MonkeyPatch
) -> None:
    demo.scenario = "empty-once"
    scan = demo.scan

    def rescan(until: str) -> Scene:
        if demo.items:
            demo.box[0] += 8
        return scan(until)

    monkeypatch.setattr(demo, "scan", rescan)
    assert run(demo, Options(until="grasp", retries=1)) == Counts(2, 0, 1, 0, 1)


def test_rank_avoids_neighbours_and_skips_unreachable_targets(demo: Demo) -> None:
    old = demo.scan()
    target = old.outside[0]
    other = replace(target, top_mm=target.top_mm + [40, 0, 0])
    close = replace(old, outside=(target, other))
    with pytest.raises(ValueError, match="空间不足"):
        demo.planner.choose(demo.feedback.state, close, "place")
    with pytest.raises(ValueError, match="白框"):
        demo.planner.choose(demo.feedback.state, replace(old, rim=None), "place")
    distant = replace(target, top_mm=target.top_mm + [350, 0, 0], pixel=target.pixel + [50, 0], fit_px=0.0)
    local = replace(target, fit_px=1.24)
    scene = Scene((local, distant), (), None)
    assert rank(scene, distant.top_mm[:2])[0][0] is distant
    route = demo.planner.choose(demo.feedback.state, scene, "hover")
    assert route.target is local
    assert not route.pick and not route.place


def test_preview_checks_candidates_even_after_finding_one(demo: Demo, tmp_path: Path) -> None:
    demo.blocks.extend(
        [np.array([170.0, 95.0, demo.blocks[0][2]]), np.array([210.0, 95.0, demo.blocks[0][2]])]
    )
    scene = demo.scan()
    assert len(scene.outside) == 3
    original = demo.view().top
    cli._preview(demo.planner, demo.camera, demo.feedback.state, scene, original, Options(blocks=2), tmp_path)
    info = json.loads((tmp_path / "preview.json").read_text())
    assert info["available_first_targets"] == 1
    assert not info["allowed_for_motion"]
    first, *remaining = info["candidates"]
    assert first["status"] == "selected"
    assert all(item["status"] == "rejected" and "48 mm" in item["reason"] for item in remaining)
    np.testing.assert_array_equal(original, demo.view().top)
    assert (tmp_path / "selection.png").is_file()


def test_high_contact_slip_and_stationary_cube_rejected(demo: Demo) -> None:
    judge = GripJudge()
    contact = Feedback(np.array([0.0, 0, 0, 0, 0, 10]), 1, True)
    low = demo.blocks[0] + [0, 0, 12]
    high = low + [0, 0, 82]
    with pytest.raises(ValueError, match="尚未下降"):
        judge.observe(contact, high, demo.view())
    judge.observe(contact, low, demo.view())
    with pytest.raises(ValueError, match="滑落"):
        judge.observe(replace(contact, contact=False), low, demo.view())
    with pytest.raises(ValueError, match="夹持状态"):
        check_hold(contact, 13)
    # 指尖上移而桌面上的目标没有动。J6 锁存也不能令视觉通过。
    demo.held = 0
    for i in range(1, 7):
        judge.observe(contact, low + [0, 0, i * 13], replace(demo.view(), top_ns=i + 1, wrist_ns=i + 1))
    assert not visual_lift(demo.camera, judge.images)


def test_controller_spatial_guard_does_not_accept_release(demo: Demo) -> None:
    scene = demo.scan()
    task = Task(demo, demo.planner, Scripted(), Options())
    route = demo.planner.choose(task.command, scene, "place")
    task.command = route.pick[-1].end.copy()
    demo.feedback = Feedback(task.command.copy(), 2, True)
    task.held = 10
    with pytest.raises(ValueError, match="松爪"):
        task._request(task.command + [0, 0, 0, 0, 0, 5], scene, route.target)
    with pytest.raises(ValueError, match="跳变"):
        task._request(task.command + [17, 0, 0, 0, 0, 0], scene, route.target)
    with pytest.raises(ValueError, match="释放区"):
        task._allow_release(scene, route.slot)
    with pytest.raises(ValueError, match="开度"):
        task._request(task.command + [0, 0, 0, 0, 0, -20], scene, route.target)


@pytest.mark.parametrize(
    ("dx", "height", "occupied", "reason"),
    [
        (14.9, 32.1, False, None),  # 实机停在 lower 末帧，原 29 mm 上限误拦
        (20, 18, False, None),  # 偏离计划点超过 16 mm，仍有足够空间
        (0, 18, True, "已有块中心"),
        (37, 18, False, "距框边"),
        (70, 18, False, "距框边"),
        (0, 7.9, False, "高于框沿"),
        (0, 40.1, False, "高于框沿"),
    ],
)
def test_release_uses_actual_clearance(
    demo: Demo, monkeypatch: pytest.MonkeyPatch, dx: float, height: float, occupied: bool, reason: str | None
) -> None:
    scene = demo.scan()
    assert scene.rim is not None
    slot = scene.rim.xy.mean(axis=0)
    actual = np.r_[slot + [dx, 0], TABLE_Z + scene.rim.height_mm + height]
    if occupied:
        other = replace(scene.outside[0], top_mm=np.r_[slot + [0, 25], TABLE_Z + 20])
        scene = replace(scene, inside=(other,))
    task = Task(demo, demo.planner, Scripted(), Options())
    demo.feedback = Feedback(np.array([0.0, 0, 0, 0, 0, 10]), 1, True)
    task.held = 10
    monkeypatch.setattr(task, "centre", lambda: actual)
    if reason:
        with pytest.raises(ValueError, match=reason):
            task._allow_release(scene, slot)
        assert demo.events[-1]["event"] == "release_blocked"
        assert task.held == 10
    else:
        task._allow_release(scene, slot)
        assert demo.events[-1]["event"] == "release_authorized"
    assert demo.events[-1]["above_rim_mm"] == pytest.approx(height)
    assert demo.events[-1]["slot_error_mm"] == pytest.approx(dx)


def test_act_only_takes_grasp_and_resets(monkeypatch: pytest.MonkeyPatch) -> None:
    engine = Mock()
    worker = Mock()
    futures = [Future(), Future()]
    worker.submit.side_effect = futures
    clock = SimpleNamespace(perf_counter_ns=lambda: now)
    monkeypatch.setattr(policy, "time", clock)
    now = 1_000_000_000
    driver = ACT(engine, worker)
    driver.start(Mock())
    frame = np.ones(IMAGE_SHAPE, np.uint8)
    obs = Feedback(np.arange(6), now, False)
    view = View(frame, frame, now, now)
    assert driver.step(obs, view) is None and not worker.submit.called
    now += 10_000_000
    view = replace(view, top_ns=now, wrist_ns=now)
    assert driver.step(obs, view) is None
    assert driver.step(obs, view) is None and worker.submit.call_count == 1
    image_dict = worker.submit.call_args.args[2]
    assert set(image_dict) == {*IMAGE_KEYS, "observation.state"}
    assert image_dict["observation.state"].dtype == np.float32
    frame.fill(0)
    assert np.all(image_dict[IMAGE_KEYS[1]] == 1)
    futures[0].set_result([0.0, 1, 2, 3, 4, 5])
    now += 10_000_000
    np.testing.assert_allclose(driver.step(obs, replace(view, top_ns=now, wrist_ns=now)), np.arange(6))
    driver.stop()
    assert futures[1].cancelled() and engine.reset.call_count == 2
    with pytest.raises(RuntimeError, match="交还"):
        driver.step(obs, view)
    assert driver.pending is None


def test_act_expired_prediction_never_emitted(monkeypatch: pytest.MonkeyPatch) -> None:
    now = 1000
    monkeypatch.setattr(policy, "time", SimpleNamespace(perf_counter_ns=lambda: now))
    worker = Mock()
    worker.submit.return_value = Future()
    driver = ACT(Mock(), worker)
    driver.start(Mock())
    frame = np.zeros(IMAGE_SHAPE, np.uint8)

    def step():
        return driver.step(Feedback(np.zeros(6), now, False), View(frame, frame, now, now))

    now += 500
    assert step() is None
    driver.pending.set_result([1.0] * 6)
    now += 230_000_000
    with pytest.raises(RuntimeError, match="过期"):
        step()
    driver.stop()


@pytest.mark.parametrize(
    "stamps", [(0, 1), (1, 300_000_000), (300_000_001, 300_000_000), (300_000_000, 240_000_000)]
)
def test_freshness(stamps: tuple[int, int]) -> None:
    image = np.zeros(IMAGE_SHAPE, np.uint8)
    with pytest.raises(ValueError):
        View(image, image, *stamps).check(300_000_000, 300_000_000)


@pytest.mark.parametrize(
    "argv",
    [
        ["run", "--scripted"],
        ["run", "--execute"],
        ["run", "--scripted", "--execute", "--policy", "foo"],
        ["run", "--scripted", "--execute"],
        ["demo", "--blocks", "2", "--until", "hover"],
        ["demo", "--opening", "nan"],
        ["demo", "--retries", "2"],
        ["demo", "--seconds", "0"],
        ["demo", "--speed", "2.1"],
    ],
)
def test_errors_before_any_devices(argv: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    monkeypatch.setattr(cli, "_hardware", Mock(side_effect=AssertionError("opened")))
    with pytest.raises(SystemExit) as info:
        so101.main(["pick", *argv])
    assert info.value.code != 0


def test_demo_cli_without_real_configuration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("placo")
    monkeypatch.setattr(cli.visual, "calibration", Mock(side_effect=AssertionError("read real calibration")))
    folder = tmp_path / "demo"
    args = ["pick", "demo", "--output", str(folder), "--until", "hover"]
    so101.main(args)
    assert (folder / "selection.png").is_file()
    preview = json.loads((folder / "preview.json").read_text())
    assert (preview["speed_deg_s"], preview["speed_mm_s"]) == (40, 100)
    info = json.loads((folder / "demo.json").read_text())
    assert info["counts"]["attempts"] == 0 and info["allowed_for_motion"] is False
    assert info["session_completed"] and info["task_error"] is None
    with pytest.raises(SystemExit):
        so101.main(args)
    failed = tmp_path / "occluded"
    with pytest.raises(SystemExit) as result:
        so101.main(["pick", "demo", "--output", str(failed), "--scenario", "occluded"])
    assert result.value.code != 0
    report = json.loads((failed / "demo.json").read_text())
    assert not report["session_completed"] and "视觉证据不足" in report["task_error"]
    assert report["counts"]["grasps"] == report["counts"]["placed"] == 0
