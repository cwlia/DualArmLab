"""复拍与初拍必须共同满足锁定目标的张爪空间。仅使用合成图和离线几何。"""

from dataclasses import replace

import numpy as np
import pytest

from scripts.DualArmLab.pick.demo import Demo
from scripts.DualArmLab.pick.plan import MIN_GAP, rank
from scripts.DualArmLab.pick.scene import Scene, observe
from tests.scripts.test_DualArmLab_pick_blue_box import _scene

pytestmark = pytest.mark.hardware


@pytest.fixture
def demo() -> Demo:
    pytest.importorskip("placo")
    return Demo(1, speed=2)


def _scan(demo: Demo, mode: str = "formal", blue: bool = False) -> Scene:
    if blue:
        _, frame, _ = _scene(offset=demo.box - [245, -44], blocks=[(227, -19)])
    else:
        frame = demo.view().top[:, :, ::-1]
    return observe(demo.camera, [frame] * 6, 42, validation=mode == "validation", act_slots=mode == "act")


@pytest.mark.parametrize("mode", ["formal", "act", "validation"])
@pytest.mark.parametrize("blue", [False, True])
def test_recheck_vetoes_four_mm_towards_block(demo: Demo, mode: str, blue: bool) -> None:
    demo.box[1] = -109
    old = _scan(demo, mode, blue)
    state = demo.feedback.state
    route = demo.planner.choose(state, old, "place")
    demo.box[1] += 4
    fresh = _scan(demo, mode, blue)
    old.check_rim(fresh)  # 在 5 mm 角点容差内，但不再满足 48 mm 抓取净空。
    assert rank(old, demo.box)[0][2] >= MIN_GAP > rank(fresh, demo.box)[0][2]
    with pytest.raises(ValueError, match="张爪空间不足"):
        demo.planner.choose(state, fresh, "place")
    with pytest.raises(ValueError, match="张爪空间不足|距框沿过近"):
        demo.planner.recheck(old, fresh, route, "place")


@pytest.mark.parametrize("mode", ["formal", "act", "validation"])
def test_neighbour_crosses_old_target_margin_in_reordered_scan(demo: Demo, mode: str) -> None:
    old = _scan(demo, mode)
    target = old.outside[0]
    neighbour = replace(target, top_mm=target.top_mm + [49, 0, 0])
    old = replace(old, outside=(target, neighbour))
    route = demo.planner.choose(demo.feedback.state, old, "place", locked=target)
    moved = tuple(replace(c, top_mm=c.top_mm - [1.5, 0, 0]) for c in reversed(old.outside))
    fresh = replace(old, outside=moved)
    assert rank(fresh, demo.box)[0][2] == pytest.approx(49)
    # 各自单看两幅图都合格，复拍的邻块离原路线目标仅 47.5 mm。
    with pytest.raises(ValueError, match="张爪空间不足"):
        demo.planner.recheck(old, fresh, route, "place")


def test_recheck_preserves_occlusions_from_both_batches(demo: Demo) -> None:
    scene = _scan(demo, "act")
    target = scene.outside[0]
    route = demo.planner.choose(demo.feedback.state, scene, "place")
    mask = np.float32(target.top_mm[:2] + [[49, -2], [55, -2], [55, 2], [49, 2]])
    old = replace(scene, self_occlusions=(mask,), released=((229.0, -119.0),))
    fresh = replace(scene, outside=(replace(target, top_mm=target.top_mm + [1.5, 0, 0]),))
    with pytest.raises(ValueError, match="张爪空间不足"):
        demo.planner.recheck(old, fresh, route, "place")
    fresh = replace(scene, self_occlusions=(mask + 100,))
    checked = demo.planner.recheck(old, fresh, route, "place")
    assert checked.outside[0] is target and len(checked.self_occlusions) == 2
    assert checked.released == old.released and len(checked.areas) == 2


def test_recheck_never_changes_placement_mode(demo: Demo) -> None:
    formal, act, validation = (_scan(demo, mode) for mode in ("formal", "act", "validation"))
    for old, fresh in ((act, validation), (validation, act), (formal, act), (act, formal)):
        route = demo.planner.choose(demo.feedback.state, old, "place")
        with pytest.raises(ValueError, match="复拍模式"):
            demo.planner.recheck(old, fresh, route, "place")


def test_act_rechecks_known_blocks_and_keeps_clearance_at_release(demo: Demo) -> None:
    scene = _scan(demo, "act")
    route = demo.planner.choose(demo.feedback.state, scene, "place")
    cube = replace(route.target, top_mm=np.r_[route.slot + [30, 0], route.target.top_mm[2]])
    crowded = replace(scene, inside=(cube,))
    assert crowded.safe_slot(route.slot, release=True)
    assert not crowded.safe_slot(route.slot)
    assert not crowded.safe_slot(route.slot + [3, 0], release=True)
    with pytest.raises(ValueError, match="净空不足"):
        demo.planner.recheck(scene, crowded, route, "place")
    with pytest.raises(ValueError, match="净空不足"):
        demo.planner.place(route.pick[-1].end, crowded, route.target, route.slot)


def test_act_keeps_centres_for_clearance_when_one_frame_misses_a_block() -> None:
    a, b = (220, -56), (270, -56)
    camera, pair, _ = _scene(blocks=[a, b])
    _, single, _ = _scene(blocks=[a])
    _, empty, _ = _scene()
    frames = [pair] * 5 + [single]
    scene = observe(camera, frames, 42, act_slots=True)
    clean = observe(camera, [empty] * 6, 42, act_slots=True)
    validation = observe(camera, frames, 42, validation=True)
    assert not scene.count_reliable and not scene.inside
    assert not validation.count_reliable and not validation.inside
    # 25 mm 处原图中心空白，仍须执行 ACT 的 31/28 mm 规划和释放间距。
    for centre in (a, b):
        point = np.array(centre) + [0, 25]
        assert validation.safe_slot(point) and clean.safe_slot(point)
        for checked in (scene, clean.remember(scene), scene.remember(clean)):
            assert not checked.safe_slot(point)
            assert not checked.safe_slot(point, release=True)
        assert not scene.remember(clean, point).safe_slot(point)
        assert clean.remember(scene, point).safe_slot(point)
