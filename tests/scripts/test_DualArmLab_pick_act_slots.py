"""ACT 空位取放。合成静态图和离线事件，不访问设备。"""

import argparse
import json
from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import pytest

from scripts.DualArmLab.pick import add_commands, cli
from scripts.DualArmLab.pick.aligned import AlignedDriver
from scripts.DualArmLab.pick.demo import Demo
from scripts.DualArmLab.pick.report import summarize
from scripts.DualArmLab.pick.task import Options
from scripts.DualArmLab.pick.validation import SlotScene

pytestmark = pytest.mark.hardware


def preview(monkeypatch, tmp_path, *extra):
    parser = argparse.ArgumentParser()
    add_commands(parser)
    args = parser.parse_args(["preview", "--act-slots", "--blocks", "4", "--output", str(tmp_path / "run"), *extra])
    monkeypatch.setattr(cli.visual, "calibration", lambda *args: (None, {"box_rim_height_mm": 42}))
    monkeypatch.setattr(cli.hover_trial, "fixed_reference", lambda *args: {})
    hardware = Mock()
    monkeypatch.setattr(cli, "_hardware", hardware)
    cli.run(args)
    hardware.assert_called_once()
    return hardware.call_args.args[:2]


def test_preview_keeps_refinement_and_exact_driver(monkeypatch, tmp_path):
    args, options = preview(monkeypatch, tmp_path)
    assert args.speed == 1 and args.opening == 20
    assert options == Options(blocks=4, refine_s=True, act_slots=True)
    planner = Mock()
    with pytest.raises(ValueError, match="增量 ACT"):
        options.check_driver(Mock(), planner)
    driver = Mock(spec=AlignedDriver)
    driver.arm, driver.active, driver.spec = planner.arm, False, {}
    options.check_driver(driver, planner)
    for key in ("controller_table_mm", "frame_shift_mm"):
        driver.spec = {key: 0.0}
        with pytest.raises(ValueError, match="0704"):
            options.check_driver(driver, planner)


@pytest.mark.parametrize("args", [
    ("--validation",), ("--until", "hover"), ("--retries", "1"), ("--opening", "25"), ("--speed", "2"),
])
def test_preview_rejects_incompatible_modes(monkeypatch, tmp_path, args):
    with pytest.raises(ValueError):
        preview(monkeypatch, tmp_path, *args)


@pytest.fixture
def slots(tmp_path):
    pytest.importorskip("placo")
    demo = Demo(1, speed=1)
    frames = [demo.view().top for _ in range(6)]
    scene = cli._selection(demo.camera, frames, 42, Options(refine_s=True, act_slots=True), tmp_path)
    assert type(scene) is SlotScene
    return scene


def test_lock_b_and_retain_prior_occupancy(slots):
    point = slots.slots()[0]
    locked = replace(slots, preferred_slot=tuple(point))
    np.testing.assert_allclose(locked.slots(), [point])
    cube = replace(slots.outside[0], top_mm=np.r_[point, 20])
    updated = locked.remember(replace(slots, inside=(cube,)))
    assert not updated.safe_slot(point, release=True)
    assert replace(updated, preferred_slot=None).slots()
    with pytest.raises(ValueError, match="落点 B"):
        updated.slots()


def test_preview_slot_stays_locked_until_release(slots):
    point = slots.slots()[0]
    locked = replace(slots, preferred_slot=tuple(point))
    route = Mock(target=slots.outside[0], slot=point)
    checked = locked.recheck(slots, route)
    np.testing.assert_allclose(checked.slots(), [point])
    cube = replace(route.target, top_mm=np.r_[point, 20])
    occupied = replace(checked, inside=(cube,))
    with pytest.raises(ValueError, match="落点 B"):
        occupied.slots()
    fresh = replace(slots, outside=(), inside=(cube,))
    following, added = checked.after_release(fresh, route.target, point)
    assert added is cube and following.preferred_slot is None
    assert following.slots()


def test_uncertain_count_never_hides_a_block_outside(slots):
    point = slots.slots()[0]
    target = slots.outside[0]
    unknown = replace(slots, count_reliable=False)
    with pytest.raises(ValueError):
        slots.after_release(unknown, target, point)
    following, added = slots.after_release(replace(unknown, outside=()), target, point)
    assert added is None and following.released == (tuple(point),)
    inside = replace(target, top_mm=np.r_[point, 20])
    _, added = slots.after_release(replace(slots, outside=(), inside=(inside,)), target, point)
    assert added is inside


def test_four_reviews_do_not_imply_four_successes(tmp_path):
    path = tmp_path / "pick.jsonl"
    events = [{"event": "pick_config", "act_slots": True}]
    for i in range(4):
        events.extend([{"event": "target"}, {"event": "slot", "round": i + 1},
                       {"event": "placement_unverified" if i else "placed"}])
    events.extend([{"event": "counts", "placed": 1}, {"event": "stop", "dropped": 0, "reason": "正常退出"}])
    path.write_text("".join(json.dumps(event) + "\n" for event in events))
    result = summarize(path)
    assert result["session_completed"]
    assert (result["reviewed_releases"], result["unverified"], result["confirmed_fraction"]) == (4, 3, 0.25)
