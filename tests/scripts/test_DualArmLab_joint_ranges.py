"""SO-101 离线回归。对照 FK、孪生网页、标定和日志，不访问串口。"""

import json
import math
import re
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.DualArmLab import joint_ranges as ranges, pose

WEB = Path(__file__).resolve().parents[2] / "examples/DualArmLab/web-twin"
BOUNDS = [[610, 3180], [1500, 3901], [760, 2970], [1380, 3743], [0, 4095]]


def test_web_and_fk_model_agree():
    html = (WEB / "DualArmLab.html").read_text(encoding="utf-8")
    embedded = json.loads(re.search(r'"limits":\s*(\[\[.*?\]\])', html)[1])
    model = pose.MODEL.read_bytes()
    assert [list(pair) for pair in ranges.model_limits_rad(model).values()] == embedded[6:11]
    angles = [0, 0, 96.92308, 98.02198, 0]
    assert ranges.outside_joints(angles, pose.model_limits(model)) == ["J3", "J4"]
    assert ranges.outside_joints(angles, ranges.calibrated_limits(BOUNDS)) == []


@pytest.mark.skipif(not shutil.which("node"), reason="web-twin requires Node")
def test_web_local_ranges_match_both_arms():
    leader = [[lo + 1, hi] for lo, hi in BOUNDS]
    spans = [hi - lo for arm in (leader, BOUNDS) for lo, hi in [*arm, [400, 2100]]]
    result = subprocess.check_output(
        [
            "node", "--input-type=module", "-e",
            """import {localRanges} from './feedback.mjs'
            console.log(JSON.stringify(localRanges(Array(12).fill([0,1]), JSON.parse(process.argv[1]))))""",
            json.dumps(spans),
        ],
        cwd=WEB,
        text=True,
    )
    web = json.loads(result)
    for offset, arm in ((0, leader), (6, BOUNDS)):
        for i, pair in enumerate(ranges.calibrated_limits(arm).values(), offset):
            assert list(map(math.degrees, web[i])) == pytest.approx(pair)
        assert web[offset + 5] == [0, 1]


def test_lifecycle_keeps_feedback_separate_from_writes():
    bus = {
        name: SimpleNamespace(range_min=lo, range_max=hi)
        for name, (lo, hi) in zip(ranges.ARM_JOINTS, BOUNDS, strict=True)
    }
    assert ranges.arm_snapshot(bus) == BOUNDS
    for name in ranges.ARM_JOINTS:
        expected = (99, 201) if name in ranges.EDGE_JOINTS else (100, 200)
        assert ranges.feedback_bounds(name, 100, 200, 4095, follower=False, leader_step=1) == expected
        assert ranges.feedback_bounds(name, 100, 200, 4095, follower=False, leader_step=None) == (100, 200)
        assert ranges.feedback_bounds(name, 100, 200, 4095, follower=True, leader_step=1) == (100, 200)
    assert not ranges.in_count_range(99, 100, 200)
    assert not ranges.in_count_range(True, 0, 4095)
    assert ranges.in_count_range(100, 100, 200)


@pytest.mark.parametrize("pair", [[0, True], [3, 3], [-1, 4095], [3, 4096], [0], "bad"])
def test_invalid_endpoints(pair):
    with pytest.raises(ValueError, match="标定范围"):
        ranges.validate_snapshot([*BOUNDS[:4], pair])


def test_log_rounding_never_hides_a_one_tick_error():
    lo, hi = BOUNDS[3]
    end = round(ranges.count_degrees(hi, lo, hi), 5)
    ranges.verify_logged_angle(end, lo, hi, label="J4", index=0, source="state")
    with pytest.raises(ValueError, match="超过从臂标定"):
        ranges.verify_logged_angle(end + 0.00002, lo, hi, label="J4", index=0, source="state")
    request = round(ranges.count_degrees(hi - 1, lo, hi), 5)
    ranges.verify_logged_angle(request, lo, hi, label="J4", index=0, source="action", target=hi - 1)
    for target in (hi, hi - 2, hi + 1, None):
        with pytest.raises(ValueError, match="原始目标"):
            ranges.verify_logged_angle(request, lo, hi, label="J4", index=0, source="action", target=target)


def test_narrower_snapshot_is_checked_even_inside_urdf(monkeypatch):
    from scripts.DualArmLab import grasp_clip

    frame = {"seq": 1, "state": [0] * 6, "follower_raw": {f"J{i}": 2000 for i in range(1, 6)}}
    frame["follower_raw"]["J4"] = 2201
    motion = {"frames": [frame], "follower_ranges": [[1800, 2200] for _ in range(5)]}
    monkeypatch.setattr(pose, "FollowerFK", lambda: SimpleNamespace())
    with pytest.raises(ValueError, match="J4.*原始反馈"):
        grasp_clip.tool_xyz_mm([frame["state"]], motion=motion, evidence={})


def test_narrower_snapshot_rejects_wrong_target_inside_model(monkeypatch):
    from scripts.DualArmLab import grasp_clip

    counts = {f"J{i}": 2000 for i in range(1, 6)}
    frame = {"seq": 1, "state": [0] * 6, "follower_raw": counts, "target_raw": {**counts, "J3": 1999}}
    motion = {"frames": [frame], "follower_ranges": [[1800, 2200] for _ in range(5)]}
    fake = SimpleNamespace(compute=lambda state: {"outside_model": []})
    monkeypatch.setattr(pose, "FollowerFK", lambda: fake)
    with pytest.raises(ValueError, match="J3.*原始目标"):
        grasp_clip.tool_xyz_mm([[0] * 6], motion=motion, evidence={}, source="action")
